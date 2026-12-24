"""Resumable extraction, JSON repair, missing-review recovery, and manifests."""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from .batching import make_batches, recovery_batch
from .prompts import canonical, extraction_messages, repair_messages
from .schemas import EXTRACTION_SCHEMA, strict_json_loads, validate_extraction
from .validation import coverage


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def parse_event(event: dict, batch: dict) -> tuple[dict | None, str | None]:
    try:
        content = event["response"]["message"]["content"]
        value = strict_json_loads(content)
        return validate_extraction(value, batch["batch_id"], batch["product_id"]), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def execute_batch(batch: dict, client, config: dict, system_prompt: str, prompt_hash: str, private_root: Path, purpose: str) -> dict:
    parsed_path = private_root / "parsed_results" / f"{batch['batch_id']}.json"
    expected_ids = [row["review_id"] for row in batch["reviews"]]
    if parsed_path.exists():
        saved = json.loads(parsed_path.read_text(encoding="utf-8"))
        if saved["input_review_ids"] != expected_ids or saved["prompt_sha256"] != prompt_hash or saved["model_digest"] != config["model_digest"]:
            raise RuntimeError("saved batch result does not match current input/prompt/model")
        return saved
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    initial = client.chat(batch["batch_id"] + "_extract", extraction_messages(batch, system_prompt), EXTRACTION_SCHEMA, purpose)
    parsed, error = parse_event(initial, batch)
    repaired = None
    if parsed is None and int(config["json_repair_retries"]) == 1:
        raw = initial.get("response", {}).get("message", {}).get("content", "")
        repaired = client.chat(batch["batch_id"] + "_json_repair", repair_messages(raw, batch), EXTRACTION_SCHEMA, purpose + "_json_repair")
        parsed, repair_error = parse_event(repaired, batch)
        error = None if parsed is not None else f"initial={error}; repair={repair_error}"
    result = {
        "batch_id": batch["batch_id"],
        "input_review_ids": expected_ids,
        "input_review_count": len(expected_ids),
        "estimated_prompt_tokens": batch["estimated_prompt_tokens"],
        "model": config["model"],
        "model_digest": config["model_digest"],
        "prompt_sha256": prompt_hash,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "seconds": time.monotonic() - started,
        "initial_json_schema_success": parsed is not None and repaired is None,
        "json_repair_attempted": repaired is not None,
        "final_json_schema_success": parsed is not None,
        "parse_error": error,
        "actual_prompt_tokens": initial.get("response", {}).get("prompt_eval_count"),
        "actual_output_tokens": initial.get("response", {}).get("eval_count"),
        "repair_prompt_tokens": repaired.get("response", {}).get("prompt_eval_count") if repaired else None,
        "repair_output_tokens": repaired.get("response", {}).get("eval_count") if repaired else None,
        "response": parsed,
    }
    atomic_json(parsed_path, result)
    append_jsonl(private_root / "manifests" / "batch_manifest.jsonl", {key: value for key, value in result.items() if key != "response"})
    return result


def unique_known(output_reviews: list[dict], input_ids: set[str]) -> dict[str, dict]:
    result = {}
    for row in output_reviews:
        review_id = row.get("review_id")
        if review_id in input_ids and review_id not in result:
            result[review_id] = row
    return result


def run_scope(reviews: list[dict], scope: str, client, config: dict, system_prompt: str, private_root: Path) -> dict:
    prompt_hash = sha256_text(system_prompt)
    batches = make_batches(reviews, scope, config, system_prompt)
    first_results = [execute_batch(batch, client, config, system_prompt, prompt_hash, private_root, scope) for batch in batches]
    first_rows = [row for result in first_results if result["response"] for row in result["response"]["reviews"]]
    input_ids = [row["review_id"] for row in reviews]
    first_coverage = coverage(input_ids, first_rows)
    invalid_batch_ids = [result["batch_id"] for result in first_results if not result["final_json_schema_success"]]
    invalid_input_ids = {review_id for result in first_results if not result["final_json_schema_success"] for review_id in result["input_review_ids"]}
    missing_for_recovery = [review_id for review_id in first_coverage["missing_review_ids"] if review_id not in invalid_input_ids]
    recovery_results = []
    recovery_rows = []
    if missing_for_recovery and int(config["missing_review_retries"]) == 1:
        by_id = {row["review_id"]: row for row in reviews}
        for batch in recovery_batch(missing_for_recovery, by_id, scope, config, system_prompt):
            result = execute_batch(batch, client, config, system_prompt, prompt_hash, private_root, scope + "_missing_recovery")
            recovery_results.append(result)
            if result["response"]:
                recovery_rows.extend(result["response"]["reviews"])
    combined = unique_known(first_rows, set(input_ids))
    for review_id, row in unique_known(recovery_rows, set(missing_for_recovery)).items():
        combined[review_id] = row
    final_rows = [combined[review_id] for review_id in input_ids if review_id in combined]
    final_coverage = coverage(input_ids, final_rows)
    unknown = sorted(set(first_coverage["unknown_review_ids"]) | set(coverage(missing_for_recovery, recovery_rows)["unknown_review_ids"] if recovery_rows else []))
    duplicate = sorted(set(first_coverage["duplicate_review_ids"]) | set(coverage(missing_for_recovery, recovery_rows)["duplicate_review_ids"] if recovery_rows else []))
    summary = {
        "scope": scope,
        "product_id": config["product"]["proxy_id"],
        "prompt_sha256": prompt_hash,
        "input_review_count": len(input_ids),
        "first_pass_batch_count": len(batches),
        "first_pass_output_count": first_coverage["output_unique_known_count"],
        "first_pass_coverage": first_coverage["coverage"],
        "missing_review_ids_before_retry": first_coverage["missing_review_ids"],
        "recovery_review_ids": missing_for_recovery,
        "recovery_batch_count": len(recovery_results),
        "recovery_output_count": len(unique_known(recovery_rows, set(missing_for_recovery))),
        "final_output_count": final_coverage["output_unique_known_count"],
        "final_coverage": final_coverage["coverage"],
        "unresolved_review_ids": final_coverage["missing_review_ids"],
        "unknown_review_ids": unknown,
        "duplicate_review_ids": duplicate,
        "invalid_json_batch_ids": invalid_batch_ids,
        "first_pass_schema_success_rate": sum(result["initial_json_schema_success"] for result in first_results) / len(first_results) if first_results else 1.0,
        "final_schema_success_rate": sum(result["final_json_schema_success"] for result in first_results) / len(first_results) if first_results else 1.0,
        "json_repair_count": sum(result["json_repair_attempted"] for result in first_results),
        "batches": [{key: value for key, value in result.items() if key not in {"response", "parse_error"}} for result in first_results + recovery_results],
        "total_seconds": sum(result["seconds"] for result in first_results + recovery_results),
        "actual_prompt_tokens": sum(result["actual_prompt_tokens"] or 0 for result in first_results + recovery_results),
        "actual_output_tokens": sum(result["actual_output_tokens"] or 0 for result in first_results + recovery_results),
        "output_reviews": final_rows,
    }
    atomic_json(private_root / "parsed_results" / f"{scope}_complete.json", summary)
    return summary
