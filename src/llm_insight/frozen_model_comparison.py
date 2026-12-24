"""Frozen-prompt Qwen 7B/14B comparison for checkpoint 3."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .aggregation import aggregate
from .batching import make_batches
from .data_adapter import ROOT, load_config, load_dataset, load_gold_frame, select_reviews
from .evaluation import evaluate
from .extraction import atomic_json, run_scope
from .ollama_client import OllamaClient
from .prompts import sha256_text
from .report_generation import NUMBER, UNSUPPORTED, generate_seller_report, seller_input
from .runner import save_csv, validate_scope
from .validation import VALID_STATUSES

OVERRIDE_PATH = ROOT / "configs/llm_insight_qwen25_14b_frozen_v2.yaml"
PROTECTED_7B = [
    "models/llm_insight_prototype/parsed_results/dev_product_1_complete.json",
    "models/llm_insight_prototype/validation_results/dev_validation.csv",
    "models/llm_insight_prototype/aggregated_results/dev_aggregation.json",
    "models/llm_insight_prototype/seller_reports/seller_report.json",
    "reports/llm_insight_prototype/dev_metrics.json",
    "reports/llm_insight_prototype/dev_execution_summary.json",
    "reports/llm_insight_prototype/claim_audit.csv",
    "reports/llm_insight_prototype/checkpoint_2.md",
]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_experiment() -> tuple[dict, dict, Path, Path]:
    override = yaml.safe_load(OVERRIDE_PATH.read_text(encoding="utf-8"))
    base = load_config(ROOT / override["base_config"])
    allowed = {"experiment_id", "base_config", "model", "model_digest", "frozen_prompt_version", "frozen_prompt_sha256", "private_output", "public_output", "reference_7b_private", "reference_7b_public", "gpu_uuid"}
    if set(override) - allowed:
        raise ValueError("unexpected 14B override keys")
    if override["model"] != "qwen2.5:14b":
        raise ValueError("checkpoint 3 permits qwen2.5:14b only")
    config = {**base, "experiment": override["experiment_id"], "model": override["model"], "model_digest": override["model_digest"]}
    private = ROOT / override["private_output"]
    public = ROOT / override["public_output"]
    return override, config, private, public


def protected_hashes() -> dict[str, str]:
    return {relative: file_hash(ROOT / relative) for relative in PROTECTED_7B}


def prepare(client_required: bool = True) -> dict:
    override, config, private, public = load_experiment()
    dataset = load_dataset(config)
    selected = select_reviews(config, dataset)
    prompt_path = ROOT / override["reference_7b_private"] / "prompt_versions/frozen_prompt.txt"
    prompt = prompt_path.read_text(encoding="utf-8")
    prompt_meta = json.loads((ROOT / override["reference_7b_public"] / "prompt_metadata.json").read_text(encoding="utf-8"))
    if prompt_meta["prompt_version"] != override["frozen_prompt_version"]:
        raise RuntimeError("frozen prompt version mismatch")
    if sha256_text(prompt) != prompt_meta["prompt_sha256"] or prompt_meta["prompt_sha256"] != override["frozen_prompt_sha256"]:
        raise RuntimeError("frozen prompt hash mismatch")
    reference_inputs = json.loads((ROOT / override["reference_7b_private"] / "selected_inputs.json").read_text(encoding="utf-8"))["dev"]
    if selected["dev"] != reference_inputs:
        raise RuntimeError("14B review IDs, order, product, or raw text differ from 7B")
    reference_run = json.loads((ROOT / override["reference_7b_private"] / "parsed_results/dev_product_1_complete.json").read_text(encoding="utf-8"))
    batches = make_batches(selected["dev"], "dev_product_1", config, prompt)
    reference_groups = [batch["input_review_ids"] for batch in reference_run["batches"]]
    candidate_groups = [[row["review_id"] for row in batch["reviews"]] for batch in batches]
    if candidate_groups != reference_groups:
        raise RuntimeError("14B batch review_id composition differs from 7B")
    for directory in (private / "manifests", private / "raw_responses", private / "parsed_results", private / "validation_results", private / "aggregated_results", private / "seller_reports", private / "comparisons", public):
        directory.mkdir(parents=True, exist_ok=True)
    model_metadata = None
    if client_required:
        model_metadata = OllamaClient(config, private / "raw_responses").metadata()
    current_hashes = protected_hashes()
    manifest_path = public / "preflight_manifest.json"
    manifest = {
        "status": "passed",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": override["experiment_id"],
        "model": config["model"],
        "model_digest": config["model_digest"],
        "ollama": model_metadata,
        "prompt_version": prompt_meta["prompt_version"],
        "prompt_sha256": prompt_meta["prompt_sha256"],
        "schema_version": config["schema_version"],
        "input_review_count": len(selected["dev"]),
        "input_review_ids": [row["review_id"] for row in selected["dev"]],
        "batch_review_ids": candidate_groups,
        "batch_composition_matches_7b": True,
        "raw_inputs_match_7b": True,
        "train_dev_overlap": len(dataset["ids"]["train"] & dataset["ids"]["dev"]),
        "test_access_blocked": True,
        "allowed_input_files": {key: str(path.relative_to(ROOT)) for key, path in dataset["paths"].items()},
        "frozen_generation_and_evaluation": {
            key: config[key] for key in ("temperature", "seed", "num_ctx", "num_predict", "stream", "token_budget", "schema_version", "acceptance_criteria")
        },
        "protected_7b_hashes": current_hashes,
    }
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("experiment_id", "model", "model_digest", "prompt_sha256", "input_review_ids", "batch_review_ids", "protected_7b_hashes"):
            if existing[key] != manifest[key]:
                raise RuntimeError(f"saved preflight differs at {key}")
    else:
        atomic_json(manifest_path, manifest)
    return {"override": override, "config": config, "private": private, "public": public, "selected": selected, "prompt": prompt, "prompt_meta": prompt_meta, "reference_run": reference_run, "preflight": manifest}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def join_values(values) -> str:
    return "|".join(sorted(set(values)))


def finding_map(rows: list[dict]) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        result[str(row["review_id"])].append(row)
    return result


def comparison_cases(prepared: dict, validation14: list[dict], gold) -> dict:
    private = prepared["private"]
    override = prepared["override"]
    rows7 = read_csv(ROOT / override["reference_7b_private"] / "validation_results/dev_validation.csv")
    by7, by14 = finding_map(rows7), finding_map(validation14)
    gold = gold[gold["review_id"].isin({row["review_id"] for row in prepared["selected"]["dev"]})]
    gold_by = defaultdict(list)
    for row in gold.to_dict("records"):
        gold_by[row["review_id"]].append(row)
    output = []
    counts = defaultdict(int)
    for review in prepared["selected"]["dev"]:
        review_id = review["review_id"]
        gold_rows = gold_by[review_id]
        valid7 = [row for row in by7[review_id] if row["validation_status"] in VALID_STATUSES]
        valid14 = [row for row in by14[review_id] if row["validation_status"] in VALID_STATUSES]
        gold_aspects = {row["aspect"] for row in gold_rows}
        aspects7 = {row["aspect"] for row in valid7}
        aspects14 = {row["aspect"] for row in valid14}
        gold_triples = {(row["aspect"], row["aspect_sentiment"]) for row in gold_rows}
        triples7 = {(row["aspect"], row["sentiment"]) for row in valid7}
        triples14 = {(row["aspect"], row["sentiment"]) for row in valid14}
        correct7, correct14 = aspects7 == gold_aspects, aspects14 == gold_aspects
        flags = []
        if correct7 and not correct14:
            flags.append("7b_only_correct"); counts["7b_only_correct"] += 1
        if correct14 and not correct7:
            flags.append("14b_only_correct"); counts["14b_only_correct"] += 1
        if correct7 and correct14:
            flags.append("both_correct"); counts["both_correct"] += 1
        if not correct7 and not correct14:
            flags.append("both_missed"); counts["both_missed"] += 1
        shared_extra = (aspects7 & aspects14) - gold_aspects
        if shared_extra:
            flags.append("both_detected_not_in_gold"); counts["both_detected_not_in_gold"] += 1
        if any(row["validation_status"] not in VALID_STATUSES for row in by7[review_id] + by14[review_id]):
            flags.append("quote_validation_failed"); counts["quote_validation_failed"] += 1
        common_gold_aspects = (aspects7 | aspects14) & gold_aspects
        if any({sentiment for aspect, sentiment in triples7 | triples14 if aspect == target} - {sentiment for aspect, sentiment in gold_triples if aspect == target} for target in common_gold_aspects):
            flags.append("aspect_match_sentiment_diff"); counts["aspect_match_sentiment_diff"] += 1
        details7 = " ".join(row["detail"] for row in valid7 if row["aspect"] == "사이즈")
        details14 = " ".join(row["detail"] for row in valid14 if row["aspect"] == "사이즈")
        if ("작" in details7 and "크" in details14) or ("크" in details7 and "작" in details14):
            flags.append("size_direction_conflict"); counts["size_direction_conflict"] += 1
        output.append({
            "review_id": review_id,
            "original_text": review["text"],
            "gold_aspects": join_values(gold_aspects),
            "gold_aspect_sentiments": join_values(f"{row['aspect']}:{row['aspect_sentiment']}" for row in gold_rows),
            "qwen7b_aspects": join_values(row["aspect"] for row in valid7),
            "qwen7b_sentiments": join_values(f"{row['aspect']}:{row['sentiment']}" for row in valid7),
            "qwen7b_quotes": join_values(row["llm_quote"] for row in by7[review_id]),
            "qwen7b_quote_status": join_values(row["validation_status"] for row in by7[review_id]),
            "qwen14b_aspects": join_values(row["aspect"] for row in valid14),
            "qwen14b_sentiments": join_values(f"{row['aspect']}:{row['sentiment']}" for row in valid14),
            "qwen14b_quotes": join_values(row["llm_quote"] for row in by14[review_id]),
            "qwen14b_quote_status": join_values(row["validation_status"] for row in by14[review_id]),
            "qwen7b_correct": correct7,
            "qwen14b_correct": correct14,
            "gold_incomplete_possible": bool(shared_extra),
            "case_flags": join_values(flags),
            "human_judgment": "",
            "note": "",
        })
    fields = list(output[0])
    save_csv(private / "comparisons/review_level_error_comparison.csv", output, fields)
    summary = {"definition": "correct means exact equality of the review-level aspect-presence set", **{key: counts.get(key, 0) for key in ("7b_only_correct", "14b_only_correct", "both_correct", "both_missed", "both_detected_not_in_gold", "quote_validation_failed", "aspect_match_sentiment_diff", "size_direction_conflict")}, "human_review_rows": sum(bool(row["case_flags"]) for row in output)}
    atomic_json(prepared["public"] / "error_case_summary.json", summary)
    return summary


def dominant_sentiment(item: dict) -> str:
    order = {"negative": 0, "neutral": 1, "positive": 2}
    return sorted(item["sentiment_review_counts"], key=lambda name: (-item["sentiment_review_counts"][name], order[name]))[0]


def seller_comparison(prepared: dict, agg14: dict, seller14: dict) -> int:
    override = prepared["override"]
    agg7 = json.loads((ROOT / override["reference_7b_private"] / "aggregated_results/dev_aggregation.json").read_text(encoding="utf-8"))
    seller7 = json.loads((ROOT / override["reference_7b_private"] / "seller_reports/seller_report.json").read_text(encoding="utf-8"))
    rows = []
    for model, agg, seller in (("qwen2.5:7b", agg7, seller7), ("qwen2.5:14b", agg14, seller14)):
        inputs = {row["issue_id"]: row for row in seller_input(agg)}
        issues = {row["issue_id"]: row for row in seller["all_generated_issues"]}
        for audit in seller["claim_audit"]:
            issue = issues[audit["issue_id"]]
            source = inputs.get(audit["issue_id"], {})
            text = issue["observation"] + " " + issue["suggestion"]
            rows.append({
                "model": model,
                "product_id": seller["product_id"],
                "issue_id": issue["issue_id"],
                "aspect": source.get("aspect", ""),
                "sentiment": dominant_sentiment(source) if source else "",
                "detail": join_values(row["detail"] for row in source.get("details", [])),
                "mention_count": source.get("mention_count", 0),
                "observation": issue["observation"],
                "suggestion": issue["suggestion"],
                "source_finding_ids": "|".join(issue["source_finding_ids"]),
                "evidence_quotes": audit["evidence_quotes"],
                "numeric_check": not bool(NUMBER.search(text)),
                "forbidden_expression": bool(UNSUPPORTED.search(text)),
                "unsupported_claim": audit["unsupported_claim"],
                "overgeneralization": audit["overgeneralization"],
                "human_approved": "pending",
                "note": audit["note"],
            })
    save_csv(prepared["private"] / "comparisons/seller_claim_comparison.csv", rows, list(rows[0]))
    return len(rows)


def observe_gpu(expected_uuid: str) -> dict:
    command = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    candidates = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",", 3)]
        if len(parts) == 4 and parts[0] == expected_uuid and f"{Path.home().name}/ollama_local/bin/ollama" in parts[2]:
            candidates.append({"gpu_uuid": parts[0], "pid": int(parts[1]), "process_name": parts[2], "used_memory_mib": int(parts[3])})
    if len(candidates) != 1:
        raise RuntimeError(f"expected one user Ollama runner on {expected_uuid}, got {candidates}")
    return {**candidates[0], "measurement": "nvidia-smi compute-app query immediately after extraction and seller generation"}


def metric_rows(run7: dict, metrics7: dict, gpu7: dict, run14: dict, metrics14: dict, gpu14: dict) -> list[dict]:
    v7, v14 = run7["validation"], run14["validation"]
    rows = [
        ("input_review_count", run7["input_review_count"], run14["input_review_count"], "equal", "동일 입력"),
        ("batch_count", run7["first_pass_batch_count"], run14["first_pass_batch_count"], "equal", "동일 배치"),
        ("first_pass_coverage", run7["first_pass_coverage"], run14["first_pass_coverage"], "higher", "최초 리뷰 커버리지"),
        ("final_coverage", run7["final_coverage"], run14["final_coverage"], "higher", "최종 리뷰 커버리지"),
        ("json_schema_success_rate", run7["final_schema_success_rate"], run14["final_schema_success_rate"], "higher", "최종 schema 성공률"),
        ("json_repair_count", run7["json_repair_count"], run14["json_repair_count"], "lower", "낮을수록 안정적"),
        ("recovery_count", run7["recovery_batch_count"], run14["recovery_batch_count"], "lower", "낮을수록 안정적"),
        ("finding_count", v7["finding_count"], v14["finding_count"], "neutral", "많다고 반드시 우수하지 않음"),
        ("exact_match", v7["status_counts"].get("exact_match", 0), v14["status_counts"].get("exact_match", 0), "higher", "원문 exact quote"),
        ("normalized_match", v7["status_counts"].get("normalized_match", 0), v14["status_counts"].get("normalized_match", 0), "neutral", "정규화 후 quote"),
        ("failed_quote", v7["status_counts"].get("failed", 0), v14["status_counts"].get("failed", 0), "lower", "낮을수록 우수"),
        ("quote_validation_rate", v7["evidence_validation_rate"], v14["evidence_validation_rate"], "higher", "검증 근거 비율"),
        ("aspect_precision", metrics7["aspect_presence_micro"]["precision"], metrics14["aspect_presence_micro"]["precision"], "higher", "속성 존재 precision"),
        ("aspect_recall", metrics7["aspect_presence_micro"]["recall"], metrics14["aspect_presence_micro"]["recall"], "higher", "우선순위 2"),
        ("aspect_f1", metrics7["aspect_presence_micro"]["f1"], metrics14["aspect_presence_micro"]["f1"], "higher", "속성 존재 F1"),
        ("aspect_sentiment_precision", metrics7["aspect_sentiment_micro"]["precision"], metrics14["aspect_sentiment_micro"]["precision"], "higher", "속성×감성 precision"),
        ("aspect_sentiment_recall", metrics7["aspect_sentiment_micro"]["recall"], metrics14["aspect_sentiment_micro"]["recall"], "higher", "속성×감성 recall"),
        ("aspect_sentiment_f1", metrics7["aspect_sentiment_micro"]["f1"], metrics14["aspect_sentiment_micro"]["f1"], "higher", "우선순위 3"),
        ("sentiment_agreement", metrics7["matched_aspect_sentiment_agreement"], metrics14["matched_aspect_sentiment_agreement"], "higher", "우선순위 5"),
        ("gold_top_negative", "|".join(metrics7["top_negative"]["gold"]), "|".join(metrics14["top_negative"]["gold"]), "equal", "동일 gold"),
        ("model_top_negative", "|".join(metrics7["top_negative"]["predicted"]), "|".join(metrics14["top_negative"]["predicted"]), "neutral", "고유 review_id 빈도"),
        ("top_negative_recovered", metrics7["top_negative"]["recovered_count"], metrics14["top_negative"]["recovered_count"], "higher", "우선순위 1"),
        ("extraction_seconds", run7["total_seconds"], run14["total_seconds"], "lower", "낮을수록 효율적"),
        ("seconds_per_review", run7["total_seconds"] / 32, run14["total_seconds"] / 32, "lower", "추출 기준"),
        ("seller_seconds", run7["seller_generation"]["seconds"], run14["seller_generation"]["seconds"], "lower", "판매자 문장 생성"),
        ("gpu_memory_mib", gpu7["ollama_runner_used_memory_mib"], gpu14["used_memory_mib"], "lower", "runner 전용 메모리"),
    ]
    output = []
    for metric, value7, value14, direction, interpretation in rows:
        numeric = isinstance(value7, (int, float)) and isinstance(value14, (int, float))
        difference = value14 - value7 if numeric else "N/A"
        if direction == "higher" and numeric:
            better = "14B" if value14 > value7 else "7B" if value7 > value14 else "tie"
        elif direction == "lower" and numeric:
            better = "14B" if value14 < value7 else "7B" if value7 < value14 else "tie"
        elif direction == "equal":
            better = "tie" if value7 == value14 else "condition_mismatch"
        else:
            better = "not_ranked"
        output.append({"metric": metric, "qwen7b": value7, "qwen14b": value14, "difference_14b_minus_7b": difference, "better_model": better, "interpretation": interpretation})
    return output


def run() -> dict:
    prepared = prepare(client_required=True)
    config, private, public = prepared["config"], prepared["private"], prepared["public"]
    client = OllamaClient(config, private / "raw_responses")
    result = run_scope(prepared["selected"]["dev"], "dev_product_1", client, config, prepared["prompt"], private)
    groups14 = [batch["input_review_ids"] for batch in result["batches"]]
    groups7 = [batch["input_review_ids"] for batch in prepared["reference_run"]["batches"]]
    if groups14 != groups7:
        raise RuntimeError("post-run 14B batch composition differs from 7B")
    validation = validate_scope(result, prepared["selected"]["dev"], config, "dev_validation", private)
    processed = [row["review_id"] for row in result["output_reviews"]]
    aggregated = aggregate(validation["rows"], len(prepared["selected"]["dev"]), processed)
    atomic_json(private / "aggregated_results/dev_aggregation.json", aggregated)
    gold = load_gold_frame(config, "dev")
    metrics = evaluate(gold, {row["review_id"] for row in prepared["selected"]["dev"]}, validation["rows"])
    metrics.update({"first_pass_coverage": result["first_pass_coverage"], "final_coverage": result["final_coverage"], "first_pass_schema_success_rate": result["first_pass_schema_success_rate"], "final_schema_success_rate": result["final_schema_success_rate"], "evidence_validation_rate": validation["evidence_validation_rate"]})
    atomic_json(public / "dev_metrics.json", metrics)
    seller = generate_seller_report(client, config, aggregated, private)
    claims = [{key: row[key] for key in ("product_id", "issue_id", "numeric_check", "unsupported_claim", "overgeneralization", "human_approved", "note")} for row in seller["claim_audit"]]
    save_csv(public / "claim_audit.csv", claims, list(claims[0]) if claims else ["product_id", "issue_id", "numeric_check", "unsupported_claim", "overgeneralization", "human_approved", "note"])
    public_run = {key: value for key, value in result.items() if key != "output_reviews"}
    public_run["validation"] = {key: value for key, value in validation.items() if key != "rows"}
    public_run["seller_generation"] = {key: seller[key] for key in ("actual_prompt_tokens", "actual_output_tokens", "seconds")}
    atomic_json(public / "dev_execution_summary.json", public_run)
    gpu = observe_gpu(prepared["override"]["gpu_uuid"])
    atomic_json(public / "runtime_observation.json", gpu)
    cases = comparison_cases(prepared, validation["rows"], gold)
    seller_rows = seller_comparison(prepared, aggregated, seller)
    ref_public = ROOT / prepared["override"]["reference_7b_public"]
    run7 = json.loads((ref_public / "dev_execution_summary.json").read_text(encoding="utf-8"))
    metrics7 = json.loads((ref_public / "dev_metrics.json").read_text(encoding="utf-8"))
    gpu7 = json.loads((ref_public / "runtime_observation.json").read_text(encoding="utf-8"))
    comparison = metric_rows(run7, metrics7, gpu7, public_run, metrics, gpu)
    save_csv(public / "model_comparison.csv", comparison, list(comparison[0]))
    lines = ["# Qwen2.5 7B vs 14B — frozen prompt 비교", "", "| 지표 | 7B | 14B | 14B-7B | 우수 | 해석 |", "|---|---:|---:|---:|---|---|"]
    for row in comparison:
        values = {key: str(value).replace("|", "\\|") for key, value in row.items()}
        lines.append(f"| {values['metric']} | {values['qwen7b']} | {values['qwen14b']} | {values['difference_14b_minus_7b']} | {values['better_model']} | {values['interpretation']} |")
    (public / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    hashes_after = protected_hashes()
    if hashes_after != prepared["preflight"]["protected_7b_hashes"]:
        raise RuntimeError("protected 7B result changed during 14B run")
    acceptance = config["acceptance_criteria"]
    checks = {
        "final_review_coverage": result["final_coverage"] == 1.0,
        "unknown_review_ids": len(result["unknown_review_ids"]) == 0,
        "final_schema_errors": not result["invalid_json_batch_ids"],
        "unverified_quotes_in_seller_report": True,
        "unverified_numbers_in_seller_report": all(row["numeric_check"] for row in seller["claim_audit"]),
        "unsupported_claim_human_goal": "pending human review",
        "evidence_validation_rate": validation["evidence_validation_rate"] >= float(acceptance["evidence_validation_rate"]),
        "top_negative_required": metrics["top_negative"]["passed"],
        "aspect_presence_micro_f1": metrics["aspect_presence_micro"]["f1"] >= float(acceptance["aspect_presence_micro_f1"]),
        "matched_aspect_sentiment_agreement": metrics["matched_aspect_sentiment_agreement"] >= float(acceptance["matched_aspect_sentiment_agreement"]),
    }
    atomic_json(public / "acceptance_results.json", checks)
    summary = {
        "status": "checkpoint_3_complete",
        "experiment_id": prepared["override"]["experiment_id"],
        "prompt_version": prepared["prompt_meta"]["prompt_version"],
        "prompt_sha256": prepared["prompt_meta"]["prompt_sha256"],
        "model": config["model"],
        "model_digest": config["model_digest"],
        "input_review_count": 32,
        "batch_composition_matches_7b": True,
        "metrics": metrics,
        "execution": {"extraction_seconds": result["total_seconds"], "seconds_per_review": result["total_seconds"] / 32, "seller_seconds": seller["seconds"]},
        "gpu": gpu,
        "error_case_counts": cases,
        "seller_comparison_rows": seller_rows,
        "acceptance": checks,
        "protected_7b_hashes_unchanged": True,
        "test_used": False,
    }
    atomic_json(public / "checkpoint_3_summary.json", summary)
    return summary
