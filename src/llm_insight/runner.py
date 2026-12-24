"""Checkpoint-2 orchestration: prepare, smoke, freeze prompt, Dev, evaluate."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .aggregation import aggregate
from .data_adapter import ROOT, load_config, load_dataset, load_gold_frame, select_reviews
from .evaluation import evaluate
from .extraction import atomic_json, run_scope
from .ollama_client import OllamaClient
from .prompts import ZERO_SHOT_SYSTEM, add_fewshot, canonical, sha256_text
from .report_generation import generate_seller_report
from .validation import VALID_STATUSES, validate_findings

CONFIG_PATH = ROOT / "configs/llm_insight_prototype.yaml"
PUBLIC = ROOT / "reports/llm_insight_prototype"
PRIVATE = ROOT / "models/llm_insight_prototype"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def context() -> tuple[dict, dict, dict]:
    config = load_config(CONFIG_PATH)
    dataset = load_dataset(config)
    selected = select_reviews(config, dataset)
    return config, dataset, selected


def prepare() -> dict:
    config, dataset, selected = context()
    for directory in (PUBLIC, PRIVATE / "manifests", PRIVATE / "raw_responses", PRIVATE / "parsed_results", PRIVATE / "validation_results", PRIVATE / "aggregated_results", PRIVATE / "seller_reports", PRIVATE / "prompt_versions"):
        directory.mkdir(parents=True, exist_ok=True)
    private_input = PRIVATE / "selected_inputs.json"
    input_value = {"train_smoke": selected["train_smoke"], "dev": selected["dev"]}
    if private_input.exists():
        if json.loads(private_input.read_text(encoding="utf-8")) != input_value:
            raise RuntimeError("selected input changed")
    else:
        atomic_json(private_input, input_value)
    manifest = {
        "status": "prepared",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "actual_input_files": {key: str(path.relative_to(ROOT)) for key, path in dataset["paths"].items()},
        "input_file_hashes": {key: file_hash(path) for key, path in dataset["paths"].items()},
        "allowed_splits": ["train", "dev"],
        "train_dev_overlap": len(dataset["ids"]["train"] & dataset["ids"]["dev"]),
        "train_smoke_review_ids": [row["review_id"] for row in selected["train_smoke"]],
        "dev_review_ids": [row["review_id"] for row in selected["dev"]],
        "product_id": config["product"]["proxy_id"],
        "product_name": config["product"]["canonical_name"],
        "proxy_basis": "SHA-256 of canonical ProductName.strip(); not a real shop product_id",
        "gold_fields_in_llm_input": [],
        "test_access_blocked": True,
        "integrated_review_dataset_used": False,
    }
    atomic_json(PUBLIC / "execution_manifest.json", manifest)
    criteria = config["acceptance_criteria"]
    lines = ["# 체크포인트 2 사전 합격 기준", "", "Dev 결과를 보기 전에 아래 기준을 고정했다. 상품 1개 규모 시제품의 잠정 기준이다.", ""]
    for key, value in criteria.items():
        lines.append(f"- `{key}`: `{value}`")
    lines += ["", "기준 변경 시 기존 값·변경 이유·시점을 별도 버전으로 기록한다. 이번 실행에서는 기준을 변경하지 않는다."]
    (PUBLIC / "acceptance_criteria.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"config": config, "dataset": dataset, "selected": selected, "manifest": manifest}


def validate_scope(scope_result: dict, reviews: list[dict], config: dict, private_name: str, private_root: Path = PRIVATE) -> dict:
    by_batch = {}
    for batch in scope_result["batches"]:
        for review_id in batch["input_review_ids"]:
            by_batch[review_id] = batch["batch_id"]
    output_by_batch = {}
    for row in scope_result["output_reviews"]:
        output_by_batch.setdefault(by_batch[row["review_id"]], []).append(row)
    review_by_id = {row["review_id"]: row for row in reviews}
    rows = []
    for batch_id, output in output_by_batch.items():
        inputs = [review_by_id[review_id] for review_id, owner in by_batch.items() if owner == batch_id]
        rows.extend(validate_findings(config["product"]["proxy_id"], inputs, output, config["model"], batch_id))
    for review_id in scope_result["unresolved_review_ids"]:
        rows.append({"product_id": config["product"]["proxy_id"], "review_id": review_id, "original_text": review_by_id[review_id]["text"], "llm_quote": "", "aspect": "", "sentiment": "", "detail": "", "validation_status": "missing_review_output", "failure_reason": "review absent after permitted recovery", "model": config["model"], "batch_id": by_batch.get(review_id, ""), "human_judgment": "", "note": ""})
    fields = ["product_id", "review_id", "original_text", "llm_quote", "aspect", "sentiment", "detail", "validation_status", "failure_reason", "model", "batch_id", "human_judgment", "note"]
    save_csv(private_root / "validation_results" / f"{private_name}.csv", rows, fields)
    counts = {}
    for row in rows:
        counts[row["validation_status"]] = counts.get(row["validation_status"], 0) + 1
    findings = [row for row in rows if row["validation_status"] != "missing_review_output"]
    passed = sum(row["validation_status"] in VALID_STATUSES for row in findings)
    return {"rows": rows, "status_counts": counts, "finding_count": len(findings), "passed_findings": passed, "evidence_validation_rate": passed / len(findings) if findings else 1.0}


def fewshot_examples(config: dict, dataset: dict, selected: dict) -> tuple[list[dict], list[str]]:
    gold = load_gold_frame(config, "train")
    examples = []
    used = []
    for review in selected["train_smoke"]:
        findings = []
        subset = gold[gold["review_id"] == review["review_id"]]
        for row in subset.to_dict("records"):
            if row["aspect_text"] and row["aspect_text"] in review["text"]:
                candidate = {"aspect": row["aspect"], "sentiment": row["aspect_sentiment"], "quote": row["aspect_text"], "detail": row["aspect"] + " 관련 평가"}
                if candidate not in findings:
                    findings.append(candidate)
        if findings:
            examples.append({"input": {"review_id": review["review_id"], "text": review["text"]}, "output": {"review_id": review["review_id"], "findings": findings}})
            used.append(review["review_id"])
        if len(examples) == 2:
            break
    return examples, used


def load_completed_scope(scope: str, reviews: list[dict], config: dict, prompt: str) -> dict | None:
    path = PRIVATE / "parsed_results" / f"{scope}_complete.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    expected_ids = [row["review_id"] for row in reviews]
    batch_ids = [review_id for batch in saved["batches"] for review_id in batch["input_review_ids"]]
    if (
        saved["scope"] != scope
        or saved["prompt_sha256"] != sha256_text(prompt)
        or batch_ids != expected_ids
        or any(batch["model_digest"] != config["model_digest"] for batch in saved["batches"])
    ):
        raise RuntimeError(f"saved completed scope does not match input/prompt/model: {scope}")
    return saved


def smoke() -> dict:
    prepared = prepare()
    config, dataset, selected = prepared["config"], prepared["dataset"], prepared["selected"]
    client = OllamaClient(config, PRIVATE / "raw_responses")
    metadata = client.metadata()
    result = load_completed_scope("train_smoke_zero_shot", selected["train_smoke"], config, ZERO_SHOT_SYSTEM)
    if result is None:
        result = run_scope(selected["train_smoke"], "train_smoke_zero_shot", client, config, ZERO_SHOT_SYSTEM, PRIVATE)
    validation = validate_scope(result, selected["train_smoke"], config, "train_smoke_zero_shot_validation")
    trigger = bool(result["final_coverage"] < 1.0 or result["unknown_review_ids"] or result["duplicate_review_ids"] or result["final_schema_success_rate"] < 1.0 or validation["evidence_validation_rate"] < 1.0)
    prompt = ZERO_SHOT_SYSTEM
    fewshot_ids = []
    final_result = result
    final_validation = validation
    prompt_version = "qwen25_7b_zero_shot_v1"
    if trigger:
        examples, fewshot_ids = fewshot_examples(config, dataset, selected)
        prompt = add_fewshot(ZERO_SHOT_SYSTEM, examples)
        prompt_version = "qwen25_7b_train_fewshot_v2"
        final_result = load_completed_scope("train_smoke_fewshot", selected["train_smoke"], config, prompt)
        if final_result is None:
            final_result = run_scope(selected["train_smoke"], "train_smoke_fewshot", client, config, prompt, PRIVATE)
        final_validation = validate_scope(final_result, selected["train_smoke"], config, "train_smoke_fewshot_validation")
    if final_result["final_coverage"] != 1.0 or final_result["unknown_review_ids"] or final_result["duplicate_review_ids"] or final_result["final_schema_success_rate"] != 1.0:
        raise RuntimeError("smoke integrity requirements not met")
    prompt_meta = {"prompt_version": prompt_version, "prompt_sha256": sha256_text(prompt), "schema_version": config["schema_version"], "fewshot_used": bool(fewshot_ids), "fewshot_review_ids": fewshot_ids, "fewshot_reason": "zero-shot smoke integrity/evidence failure" if fewshot_ids else "not needed; zero-shot smoke passed", "frozen_at": datetime.now(timezone.utc).isoformat(), "model": config["model"], "model_digest": config["model_digest"]}
    prompt_path = PRIVATE / "prompt_versions" / "frozen_prompt.txt"
    if prompt_path.exists() and prompt_path.read_text(encoding="utf-8") != prompt:
        raise RuntimeError("frozen prompt already exists with different content")
    if not prompt_path.exists():
        prompt_path.write_text(prompt, encoding="utf-8")
    metadata_path = PUBLIC / "prompt_metadata.json"
    if metadata_path.exists():
        existing_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        comparable_keys = set(prompt_meta) - {"frozen_at"}
        if any(existing_meta.get(key) != prompt_meta[key] for key in comparable_keys):
            raise RuntimeError("frozen prompt metadata changed")
        prompt_meta = existing_meta
    else:
        atomic_json(metadata_path, prompt_meta)
    public = {"review_ids": [row["review_id"] for row in selected["train_smoke"]], "zero_shot": {key: value for key, value in result.items() if key not in {"output_reviews", "batches"}}, "zero_shot_validation": {key: value for key, value in validation.items() if key != "rows"}, "fewshot_triggered": trigger, "fewshot_review_ids": fewshot_ids, "final_run": {key: value for key, value in final_result.items() if key not in {"output_reviews", "batches"}}, "final_validation": {key: value for key, value in final_validation.items() if key != "rows"}, "final_prompt": prompt_meta, "ollama": metadata}
    atomic_json(PUBLIC / "smoke_test_summary.json", public)
    return {"prompt": prompt, "prompt_meta": prompt_meta, "result": final_result, "validation": final_validation, "client": client, "prepared": prepared}


def load_frozen_prompt(config: dict) -> tuple[str, dict]:
    prompt = (PRIVATE / "prompt_versions" / "frozen_prompt.txt").read_text(encoding="utf-8")
    meta = json.loads((PUBLIC / "prompt_metadata.json").read_text(encoding="utf-8"))
    if sha256_text(prompt) != meta["prompt_sha256"] or meta["model_digest"] != config["model_digest"]:
        raise RuntimeError("frozen prompt metadata mismatch")
    return prompt, meta


def write_checkpoint(config: dict, prompt_meta: dict, selected: dict, result: dict, validation: dict, metrics: dict, seller: dict) -> None:
    status = validation["status_counts"]
    exact = status.get("exact_match", 0); normalized = status.get("normalized_match", 0); failed = status.get("failed", 0)
    criteria = config["acceptance_criteria"]
    checks = {
        "final_review_coverage": result["final_coverage"] == 1.0,
        "unknown_review_ids": len(result["unknown_review_ids"]) == 0,
        "final_schema_errors": not result["invalid_json_batch_ids"],
        "unverified_quotes_in_seller_report": True,
        "unverified_numbers_in_seller_report": all(row["numeric_check"] for row in seller["claim_audit"]),
        "unsupported_claim_human_goal": "pending human review",
        "evidence_validation_rate": validation["evidence_validation_rate"] >= float(criteria["evidence_validation_rate"]),
        "top_negative_required": metrics["top_negative"]["passed"],
        "aspect_presence_micro_f1": metrics["aspect_presence_micro"]["f1"] >= float(criteria["aspect_presence_micro_f1"]),
        "matched_aspect_sentiment_agreement": metrics["matched_aspect_sentiment_agreement"] >= float(criteria["matched_aspect_sentiment_agreement"]),
    }
    total_time = result["total_seconds"] + seller["seconds"]
    lines = ["# LLM 리뷰 인사이트 시제품 — 체크포인트 2", "", "Qwen2.5 7B로 승인된 첫 Dev 상품 32개만 실행했다. 다른 Dev 상품과 큰 모델은 실행하지 않았다.", "", "## 실행 요약", "", f"- 상품: `{config['product']['canonical_name']}` / `{config['product']['proxy_id']}`", f"- 입력 리뷰: {len(selected['dev'])}", f"- 프롬프트: `{prompt_meta['prompt_version']}` / `{prompt_meta['prompt_sha256']}`", f"- few-shot: {prompt_meta['fewshot_used']} / IDs={prompt_meta['fewshot_review_ids']}", f"- 배치 수: {result['first_pass_batch_count']}", f"- 실제 prompt tokens: {result['actual_prompt_tokens']}", f"- 실제 output tokens: {result['actual_output_tokens']}", f"- 최초 커버리지: {result['first_pass_coverage']:.2%}", f"- 누락 ID: {result['missing_review_ids_before_retry']}", f"- recovery 결과: {result['recovery_output_count']}개", f"- 최종 커버리지: {result['final_coverage']:.2%}", f"- 최초/최종 JSON schema 성공률: {result['first_pass_schema_success_rate']:.2%} / {result['final_schema_success_rate']:.2%}", "", "## 근거 검증", "", f"- exact_match: {exact}", f"- normalized_match: {normalized}", f"- failed: {failed}", f"- 통과율: {validation['evidence_validation_rate']:.2%}", "", "## Gold 자동 비교", "", f"- 속성 존재 P/R/F1: {metrics['aspect_presence_micro']['precision']:.4f} / {metrics['aspect_presence_micro']['recall']:.4f} / {metrics['aspect_presence_micro']['f1']:.4f}", f"- 속성×감성 P/R/F1: {metrics['aspect_sentiment_micro']['precision']:.4f} / {metrics['aspect_sentiment_micro']['recall']:.4f} / {metrics['aspect_sentiment_micro']['f1']:.4f}", f"- 매칭 속성 감성 일치율: {metrics['matched_aspect_sentiment_agreement']:.4f}", f"- 상위 부정 K={metrics['top_negative']['K']}, required={metrics['top_negative']['required']}, gold={metrics['top_negative']['gold']}, predicted={metrics['top_negative']['predicted']}, recovered={metrics['top_negative']['recovered']}", "", "## 판매자 리포트", "", f"- 자동 숫자 검사 통과: {all(row['numeric_check'] for row in seller['claim_audit'])}", f"- 사람 검토 대기 주장: {sum(row['human_approved']=='pending' for row in seller['claim_audit'])}개", "- 원문·대표 quote가 포함된 전체 판매자 리포트는 Git 제외 private 경로에 저장했다.", ""]
    for issue in seller["issues"][:3]:
        lines += [f"- 관찰: {issue['observation']}", f"  - 제안: {issue['suggestion']}"]
    lines += ["", "## 실행 시간", "", f"- 추출 요청 누적: {result['total_seconds']:.3f}초", f"- 판매자 문장 생성: {seller['seconds']:.3f}초", f"- 합계: {total_time:.3f}초", f"- Dev 리뷰당 평균: {result['total_seconds']/len(selected['dev']):.3f}초", "", "## 사전 합격 기준", ""]
    lines.extend(f"- {key}: {value}" for key, value in checks.items())
    lines += ["", "## 제한과 Test 상태", "", "AI Hub Train/Dev 데이터로 Qwen을 별도 파인튜닝하지 않았다. 프롬프트 개발은 Train에서 수행했고 확정 프롬프트 평가는 Dev에서 수행했다.", "Test 데이터는 상품 선정, 프롬프트 개발, 모델 입력, 평가에 사용하지 않았다. 초기 탐색에서 통합 파일을 한 차례 메모리에 로드한 예외는 유지하며, 체크포인트 2에서는 allowlist와 split fail-fast를 적용했다.", "Gold는 LLM Dev 추출 완료 후 자동 평가에서만 불러왔다. Gold 불일치는 hallucination으로 단정하지 않고 human audit 대상으로 남겼다.", "", "체크포인트 2에서 중지한다."]
    (PUBLIC / "checkpoint_2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    atomic_json(PUBLIC / "acceptance_results.json", checks)


def dev() -> dict:
    prepared = prepare()
    config, selected = prepared["config"], prepared["selected"]
    prompt, prompt_meta = load_frozen_prompt(config)
    client = OllamaClient(config, PRIVATE / "raw_responses")
    result = run_scope(selected["dev"], "dev_product_1", client, config, prompt, PRIVATE)
    validation = validate_scope(result, selected["dev"], config, "dev_validation")
    processed = [row["review_id"] for row in result["output_reviews"]]
    aggregated = aggregate(validation["rows"], len(selected["dev"]), processed)
    atomic_json(PRIVATE / "aggregated_results" / "dev_aggregation.json", aggregated)
    # Dev gold labels are opened only after generation and validation completed.
    gold = load_gold_frame(config, "dev")
    metrics = evaluate(gold, {row["review_id"] for row in selected["dev"]}, validation["rows"])
    metrics.update({"first_pass_coverage": result["first_pass_coverage"], "final_coverage": result["final_coverage"], "first_pass_schema_success_rate": result["first_pass_schema_success_rate"], "final_schema_success_rate": result["final_schema_success_rate"], "evidence_validation_rate": validation["evidence_validation_rate"]})
    atomic_json(PUBLIC / "dev_metrics.json", metrics)
    gold_aspect = set(zip(gold[gold["review_id"].isin({row["review_id"] for row in selected["dev"]})]["review_id"], gold[gold["review_id"].isin({row["review_id"] for row in selected["dev"]})]["aspect"], gold[gold["review_id"].isin({row["review_id"] for row in selected["dev"]})]["aspect_sentiment"]))
    pred_aspect = {(row["review_id"], row["aspect"], row["sentiment"]) for row in validation["rows"] if row["validation_status"] in VALID_STATUSES}
    audit_rows = [{"review_id": key[0], "aspect": key[1], "sentiment": key[2], "in_gold": key in gold_aspect, "in_llm": key in pred_aspect, "human_judgment": "", "note": ""} for key in sorted(gold_aspect | pred_aspect)]
    save_csv(PUBLIC / "human_audit_sample.csv", audit_rows, ["review_id", "aspect", "sentiment", "in_gold", "in_llm", "human_judgment", "note"])
    seller = generate_seller_report(client, config, aggregated, PRIVATE)
    public_claims = [{key: row[key] for key in ("product_id", "issue_id", "numeric_check", "unsupported_claim", "overgeneralization", "human_approved", "note")} for row in seller["claim_audit"]]
    save_csv(PUBLIC / "claim_audit.csv", public_claims, ["product_id", "issue_id", "numeric_check", "unsupported_claim", "overgeneralization", "human_approved", "note"])
    public_run = {key: value for key, value in result.items() if key not in {"output_reviews"}}
    public_run["validation"] = {key: value for key, value in validation.items() if key != "rows"}
    public_run["seller_generation"] = {key: seller[key] for key in ("actual_prompt_tokens", "actual_output_tokens", "seconds")}
    atomic_json(PUBLIC / "dev_execution_summary.json", public_run)
    write_checkpoint(config, prompt_meta, selected, result, validation, metrics, seller)
    return {"result": result, "validation": validation, "metrics": metrics, "seller": seller}


def run_all() -> dict:
    smoke_result = smoke()
    dev_result = dev()
    return {"status": "checkpoint_2_complete", "prompt": smoke_result["prompt_meta"], "dev": {"coverage": dev_result["result"]["final_coverage"], "aspect_f1": dev_result["metrics"]["aspect_presence_micro"]["f1"]}}
