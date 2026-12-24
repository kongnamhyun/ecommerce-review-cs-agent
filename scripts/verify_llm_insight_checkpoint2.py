#!/usr/bin/env python3
"""Independently verify checkpoint-2 artifacts without any model call."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_insight.aggregation import aggregate
from src.llm_insight.data_adapter import load_config, load_dataset, load_gold_frame, select_reviews
from src.llm_insight.evaluation import evaluate
from src.llm_insight.extraction import atomic_json
from src.llm_insight.prompts import sha256_text
from src.llm_insight.report_generation import NUMBER, UNSUPPORTED
from src.llm_insight.validation import VALID_STATUSES

PUBLIC = ROOT / "reports/llm_insight_prototype"
PRIVATE = ROOT / "models/llm_insight_prototype"


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def equal_nested(left, right, path="root") -> None:
    if isinstance(left, dict):
        check(set(left) == set(right), f"key mismatch at {path}")
        for key in left:
            equal_nested(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, list):
        check(len(left) == len(right), f"length mismatch at {path}")
        for index, (a, b) in enumerate(zip(left, right)):
            equal_nested(a, b, f"{path}[{index}]")
    elif isinstance(left, float):
        check(math.isclose(left, right, rel_tol=0, abs_tol=1e-12), f"float mismatch at {path}")
    else:
        check(left == right, f"value mismatch at {path}")


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    config = load_config(ROOT / "configs/llm_insight_prototype.yaml")
    dataset = load_dataset(config)
    selected = select_reviews(config, dataset)
    manifest = json.loads((PUBLIC / "execution_manifest.json").read_text(encoding="utf-8"))
    prompt = (PRIVATE / "prompt_versions/frozen_prompt.txt").read_text(encoding="utf-8")
    prompt_meta = json.loads((PUBLIC / "prompt_metadata.json").read_text(encoding="utf-8"))
    smoke = json.loads((PUBLIC / "smoke_test_summary.json").read_text(encoding="utf-8"))
    dev = json.loads((PRIVATE / "parsed_results/dev_product_1_complete.json").read_text(encoding="utf-8"))
    public_run = json.loads((PUBLIC / "dev_execution_summary.json").read_text(encoding="utf-8"))
    saved_metrics = json.loads((PUBLIC / "dev_metrics.json").read_text(encoding="utf-8"))
    seller = json.loads((PRIVATE / "seller_reports/seller_report.json").read_text(encoding="utf-8"))

    check(manifest["actual_input_files"] == {key: str(path.relative_to(ROOT)) for key, path in dataset["paths"].items()}, "input manifest mismatch")
    check(manifest["allowed_splits"] == ["train", "dev"] and manifest["train_dev_overlap"] == 0, "split guard mismatch")
    check(manifest["integrated_review_dataset_used"] is False and manifest["test_access_blocked"] is True, "Test guard manifest mismatch")
    check(manifest["train_smoke_review_ids"] == [row["review_id"] for row in selected["train_smoke"]], "smoke selection mismatch")
    check(manifest["dev_review_ids"] == [row["review_id"] for row in selected["dev"]], "Dev selection mismatch")
    check(sha256_text(prompt) == prompt_meta["prompt_sha256"] == dev["prompt_sha256"], "prompt hash mismatch")
    check(prompt_meta["model"] == config["model"] and prompt_meta["model_digest"] == config["model_digest"], "model metadata mismatch")
    check(smoke["final_prompt"] == prompt_meta, "smoke frozen prompt metadata mismatch")

    expected_ids = [row["review_id"] for row in selected["dev"]]
    batch_ids = [review_id for batch in dev["batches"] for review_id in batch["input_review_ids"]]
    check(batch_ids == expected_ids and len(batch_ids) == len(set(batch_ids)) == 32, "Dev batch ID assignment mismatch")
    check(dev["first_pass_output_count"] == dev["final_output_count"] == 32, "Dev output count mismatch")
    check(dev["first_pass_coverage"] == dev["final_coverage"] == 1.0, "Dev coverage mismatch")
    check(not dev["missing_review_ids_before_retry"] and not dev["unresolved_review_ids"], "unexpected missing IDs")
    check(not dev["unknown_review_ids"] and not dev["duplicate_review_ids"], "unknown/duplicate IDs")
    check(not dev["invalid_json_batch_ids"] and dev["final_schema_success_rate"] == 1.0, "schema failure")
    check(all(batch["actual_prompt_tokens"] + batch["actual_output_tokens"] <= config["num_ctx"] for batch in dev["batches"]), "actual context overflow")
    check(all(batch["model_digest"] == config["model_digest"] and batch["prompt_sha256"] == prompt_meta["prompt_sha256"] for batch in dev["batches"]), "batch identity mismatch")
    check(public_run["actual_prompt_tokens"] == dev["actual_prompt_tokens"] and public_run["actual_output_tokens"] == dev["actual_output_tokens"], "public token totals mismatch")

    validation_rows = load_csv(PRIVATE / "validation_results/dev_validation.csv")
    status_counts = Counter(row["validation_status"] for row in validation_rows)
    check(status_counts == Counter(public_run["validation"]["status_counts"]), "validation count mismatch")
    passed = sum(row["validation_status"] in VALID_STATUSES for row in validation_rows)
    check(math.isclose(passed / len(validation_rows), public_run["validation"]["evidence_validation_rate"]), "quote rate mismatch")
    recomputed_agg = aggregate(validation_rows, 32, expected_ids)
    saved_agg = json.loads((PRIVATE / "aggregated_results/dev_aggregation.json").read_text(encoding="utf-8"))
    equal_nested(recomputed_agg, saved_agg, "aggregation")

    gold = load_gold_frame(config, "dev")
    recomputed_metrics = evaluate(gold, set(expected_ids), validation_rows)
    for key, value in recomputed_metrics.items():
        equal_nested(value, saved_metrics[key], f"metrics.{key}")

    request_events = [json.loads(line) for line in (PRIVATE / "raw_responses/requests.jsonl").read_text(encoding="utf-8").splitlines() if line]
    check(all(event["payload"]["model"] == "qwen2.5:7b" for event in request_events), "unapproved model request")
    check(all(event["payload"]["options"]["temperature"] == 0 and event["payload"]["options"]["seed"] == 42 and event["payload"]["options"]["num_ctx"] == 4096 for event in request_events), "generation option mismatch")
    extraction_events = [event for event in request_events if event["purpose"] != "seller_report"]
    allowed_ids = set(manifest["train_smoke_review_ids"]) | set(manifest["dev_review_ids"])
    for event in extraction_events:
        content = event["payload"]["messages"][-1]["content"].split("\n", 1)[1]
        llm_input = json.loads(content)
        check(all(set(row) == {"review_id", "text"} for row in llm_input["reviews"]), "gold field leaked into LLM input")
        check({row["review_id"] for row in llm_input["reviews"]} <= allowed_ids, "unapproved review ID in request")
    check(not any(event["attempt"] > 0 for event in request_events), "unexpected transport retry")

    valid_finding_ids = set(saved_agg["finding_rows"][index]["finding_id"] for index in range(len(saved_agg["finding_rows"])))
    for issue in seller["issues"]:
        text = issue["observation"] + " " + issue["suggestion"]
        check(not NUMBER.search(text), "accepted seller issue contains LLM-generated number")
        check(not UNSUPPORTED.search(text), "accepted seller issue contains unsupported claim")
        check(set(issue["source_finding_ids"]) <= valid_finding_ids, "seller source ID mismatch")

    verification = {
        "status": "passed",
        "test_access_guard": "passed",
        "actual_input_files": manifest["actual_input_files"],
        "train_smoke_review_ids": manifest["train_smoke_review_ids"],
        "dev_review_count": 32,
        "dev_batch_count": dev["first_pass_batch_count"],
        "dev_unique_batch_review_ids": len(set(batch_ids)),
        "model": config["model"],
        "model_digest": config["model_digest"],
        "prompt_sha256": prompt_meta["prompt_sha256"],
        "request_event_count": len(request_events),
        "transport_retry_count": sum(event["attempt"] > 0 for event in request_events),
        "dev_actual_prompt_tokens": dev["actual_prompt_tokens"],
        "dev_actual_output_tokens": dev["actual_output_tokens"],
        "max_actual_batch_context_tokens": max(batch["actual_prompt_tokens"] + batch["actual_output_tokens"] for batch in dev["batches"]),
        "validation_status_counts": dict(status_counts),
        "metric_recalculation": "passed",
        "aggregation_recalculation": "passed",
        "seller_numeric_and_source_checks": "passed",
        "accepted_seller_issue_count": len(seller["issues"]),
        "human_pending_claim_count": sum(row["human_approved"] == "pending" for row in seller["claim_audit"]),
        "unapproved_models_or_products": 0,
    }
    atomic_json(PUBLIC / "verification.json", verification)
    lines = [
        "# 체크포인트 2 독립 검증",
        "",
        "- 상태: passed",
        "- Test/Validation 경로 차단 및 Train/Dev split 검사: passed",
        "- Train/Dev review_id 교집합: 0",
        "- Dev 입력/배치 고유 review_id: 32/32",
        "- Dev 최초/최종 커버리지: 100%/100%",
        "- JSON schema 성공률: 100%",
        f"- quote 상태: {dict(status_counts)}",
        "- 저장 지표 재계산: passed",
        "- 저장 집계 재계산: passed",
        f"- 요청 journal: {len(request_events)}건, 통신 재시도 0건, 모두 qwen2.5:7b",
        f"- 최대 실제 batch prompt+output: {verification['max_actual_batch_context_tokens']} / 4096 tokens",
        "- LLM 입력 리뷰 필드: review_id, text만 허용됨",
        "- 판매자 숫자·source finding 검사: passed",
        "- Test 데이터는 상품 선정·프롬프트 개발·모델 입력·평가에 사용하지 않음",
        "- 초기 탐색에서 Test 포함 통합 파일을 한 차례 메모리에 로드했으나 Test 행 출력·실험 사용은 하지 않았음",
        "",
        "체크포인트 2에서 중지한다.",
    ]
    (PUBLIC / "checkpoint_2_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == "__main__":
    main()
