#!/usr/bin/env python3
"""Recompute and verify checkpoint-3 results without an LLM call."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_insight.aggregation import aggregate
from src.llm_insight.data_adapter import load_dataset, load_gold_frame, select_reviews
from src.llm_insight.evaluation import evaluate
from src.llm_insight.extraction import atomic_json
from src.llm_insight.frozen_model_comparison import load_experiment, protected_hashes
from src.llm_insight.prompts import sha256_text
from src.llm_insight.validation import VALID_STATUSES


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def equal_nested(left, right, path="root") -> None:
    if isinstance(left, dict):
        check(set(left) == set(right), f"keys differ at {path}")
        for key in left:
            equal_nested(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, list):
        check(len(left) == len(right), f"length differs at {path}")
        for index, (a, b) in enumerate(zip(left, right)):
            equal_nested(a, b, f"{path}[{index}]")
    elif isinstance(left, float):
        check(math.isclose(left, right, rel_tol=0, abs_tol=1e-12), f"float differs at {path}")
    else:
        check(left == right, f"value differs at {path}")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    override, config, private, public = load_experiment()
    reference_private = ROOT / override["reference_7b_private"]
    reference_public = ROOT / override["reference_7b_public"]
    preflight = json.loads((public / "preflight_manifest.json").read_text(encoding="utf-8"))
    result = json.loads((private / "parsed_results/dev_product_1_complete.json").read_text(encoding="utf-8"))
    run = json.loads((public / "dev_execution_summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((public / "dev_metrics.json").read_text(encoding="utf-8"))
    cases = json.loads((public / "error_case_summary.json").read_text(encoding="utf-8"))
    summary = json.loads((public / "checkpoint_3_summary.json").read_text(encoding="utf-8"))
    prompt = (reference_private / "prompt_versions/frozen_prompt.txt").read_text(encoding="utf-8")
    prompt_meta = json.loads((reference_public / "prompt_metadata.json").read_text(encoding="utf-8"))
    check(sha256_text(prompt) == prompt_meta["prompt_sha256"] == preflight["prompt_sha256"] == result["prompt_sha256"], "prompt hash mismatch")
    check(prompt_meta["prompt_version"] == preflight["prompt_version"] == "qwen25_7b_train_fewshot_v2", "prompt version mismatch")

    dataset = load_dataset(config)
    selected = select_reviews(config, dataset)
    expected_ids = [row["review_id"] for row in selected["dev"]]
    groups14 = [batch["input_review_ids"] for batch in result["batches"]]
    run7 = json.loads((reference_private / "parsed_results/dev_product_1_complete.json").read_text(encoding="utf-8"))
    groups7 = [batch["input_review_ids"] for batch in run7["batches"]]
    check(groups14 == groups7 == preflight["batch_review_ids"], "batch composition mismatch")
    check([review_id for group in groups14 for review_id in group] == expected_ids, "input ID order mismatch")
    check(len(expected_ids) == len(set(expected_ids)) == 32, "input ID count mismatch")
    check(preflight["raw_inputs_match_7b"] and preflight["test_access_blocked"] and preflight["train_dev_overlap"] == 0, "input safety mismatch")
    check(result["first_pass_output_count"] == result["final_output_count"] == 32, "output count mismatch")
    check(result["first_pass_coverage"] == result["final_coverage"] == 1.0, "coverage mismatch")
    check(not result["missing_review_ids_before_retry"] and not result["unresolved_review_ids"] and not result["unknown_review_ids"] and not result["duplicate_review_ids"], "ID integrity failure")
    check(result["first_pass_schema_success_rate"] == result["final_schema_success_rate"] == 1.0 and not result["invalid_json_batch_ids"], "schema failure")
    check(all(batch["model"] == config["model"] and batch["model_digest"] == config["model_digest"] for batch in result["batches"]), "model identity mismatch")

    validation = read_csv(private / "validation_results/dev_validation.csv")
    counts = Counter(row["validation_status"] for row in validation)
    check(counts == Counter(run["validation"]["status_counts"]), "quote status count mismatch")
    passed = sum(row["validation_status"] in VALID_STATUSES for row in validation)
    check(math.isclose(passed / len(validation), run["validation"]["evidence_validation_rate"]), "quote rate mismatch")
    recomputed_aggregate = aggregate(validation, 32, expected_ids)
    saved_aggregate = json.loads((private / "aggregated_results/dev_aggregation.json").read_text(encoding="utf-8"))
    equal_nested(recomputed_aggregate, saved_aggregate, "aggregation")

    gold = load_gold_frame(config, "dev")
    recomputed_metrics = evaluate(gold, set(expected_ids), validation)
    for key, value in recomputed_metrics.items():
        equal_nested(value, metrics[key], f"metrics.{key}")

    events = [json.loads(line) for line in (private / "raw_responses/requests.jsonl").read_text(encoding="utf-8").splitlines() if line]
    check(len(events) == 18 and all(event["payload"]["model"] == "qwen2.5:14b" for event in events), "request model/count mismatch")
    check(not any(event["attempt"] > 0 for event in events), "transport retry found")
    for event in (event for event in events if event["purpose"] != "seller_report"):
        payload = json.loads(event["payload"]["messages"][-1]["content"].split("\n", 1)[1])
        check(all(set(review) == {"review_id", "text"} for review in payload["reviews"]), "gold leaked into model input")
        check({review["review_id"] for review in payload["reviews"]} <= set(expected_ids), "unapproved review input")

    error_rows = read_csv(private / "comparisons/review_level_error_comparison.csv")
    required_error = {"review_id", "original_text", "gold_aspects", "gold_aspect_sentiments", "qwen7b_aspects", "qwen7b_sentiments", "qwen7b_quotes", "qwen7b_quote_status", "qwen14b_aspects", "qwen14b_sentiments", "qwen14b_quotes", "qwen14b_quote_status", "qwen7b_correct", "qwen14b_correct", "gold_incomplete_possible", "human_judgment", "note"}
    check(len(error_rows) == 32 and required_error <= set(error_rows[0]), "error comparison schema mismatch")
    check(all(not row["human_judgment"] and not row["note"] for row in error_rows), "human fields were auto-filled")
    seller_rows = read_csv(private / "comparisons/seller_claim_comparison.csv")
    required_seller = {"model", "product_id", "issue_id", "aspect", "sentiment", "detail", "mention_count", "observation", "suggestion", "source_finding_ids", "evidence_quotes", "numeric_check", "forbidden_expression", "unsupported_claim", "overgeneralization", "human_approved", "note"}
    check(required_seller == set(seller_rows[0]) and all(row["human_approved"] == "pending" for row in seller_rows), "seller comparison schema/status mismatch")
    check(protected_hashes() == preflight["protected_7b_hashes"], "protected 7B file changed")
    check(summary["protected_7b_hashes_unchanged"] and summary["test_used"] is False, "summary protection mismatch")

    verification = {
        "status": "passed",
        "prompt_and_input_identity": "passed",
        "batch_identity": "passed",
        "model_and_digest": "passed",
        "test_guard": "passed",
        "coverage_and_schema": "passed",
        "quote_counts": dict(counts),
        "aggregation_recalculation": "passed",
        "metric_recalculation": "passed",
        "raw_request_count": len(events),
        "transport_retries": 0,
        "review_comparison_rows": len(error_rows),
        "seller_comparison_rows": len(seller_rows),
        "human_fields_pending_or_blank": "passed",
        "protected_7b_hashes": "unchanged",
        "error_case_counts": cases,
    }
    atomic_json(public / "verification.json", verification)

    m7 = json.loads((reference_public / "dev_metrics.json").read_text(encoding="utf-8"))
    e7 = json.loads((reference_public / "dev_execution_summary.json").read_text(encoding="utf-8"))
    gpu7 = json.loads((reference_public / "runtime_observation.json").read_text(encoding="utf-8"))
    gpu14 = json.loads((public / "runtime_observation.json").read_text(encoding="utf-8"))
    lines = [
        "# LLM 리뷰 인사이트 시제품 — 체크포인트 3",
        "",
        "동일 프롬프트·입력·배치·평가 코드에서 Qwen2.5 7B와 14B를 비교했다.",
        "",
        "## 동결 조건 검증",
        "",
        f"- prompt: `{prompt_meta['prompt_version']}` / `{prompt_meta['prompt_sha256']}`",
        "- 상품·32개 review_id·원문·입력 순서: 동일",
        "- 17개 batch별 review_id 구성: 동일",
        "- schema/temperature/seed/context/검증·집계·gold 평가·합격 기준: 동일",
        "- Test/Validation 입력: 차단, Train/Dev 교집합: 0",
        "- 기존 7B 보호 파일 해시: unchanged",
        "",
        "## 핵심 비교",
        "",
        "| 지표 | 7B | 14B | 차이 |",
        "|---|---:|---:|---:|",
        f"| 속성 Precision | {m7['aspect_presence_micro']['precision']:.4f} | {metrics['aspect_presence_micro']['precision']:.4f} | {metrics['aspect_presence_micro']['precision']-m7['aspect_presence_micro']['precision']:+.4f} |",
        f"| 속성 Recall | {m7['aspect_presence_micro']['recall']:.4f} | {metrics['aspect_presence_micro']['recall']:.4f} | {metrics['aspect_presence_micro']['recall']-m7['aspect_presence_micro']['recall']:+.4f} |",
        f"| 속성 F1 | {m7['aspect_presence_micro']['f1']:.4f} | {metrics['aspect_presence_micro']['f1']:.4f} | {metrics['aspect_presence_micro']['f1']-m7['aspect_presence_micro']['f1']:+.4f} |",
        f"| 속성×감성 F1 | {m7['aspect_sentiment_micro']['f1']:.4f} | {metrics['aspect_sentiment_micro']['f1']:.4f} | {metrics['aspect_sentiment_micro']['f1']-m7['aspect_sentiment_micro']['f1']:+.4f} |",
        f"| quote 통과율 | {m7['evidence_validation_rate']:.2%} | {metrics['evidence_validation_rate']:.2%} | {metrics['evidence_validation_rate']-m7['evidence_validation_rate']:+.2%}p |",
        f"| 감성 일치율 | {m7['matched_aspect_sentiment_agreement']:.4f} | {metrics['matched_aspect_sentiment_agreement']:.4f} | {metrics['matched_aspect_sentiment_agreement']-m7['matched_aspect_sentiment_agreement']:+.4f} |",
        f"| 상위 부정 회수 | {m7['top_negative']['recovered_count']} | {metrics['top_negative']['recovered_count']} | {metrics['top_negative']['recovered_count']-m7['top_negative']['recovered_count']:+d} |",
        f"| 추출 시간(초) | {e7['total_seconds']:.3f} | {run['total_seconds']:.3f} | {run['total_seconds']-e7['total_seconds']:+.3f} |",
        f"| GPU runner MiB | {gpu7['ollama_runner_used_memory_mib']} | {gpu14['used_memory_mib']} | {gpu14['used_memory_mib']-gpu7['ollama_runner_used_memory_mib']:+d} |",
        "",
        "## 해석",
        "",
        "14B는 우선순위인 상위 부정 속성 회수, 속성 Recall, 속성×감성 F1을 모두 개선했고 Precision도 하락하지 않았다. 따라서 현재 표본에서는 7B 한계에 모델 크기·이해 능력이 기여했을 가능성이 높다.",
        "다만 두 모델 모두 review-level 속성 집합을 완전히 맞추지 못한 리뷰가 17건이고 기능·품질·착용감 누락이 남아 있어 프롬프트·taxonomy·gold 완전성 문제도 배제할 수 없다.",
        "14B는 추출 시간이 늘고 GPU 메모리 사용량도 증가했다. 두 모델이 gold에 없는 동일 속성을 탐지한 2건은 사람 판정 전까지 gold 누락 가능성으로만 표시한다.",
        "",
        "## 오류·판매자 검토",
        "",
        f"- 7B만 정확: {cases['7b_only_correct']}, 14B만 정확: {cases['14b_only_correct']}, 둘 다 정확: {cases['both_correct']}, 둘 다 미일치: {cases['both_missed']}",
        f"- quote 실패 포함 리뷰: {cases['quote_validation_failed']}, 속성 일치·감성 차이: {cases['aspect_match_sentiment_diff']}, 사이즈 방향 충돌: {cases['size_direction_conflict']}",
        f"- 판매자 주장 비교: {len(seller_rows)}행, 모두 human_approved=pending",
        "- 원문·quote가 있는 비교 CSV는 Git 제외 private 경로에 저장했다.",
        "",
        "## 결론",
        "",
        "이번 조건에서는 품질 우선순위 기준으로 14B가 우세하지만, 운영 비용은 7B가 유리하다. 사용자 승인 전에는 프롬프트 개선, 다른 상품, 32B 또는 Test로 확장하지 않는다.",
    ]
    (public / "checkpoint_3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == "__main__":
    main()
