#!/usr/bin/env python3
"""Paired review-level bootstrap for the frozen 7B/14B checkpoint-3 outputs."""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm_insight.data_adapter import load_config, load_dataset, load_gold_frame, select_reviews
from src.llm_insight.extraction import atomic_json
from src.llm_insight.validation import VALID_STATUSES

ITERATIONS = 10_000
SEED = 42
PUBLIC = ROOT / "reports/llm_insight_prototype/checkpoint_3_5"
VAL7 = ROOT / "models/llm_insight_prototype/validation_results/dev_validation.csv"
VAL14 = ROOT / "models/llm_insight_prototype/qwen25_14b_frozen_v2/validation_results/dev_validation.csv"
METRICS7 = ROOT / "reports/llm_insight_prototype/dev_metrics.json"
METRICS14 = ROOT / "reports/llm_insight_prototype/qwen25_14b_frozen_v2/dev_metrics.json"


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def review_contribution(gold_rows: list[dict], model_rows: list[dict]) -> dict[str, int]:
    gold_aspects = {row["aspect"] for row in gold_rows}
    gold_triples = {(row["aspect"], row["aspect_sentiment"]) for row in gold_rows}
    valid = [row for row in model_rows if row["validation_status"] in VALID_STATUSES]
    pred_aspects = {row["aspect"] for row in valid}
    pred_triples = {(row["aspect"], row["sentiment"]) for row in valid}

    common = gold_aspects & pred_aspects
    gold_sentiments: dict[str, set[str]] = defaultdict(set)
    pred_sentiments: dict[str, set[str]] = defaultdict(set)
    for aspect, sentiment in gold_triples:
        gold_sentiments[aspect].add(sentiment)
    for aspect, sentiment in pred_triples:
        pred_sentiments[aspect].add(sentiment)

    return {
        "aspect_tp": len(gold_aspects & pred_aspects),
        "aspect_fp": len(pred_aspects - gold_aspects),
        "aspect_fn": len(gold_aspects - pred_aspects),
        "triple_tp": len(gold_triples & pred_triples),
        "triple_fp": len(pred_triples - gold_triples),
        "triple_fn": len(gold_triples - pred_triples),
        "sentiment_num": sum(len(gold_sentiments[key] & pred_sentiments[key]) for key in common),
        "sentiment_den": sum(max(len(gold_sentiments[key]), len(pred_sentiments[key])) for key in common),
        "quote_pass": sum(row["validation_status"] in VALID_STATUSES for row in model_rows),
        "quote_total": len(model_rows),
    }


def aggregate(contributions: dict[str, dict[str, int]], sampled_ids: list[str]) -> dict[str, float]:
    counts = {key: 0 for key in next(iter(contributions.values()))}
    for review_id in sampled_ids:
        for key, value in contributions[review_id].items():
            counts[key] += value
    ap, ar, af = prf(counts["aspect_tp"], counts["aspect_fp"], counts["aspect_fn"])
    tp, tr, tf = prf(counts["triple_tp"], counts["triple_fp"], counts["triple_fn"])
    return {
        "aspect_precision": ap,
        "aspect_recall": ar,
        "aspect_f1": af,
        "aspect_sentiment_precision": tp,
        "aspect_sentiment_recall": tr,
        "aspect_sentiment_f1": tf,
        "sentiment_agreement": counts["sentiment_num"] / counts["sentiment_den"] if counts["sentiment_den"] else 0.0,
        "quote_validation_rate": counts["quote_pass"] / counts["quote_total"] if counts["quote_total"] else 0.0,
    }


def percentile(values: list[float], percentage: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def assert_point_scores(point7: dict[str, float], point14: dict[str, float]) -> None:
    saved7 = json.loads(METRICS7.read_text(encoding="utf-8"))
    saved14 = json.loads(METRICS14.read_text(encoding="utf-8"))
    expected = {
        "aspect_precision": ("aspect_presence_micro", "precision"),
        "aspect_recall": ("aspect_presence_micro", "recall"),
        "aspect_f1": ("aspect_presence_micro", "f1"),
        "aspect_sentiment_precision": ("aspect_sentiment_micro", "precision"),
        "aspect_sentiment_recall": ("aspect_sentiment_micro", "recall"),
        "aspect_sentiment_f1": ("aspect_sentiment_micro", "f1"),
    }
    for name, (group, metric) in expected.items():
        if abs(point7[name] - saved7[group][metric]) > 1e-12:
            raise RuntimeError(f"7B point score differs from frozen metric: {name}")
        if abs(point14[name] - saved14[group][metric]) > 1e-12:
            raise RuntimeError(f"14B point score differs from frozen metric: {name}")
    for name, key in (
        ("sentiment_agreement", "matched_aspect_sentiment_agreement"),
        ("quote_validation_rate", "evidence_validation_rate"),
    ):
        if abs(point7[name] - saved7[key]) > 1e-12:
            raise RuntimeError(f"7B point score differs from frozen metric: {name}")
        if abs(point14[name] - saved14[key]) > 1e-12:
            raise RuntimeError(f"14B point score differs from frozen metric: {name}")


def main() -> None:
    config = load_config(ROOT / "configs/llm_insight_prototype.yaml")
    selected = select_reviews(config, load_dataset(config))
    review_ids = [row["review_id"] for row in selected["dev"]]
    if len(review_ids) != 32 or len(set(review_ids)) != 32:
        raise RuntimeError("frozen Dev review set is not 32 unique review_ids")

    gold = load_gold_frame(config, "dev")
    gold_by: dict[str, list[dict]] = defaultdict(list)
    for row in gold[gold["review_id"].isin(review_ids)].to_dict("records"):
        gold_by[row["review_id"]].append(row)
    rows7, rows14 = read_csv(VAL7), read_csv(VAL14)
    by7: dict[str, list[dict]] = defaultdict(list)
    by14: dict[str, list[dict]] = defaultdict(list)
    for row in rows7:
        by7[row["review_id"]].append(row)
    for row in rows14:
        by14[row["review_id"]].append(row)
    if set(by7) - set(review_ids) or set(by14) - set(review_ids):
        raise RuntimeError("validation rows contain a review outside the frozen Dev set")

    contributions7 = {rid: review_contribution(gold_by[rid], by7[rid]) for rid in review_ids}
    contributions14 = {rid: review_contribution(gold_by[rid], by14[rid]) for rid in review_ids}
    point7 = aggregate(contributions7, review_ids)
    point14 = aggregate(contributions14, review_ids)
    assert_point_scores(point7, point14)

    rng = random.Random(SEED)
    differences = {metric: [] for metric in point7}
    for _ in range(ITERATIONS):
        sampled = [review_ids[rng.randrange(len(review_ids))] for _ in review_ids]
        sample7 = aggregate(contributions7, sampled)
        sample14 = aggregate(contributions14, sampled)
        for metric in differences:
            differences[metric].append(sample14[metric] - sample7[metric])

    results = {}
    for metric, values in differences.items():
        lower, upper = percentile(values, 2.5), percentile(values, 97.5)
        results[metric] = {
            "qwen2.5_7b_point": point7[metric],
            "qwen2.5_14b_point": point14[metric],
            "point_difference_14b_minus_7b": point14[metric] - point7[metric],
            "bootstrap_mean_difference": sum(values) / len(values),
            "ci_95_percentile_lower": lower,
            "ci_95_percentile_upper": upper,
            "ci_includes_zero": lower <= 0.0 <= upper,
        }

    output = {
        "analysis": "preliminary paired review-level bootstrap",
        "comparison_unit": "review_id",
        "review_count": len(review_ids),
        "iterations": ITERATIONS,
        "seed": SEED,
        "resampling": "the same 32-review bootstrap sample is applied to both models; repeated sampled reviews retain multiplicity through sufficient-statistic summation",
        "difference_direction": "qwen2.5:14b - qwen2.5:7b",
        "confidence_interval": "95% percentile interval with linear interpolation",
        "valid_quote_statuses": sorted(VALID_STATUSES),
        "top_negative_excluded": True,
        "results": results,
        "caution": "Only 32 reviews from one proxy product are available. These intervals are preliminary and are not a definitive significance claim.",
        "llm_calls": 0,
        "test_used": False,
    }
    PUBLIC.mkdir(parents=True, exist_ok=True)
    atomic_json(PUBLIC / "bootstrap_preliminary.json", output)

    labels = {
        "aspect_precision": "속성 Precision",
        "aspect_recall": "속성 Recall",
        "aspect_f1": "속성 F1",
        "aspect_sentiment_precision": "속성×감성 Precision",
        "aspect_sentiment_recall": "속성×감성 Recall",
        "aspect_sentiment_f1": "속성×감성 F1",
        "sentiment_agreement": "감성 일치율",
        "quote_validation_rate": "quote 검증률",
    }
    lines = [
        "# 7B·14B paired bootstrap 예비 분석",
        "",
        "- 비교 단위: review_id",
        f"- 표본: 단일 proxy 상품의 Dev 리뷰 {len(review_ids)}개",
        f"- 반복/seed: {ITERATIONS:,} / {SEED}",
        "- 방식: 매 반복마다 같은 review-level 표본을 두 모델에 적용한 paired bootstrap",
        "- 차이 방향: 14B - 7B",
        "- 구간: 95% percentile confidence interval",
        "- 상위 부정 속성 지표는 단일 상품 결과라 분석에서 제외했다.",
        "",
        "| 지표 | 7B | 14B | 차이 | bootstrap 평균 차이 | 95% CI | 0 포함 |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for metric, result in results.items():
        lines.append(
            f"| {labels[metric]} | {result['qwen2.5_7b_point']:.6f} | "
            f"{result['qwen2.5_14b_point']:.6f} | {result['point_difference_14b_minus_7b']:+.6f} | "
            f"{result['bootstrap_mean_difference']:+.6f} | "
            f"[{result['ci_95_percentile_lower']:+.6f}, {result['ci_95_percentile_upper']:+.6f}] | "
            f"{'예' if result['ci_includes_zero'] else '아니요'} |"
        )
    excluded = [labels[name] for name, value in results.items() if not value["ci_includes_zero"]]
    lines += [
        "",
        "## 해석 제한",
        "",
        "이 결과는 리뷰 32개와 상품 proxy 하나에 국한된 예비 불확실성 분석이다. CI가 0을 포함하지 않는 경우도 더 넓은 상품·리뷰 모집단에 대한 확정적 통계 검정으로 해석하지 않는다.",
        f"- CI가 0을 포함하지 않은 지표: {', '.join(excluded) if excluded else '없음'}",
        "- LLM 추가 호출: 0회",
        "- Test 사용: 없음",
    ]
    (PUBLIC / "bootstrap_preliminary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
