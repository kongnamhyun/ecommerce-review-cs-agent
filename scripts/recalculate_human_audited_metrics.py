#!/usr/bin/env python3
"""Recalculate checkpoint-3 metrics after a completed blind human audit.

This script is intentionally prepared but not run during checkpoint 3.5.
It validates every human field and hashes the completed audit files before it
opens either private blind-mapping file.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "models/llm_insight_prototype/human_audit_checkpoint3"
PUBLIC = ROOT / "reports/llm_insight_prototype/checkpoint_3_5"
ITEMS = PRIVATE / "candidate_item_audit.csv"
PREFERENCES = PRIVATE / "review_preference_audit.csv"
CLAIMS = PRIVATE / "seller_claim_audit.csv"
BLIND = PRIVATE / "blind_mapping.json"
CLAIM_BLIND = PRIVATE / "claim_blind_mapping.json"
POLARITIES = {"positive", "neutral", "negative"}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_fields(path: Path, required: dict[str, set[str] | None]) -> list[dict]:
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"audit file is empty: {path}")
    failures = []
    for line_number, row in enumerate(rows, 2):
        for field, allowed in required.items():
            value = row.get(field, "").strip()
            if not value:
                failures.append(f"{path.name}:{line_number}: missing {field}")
            elif allowed is not None and value not in allowed:
                failures.append(f"{path.name}:{line_number}: invalid {field}={value!r}")
    if failures:
        preview = "\n".join(failures[:20])
        suffix = f"\n... and {len(failures) - 20} more" if len(failures) > 20 else ""
        raise ValueError(
            "Human audit is incomplete or invalid. Blind mappings were not opened.\n"
            + preview
            + suffix
        )
    return rows


def validate_all_before_unblinding() -> tuple[list[dict], list[dict], list[dict]]:
    items = validate_fields(
        ITEMS,
        {
            "actual_present": {"yes", "no", "uncertain"},
            "actual_sentiment": POLARITIES | {"mixed", "uncertain"},
            "note": None,
        },
    )
    preferences = validate_fields(
        PREFERENCES,
        {"preferred_output": {"A", "B", "tie", "neither", "uncertain"}, "note": None},
    )
    claims = validate_fields(
        CLAIMS,
        {
            "evidence_supported": {"yes", "partial", "no", "uncertain"},
            "suggestion_reasonable": {"yes", "partial", "no", "uncertain"},
            "verdict": {"approve", "revise", "reject", "uncertain"},
            "revised_text": None,
            "note": None,
        },
    )
    item_keys = [(row["review_id"], row["aspect"]) for row in items]
    if len(item_keys) != len(set(item_keys)):
        raise ValueError("candidate_item_audit contains duplicate review_id/aspect rows")
    if len({row["review_id"] for row in preferences}) != len(preferences):
        raise ValueError("review_preference_audit contains duplicate review_ids")
    if len({row["claim_code"] for row in claims}) != len(claims):
        raise ValueError("seller_claim_audit contains duplicate claim_codes")
    invalid_pairs = [
        (row["review_id"], row["aspect"])
        for row in items
        if (
            row["actual_present"] in {"no", "uncertain"}
            and row["actual_sentiment"] != "uncertain"
        )
    ]
    if invalid_pairs:
        raise ValueError(
            "absent/uncertain aspects must use actual_sentiment=uncertain; "
            "blind mappings were not opened"
        )
    return items, preferences, claims


def split_values(value: str) -> set[str]:
    return {item.strip() for item in value.split("|") if item.strip()}


def prf(gold: set[tuple], pred: set[tuple]) -> dict:
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def source_fields(row: dict, source: str, review_mapping: dict) -> tuple[str, str]:
    if source == "gold":
        return row["gold_present"], row["gold_sentiment"]
    assignment = review_mapping[row["review_id"]]
    if source == assignment["model_a"]:
        return row["model_a_present"], row["model_a_sentiment"]
    if source == assignment["model_b"]:
        return row["model_b_present"], row["model_b_sentiment"]
    raise ValueError(f"model not present in blind mapping: {source}")


def corrected_metrics(items: list[dict], source: str, review_mapping: dict) -> dict:
    actual_aspects, predicted_aspects = set(), set()
    actual_triples, predicted_triples = set(), set()
    actual_sentiments: dict[tuple[str, str], set[str]] = defaultdict(set)
    predicted_sentiments: dict[tuple[str, str], set[str]] = defaultdict(set)
    presence_excluded = 0
    sentiment_excluded = 0
    sentiment_eligible = 0

    for row in items:
        rid, aspect = row["review_id"], row["aspect"]
        actual_present = row["actual_present"]
        predicted_present, predicted_sentiment = source_fields(row, source, review_mapping)
        if actual_present == "uncertain":
            presence_excluded += 1
            sentiment_excluded += 1
            continue
        if actual_present == "yes":
            actual_aspects.add((rid, aspect))
        if predicted_present == "yes":
            predicted_aspects.add((rid, aspect))

        human_sentiment = row["actual_sentiment"]
        if actual_present == "yes" and human_sentiment not in POLARITIES:
            sentiment_excluded += 1
            continue
        sentiment_eligible += 1
        key = (rid, aspect)
        if actual_present == "yes":
            actual_triples.add((rid, aspect, human_sentiment))
            actual_sentiments[key].add(human_sentiment)
        if predicted_present == "yes":
            for sentiment in split_values(predicted_sentiment) & POLARITIES:
                predicted_triples.add((rid, aspect, sentiment))
                predicted_sentiments[key].add(sentiment)

    common = set(actual_sentiments) & set(predicted_sentiments)
    agreement_num = sum(len(actual_sentiments[key] & predicted_sentiments[key]) for key in common)
    agreement_den = sum(max(len(actual_sentiments[key]), len(predicted_sentiments[key])) for key in common)
    return {
        "aspect_presence_micro": prf(actual_aspects, predicted_aspects),
        "aspect_sentiment_micro": prf(actual_triples, predicted_triples),
        "matched_aspect_sentiment_agreement": agreement_num / agreement_den if agreement_den else 0.0,
        "matched_aspect_sentiment_correct": agreement_num,
        "matched_aspect_sentiment_denominator": agreement_den,
        "coverage": {
            "candidate_item_rows": len(items),
            "presence_evaluable_rows": len(items) - presence_excluded,
            "presence_excluded_uncertain": presence_excluded,
            "sentiment_evaluable_rows": sentiment_eligible,
            "sentiment_excluded_uncertain_or_mixed": sentiment_excluded,
            "sentiment_rule": "mixed/uncertain present-aspect labels are excluded because they do not define an exact three-class triple; absent aspects remain eligible so predictions can count as false positives",
        },
    }


def preference_summary(rows: list[dict], review_mapping: dict) -> dict:
    counts = Counter()
    for row in rows:
        choice = row["preferred_output"]
        if choice in {"A", "B"}:
            counts[review_mapping[row["review_id"]][f"model_{choice.lower()}"]] += 1
        else:
            counts[choice] += 1
    return dict(sorted(counts.items()))


def claim_summary(rows: list[dict], claim_mapping: dict) -> dict:
    result: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for row in rows:
        model = claim_mapping[row["claim_code"]]["model"]
        for field in ("evidence_supported", "suggestion_reasonable", "verdict"):
            result[model][field][row[field]] += 1
    return {
        model: {field: dict(sorted(counts.items())) for field, counts in fields.items()}
        for model, fields in sorted(result.items())
    }


def main() -> None:
    # Do not move mapping reads above this validation-and-hash gate.
    items, preferences, claims = validate_all_before_unblinding()
    completed_hashes = {
        "candidate_item_audit.csv": sha256(ITEMS),
        "review_preference_audit.csv": sha256(PREFERENCES),
        "seller_claim_audit.csv": sha256(CLAIMS),
    }
    (PRIVATE / "completed_audit_hashes.json").write_text(
        json.dumps(completed_hashes, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Blind mappings are opened only after every required field passed.
    review_mapping = json.loads(BLIND.read_text(encoding="utf-8"))["reviews"]
    claim_mapping = json.loads(CLAIM_BLIND.read_text(encoding="utf-8"))["claims"]
    item_review_ids = {row["review_id"] for row in items}
    preference_review_ids = {row["review_id"] for row in preferences}
    if item_review_ids != set(review_mapping) or preference_review_ids != set(review_mapping):
        raise ValueError("audit review IDs and blind mapping differ")
    if {row["claim_code"] for row in claims} != set(claim_mapping):
        raise ValueError("claim audit codes and blind mapping differ")

    original7 = json.loads((ROOT / "reports/llm_insight_prototype/dev_metrics.json").read_text(encoding="utf-8"))
    original14 = json.loads(
        (ROOT / "reports/llm_insight_prototype/qwen25_14b_frozen_v2/dev_metrics.json").read_text(encoding="utf-8")
    )
    output = {
        "status": "human_audit_complete",
        "audit_file_sha256": completed_hashes,
        "original_gold_based_metrics_unchanged": {
            "qwen2.5:7b": original7,
            "qwen2.5:14b": original14,
        },
        "human_corrected_metrics": {
            "gold_labels": corrected_metrics(items, "gold", review_mapping),
            "qwen2.5:7b": corrected_metrics(items, "qwen2.5:7b", review_mapping),
            "qwen2.5:14b": corrected_metrics(items, "qwen2.5:14b", review_mapping),
        },
        "review_preference": preference_summary(preferences, review_mapping),
        "seller_claim_review": claim_summary(claims, claim_mapping),
        "automatic_metrics_overwritten": False,
        "test_used": False,
    }
    PUBLIC.mkdir(parents=True, exist_ok=True)
    output_path = PUBLIC / "human_audited_metrics.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 사람 감사 후 보정 지표",
        "",
        "완료된 감사 CSV의 모든 필수 칸을 검증하고 SHA-256을 저장한 뒤에만 블라인드 매핑을 열었다. 기존 자동 `dev_metrics.json`은 수정하지 않았다.",
        "",
        "| 기준/모델 | 속성 P | 속성 R | 속성 F1 | 속성×감성 P | 속성×감성 R | 속성×감성 F1 | 감성 일치율 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for source, metrics in output["human_corrected_metrics"].items():
        aspect = metrics["aspect_presence_micro"]
        triple = metrics["aspect_sentiment_micro"]
        lines.append(
            f"| {source} | {aspect['precision']:.4f} | {aspect['recall']:.4f} | {aspect['f1']:.4f} | "
            f"{triple['precision']:.4f} | {triple['recall']:.4f} | {triple['f1']:.4f} | "
            f"{metrics['matched_aspect_sentiment_agreement']:.4f} |"
        )
    lines += [
        "",
        "## 범위",
        "",
        "- `actual_present=uncertain`인 항목은 속성 지표에서 제외했다.",
        "- 실제 속성이 존재하지만 감성이 `mixed` 또는 `uncertain`이면 정확한 3-class triple을 정의할 수 없어 감성 지표에서 제외했다.",
        "- 원래 gold 기준 자동 지표와 사람 보정 지표는 JSON에 함께 보존했다.",
        f"- 리뷰 선호도: {output['review_preference']}",
        "- 판매자 주장 판정은 모델별·항목별 집계로 JSON에 기록했다.",
        "- Test 사용: 없음",
    ]
    (PUBLIC / "human_audited_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_path), "audit_hashes": completed_hashes}, ensure_ascii=False))


if __name__ == "__main__":
    main()
