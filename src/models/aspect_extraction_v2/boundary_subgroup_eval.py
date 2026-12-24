"""Independent boundary-subgroup replay for saved v2 Dev predictions.

This module does not mutate predictions or baseline reports and never reads Test.
"""
from __future__ import annotations

from collections import Counter

from .common import DERIVED, PRIVATE, PUBLIC, maximum, read_jsonl, tokenizer, write_json


def boundary_reason(offsets, start, end):
    offsets = [(a, b) for a, b in offsets if b > a]
    starts = {a for a, _ in offsets}
    ends = {b for _, b in offsets}
    if start in starts and end in ends:
        return "token_boundary_exact"
    max_end = max((b for _, b in offsets), default=0)

    def state(point, boundaries):
        if point in boundaries:
            return "boundary"
        if any(a < point < b for a, b in offsets):
            return "inside_token"
        if point < 0 or point > max_end:
            return "outside_offset_range"
        return "uncovered_character"

    start_state = state(start, starts)
    end_state = state(end, ends)
    if "inside_token" in (start_state, end_state):
        return "inside_token_boundary"
    if "uncovered_character" in (start_state, end_state):
        return "whitespace_or_uncovered_boundary"
    return "other_offset_boundary"


def main():
    reviews = read_jsonl(DERIVED / "dev.jsonl")
    events = read_jsonl(PRIVATE / "dev_predictions.jsonl")
    predictions = {row["review_id"]: row["predictions"] for row in events}
    if len(predictions) != len(events):
        raise RuntimeError("duplicate prediction review_id")
    tok = tokenizer()
    totals = Counter()
    true_positives = Counter()
    for review in reviews:
        review_id = review["review_id"]
        offsets = tok(
            review["review_text"], truncation=False, return_offsets_mapping=True
        )["offset_mapping"]
        grouped = {}
        for gold in review["annotations"]:
            reason = boundary_reason(offsets, gold["start"], gold["end"])
            grouped.setdefault(reason, []).append(gold)
        for reason, gold in grouped.items():
            matched = maximum(
                gold,
                predictions.get(review_id, []),
                lambda g, p: (g["aspect"], g["start"], g["end"])
                == (p["aspect"], p["start"], p["end"]),
            )
            totals[reason] += len(gold)
            true_positives[reason] += matched

    names = (
        "token_boundary_exact",
        "whitespace_or_uncovered_boundary",
        "inside_token_boundary",
        "other_offset_boundary",
    )
    groups = {
        name: {
            "support": totals[name],
            "tp": true_positives[name],
            "fn": totals[name] - true_positives[name],
            "recall": true_positives[name] / totals[name] if totals[name] else 0.0,
        }
        for name in names
    }
    adjusted_support = sum(groups[name]["support"] for name in names[1:])
    if (groups["whitespace_or_uncovered_boundary"]["support"],
        groups["inside_token_boundary"]["support"],
        groups["other_offset_boundary"]["support"], adjusted_support) != (945, 15, 10, 970):
        raise RuntimeError("boundary subgroup counts do not reproduce the independent audit")
    result = {
        "status": "verified",
        "scope": "coordinate-resolved Dev only",
        "matching": "strict maximum one-to-one within review and subgroup",
        "groups": groups,
        "token_adjusted": {
            "support": adjusted_support,
            "tp": sum(groups[name]["tp"] for name in names[1:]),
        },
        "prediction_reviews": len(predictions),
        "test_accessed": False,
    }
    result["token_adjusted"]["fn"] = (
        result["token_adjusted"]["support"] - result["token_adjusted"]["tp"]
    )
    result["token_adjusted"]["recall"] = (
        result["token_adjusted"]["tp"] / result["token_adjusted"]["support"]
    )
    write_json(PUBLIC / "boundary_subgroup_metrics.json", result)
    lines = [
        "# v2 문자 경계 subgroup 독립 재계산",
        "",
        "저장된 Dev 예측을 변경하지 않고 fast-tokenizer offset과 원본 문자 좌표를 독립 대조했다.",
        "동일 리뷰·subgroup에서 strict `(aspect,start,end)` 최대 일대일 매칭을 사용했다.",
        "",
        "|경계 원인|support|TP|FN|recall|",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "token_boundary_exact": "token 경계 일치",
        "whitespace_or_uncovered_boundary": "공백·uncovered 경계",
        "inside_token_boundary": "실제 token 내부 경계",
        "other_offset_boundary": "기타 offset 경계",
    }
    for name in names:
        row = groups[name]
        lines.append(
            f"|{labels[name]}|{row['support']:,}|{row['tp']:,}|{row['fn']:,}|{row['recall']:.6f}|"
        )
    lines += [
        "",
        f"Token 비표현 gold 합계는 {adjusted_support:,}개이며 strict TP는 "
        f"{result['token_adjusted']['tp']:,}개다. v2 구조가 문자 좌표를 표현할 수 있다는 사실과 "
        "이번 학습에서 그 경계를 실제 복원했다는 사실은 구분해야 한다.",
        "",
        "Test에는 접근하지 않았다.",
    ]
    (PUBLIC / "boundary_subgroup_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
