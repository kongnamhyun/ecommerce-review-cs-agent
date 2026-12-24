"""Set-based Dev gold evaluation after LLM generation has completed."""
from __future__ import annotations

from collections import Counter, defaultdict

from .validation import VALID_STATUSES


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "tp": tp, "fp": fp, "fn": fn}


def set_metric(gold: set[tuple], pred: set[tuple]) -> dict:
    return prf(len(gold & pred), len(pred - gold), len(gold - pred))


def evaluate(gold_frame, review_ids: set[str], validation_rows: list[dict]) -> dict:
    gold_frame = gold_frame[gold_frame["review_id"].isin(review_ids)]
    gold_aspect = set(zip(gold_frame["review_id"], gold_frame["aspect"]))
    gold_triple = set(zip(gold_frame["review_id"], gold_frame["aspect"], gold_frame["aspect_sentiment"]))
    valid = [row for row in validation_rows if row["validation_status"] in VALID_STATUSES and row["review_id"] in review_ids]
    pred_aspect = {(row["review_id"], row["aspect"]) for row in valid}
    pred_triple = {(row["review_id"], row["aspect"], row["sentiment"]) for row in valid}
    common_aspects = gold_aspect & pred_aspect
    gold_sentiments = defaultdict(set)
    pred_sentiments = defaultdict(set)
    for review_id, aspect, sentiment in gold_triple:
        gold_sentiments[(review_id, aspect)].add(sentiment)
    for review_id, aspect, sentiment in pred_triple:
        pred_sentiments[(review_id, aspect)].add(sentiment)
    agreement_num = sum(len(gold_sentiments[key] & pred_sentiments[key]) for key in common_aspects)
    agreement_den = sum(max(len(gold_sentiments[key]), len(pred_sentiments[key])) for key in common_aspects)
    gold_negative = Counter()
    pred_negative = Counter()
    for review_id, aspect, sentiment in gold_triple:
        if sentiment == "negative":
            gold_negative[aspect] += 1
    for review_id, aspect, sentiment in pred_triple:
        if sentiment == "negative":
            pred_negative[aspect] += 1
    k = min(3, len(gold_negative))
    gold_top = [aspect for aspect, _ in sorted(gold_negative.items(), key=lambda item: (-item[1], item[0]))[:k]]
    pred_top = [aspect for aspect, _ in sorted(pred_negative.items(), key=lambda item: (-item[1], item[0]))[:k]]
    recovered = sorted(set(gold_top) & set(pred_top))
    aspects = sorted({aspect for _, aspect in gold_aspect | pred_aspect})
    per_aspect = []
    for aspect in aspects:
        gold_items = {(review_id, name) for review_id, name in gold_aspect if name == aspect}
        pred_items = {(review_id, name) for review_id, name in pred_aspect if name == aspect}
        per_aspect.append({"aspect": aspect, "gold_review_count": len(gold_items), "pred_review_count": len(pred_items), "missed": len(gold_items - pred_items), "over_extracted": len(pred_items - gold_items)})
    return {
        "gold_unique_aspect_pairs": len(gold_aspect),
        "gold_unique_aspect_sentiment_triples": len(gold_triple),
        "pred_unique_aspect_pairs": len(pred_aspect),
        "pred_unique_aspect_sentiment_triples": len(pred_triple),
        "aspect_presence_micro": set_metric(gold_aspect, pred_aspect),
        "aspect_sentiment_micro": set_metric(gold_triple, pred_triple),
        "matched_aspect_sentiment_agreement": agreement_num / agreement_den if agreement_den else 0.0,
        "matched_aspect_sentiment_correct": agreement_num,
        "matched_aspect_sentiment_denominator": agreement_den,
        "top_negative": {"tie_break": "mention_count descending, then aspect ascending; exactly K aspects", "K": k, "required": min(2, k), "gold": gold_top, "predicted": pred_top, "recovered": recovered, "recovered_count": len(recovered), "passed": None if k == 0 else len(recovered) >= min(2, k)},
        "per_aspect_errors": per_aspect,
    }
