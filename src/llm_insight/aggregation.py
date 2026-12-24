"""Code-only aggregation over validated findings."""
from __future__ import annotations

from collections import defaultdict

from .validation import VALID_STATUSES


def aggregate(validation_rows: list[dict], total_reviews: int, processed_review_ids: list[str]) -> dict:
    valid = [row for row in validation_rows if row["validation_status"] in VALID_STATUSES]
    by_aspect = defaultdict(lambda: {"review_ids": set(), "sentiments": defaultdict(set), "details": defaultdict(set), "finding_ids": [], "quotes": []})
    finding_rows = []
    for ordinal, row in enumerate(valid, 1):
        finding_id = f"F{ordinal:04d}"
        enriched = {**row, "finding_id": finding_id}
        finding_rows.append(enriched)
        group = by_aspect[row["aspect"]]
        group["review_ids"].add(row["review_id"])
        group["sentiments"][row["sentiment"]].add(row["review_id"])
        group["details"][(row["sentiment"], row["detail"])].add(row["review_id"])
        group["finding_ids"].append(finding_id)
        if row["llm_quote"] not in group["quotes"]:
            group["quotes"].append(row["llm_quote"])
    aspects = []
    denominator = len(set(processed_review_ids))
    for aspect, group in sorted(by_aspect.items()):
        mention_count = len(group["review_ids"])
        aspects.append({
            "aspect": aspect,
            "review_ids": sorted(group["review_ids"]),
            "mention_count": mention_count,
            "ratio": mention_count / denominator if denominator else 0.0,
            "sentiment_review_counts": {name: len(group["sentiments"].get(name, set())) for name in ("negative", "neutral", "positive")},
            "details": [{"sentiment": key[0], "detail": key[1], "review_ids": sorted(ids), "mention_count": len(ids)} for key, ids in sorted(group["details"].items())],
            "finding_ids": group["finding_ids"],
            "representative_quotes": group["quotes"][:3],
        })
    def top(sentiment):
        return sorted(({"aspect": row["aspect"], "mention_count": row["sentiment_review_counts"][sentiment]} for row in aspects if row["sentiment_review_counts"][sentiment]), key=lambda row: (-row["mention_count"], row["aspect"]))
    return {"total_review_count": total_reviews, "processed_review_count": denominator, "processed_review_ids": sorted(set(processed_review_ids)), "valid_finding_count": len(valid), "aspects": aspects, "top_positive_aspects": top("positive"), "top_negative_aspects": top("negative"), "finding_rows": finding_rows}
