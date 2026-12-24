"""Review coverage and quote validation without fuzzy approval."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from .schemas import ASPECTS, SENTIMENTS

VALID_STATUSES = {"exact_match", "normalized_match"}


def normalize_quote(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    table = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "‐": "-", "‑": "-", "–": "-", "—": "-", "…": "..."})
    value = value.translate(table).replace("\n", " ").replace("\r", " ").replace("\t", " ")
    return re.sub(r"\s+", " ", value).strip()


def coverage(input_ids: list[str], output_reviews: list[dict]) -> dict:
    input_set = set(input_ids)
    output_ids = [row.get("review_id") for row in output_reviews if isinstance(row, dict)]
    counts = Counter(output_ids)
    known_unique = {review_id for review_id in counts if review_id in input_set}
    missing = [review_id for review_id in input_ids if review_id not in known_unique]
    return {
        "input_review_count": len(input_ids),
        "output_row_count": len(output_ids),
        "output_unique_known_count": len(known_unique),
        "coverage": len(known_unique) / len(input_ids) if input_ids else 1.0,
        "missing_review_ids": missing,
        "unknown_review_ids": sorted({review_id for review_id in counts if review_id not in input_set}),
        "duplicate_review_ids": sorted(review_id for review_id, count in counts.items() if count > 1),
    }


def validate_findings(product_id: str, input_reviews: list[dict], output_reviews: list[dict], model: str, batch_id: str) -> list[dict]:
    text_by_id = {row["review_id"]: row["text"] for row in input_reviews}
    seen = set()
    rows = []
    for review in output_reviews:
        review_id = review.get("review_id")
        for finding in review.get("findings", []):
            aspect = finding.get("aspect")
            sentiment = finding.get("sentiment")
            quote = finding.get("quote", "")
            detail = finding.get("detail", "")
            key = (review_id, aspect, sentiment, quote)
            failure = ""
            if review_id not in text_by_id:
                status, failure = "invalid_review_id", "review_id was not in input"
            elif aspect not in ASPECTS:
                status, failure = "invalid_aspect", "aspect outside 18-label taxonomy"
            elif sentiment not in SENTIMENTS:
                status, failure = "invalid_sentiment", "sentiment outside allowed values"
            elif not isinstance(quote, str) or not quote.strip():
                status, failure = "failed", "empty quote"
            elif key in seen:
                status, failure = "duplicate", "duplicate review/aspect/sentiment/quote"
            elif quote in text_by_id[review_id]:
                status = "exact_match"
            elif normalize_quote(quote) and normalize_quote(quote) in normalize_quote(text_by_id[review_id]):
                status = "normalized_match"
            else:
                status, failure = "failed", "quote not found after allowed normalization"
            seen.add(key)
            rows.append({"product_id": product_id, "review_id": review_id, "original_text": text_by_id.get(review_id, ""), "llm_quote": quote, "aspect": aspect, "sentiment": sentiment, "detail": detail, "validation_status": status, "failure_reason": failure, "model": model, "batch_id": batch_id, "human_judgment": "", "note": ""})
    return rows
