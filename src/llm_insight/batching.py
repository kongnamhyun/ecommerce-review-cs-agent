"""Deterministic token-budget-aware review batching."""
from __future__ import annotations

import math

from .prompts import extraction_messages, canonical
from .schemas import EXTRACTION_SCHEMA


def estimated_prompt_tokens(messages: list[dict], template_bytes: int, bytes_per_token: float) -> int:
    # Ollama exposes actual prompt_eval_count only after generation. This
    # deliberately overestimates Korean/JSON prompt tokens before the request.
    byte_count = len(canonical({"messages": messages, "format": EXTRACTION_SCHEMA}).encode("utf-8")) + template_bytes
    return math.ceil(byte_count / bytes_per_token)


def make_batches(reviews: list[dict], scope: str, config: dict, system_prompt: str) -> list[dict]:
    budget = config["token_budget"]
    batches = []
    current = []
    for review in reviews:
        candidate = current + [review]
        batch = {
            "batch_id": f"{scope}_b{len(batches) + 1:03d}",
            "product_id": config["product"]["proxy_id"],
            "product_name": config["product"]["canonical_name"],
            "reviews": candidate,
        }
        estimate = estimated_prompt_tokens(extraction_messages(batch, system_prompt), int(budget["ollama_template_bytes"]), float(budget["utf8_bytes_per_estimated_token"]))
        if estimate > int(budget["max_estimated_prompt_tokens"]) and current:
            final = {**batch, "batch_id": f"{scope}_b{len(batches) + 1:03d}", "reviews": current}
            final["estimated_prompt_tokens"] = estimated_prompt_tokens(extraction_messages(final, system_prompt), int(budget["ollama_template_bytes"]), float(budget["utf8_bytes_per_estimated_token"]))
            batches.append(final)
            current = [review]
        else:
            current = candidate
    if current:
        final = {"batch_id": f"{scope}_b{len(batches) + 1:03d}", "product_id": config["product"]["proxy_id"], "product_name": config["product"]["canonical_name"], "reviews": current}
        final["estimated_prompt_tokens"] = estimated_prompt_tokens(extraction_messages(final, system_prompt), int(budget["ollama_template_bytes"]), float(budget["utf8_bytes_per_estimated_token"]))
        batches.append(final)
    seen = [row["review_id"] for batch in batches for row in batch["reviews"]]
    expected = [row["review_id"] for row in reviews]
    if seen != expected or len(seen) != len(set(seen)):
        raise ValueError("batch review IDs are missing, reordered, or duplicated")
    if any(batch["estimated_prompt_tokens"] > int(budget["max_estimated_prompt_tokens"]) for batch in batches):
        raise ValueError("single review exceeds estimated prompt budget")
    return batches


def recovery_batch(missing: list[str], reviews_by_id: dict[str, dict], original_scope: str, config: dict, system_prompt: str) -> list[dict]:
    rows = [reviews_by_id[review_id] for review_id in missing]
    return make_batches(rows, original_scope + "_recovery", config, system_prompt)
