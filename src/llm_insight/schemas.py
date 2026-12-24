"""JSON schemas and strict parsing for per-review extraction output."""
from __future__ import annotations

import json
from jsonschema import Draft202012Validator

ASPECTS = ["가격", "기능", "길이", "냄새", "두께", "디자인", "마감", "무게", "사이즈", "색상", "소재", "신축성", "제품구성", "착용감", "촉감", "품질", "핏", "활용성"]
SENTIMENTS = ["negative", "neutral", "positive"]
SCHEMA_VERSION = "1.0"

FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        "aspect": {"type": "string", "enum": ASPECTS},
        "sentiment": {"type": "string", "enum": SENTIMENTS},
        "quote": {"type": "string", "minLength": 1},
        "detail": {"type": "string", "minLength": 1, "maxLength": 80},
    },
    "required": ["aspect", "sentiment", "quote", "detail"],
    "additionalProperties": False,
}

EXTRACTION_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "batch_id": {"type": "string", "minLength": 1},
        "product_id": {"type": "string", "minLength": 1},
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "review_id": {"type": "string", "minLength": 1},
                    "findings": {"type": "array", "items": FINDING_SCHEMA},
                },
                "required": ["review_id", "findings"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["schema_version", "batch_id", "product_id", "reviews"],
    "additionalProperties": False,
}

SELLER_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "properties": {
        "product_id": {"type": "string"},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "issue_id": {"type": "string"},
                    "observation": {"type": "string", "minLength": 1},
                    "suggestion": {"type": "string", "minLength": 1},
                    "source_finding_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                },
                "required": ["issue_id", "observation", "suggestion", "source_finding_ids"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["product_id", "issues"],
    "additionalProperties": False,
}


def strict_json_loads(content: str) -> object:
    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(content, object_pairs_hook=reject_duplicate_keys)


def validate_extraction(value: object, batch_id: str, product_id: str) -> dict:
    Draft202012Validator(EXTRACTION_SCHEMA).validate(value)
    if value["batch_id"] != batch_id:
        raise ValueError("batch_id mismatch")
    if value["product_id"] != product_id:
        raise ValueError("product_id mismatch")
    return value


def validate_seller(value: object, product_id: str) -> dict:
    Draft202012Validator(SELLER_SCHEMA).validate(value)
    if value["product_id"] != product_id:
        raise ValueError("seller product_id mismatch")
    return value
