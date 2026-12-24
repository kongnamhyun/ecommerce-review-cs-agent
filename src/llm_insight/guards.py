"""Fail-fast protection against held-out Test access or split leakage."""
from __future__ import annotations

from pathlib import Path

ALLOWED_RELATIVE_PATHS = {
    "Women's clothing data/Training/02.라벨링데이터/TL_쇼핑몰_01.패션_1-1.여성의류.zip",
    "data/model/aspect_sentiment_train.csv",
    "data/model/aspect_sentiment_dev.csv",
}
FORBIDDEN_PARTS = {"test", "testing", "validation", "검증", "평가용"}


def assert_allowed_input(root: Path, path: Path) -> Path:
    resolved_root = root.resolve()
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise ValueError("input path outside repository") from exc
    lowered = {part.lower() for part in Path(relative).parts}
    if lowered & FORBIDDEN_PARTS or "review_dataset.csv" in relative.lower():
        raise ValueError(f"forbidden Test-capable input path: {relative}")
    if relative not in ALLOWED_RELATIVE_PATHS:
        raise ValueError(f"input path is not allow-listed: {relative}")
    return resolved


def assert_split(frame, expected: str) -> None:
    if expected not in {"train", "dev"}:
        raise ValueError("only train/dev splits are permitted")
    if "model_split" not in frame.columns or set(frame["model_split"]) != {expected}:
        raise ValueError(f"unexpected model_split for {expected}")


def assert_disjoint(train_ids: set[str], dev_ids: set[str]) -> None:
    overlap = train_ids & dev_ids
    if overlap:
        raise ValueError(f"Train/Dev review_id overlap: {sorted(overlap)[:10]}")


def assert_safe_config(config: dict) -> None:
    if config.get("scope", {}).get("access_test") is not False:
        raise ValueError("scope.access_test must be false")
    if config.get("scope", {}).get("run_other_dev_products") is not False:
        raise ValueError("other Dev products are not approved")
    if config.get("scope", {}).get("run_larger_models") is not False:
        raise ValueError("larger models are not approved")
    for value in config.get("input", {}).values():
        if isinstance(value, str):
            parts = {part.lower() for part in Path(value).parts}
            if parts & FORBIDDEN_PARTS or "review_dataset.csv" in value.lower():
                raise ValueError(f"forbidden configured path: {value}")
