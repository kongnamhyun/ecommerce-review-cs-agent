"""Load approved Train/Dev IDs and recover raw reviews from Training ZIP."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import yaml

from .guards import assert_allowed_input, assert_disjoint, assert_safe_config, assert_split

ROOT = Path(__file__).resolve().parents[2]


def canonical_name(value) -> str | None:
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def proxy_id(name: str) -> str:
    return "aihub_name_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]


def load_config(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert_safe_config(value)
    if value["model"] != "qwen2.5:7b":
        raise ValueError("only qwen2.5:7b is approved")
    return value


def load_dataset(config: dict) -> dict:
    paths = {key: assert_allowed_input(ROOT, ROOT / config["input"][key]) for key in ("training_label_zip", "aspect_train", "aspect_dev")}
    frames = {}
    ids = {}
    for split in ("train", "dev"):
        # Before Dev inference only review IDs and split markers are loaded.
        frame = pd.read_csv(paths[f"aspect_{split}"], usecols=["review_id", "model_split"], dtype=str, keep_default_na=False)
        assert_split(frame, split)
        frames[split] = frame
        ids[split] = set(frame["review_id"])
    assert_disjoint(ids["train"], ids["dev"])
    allowed = ids["train"] | ids["dev"]
    by_id: dict[str, list[dict]] = defaultdict(list)
    with ZipFile(paths["training_label_zip"]) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".json"):
                continue
            for record in json.loads(archive.read(name).decode("utf-8-sig")):
                review_id = str(record["Index"]).strip()
                if review_id in allowed:
                    by_id[review_id].append(record)
    if set(by_id) != allowed:
        raise ValueError("Training ZIP and Train/Dev allowlists differ")
    records = {}
    for review_id, candidates in by_id.items():
        if len(candidates) != 1:
            raise ValueError(f"review_id does not map to one RawText: {review_id}")
        record = candidates[0]
        if not str(record.get("RawText", "")):
            raise ValueError(f"empty RawText: {review_id}")
        records[review_id] = record
    return {"paths": paths, "frames": frames, "ids": ids, "records": records}


def load_gold_frame(config: dict, split: str) -> pd.DataFrame:
    if split not in {"train", "dev"}:
        raise ValueError("only Train/Dev gold is permitted")
    path = assert_allowed_input(ROOT, ROOT / config["input"][f"aspect_{split}"])
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    expected = {"review_id", "aspect", "aspect_text", "aspect_sentiment", "split", "model_split"}
    if set(frame.columns) != expected:
        raise ValueError(f"unexpected {split} gold columns")
    assert_split(frame, split)
    return frame


def select_reviews(config: dict, dataset: dict) -> dict:
    expected_name = config["product"]["canonical_name"]
    expected_proxy = config["product"]["proxy_id"]
    if proxy_id(expected_name) != expected_proxy:
        raise ValueError("configured product proxy does not match canonical name")
    selected = {}
    for split in ("train", "dev"):
        rows = []
        for review_id in dataset["ids"][split]:
            record = dataset["records"][review_id]
            if canonical_name(record.get("ProductName")) == expected_name:
                rows.append({"review_id": review_id, "product_id": expected_proxy, "product_name": expected_name, "text": str(record["RawText"])})
        rows.sort(key=lambda row: (not row["review_id"].isdigit(), int(row["review_id"]) if row["review_id"].isdigit() else row["review_id"]))
        selected[split] = rows
    selected["train_smoke"] = selected["train"][: int(config["product"]["train_smoke_count"])]
    if len(selected["train"]) != 200 or len(selected["train_smoke"]) != 5 or len(selected["dev"]) != 32:
        raise ValueError("selected product review counts changed")
    train_smoke_ids = {row["review_id"] for row in selected["train_smoke"]}
    dev_ids = {row["review_id"] for row in selected["dev"]}
    assert_disjoint(train_smoke_ids, dev_ids)
    if any(proxy_id(row["product_name"]) != expected_proxy for split in ("train_smoke", "dev") for row in selected[split]):
        raise ValueError("review linked to a different product")
    return selected
