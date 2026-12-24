"""Shared data, model, decoding, and metric utilities for aspect extraction."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
PUBLIC = ROOT / "reports/aspect_extraction"
PRIVATE = ROOT / "models/aspect_extraction"
DERIVED = ROOT / "data/derived/aspect_extraction"
BASE_SNAPSHOT = ROOT / "models/transformer/hf_cache/hub/models--monologg--koelectra-base-v3-discriminator/snapshots/68b30cd259f34a4b5aa8786392612ba2a2617fcc"
MODEL_ID = "monologg/koelectra-base-v3-discriminator"
MODEL_REVISION = "68b30cd259f34a4b5aa8786392612ba2a2617fcc"
ASPECTS = ["가격", "기능", "길이", "냄새", "두께", "디자인", "마감", "무게", "사이즈", "색상", "소재", "신축성", "제품구성", "착용감", "촉감", "품질", "핏", "활용성"]
A2I = {name: index for index, name in enumerate(ASPECTS)}
SENTIMENTS = ["negative", "neutral", "positive"]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def filtered_review_texts(path, allowed_ids):
    """Read only allowed CSV records; excluded Test text is never decoded."""
    allowed = {str(value).encode() for value in allowed_ids}
    result = {}
    with Path(path).open("rb") as stream:
        header = next(csv.reader([stream.readline().decode("utf-8-sig")]))
        assert header[0] == "review_id"
        buffer = bytearray()
        quote_parity = 0
        for line in stream:
            buffer.extend(line)
            quote_parity ^= line.count(b'"') % 2
            if quote_parity:
                continue
            raw = bytes(buffer)
            buffer.clear()
            if raw.split(b",", 1)[0].strip(b'"') not in allowed:
                continue
            row = dict(zip(header, next(csv.reader(io.StringIO(raw.decode("utf-8"))))))
            result[row["review_id"]] = row["review_text"]
        if buffer:
            raise ValueError("Incomplete CSV record")
    if set(result) != {str(value) for value in allowed_ids}:
        raise ValueError("Review text ID mismatch")
    return result


def literal_positions(text, phrase):
    if not phrase:
        return []
    positions = []
    cursor = 0
    while True:
        start = text.find(phrase, cursor)
        if start < 0:
            return positions
        positions.append((start, start + len(phrase)))
        cursor = start + 1


def normalize_with_map(text):
    """Collapse whitespace and retain normalized-character -> raw [start,end) map."""
    chars = []
    mapping = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            end = index + 1
            while end < len(text) and text[end].isspace():
                end += 1
            if chars and end < len(text):
                chars.append(" ")
                mapping.append((index, end))
            index = end
        else:
            chars.append(text[index])
            mapping.append((index, index + 1))
            index += 1
    return "".join(chars), mapping


def match_annotation(text, phrase):
    exact = literal_positions(text, phrase)
    if len(exact) == 1:
        start, end = exact[0]
        return {"status": "exact_unique", "candidates": [[start, end]], "start": start, "end": end, "evidence": text[start:end]}
    if len(exact) > 1:
        return {"status": "multiple", "candidates": [list(x) for x in exact], "start": None, "end": None, "evidence": None}
    normalized_text, raw_map = normalize_with_map(text)
    normalized_phrase, _ = normalize_with_map(phrase)
    if not normalized_phrase:
        return {"status": "unmatched", "candidates": [], "start": None, "end": None, "evidence": None}
    normalized_hits = literal_positions(normalized_text, normalized_phrase)
    raw_hits = []
    for start, end in normalized_hits:
        if start >= len(raw_map) or end <= start or end > len(raw_map):
            continue
        raw_start, raw_end = raw_map[start][0], raw_map[end - 1][1]
        evidence = text[raw_start:raw_end]
        roundtrip, _ = normalize_with_map(evidence)
        if roundtrip == normalized_phrase:
            raw_hits.append((raw_start, raw_end))
    raw_hits = sorted(set(raw_hits))
    if len(raw_hits) == 1:
        start, end = raw_hits[0]
        return {"status": "normalized_unique", "candidates": [[start, end]], "start": start, "end": end, "evidence": text[start:end]}
    return {"status": "multiple" if raw_hits else "unmatched", "candidates": [list(x) for x in raw_hits], "start": None, "end": None, "evidence": None}


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(BASE_SNAPSHOT, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("Fast tokenizer with offset mappings is required")
    return tokenizer


def tokenize_windows(tokenizer, text, max_length, stride):
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
    )
    windows = []
    for index, input_ids in enumerate(encoded["input_ids"]):
        windows.append({
            "input_ids": input_ids,
            "attention_mask": encoded["attention_mask"][index],
            "token_type_ids": encoded.get("token_type_ids", [[0] * len(input_ids) for _ in encoded["input_ids"]])[index],
            "offset_mapping": [tuple(x) for x in encoded["offset_mapping"][index]],
        })
    return windows


def token_span_for_annotation(windows, start, end, max_span_tokens=None):
    candidates = []
    for window_index, window in enumerate(windows):
        offsets = window["offset_mapping"]
        starts = [i for i, (a, b) in enumerate(offsets) if b > a and a == start]
        ends = [i for i, (a, b) in enumerate(offsets) if b > a and b == end]
        for token_start in starts:
            for token_end in ends:
                if token_start <= token_end:
                    length = token_end - token_start + 1
                    if max_span_tokens is None or length <= max_span_tokens:
                        candidates.append((window_index, token_start, token_end, length))
    return candidates


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


class SpanExtractor(nn.Module):
    """KoELECTRA encoder with an 18-label biaffine GlobalPointer-style head."""

    def __init__(self, backbone_path, num_aspects=18, head_size=64, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_path, local_files_only=True)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden, num_aspects * head_size * 2)
        self.num_aspects = num_aspects
        self.head_size = head_size

    @staticmethod
    def _rope(tensor):
        length = tensor.shape[1]
        dim = tensor.shape[-1]
        position = torch.arange(length, device=tensor.device, dtype=tensor.dtype)
        frequency = torch.pow(10000.0, -torch.arange(0, dim, 2, device=tensor.device, dtype=tensor.dtype) / dim)
        angle = torch.einsum("l,d->ld", position, frequency)
        sin = torch.repeat_interleave(angle.sin(), 2, dim=-1)[None, :, None, :]
        cos = torch.repeat_interleave(angle.cos(), 2, dim=-1)[None, :, None, :]
        rotated = torch.stack((-tensor[..., 1::2], tensor[..., ::2]), dim=-1).reshape_as(tensor)
        return tensor * cos + rotated * sin

    def forward(self, input_ids, attention_mask, token_type_ids=None, span_mask=None):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        hidden = self.dropout(outputs.last_hidden_state)
        batch, length, _ = hidden.shape
        projected = self.projection(hidden).view(batch, length, self.num_aspects, 2, self.head_size)
        query = self._rope(projected[..., 0, :])
        key = self._rope(projected[..., 1, :])
        logits = torch.einsum("blah,bmah->balm", query, key) / math.sqrt(self.head_size)
        if span_mask is not None:
            logits = logits.masked_fill(~span_mask[:, None, :, :], -1e4)
        return logits


def multilabel_categorical_crossentropy(labels, logits, span_mask):
    labels = labels.to(logits.dtype)
    flat_labels = labels.flatten(2)
    flat_logits = logits.flatten(2)
    flat_mask = span_mask[:, None].expand(-1, logits.shape[1], -1, -1).flatten(2)
    flat_logits = flat_logits.masked_fill(~flat_mask, -1e4)
    transformed = (1 - 2 * flat_labels) * flat_logits
    negative = transformed - flat_labels * 1e12
    positive = transformed - (1 - flat_labels) * 1e12
    zeros = torch.zeros_like(transformed[..., :1])
    negative_loss = torch.logsumexp(torch.cat([negative, zeros], dim=-1), dim=-1)
    positive_loss = torch.logsumexp(torch.cat([positive, zeros], dim=-1), dim=-1)
    return (negative_loss + positive_loss).mean()


def make_span_mask(offsets, attention_mask, max_span_tokens):
    length = len(offsets)
    valid = torch.tensor([bool(attention_mask[i]) and b > a for i, (a, b) in enumerate(offsets)], dtype=torch.bool)
    indices = torch.arange(length)
    mask = valid[:, None] & valid[None, :]
    mask &= indices[:, None] <= indices[None, :]
    mask &= (indices[None, :] - indices[:, None] + 1) <= max_span_tokens
    return mask


def span_iou(first, second):
    intersection = max(0, min(first[1], second[1]) - max(first[0], second[0]))
    union = max(first[1], second[1]) - min(first[0], second[0])
    return intersection / union if union else 0.0


def maximum_bipartite_matches(gold, predicted, compatible):
    """Deterministic maximum-cardinality one-to-one matching."""
    adjacency = []
    for prediction in predicted:
        matches = [index for index, target in enumerate(gold) if compatible(target, prediction)]
        adjacency.append(matches)
    assigned = {}

    def augment(prediction_index, seen):
        for gold_index in adjacency[prediction_index]:
            if gold_index in seen:
                continue
            seen.add(gold_index)
            if gold_index not in assigned or augment(assigned[gold_index], seen):
                assigned[gold_index] = prediction_index
                return True
        return False

    count = 0
    for prediction_index in range(len(predicted)):
        count += int(augment(prediction_index, set()))
    return count


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": int(tp), "fp": int(fp), "fn": int(fn), "support": int(tp + fn)}


def extraction_metrics(gold_by_review, predictions_by_review):
    exact_counts = [0, 0, 0]
    relaxed_counts = [0, 0, 0]
    span_counts = [0, 0, 0]
    per_aspect = {aspect: [0, 0, 0] for aspect in ASPECTS}
    aspect_presence = [0, 0, 0]
    for review_id, gold_items in gold_by_review.items():
        predicted_items = predictions_by_review.get(review_id, [])
        exact = maximum_bipartite_matches(gold_items, predicted_items, lambda g, p: g["aspect"] == p["aspect"] and g["start"] == p["start"] and g["end"] == p["end"])
        relaxed = maximum_bipartite_matches(gold_items, predicted_items, lambda g, p: g["aspect"] == p["aspect"] and span_iou((g["start"], g["end"]), (p["start"], p["end"])) >= 0.5)
        span = maximum_bipartite_matches(gold_items, predicted_items, lambda g, p: g["start"] == p["start"] and g["end"] == p["end"])
        for counts, matched in ((exact_counts, exact), (relaxed_counts, relaxed), (span_counts, span)):
            counts[0] += matched
            counts[1] += len(predicted_items) - matched
            counts[2] += len(gold_items) - matched
        for aspect in ASPECTS:
            gold_subset = [item for item in gold_items if item["aspect"] == aspect]
            predicted_subset = [item for item in predicted_items if item["aspect"] == aspect]
            matched = maximum_bipartite_matches(gold_subset, predicted_subset, lambda g, p: g["start"] == p["start"] and g["end"] == p["end"])
            per_aspect[aspect][0] += matched
            per_aspect[aspect][1] += len(predicted_subset) - matched
            per_aspect[aspect][2] += len(gold_subset) - matched
        gold_aspects = {item["aspect"] for item in gold_items}
        predicted_aspects = {item["aspect"] for item in predicted_items}
        aspect_presence[0] += len(gold_aspects & predicted_aspects)
        aspect_presence[1] += len(predicted_aspects - gold_aspects)
        aspect_presence[2] += len(gold_aspects - predicted_aspects)
    aspect_results = {aspect: prf(*per_aspect[aspect]) for aspect in ASPECTS}
    return {
        "exact_micro": prf(*exact_counts),
        "relaxed_iou_0_5_micro": prf(*relaxed_counts),
        "span_only_exact_micro": prf(*span_counts),
        "aspect_presence_micro": prf(*aspect_presence),
        "exact_macro_f1_fixed_18": float(np.mean([aspect_results[aspect]["f1"] for aspect in ASPECTS])),
        "per_aspect": aspect_results,
    }


def pipeline_metrics(gold_by_review, predictions_by_review):
    counts = [0, 0, 0]
    conflicts = 0
    for review_id, gold_items in gold_by_review.items():
        predicted_items = predictions_by_review.get(review_id, [])
        keys = defaultdict(set)
        for item in gold_items:
            keys[(item["aspect"], item["start"], item["end"])].add(item["sentiment"])
        conflicts += sum(len(values) > 1 for values in keys.values())
        matched = maximum_bipartite_matches(
            gold_items,
            predicted_items,
            lambda g, p: g["aspect"] == p["aspect"] and g["start"] == p["start"] and g["end"] == p["end"] and g["sentiment"] == p["sentiment"],
        )
        counts[0] += matched
        counts[1] += len(predicted_items) - matched
        counts[2] += len(gold_items) - matched
    return {"exact_micro": prf(*counts), "conflicting_gold_span_aspect_groups": conflicts}
