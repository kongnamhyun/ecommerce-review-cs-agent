"""Resumable Dev prediction, extraction evaluation, and sentiment-pipeline CLI."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .common import (
    ASPECTS, BASE_SNAPSHOT, DERIVED, PRIVATE, PUBLIC, ROOT, SpanExtractor,
    extraction_metrics, pipeline_metrics, read_jsonl, sha256_file, write_json,
)
from .train import Collator, WindowDataset, decode_batch, gold_by_review, merge_predictions

SENTIMENT_CHECKPOINTS = {
    "unweighted": ROOT / "models/transformer/koelectra/aspect/batch_32/best",
    "mild": ROOT / "models/transformer_v2/koelectra/aspect/mild/batch_32/best",
}


def load_extractor():
    config = json.loads((PUBLIC / "experiment_config.json").read_text())
    checkpoint = torch.load(PRIVATE / "best.pt", map_location="cpu", weights_only=False)
    if checkpoint["config_fingerprint"] != config["fingerprint"]:
        raise RuntimeError("Extraction checkpoint config mismatch")
    model = SpanExtractor(BASE_SNAPSHOT, len(ASPECTS), config["architecture"]["head_size"], config["architecture"]["dropout"])
    model.load_state_dict(checkpoint["model"])
    return model.cuda().eval(), config


@torch.inference_mode()
def infer_reviews(model, config, reviews, batch_size=1):
    from .common import load_tokenizer
    tokenizer = load_tokenizer()
    dataset = WindowDataset(reviews, tokenizer, config, with_labels=False)
    collator = Collator(tokenizer, config["window"]["max_span_tokens"], with_labels=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator, num_workers=0, pin_memory=True)
    rows = []
    for batch in loader:
        inputs = {key: batch[key].cuda(non_blocking=True) for key in ("input_ids", "attention_mask", "token_type_ids", "span_mask")}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**inputs)
        rows.extend(decode_batch(logits.float().cpu(), batch, config["decoding"]["threshold_logit"]))
    return merge_predictions(rows)


def load_journal(path, expected_fingerprint, checkpoint_hash):
    rows = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            event = json.loads(line)
            if event["config_fingerprint"] != expected_fingerprint or event["checkpoint_sha256"] != checkpoint_hash:
                raise RuntimeError("Mixed prediction journal")
            if event["review_id"] in rows:
                raise RuntimeError(f"Duplicate prediction review at line {line_number}")
            rows[event["review_id"]] = event
    return rows


def append_event(path, event):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def subset_error_metrics(reviews, predictions):
    def overlap(review):
        spans = [(item["start"], item["end"]) for item in review["annotations"]]
        return any(max(a[0], b[0]) < min(a[1], b[1]) for i, a in enumerate(spans) for b in spans[i + 1:])

    def repeated(review):
        values = [item["aspect"] for item in review["annotations"]]
        return len(values) != len(set(values))

    lengths = np.asarray([len(review["review_text"]) for review in reviews])
    q1, q2, q3 = np.percentile(lengths, [25, 50, 75])
    groups = {
        "single_evidence": [review for review in reviews if len(review["annotations"]) == 1],
        "multiple_evidence": [review for review in reviews if len(review["annotations"]) > 1],
        "repeated_aspect": [review for review in reviews if repeated(review)],
        "overlapping_gold_spans": [review for review in reviews if overlap(review)],
        "length_q1": [review for review in reviews if len(review["review_text"]) <= q1],
        "length_q2": [review for review in reviews if q1 < len(review["review_text"]) <= q2],
        "length_q3": [review for review in reviews if q2 < len(review["review_text"]) <= q3],
        "length_q4": [review for review in reviews if len(review["review_text"]) > q3],
    }
    result = {"length_quartile_boundaries": [float(q1), float(q2), float(q3)], "groups": {}}
    gold = gold_by_review(reviews)
    for name, subset in groups.items():
        ids = {review["review_id"] for review in subset}
        measured = extraction_metrics({review_id: gold[review_id] for review_id in ids}, {review_id: predictions.get(review_id, []) for review_id in ids}) if ids else None
        result["groups"][name] = {"reviews": len(ids), "exact_micro": measured["exact_micro"] if measured else None}
    return result


def predict_dev():
    model, config = load_extractor()
    checkpoint_hash = sha256_file(PRIVATE / "best.pt")
    reviews = read_jsonl(DERIVED / "dev.jsonl")
    expected_ids = [review["review_id"] for review in reviews]
    journal_path = PRIVATE / "dev_predictions.jsonl"
    completed = load_journal(journal_path, config["fingerprint"], checkpoint_hash)
    started = time.monotonic()
    for index, review in enumerate(reviews, 1):
        if review["review_id"] in completed:
            continue
        prediction = infer_reviews(model, config, [{"review_id": review["review_id"], "review_text": review["review_text"], "annotations": []}], batch_size=1).get(review["review_id"], [])
        event = {"review_id": review["review_id"], "predictions": prediction, "config_fingerprint": config["fingerprint"], "checkpoint_sha256": checkpoint_hash}
        append_event(journal_path, event)
        completed[review["review_id"]] = event
        if index == 1 or index % 100 == 0 or index == len(reviews):
            print(json.dumps({"done": len(completed), "total": len(reviews), "elapsed": time.monotonic() - started}), flush=True)
    if set(completed) != set(expected_ids):
        raise RuntimeError("Prediction journal missing/extra IDs")
    predictions = {review_id: completed[review_id]["predictions"] for review_id in expected_ids}
    metrics = extraction_metrics(gold_by_review(reviews), predictions)
    error_analysis = subset_error_metrics(reviews, predictions)
    result = {
        "reviews": len(reviews), "predicted_spans": sum(map(len, predictions.values())), "metrics": metrics,
        "seconds_this_run": time.monotonic() - started, "journal": str(journal_path.relative_to(ROOT)),
        "journal_sha256": sha256_file(journal_path), "checkpoint_sha256": checkpoint_hash,
        "config_fingerprint": config["fingerprint"], "test_evaluated": False,
    }
    write_json(PUBLIC / "dev_extraction_metrics.json", result)
    write_json(PUBLIC / "error_analysis.json", error_analysis)
    print(json.dumps({"complete": True, **result}, ensure_ascii=False))


@torch.inference_mode()
def sentiment_predict(items, condition):
    if not items:
        return []
    checkpoint = SENTIMENT_CHECKPOINTS[condition]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).cuda().eval()
    assert set(model.config.id2label.values()) == {"negative", "neutral", "positive"}
    predictions = []
    for start in range(0, len(items), 32):
        batch = items[start:start + 32]
        encoded = tokenizer([item["aspect"] for item in batch], text_pair=[item["evidence"] for item in batch], truncation=True, max_length=128, padding=True, return_tensors="pt")
        encoded = {key: value.cuda(non_blocking=True) for key, value in encoded.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**encoded).logits
        ids = logits.argmax(-1).cpu().tolist()
        for item, label_id in zip(batch, ids):
            label = model.config.id2label[label_id]
            predictions.append({**item, "sentiment": label})
    return predictions


def pipeline_dev():
    config = json.loads((PUBLIC / "experiment_config.json").read_text())
    extraction = load_journal(PRIVATE / "dev_predictions.jsonl", config["fingerprint"], sha256_file(PRIVATE / "best.pt"))
    reviews = read_jsonl(DERIVED / "dev.jsonl")
    gold = gold_by_review(reviews)
    report = {"extraction_exact_micro": extraction_metrics(gold, {rid: event["predictions"] for rid, event in extraction.items()})["exact_micro"], "conditions": {}, "test_evaluated": False}
    for condition in ("unweighted", "mild"):
        flat = []
        owner = []
        for review in reviews:
            for item in extraction[review["review_id"]]["predictions"]:
                flat.append(item)
                owner.append(review["review_id"])
        private_path = PRIVATE / f"pipeline_predictions_{condition}.jsonl"
        weight_paths = sorted(SENTIMENT_CHECKPOINTS[condition].glob("*.safetensors")) + sorted(SENTIMENT_CHECKPOINTS[condition].glob("pytorch_model*.bin"))
        weights_hash = {p.name: sha256_file(p) for p in weight_paths}
        if not weights_hash:
            raise RuntimeError("No local classifier weights")
        if private_path.exists():
            saved = read_jsonl(private_path)
            assert [e["review_id"] for e in saved] == [r["review_id"] for r in reviews]
            assert all(e["config_fingerprint"] == config["fingerprint"] and e["classifier_hashes"] == weights_hash for e in saved)
            predicted = [item for event in saved for item in event["predictions"]]
            assert len(predicted) == len(flat)
            assert all({k:a[k] for k in ("aspect","start","end","evidence")} == {k:b[k] for k in ("aspect","start","end","evidence")} for a,b in zip(flat,predicted))
        else:
            predicted = sentiment_predict(flat, condition)
        by_review = defaultdict(list)
        for review_id, item in zip(owner, predicted):
            by_review[review_id].append(item)
        metrics = pipeline_metrics(gold, by_review)
        tok = AutoTokenizer.from_pretrained(SENTIMENT_CHECKPOINTS[condition], local_files_only=True, use_fast=True)
        lengths = [len(x) for x in tok([x["aspect"] for x in flat], text_pair=[x["evidence"] for x in flat], truncation=False)["input_ids"]] if flat else []
        report["conditions"][condition] = {
            "checkpoint": str(SENTIMENT_CHECKPOINTS[condition].relative_to(ROOT)),
            "checkpoint_config_sha256": sha256_file(SENTIMENT_CHECKPOINTS[condition] / "config.json"),
            "metrics": metrics,
            "classifier_weight_hashes": weights_hash,
            "predicted_inputs_truncated_at_128": sum(n > 128 for n in lengths),
            "classifier_input": "predicted aspect / predicted evidence tokenizer pair; no gold inputs",
        }
        private_path = PRIVATE / f"pipeline_predictions_{condition}.jsonl"
        events = [{"review_id": review["review_id"], "predictions": by_review.get(review["review_id"], []), "config_fingerprint": config["fingerprint"], "classifier_hashes": weights_hash} for review in reviews]
        from .common import write_jsonl
        if not private_path.exists():
            write_jsonl(private_path, events)
    write_json(PUBLIC / "pipeline_metrics.json", report)
    print(json.dumps(report, ensure_ascii=False))


def analyze_text(text, condition):
    model, config = load_extractor()
    review_id = "cli"
    extracted = infer_reviews(model, config, [{"review_id": review_id, "review_text": text, "annotations": []}]).get(review_id, [])
    if condition == "both":
        return {name: sentiment_predict(extracted, name) for name in ("unweighted", "mild")}
    return sentiment_predict(extracted, condition)


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("predict-dev")
    subparsers.add_parser("pipeline-dev")
    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--text", required=True)
    analyze.add_argument("--sentiment", choices=["unweighted", "mild", "both"], default="both")
    args = parser.parse_args()
    if args.command == "predict-dev":
        predict_dev()
    elif args.command == "pipeline-dev":
        pipeline_dev()
    else:
        print(json.dumps(analyze_text(args.text, args.sentiment), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
