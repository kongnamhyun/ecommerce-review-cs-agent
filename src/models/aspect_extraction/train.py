"""Train and evaluate the fixed KoELECTRA biaffine span extraction baseline."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from .common import (
    A2I, ASPECTS, BASE_SNAPSHOT, DERIVED, PRIVATE, PUBLIC, ROOT, SpanExtractor,
    extraction_metrics, load_tokenizer, make_span_mask,
    multilabel_categorical_crossentropy, read_jsonl, set_seed,
    token_span_for_annotation, tokenize_windows, write_json,
)


def gpu_snapshot():
    raw = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU by physical UUID")
    selected = [line for line in raw.splitlines() if visible in line]
    if len(selected) != 1:
        raise RuntimeError("Visible GPU UUID not found in nvidia-smi")
    return {
        "physical_gpu_uuid": visible,
        "selected_nvidia_smi": selected[0],
        "all_gpus_nvidia_smi": raw,
        "torch_device_name": torch.cuda.get_device_name(0),
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }


class WindowDataset(Dataset):
    def __init__(self, reviews, tokenizer, config, with_labels=True):
        self.records = []
        window_config = config["window"]
        for review in reviews:
            windows = tokenize_windows(tokenizer, review["review_text"], window_config["max_length"], window_config["stride"])
            targets = defaultdict(list)
            if with_labels:
                for annotation in review["annotations"]:
                    candidates = token_span_for_annotation(windows, annotation["start"], annotation["end"], window_config["max_span_tokens"])
                    if not candidates and review.get("split") != "dev":
                        raise ValueError(f"Stored usable annotation became unrepresentable: {annotation['annotation_id']}")
                    for window_index, token_start, token_end, _ in candidates:
                        targets[window_index].append((A2I[annotation["aspect"]], token_start, token_end))
            for window_index, window in enumerate(windows):
                self.records.append({
                    **window,
                    "review_id": review["review_id"],
                    "review_text": review["review_text"],
                    "window_index": window_index,
                    "targets": targets[window_index],
                })

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[index]


class Collator:
    def __init__(self, tokenizer, max_span_tokens, with_labels=True):
        self.tokenizer = tokenizer
        self.max_span_tokens = max_span_tokens
        self.with_labels = with_labels

    def __call__(self, rows):
        features = [{key: row[key] for key in ("input_ids", "attention_mask", "token_type_ids")} for row in rows]
        encoded = self.tokenizer.pad(features, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        length = encoded["input_ids"].shape[1]
        offsets = []
        masks = []
        for row in rows:
            padded_offsets = list(row["offset_mapping"]) + [(0, 0)] * (length - len(row["offset_mapping"]))
            padded_attention = list(row["attention_mask"]) + [0] * (length - len(row["attention_mask"]))
            offsets.append(padded_offsets)
            masks.append(make_span_mask(padded_offsets, padded_attention, self.max_span_tokens))
        batch = {
            **encoded,
            "span_mask": torch.stack(masks),
            "offsets": offsets,
            "review_ids": [row["review_id"] for row in rows],
            "review_texts": [row["review_text"] for row in rows],
            "window_indices": [row["window_index"] for row in rows],
        }
        if self.with_labels:
            labels = torch.zeros((len(rows), len(ASPECTS), length, length), dtype=torch.bool)
            for batch_index, row in enumerate(rows):
                for aspect_index, token_start, token_end in row["targets"]:
                    labels[batch_index, aspect_index, token_start, token_end] = True
            batch["labels"] = labels
        return batch


def gold_by_review(reviews):
    return {
        review["review_id"]: [
            {key: annotation[key] for key in ("aspect", "start", "end", "sentiment")}
            for annotation in review["annotations"]
        ]
        for review in reviews
    }


def decode_batch(logits, batch, threshold_logit=0.0):
    decoded = []
    for batch_index in range(logits.shape[0]):
        indices = torch.nonzero((logits[batch_index] >= threshold_logit) & batch["span_mask"][batch_index, None].to(logits.device), as_tuple=False)
        text = batch["review_texts"][batch_index]
        offsets = batch["offsets"][batch_index]
        for aspect_index, token_start, token_end in indices.tolist():
            start = offsets[token_start][0]
            end = offsets[token_end][1]
            if end <= start:
                continue
            evidence = text[start:end]
            if text[start:end] != evidence:
                raise AssertionError("Coordinate roundtrip failed")
            decoded.append({
                "review_id": batch["review_ids"][batch_index],
                "aspect": ASPECTS[aspect_index],
                "evidence": evidence,
                "start": start,
                "end": end,
                "score": float(torch.sigmoid(logits[batch_index, aspect_index, token_start, token_end]).item()),
            })
    return decoded


def merge_predictions(rows):
    merged = {}
    for row in rows:
        key = (row["review_id"], row["aspect"], row["start"], row["end"])
        if key not in merged or row["score"] > merged[key]["score"]:
            merged[key] = row
    result = defaultdict(list)
    for row in merged.values():
        result[row["review_id"]].append({key: row[key] for key in ("aspect", "evidence", "start", "end", "score")})
    for review_id in result:
        result[review_id].sort(key=lambda item: (item["start"], item["end"], item["aspect"]))
    return dict(result)


@torch.inference_mode()
def evaluate(model, loader, reviews, dtype, threshold_logit=0.0):
    model.eval()
    loss_sum = 0.0
    batches = 0
    predictions = []
    for batch in loader:
        inputs = {key: batch[key].cuda(non_blocking=True) for key in ("input_ids", "attention_mask", "token_type_ids", "span_mask")}
        with torch.autocast("cuda", dtype=dtype):
            logits = model(**inputs)
            loss = multilabel_categorical_crossentropy(batch["labels"].cuda(non_blocking=True), logits, inputs["span_mask"])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite Dev loss")
        loss_sum += float(loss)
        batches += 1
        predictions.extend(decode_batch(logits.float().cpu(), batch, threshold_logit))
    merged = merge_predictions(predictions)
    metrics = extraction_metrics(gold_by_review(reviews), merged)
    return loss_sum / batches, metrics, merged


def optimizer_groups(model, weight_decay):
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if "bias" in name or "LayerNorm.weight" in name else decay).append(parameter)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def rng_state():
    return {
        "python": __import__("random").getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    __import__("random").setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def model_state_cpu(model):
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


def train():
    if (PUBLIC / "final_metrics.json").exists():
        raise FileExistsError("Completed extraction experiment already exists")
    config = json.loads((PUBLIC / "experiment_config.json").read_text())
    train_reviews = read_jsonl(DERIVED / "train.jsonl")
    dev_reviews = read_jsonl(DERIVED / "dev.jsonl")
    tokenizer = load_tokenizer()
    train_data = WindowDataset(train_reviews, tokenizer, config, with_labels=True)
    dev_data = WindowDataset(dev_reviews, tokenizer, config, with_labels=True)
    settings = config["training"]
    set_seed(config["seed"])
    gpu = gpu_snapshot()
    if settings["mixed_precision"] == "bf16" and not gpu["bf16_supported"]:
        raise RuntimeError("Fixed BF16 setting is unavailable")
    dtype = torch.bfloat16
    generator = torch.Generator().manual_seed(config["seed"])
    collator = Collator(tokenizer, config["window"]["max_span_tokens"], with_labels=True)
    train_loader = DataLoader(train_data, batch_size=settings["micro_batch_size"], shuffle=True, generator=generator, collate_fn=collator, num_workers=0, pin_memory=True)
    dev_loader = DataLoader(dev_data, batch_size=1, shuffle=False, collate_fn=collator, num_workers=0, pin_memory=True)
    model = SpanExtractor(BASE_SNAPSHOT, len(ASPECTS), config["architecture"]["head_size"], config["architecture"]["dropout"]).cuda()
    optimizer = torch.optim.AdamW(optimizer_groups(model, settings["weight_decay"]), lr=settings["learning_rate"])
    updates_per_epoch = math.ceil(len(train_loader) / settings["gradient_accumulation"])
    total_updates = updates_per_epoch * settings["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(total_updates * settings["warmup_ratio"]), total_updates)
    start_epoch = 1
    resume_step = 0
    resume_loss = 0.0
    elapsed_before = 0.0
    history = []
    best = {"f1": -1.0, "loss": float("inf"), "epoch": None}
    global_step = 0
    last_path = PRIVATE / "last.pt"
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        if checkpoint["config_fingerprint"] != config["fingerprint"]:
            raise RuntimeError("Resume config mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        history = checkpoint["history"]
        best = checkpoint["best"]
        global_step = checkpoint["global_step"]
        start_epoch = checkpoint["epoch"] + 1
        resume_step = checkpoint.get("resume_step", 0)
        resume_loss = checkpoint.get("loss_sum", 0.0)
        elapsed_before = checkpoint.get("elapsed_seconds", 0.0)
        generator.set_state(checkpoint["loader_generator_state"])
        restore_rng(checkpoint["rng"])
        print(json.dumps({"resumed_after_epoch": checkpoint["epoch"], "global_step": global_step}), flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    print(json.dumps({"start": True, "gpu": gpu, "train_reviews": len(train_reviews), "train_windows": len(train_data), "dev_reviews": len(dev_reviews), "dev_windows": len(dev_data)}), flush=True)
    for epoch in range(start_epoch, settings["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = resume_loss
        epoch_generator_state = generator.get_state()
        epoch_started = time.monotonic()
        for step, batch in enumerate(train_loader, 1):
            if step <= resume_step:
                continue
            inputs = {key: batch[key].cuda(non_blocking=True) for key in ("input_ids", "attention_mask", "token_type_ids", "span_mask")}
            labels = batch["labels"].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=dtype):
                logits = model(**inputs)
                loss = multilabel_categorical_crossentropy(labels, logits, inputs["span_mask"])
                group_start = ((step - 1) // settings["gradient_accumulation"]) * settings["gradient_accumulation"]
                group_size = min(settings["effective_batch_size"], len(train_data) - group_start * settings["micro_batch_size"])
                scaled_loss = loss * len(batch["review_ids"]) / group_size
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite train loss")
            scaled_loss.backward()
            loss_sum += float(loss.detach())
            if step % settings["gradient_accumulation"] == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 100 == 0:
                    atomic_torch_save({
                        "model": model_state_cpu(model), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "epoch": epoch - 1, "resume_step": step, "loss_sum": loss_sum,
                        "global_step": global_step, "history": history, "best": best,
                        "rng": rng_state(), "loader_generator_state": epoch_generator_state,
                        "config_fingerprint": config["fingerprint"],
                        "elapsed_seconds": elapsed_before + time.monotonic() - started,
                    }, last_path)
                    write_json(PUBLIC / "run_status.json", {
                        "phase": "training", "pid": os.getpid(), "epoch": epoch, "step": step,
                        "global_step": global_step, "config_fingerprint": config["fingerprint"],
                        "checkpoint": str(last_path.relative_to(ROOT)),
                        "resume_command": "OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=" + gpu["physical_gpu_uuid"] + " .venv/bin/python -B -m src.models.aspect_extraction.train train",
                    })
            if step % 500 == 0:
                print(json.dumps({"epoch": epoch, "step": step, "steps": len(train_loader), "train_loss": loss_sum / step}), flush=True)
        dev_loss, metrics, _ = evaluate(model, dev_loader, dev_reviews, dtype, config["decoding"]["threshold_logit"])
        result = {
            "epoch": epoch,
            "train_loss": loss_sum / len(train_loader),
            "dev_loss": dev_loss,
            "metrics": metrics,
            "seconds": time.monotonic() - epoch_started,
        }
        history.append(result)
        f1 = metrics["exact_micro"]["f1"]
        improved = f1 > best["f1"] + 1e-12 or (abs(f1 - best["f1"]) <= 1e-12 and dev_loss < best["loss"] - 1e-12)
        if improved:
            best = {"f1": f1, "loss": dev_loss, "epoch": epoch}
            atomic_torch_save({"model": model_state_cpu(model), "config_fingerprint": config["fingerprint"], "epoch": epoch}, PRIVATE / "best.pt")
        write_json(PUBLIC / "progress.json", {"history": history, "best": best, "config_fingerprint": config["fingerprint"]})
        atomic_torch_save({
            "model": model_state_cpu(model), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "global_step": global_step, "history": history, "best": best,
            "rng": rng_state(), "loader_generator_state": generator.get_state(), "config_fingerprint": config["fingerprint"],
            "elapsed_seconds": elapsed_before + time.monotonic() - started,
        }, last_path)
        resume_step = 0
        resume_loss = 0.0
        print(json.dumps({"epoch_complete": epoch, "train_loss": result["train_loss"], "dev_loss": dev_loss, "exact_f1": f1, "relaxed_f1": metrics["relaxed_iou_0_5_micro"]["f1"], "best": best}), flush=True)
    total_seconds = elapsed_before + time.monotonic() - started
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    checkpoint = torch.load(PRIVATE / "best.pt", map_location="cpu", weights_only=False)
    model = SpanExtractor(BASE_SNAPSHOT, len(ASPECTS), config["architecture"]["head_size"], config["architecture"]["dropout"]).cuda()
    model.load_state_dict(checkpoint["model"])
    reload_loss, reload_metrics, _ = evaluate(model, dev_loader, dev_reviews, dtype, config["decoding"]["threshold_logit"])
    selected = next(item for item in history if item["epoch"] == best["epoch"])
    if reload_metrics != selected["metrics"] or abs(reload_loss - selected["dev_loss"]) > 1e-8:
        raise RuntimeError("Best checkpoint reload mismatch")
    final = {
        "best_epoch": best["epoch"], "metrics": reload_metrics, "dev_loss": reload_loss, "history": history,
        "training_seconds_this_run": total_seconds, "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
        "gpu_start": gpu, "train_reviews": len(train_reviews), "train_windows": len(train_data),
        "dev_reviews": len(dev_reviews), "dev_windows": len(dev_data), "checkpoint": str((PRIVATE / "best.pt").relative_to(ROOT)),
        "checkpoint_sha256": hashlib.sha256((PRIVATE / "best.pt").read_bytes()).hexdigest(),
        "reload_identical": True, "config_fingerprint": config["fingerprint"], "test_evaluated": False,
    }
    write_json(PUBLIC / "final_metrics.json", final)
    print(json.dumps({"complete": True, "best_epoch": best["epoch"], "metrics": reload_metrics, "seconds": total_seconds, "peak_gib": peak_allocated / 1024**3}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["train"])
    args = parser.parse_args()
    if args.command == "train":
        train()


if __name__ == "__main__":
    main()
