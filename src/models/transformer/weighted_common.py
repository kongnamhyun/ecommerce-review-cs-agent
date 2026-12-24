"""Controlled KoELECTRA Aspect class-weight ablation (Train fit, Dev select, Test sealed)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(ROOT / "models/transformer/hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="encoder-v2-mpl-"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

from src.models.transformer.common import Encoded, encode, gpu, metrics, save

OLD_REPORT = ROOT / "reports/transformer/koelectra_aspect_metrics.json"
OLD_CHECKPOINT = ROOT / "models/transformer/koelectra/aspect/batch_32/best"
OUT = ROOT / "reports/transformer_v2"
FIG = ROOT / "reports/figures/transformer_v2"
MODEL_ROOT = ROOT / "models/transformer_v2/koelectra/aspect"
MULTISEED_OUT = OUT / "multiseed"
MULTISEED_FIG = FIG / "multiseed"
MULTISEED_MODEL_ROOT = MODEL_ROOT / "multiseed"
MODES = ("unweighted", "mild", "balanced")
MULTISEED_VALUES = (42, 123, 2026)
EXPECTED_BASELINE = {
    "accuracy": 0.9160902803057881,
    "macro_f1": 0.7297898173084141,
    "weighted_f1": 0.9101873404232732,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protected_manifest() -> dict[str, dict[str, int | str]]:
    """Fingerprint all data and pre-v2 experiment artifacts."""
    paths: list[Path] = []
    for folder in (
        "data/processed", "data/model", "models/baseline", "models/baseline_v2",
        "models/transformer", "reports/baseline", "reports/baseline_v2",
        "reports/transformer", "reports/figures/transformer",
    ):
        base = ROOT / folder
        if base.exists():
            paths.extend(path for path in base.rglob("*") if path.is_file())
    return {
        str(path.relative_to(ROOT)): {
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
            "sha256": sha256(path),
        }
        for path in sorted(set(paths))
    }


def multiseed_protected_manifest() -> dict[str, dict[str, int | str]]:
    """Also protect all established seed-42 v2 artifacts, excluding new multiseed outputs."""
    result = protected_manifest()
    for base in (OUT, FIG, MODEL_ROOT):
        if not base.exists():
            continue
        for path in base.rglob("*"):
            relative = path.relative_to(base)
            if path.is_file() and "multiseed" not in relative.parts:
                result[str(path.relative_to(ROOT))] = {
                    "size": path.stat().st_size,
                    "mtime_ns": path.stat().st_mtime_ns,
                    "sha256": sha256(path),
                }
    return dict(sorted(result.items()))


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    frames: dict[str, pd.DataFrame] = {}
    audit: dict = {"test_evaluated": False}
    required = {"review_id", "aspect", "aspect_text", "aspect_sentiment", "split", "model_split"}
    for split in ("train", "dev", "test"):
        path = ROOT / f"data/model/aspect_sentiment_{split}.csv"
        frame = pd.read_csv(path, dtype={"review_id": "string"})
        if set(frame.columns) != required:
            raise ValueError(f"Unexpected {split} schema: {list(frame.columns)}")
        if frame[["review_id", "aspect", "aspect_text", "aspect_sentiment"]].isna().any().any():
            raise ValueError(f"Missing required value in {split}")
        if set(frame["aspect_sentiment"]) != {"negative", "neutral", "positive"}:
            raise ValueError(f"Unexpected classes in {split}")
        if set(frame["model_split"]) != {split}:
            raise ValueError(f"model_split mismatch in {split}")
        frames[split] = frame
        audit[split] = {
            "path": str(path.relative_to(ROOT)),
            "rows": len(frame),
            "columns": list(frame.columns),
            "class_distribution": {k: int(v) for k, v in frame["aspect_sentiment"].value_counts().sort_index().items()},
            "target_missing": int(frame["aspect_sentiment"].isna().sum()),
            "sha256": sha256(path),
        }
    ids = {split: set(frame["review_id"]) for split, frame in frames.items()}
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlap = len(ids[left] & ids[right])
        audit[f"{left}_{right}_review_id_overlap"] = overlap
        if overlap:
            raise ValueError(f"review_id leakage: {left}/{right}={overlap}")
    # Test is deliberately not returned, so it cannot enter a Dataset/DataLoader/model call.
    return frames["train"], frames["dev"], audit


def read_contract() -> dict:
    old = json.loads(OLD_REPORT.read_text(encoding="utf-8"))
    config = json.loads((OLD_CHECKPOINT / "config.json").read_text(encoding="utf-8"))
    label2id = {str(k): int(v) for k, v in config["label2id"].items()}
    id2label = {int(k): str(v) for k, v in config["id2label"].items()}
    order = [name for name, _ in sorted(label2id.items(), key=lambda item: item[1])]
    if order != [id2label[i] for i in range(len(order))]:
        raise ValueError("Stored label2id/id2label disagree")
    if set(order) != {"negative", "neutral", "positive"} or len(order) != 3:
        raise ValueError(f"Unexpected stored label mapping: {label2id}")
    for key, expected in EXPECTED_BASELINE.items():
        if not math.isclose(old["metrics"][key], expected, rel_tol=0.0, abs_tol=5e-13):
            raise ValueError(f"Existing baseline {key} differs: {old['metrics'][key]} vs {expected}")
    if old["best_epoch"] != 3 or old["loss"] != "unweighted CrossEntropyLoss":
        raise ValueError("Existing baseline training contract differs")
    if old["checkpoint"] != str(OLD_CHECKPOINT.relative_to(ROOT)):
        raise ValueError("Existing baseline checkpoint path differs")
    return {"old": old, "label2id": label2id, "id2label": id2label, "label_order": order}


def class_weights(labels: pd.Series, mode: str, order: list[str]) -> dict[str, float]:
    if mode not in MODES:
        raise ValueError(f"Unknown loss mode: {mode}")
    counts = {label: int((labels == label).sum()) for label in order}
    if any(count <= 0 for count in counts.values()):
        raise ValueError(f"Non-positive class count: {counts}")
    balanced = {label: len(labels) / (len(order) * counts[label]) for label in order}
    if mode == "unweighted":
        result = {label: 1.0 for label in order}
    elif mode == "mild":
        result = {label: math.sqrt(balanced[label]) for label in order}
    else:
        result = balanced
    values = np.asarray([result[label] for label in order], dtype=np.float64)
    if len(values) != 3 or not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError(f"Invalid class weights: {result}")
    return result


def loss_tensor(weights: dict[str, float], order: list[str], device: torch.device) -> torch.Tensor:
    value = torch.tensor([weights[label] for label in order], dtype=torch.float32, device=device)
    if value.shape != (3,) or not torch.isfinite(value).all() or not (value > 0).all():
        raise ValueError("Invalid loss tensor")
    return value


def confusion_details(matrix: list[list[int]]) -> dict[str, int]:
    # Stored mapping is validated as negative, neutral, positive by ID.
    cm = np.asarray(matrix)
    return {
        "neutral_to_neutral": int(cm[1, 1]),
        "neutral_to_negative": int(cm[1, 0]),
        "neutral_to_positive": int(cm[1, 2]),
        "positive_to_neutral": int(cm[2, 1]),
        "negative_to_neutral": int(cm[0, 1]),
        "neutral_predicted": int(cm[:, 1].sum()),
    }


@torch.inference_mode()
def evaluate(model, loader, dtype, weights, order):
    model.eval()
    weighted_sum = torch.nn.CrossEntropyLoss(weight=weights, reduction="sum")
    unweighted_sum = torch.nn.CrossEntropyLoss(reduction="sum")
    weighted_numerator = 0.0
    weighted_denominator = 0.0
    unweighted_numerator = 0.0
    total = 0
    predictions: list[int] = []
    for batch in loader:
        labels = batch.pop("labels").cuda(non_blocking=True)
        inputs = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
        with torch.autocast("cuda", dtype=dtype):
            logits = model(**inputs).logits
        logits32 = logits.float()
        weighted_numerator += float(weighted_sum(logits32, labels))
        weighted_denominator += float(weights[labels].sum())
        unweighted_numerator += float(unweighted_sum(logits32, labels))
        total += len(labels)
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())
    pred = np.asarray([order[index] for index in predictions])
    return weighted_numerator / weighted_denominator, unweighted_numerator / total, pred


def preflight() -> dict:
    gpu_environment = gpu()
    train, dev, audit = load_data()
    contract = read_contract()
    order = contract["label_order"]
    old = contract["old"]
    weights = {mode: class_weights(train["aspect_sentiment"], mode, order) for mode in MODES}
    revision = old["revision"]
    model_id = old["model_id"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    probe = tokenizer(train["aspect"].iloc[:2].tolist(), text_pair=train["aspect_text"].iloc[:2].tolist(),
                      truncation=True, max_length=128)
    if not probe["input_ids"] or "review_text" in train.columns:
        raise ValueError("Aspect pair input contract failed")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, num_labels=3, id2label=contract["id2label"],
        label2id=contract["label2id"], local_files_only=True,
    )
    if model.config.label2id != contract["label2id"]:
        raise ValueError("Fresh model mapping mismatch")
    del model
    gc.collect()
    old_predictions = np.load(OLD_CHECKPOINT.parent / "dev_predictions.npy", allow_pickle=False)
    replay = metrics(dev["aspect_sentiment"], old_predictions)
    if replay != old["metrics"]:
        raise ValueError("Existing Dev predictions do not reproduce baseline metrics")
    result = {
        "python": {"executable": sys.executable, "version": sys.version},
        "torch": torch.__version__, "pytorch_cuda_runtime": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "gpu_environment": gpu_environment,
        "model_id": model_id, "revision": revision,
        "label2id": contract["label2id"], "id2label": {str(k): v for k, v in contract["id2label"].items()},
        "weight_tensor_order": order,
        "train_class_counts": audit["train"]["class_distribution"],
        "weights": weights, "data_audit": audit,
        "baseline_verified": True, "baseline_metrics": old["metrics"],
        "baseline_confusion": confusion_details(old["metrics"]["confusion_matrix"]),
        "baseline_cm_source": "embedded in reports/transformer/koelectra_aspect_metrics.json",
        "baseline_separate_cm_file_exists": (ROOT / "reports/transformer/koelectra_aspect_cm.json").exists(),
        "input": "tokenizer(text=gold aspect, text_pair=aspect_text); review_text excluded",
        "test_usage": "schema, rows, class distribution, target missing, review_id overlap only; no DataLoader/prediction/loss/metric",
        "tfidf_mild_formula": "sqrt(N/(3*n_c)), then rescaled so mean Train sample weight = 1",
        "transformer_mild_formula": "sqrt(N/(3*n_c)), without rescaling (requested controlled formula)",
        "formula_note": "A common scalar does not change ideal weighted CE gradients, but formulas and logged loss scales differ; exact requested formula is retained.",
        "existing_baseline_report": OLD_REPORT.exists(),
        "existing_baseline_checkpoint": OLD_CHECKPOINT.exists(),
        "new_result_paths_initially_absent": {
            mode: not (OUT / f"koelectra_aspect_{mode}_metrics.json").exists()
            for mode in ("mild", "balanced")
        },
        "new_paths_overlap_existing": MODEL_ROOT.is_relative_to(ROOT / "models/transformer"),
        "disk_free_bytes": shutil.disk_usage(ROOT).free,
        "protected_manifest_before_experiments": protected_manifest(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "preflight.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def make_loader(frame, tokenizer, label2id, batch_size, shuffle, seed=42):
    encoded = encode(tokenizer, frame, "aspect", truncation=True, max_length=128, padding=False)
    labels = frame["aspect_sentiment"].map(label2id)
    if labels.isna().any():
        raise ValueError("Unmapped target")
    dataset = Encoded(encoded, labels.to_numpy())
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        num_workers=0, pin_memory=True,
    )


def experiment_paths(mode: str, seed: int, batch_size: int) -> dict[str, Path]:
    if seed == 42:
        return {
            "metrics": OUT / f"koelectra_aspect_{mode}_metrics.json",
            "progress": OUT / f"koelectra_aspect_{mode}_progress.json",
            "oom": OUT / f"koelectra_aspect_{mode}_oom.json",
            "cm": OUT / f"koelectra_aspect_{mode}_cm.json",
            "local": MODEL_ROOT / mode / f"batch_{batch_size}",
            "figure": FIG / f"koelectra_aspect_{mode}_confusion_matrix.png",
        }
    return {
        "metrics": MULTISEED_OUT / f"{mode}_seed_{seed}_metrics.json",
        "progress": MULTISEED_OUT / f"{mode}_seed_{seed}_progress.json",
        "oom": MULTISEED_OUT / f"{mode}_seed_{seed}_oom.json",
        "cm": MULTISEED_OUT / f"{mode}_seed_{seed}_cm.json",
        "local": MULTISEED_MODEL_ROOT / mode / f"seed_{seed}" / f"batch_{batch_size}",
        "figure": MULTISEED_FIG / f"{mode}_seed_{seed}_confusion_matrix.png",
    }


def run_experiment(mode: str, batch_size: int, seed: int = 42) -> dict:
    if mode not in MODES:
        raise ValueError(mode)
    if seed <= 0:
        raise ValueError("seed must be a positive integer")
    paths = experiment_paths(mode, seed, batch_size)
    metrics_path = paths["metrics"]
    if metrics_path.exists():
        raise FileExistsError(f"Completed result exists: {metrics_path}")
    if shutil.disk_usage(ROOT).free < 4 * 1024**3:
        raise RuntimeError("Disk free < 4 GiB")
    g = gpu()
    torch.cuda.set_per_process_memory_fraction(0.5, 0)
    before = multiseed_protected_manifest() if seed != 42 else protected_manifest()
    train, dev, audit = load_data()
    contract = read_contract()
    old = contract["old"]
    order = contract["label_order"]
    weights_by_name = class_weights(train["aspect_sentiment"], mode, order)
    weights = loss_tensor(weights_by_name, order, torch.device("cuda"))
    weighted_loss = torch.nn.CrossEntropyLoss(weight=weights)
    weighted_sum = torch.nn.CrossEntropyLoss(weight=weights, reduction="sum")
    print(f"LOSS mode={mode} order={order} weights={weights_by_name}", flush=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    torch.backends.cudnn.benchmark = False
    tokenizer = AutoTokenizer.from_pretrained(old["model_id"], revision=old["revision"], local_files_only=True)
    train_loader = make_loader(train, tokenizer, contract["label2id"], batch_size, True, seed)
    dev_loader = make_loader(dev, tokenizer, contract["label2id"], batch_size, False, seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        old["model_id"], revision=old["revision"], num_labels=3,
        id2label=contract["id2label"], label2id=contract["label2id"], local_files_only=True,
    ).cuda()
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(term in n for term in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(term in n for term in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=2e-5)
    total_steps = len(train_loader) * 3
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(total_steps * 0.1), total_steps)
    dtype = torch.bfloat16 if g["bf16"] else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    local = paths["local"]
    local.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    history = []
    best_macro = -1.0
    gpu_monitor = []
    print(f"START koelectra aspect {mode} seed={seed} batch={batch_size} max_length=128 gpu={g}", flush=True)
    for epoch in range(1, 4):
        model.train()
        weighted_numerator = 0.0
        weighted_denominator = 0.0
        epoch_started = time.monotonic()
        for step, batch in enumerate(train_loader, 1):
            labels = batch.pop("labels").cuda(non_blocking=True)
            inputs = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                logits = model(**inputs).logits
            loss = weighted_loss(logits.float(), labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite weighted loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            with torch.no_grad():
                weighted_numerator += float(weighted_sum(logits.detach().float(), labels))
                weighted_denominator += float(weights[labels].sum())
            if step % 200 == 0:
                print(f"{mode} seed {seed} epoch {epoch} step {step}/{len(train_loader)} weighted_loss={weighted_numerator/weighted_denominator:.6f}", flush=True)

        dev_weighted, dev_unweighted, predictions = evaluate(model, dev_loader, dtype, weights, order)
        scored = metrics(dev["aspect_sentiment"], predictions)
        details = confusion_details(scored["confusion_matrix"])
        record = {
            "epoch": epoch,
            "train_weighted_loss": weighted_numerator / weighted_denominator,
            "dev_weighted_loss": dev_weighted,
            "dev_unweighted_loss": dev_unweighted,
            "metrics": scored,
            "neutral_confusion": details,
            "seconds": time.monotonic() - epoch_started,
        }
        history.append(record)
        gpu_monitor.append({"epoch": epoch, "snapshot": gpu()})
        if scored["macro_f1"] > best_macro:
            best_macro = scored["macro_f1"]
            best_epoch = epoch
            best_metrics = scored
            best_details = details
            best_predictions = predictions.copy()
            best_weighted_loss = dev_weighted
            best_unweighted_loss = dev_unweighted
            model.save_pretrained(local / "best", safe_serialization=True)
            tokenizer.save_pretrained(local / "best")
        save(paths["progress"], history)
        print(
            f"EPOCH mode={mode} seed={seed} epoch={epoch} train_weighted={record['train_weighted_loss']:.6f} "
            f"dev_weighted={dev_weighted:.6f} dev_unweighted={dev_unweighted:.6f} "
            f"macro_f1={scored['macro_f1']:.6f} neutral_P={scored['classes']['neutral']['precision']:.6f} "
            f"neutral_R={scored['classes']['neutral']['recall']:.6f} neutral_F1={scored['classes']['neutral']['f1-score']:.6f} "
            f"neutral_flow={details}", flush=True,
        )
        if shutil.disk_usage(ROOT).free < 2 * 1024**3:
            raise RuntimeError("Disk free < 2 GiB")

    torch.cuda.synchronize()
    seconds = time.monotonic() - started
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    del model, optimizer, scheduler, loss, logits, labels, inputs, batch
    gc.collect()
    torch.cuda.empty_cache()

    reloaded = AutoModelForSequenceClassification.from_pretrained(local / "best", local_files_only=True).cuda()
    reload_weighted, reload_unweighted, reload_predictions = evaluate(reloaded, dev_loader, dtype, weights, order)
    if not np.array_equal(reload_predictions, best_predictions):
        raise RuntimeError("Best checkpoint reload prediction mismatch")
    if metrics(dev["aspect_sentiment"], reload_predictions) != best_metrics:
        raise RuntimeError("Best checkpoint reload metric mismatch")
    if not math.isclose(reload_weighted, best_weighted_loss, rel_tol=0, abs_tol=1e-12):
        raise RuntimeError("Best checkpoint weighted loss mismatch")
    if not math.isclose(reload_unweighted, best_unweighted_loss, rel_tol=0, abs_tol=1e-12):
        raise RuntimeError("Best checkpoint unweighted loss mismatch")
    del reloaded
    gc.collect()
    torch.cuda.empty_cache()

    comparison_path = OLD_CHECKPOINT.parent / "dev_predictions.npy"
    comparison_name = "unweighted_seed_42"
    if seed != 42 and mode == "mild":
        paired = experiment_paths("unweighted", seed, batch_size)["local"] / "dev_predictions.npy"
        if not paired.exists():
            raise FileNotFoundError(f"Run paired unweighted seed first: {paired}")
        comparison_path = paired
        comparison_name = f"unweighted_seed_{seed}"
    old_predictions = np.load(comparison_path, allow_pickle=False)
    gold = dev["aspect_sentiment"].to_numpy()
    changed = []
    for direction, indices in (
        ("neutral_fixed", np.flatnonzero((gold == "neutral") & (old_predictions != gold) & (best_predictions == gold))),
        ("neutral_regressed", np.flatnonzero((gold == "neutral") & (old_predictions == gold) & (best_predictions != gold))),
        ("to_neutral_false_positive", np.flatnonzero((gold != "neutral") & (old_predictions == gold) & (best_predictions == "neutral"))),
    ):
        for index in indices[:10]:
            changed.append({
                "row": int(index), "review_id": str(dev.iloc[index]["review_id"]),
                "aspect": str(dev.iloc[index]["aspect"]), "gold": str(gold[index]),
                "unweighted": str(old_predictions[index]), "weighted": str(best_predictions[index]),
                "direction": direction, "text": str(dev.iloc[index]["aspect_text"]),
            })
    save(local / "dev_error_samples.json", changed)
    np.save(local / "dev_predictions.npy", best_predictions)
    after = multiseed_protected_manifest() if seed != 42 else protected_manifest()
    if before != after:
        changed_paths = sorted(set(before) ^ set(after) | {p for p in set(before) & set(after) if before[p] != after[p]})
        raise RuntimeError(f"Protected pre-v2 files changed: {changed_paths[:20]}")

    result = {
        "model": "koelectra", "model_id": old["model_id"], "revision": old["revision"],
        "task": "aspect", "loss_mode": mode,
        "loss": "torch.nn.CrossEntropyLoss(weight=class_weights)",
        "class_weights": weights_by_name, "weight_tensor_order": order,
        "weight_tensor_dtype": str(weights.dtype), "weight_tensor_device": str(weights.device),
        "train_class_counts": audit["train"]["class_distribution"],
        "label2id": contract["label2id"], "id2label": {str(k): v for k, v in contract["id2label"].items()},
        "gpu_start": g, "gpu_monitor": gpu_monitor,
        "batch_size": batch_size, "max_length": 128, "dynamic_padding": True,
        "epochs": 3, "seed": seed, "learning_rate": 2e-5, "weight_decay": 0.01,
        "warmup_ratio": 0.1, "optimizer": "torch.optim.AdamW", "scheduler": "linear",
        "mixed_precision": "bf16" if g["bf16"] else "fp16", "gradient_clip_norm": 1.0,
        "best_selection": "highest Dev Macro F1; strict > keeps earlier epoch on exact tie",
        "best_epoch": best_epoch, "best_dev_weighted_loss": best_weighted_loss,
        "best_dev_unweighted_loss": best_unweighted_loss, "metrics": best_metrics,
        "neutral_confusion": best_details, "history": history,
        "seconds": seconds, "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved, "oom_events": [],
        "checkpoint": str((local / "best").relative_to(ROOT)),
        "reload_identical": True, "data_audit": audit,
        "protected_manifest_before": before, "protected_manifest_unchanged": True,
        "test_evaluated": False,
        "prediction_comparison_reference": comparison_name,
        "errors_public": [{key: value for key, value in row.items() if key != "text"} for row in changed],
    }
    save(metrics_path, result)
    save(paths["cm"], {
        "label_order": order, "rows": "actual", "columns": "predicted",
        "best_epoch": best_epoch, "matrix": best_metrics["confusion_matrix"],
        "details": best_details, "sum": int(np.asarray(best_metrics["confusion_matrix"]).sum()),
    })
    paths["figure"].parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(np.asarray(best_metrics["confusion_matrix"]), display_labels=order).plot(ax=axis, colorbar=False)
    axis.set_title(f"KoELECTRA Aspect {mode}: Dev epoch {best_epoch}")
    figure.tight_layout()
    figure.savefig(paths["figure"], dpi=150)
    plt.close(figure)
    print(f"DONE mode={mode} seed={seed} best_epoch={best_epoch} macro_f1={best_macro:.6f} seconds={seconds:.2f} peak_GiB={peak_allocated/1024**3:.3f}", flush=True)
    return result


def flat_row(name: str, result: dict, weights: dict[str, float], oom: bool) -> dict:
    scored = result["metrics"]
    detail = confusion_details(scored["confusion_matrix"])
    row = {
        "loss_mode": name, "weight_negative": weights["negative"],
        "weight_neutral": weights["neutral"], "weight_positive": weights["positive"],
        "best_epoch": result["best_epoch"], "accuracy": scored["accuracy"],
        "macro_f1": scored["macro_f1"], "weighted_f1": scored["weighted_f1"],
    }
    for label in ("positive", "neutral", "negative"):
        row.update({
            f"{label}_precision": scored["classes"][label]["precision"],
            f"{label}_recall": scored["classes"][label]["recall"],
            f"{label}_f1": scored["classes"][label]["f1-score"],
        })
    row.update(detail)
    row["training_seconds"] = result.get("seconds", np.nan)
    row["peak_gpu_GiB"] = result.get("peak_allocated_bytes", np.nan) / 1024**3
    row["oom"] = oom
    return row


def generate_report() -> None:
    contract = read_contract()
    preflight_result = json.loads((OUT / "preflight.json").read_text(encoding="utf-8"))
    old = contract["old"]
    train, dev, audit = load_data()
    order = contract["label_order"]
    all_weights = {mode: class_weights(train["aspect_sentiment"], mode, order) for mode in MODES}
    new = {
        mode: json.loads((OUT / f"koelectra_aspect_{mode}_metrics.json").read_text(encoding="utf-8"))
        for mode in ("mild", "balanced")
    }
    baseline = {
        "best_epoch": old["best_epoch"], "metrics": old["metrics"], "seconds": old["seconds"],
        "peak_allocated_bytes": old["peak_allocated_bytes"],
    }
    rows = [flat_row("unweighted", baseline, all_weights["unweighted"], bool(json.loads((ROOT / "reports/transformer/koelectra_aspect_oom.json").read_text())))]
    rows.extend(flat_row(mode, new[mode], all_weights[mode], bool(new[mode]["oom_events"])) for mode in ("mild", "balanced"))
    base = rows[0]
    for row in rows:
        for key in ("macro_f1", "neutral_precision", "neutral_recall", "neutral_f1"):
            row[f"delta_{key}"] = row[key] - base[key]
            row[f"delta_{key}_percentage_points"] = 100 * row[f"delta_{key}"]
    pd.DataFrame(rows).to_csv(OUT / "koelectra_aspect_weighting_comparison.csv", index=False)
    eligible = [row for row in rows if row["macro_f1"] >= base["macro_f1"] and row["neutral_f1"] > base["neutral_f1"] and row["neutral_recall"] > base["neutral_recall"]]
    recommendation = max(eligible, key=lambda row: row["macro_f1"])["loss_mode"] if eligible else "unweighted"

    columns = ["loss_mode", "best_epoch", "accuracy", "macro_f1", "weighted_f1", "positive_f1", "neutral_f1", "negative_f1",
               "neutral_to_neutral", "neutral_to_negative", "neutral_to_positive", "positive_to_neutral", "negative_to_neutral",
               "training_seconds", "peak_gpu_GiB", "oom"]
    class_columns = ["loss_mode", "positive_precision", "positive_recall", "positive_f1",
                     "neutral_precision", "neutral_recall", "neutral_f1",
                     "negative_precision", "negative_recall", "negative_f1"]
    def markdown(data, cols):
        def value(x):
            if isinstance(x, (float, np.floating)):
                return f"{x:.6f}"
            return str(x)
        return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"] +
                         ["| " + " | ".join(value(row[col]) for col in cols) + " |" for row in data])

    parts = [
        "# KoELECTRA Aspect class weighting 실험 (Dev only)",
        "## 결론\n\n" + (f"seed 42 우선 후보는 **{recommendation}**이다." if recommendation != "unweighted" else "새 조건이 세 가지 우선 조건을 모두 만족하지 않아 기존 **unweighted** 모델을 유지한다.") +
        " 선택 조건은 기존 이상 Macro F1, 더 높은 neutral F1, 더 높은 neutral Recall을 동시에 요구했다. 단일 seed 결과이며 통계적 우월성을 주장하지 않는다.",
        "## 통제 조건\n\nKoELECTRA base discriminator, gold `aspect` + `aspect_text` tokenizer pair, max_length=128, dynamic padding, batch=32, lr=2e-5, weight decay=0.01, linear scheduler, warmup=10%, BF16, seed=42, 3 epochs, Dev Macro F1 선택을 고정했다. 각 조건은 동일 사전학습 checkpoint에서 새로 시작했다. 전체 review_text는 입력하지 않았다.",
        "## 실행 환경과 GPU\n\nPython=" + preflight_result["python"]["version"].split(" |")[0] +
        f", torch={preflight_result['torch']}, PyTorch CUDA runtime={preflight_result['pytorch_cuda_runtime']}, transformers={preflight_result['transformers']}. " +
        f"CUDA available={preflight_result['gpu_environment']['cuda_available']}, BF16={preflight_result['gpu_environment']['bf16']}. " +
        f"두 신규 실험 모두 physical GPU {new['mild']['gpu_start']['physical_gpu']} ({new['mild']['gpu_start']['name']}, {new['mild']['gpu_start']['total_bytes']/1024**3:.2f} GiB)를 한 장만 노출했다. " +
        "각 실험 시작 직전 전체 GPU 상태(MiB, total MiB, utilization %)는 다음과 같다.\n\nMild:\n```text\n" + new["mild"]["gpu_start"]["nvidia_smi"] +
        "```\nBalanced:\n```text\n" + new["balanced"]["gpu_start"]["nvidia_smi"] + "```\n공유 GPU 부하가 달라 training time은 순수 모델 속도 비교로 해석하지 않는다.",
        "## Label 및 Train 가중치\n\nlabel2id=" + json.dumps(contract["label2id"], ensure_ascii=False) + ", id2label=" + json.dumps({str(k): v for k, v in contract["id2label"].items()}, ensure_ascii=False) + 
        ". Tensor 순서=" + str(order) + ". Train 분포=" + str(audit["train"]["class_distribution"]) + ".\n\n" + markdown([
            {"mode": mode, **{label: all_weights[mode][label] for label in order}} for mode in MODES
        ], ["mode", *order]),
        "Balanced=`N/(3*n_c)`, Mild=`sqrt(Balanced)`. TF-IDF v2 mild는 제곱근 계산 후 Train 평균 sample weight가 1이 되도록 공통 배율로 재조정했다. 이번 Transformer는 요청된 제곱근 공식 그대로 사용한다. 공통 배율은 이상적인 weighted CE의 평균 gradient에는 영향을 주지 않지만 표시 loss scale과 구현 공식은 달라진다.",
        "## Best epoch 비교\n\n" + markdown(rows, columns),
        "## Best epoch 클래스별 지표\n\n" + markdown(rows, class_columns),
        "## 기준선 대비 변화\n\n변화량 소수와 percentage point(%p)를 별도 열로 표시한다. 예를 들어 0.023299는 2.3299%p이다.\n\n" +
        markdown(rows, ["loss_mode", "delta_macro_f1", "delta_macro_f1_percentage_points",
                        "delta_neutral_precision", "delta_neutral_precision_percentage_points",
                        "delta_neutral_recall", "delta_neutral_recall_percentage_points",
                        "delta_neutral_f1", "delta_neutral_f1_percentage_points"]),
    ]
    for mode in ("unweighted", "mild", "balanced"):
        result = old if mode == "unweighted" else new[mode]
        history = result["history"]
        epoch_rows = []
        class_rows = []
        for epoch in history:
            scored = epoch["metrics"]
            detail = confusion_details(scored["confusion_matrix"])
            epoch_rows.append({
                "epoch": epoch["epoch"],
                "train_weighted_loss": epoch.get("train_weighted_loss", epoch.get("train_loss")),
                "dev_weighted_loss": epoch.get("dev_weighted_loss", epoch.get("dev_loss")),
                "dev_unweighted_loss": epoch.get("dev_unweighted_loss", epoch.get("dev_loss")),
                "accuracy": scored["accuracy"],
                "macro_f1": scored["macro_f1"],
                "weighted_f1": scored["weighted_f1"],
                "neutral_precision": scored["classes"]["neutral"]["precision"],
                "neutral_recall": scored["classes"]["neutral"]["recall"],
                "neutral_f1": scored["classes"]["neutral"]["f1-score"], **detail,
            })
        parts.append(f"## {mode}: epoch별 Dev\n\n" + markdown(epoch_rows, [
            "epoch", "train_weighted_loss", "dev_weighted_loss", "dev_unweighted_loss",
            "accuracy", "macro_f1", "weighted_f1",
            "neutral_precision", "neutral_recall", "neutral_f1", "neutral_to_neutral",
                "neutral_to_negative", "neutral_to_positive", "positive_to_neutral", "negative_to_neutral",
        ]))
        for epoch in history:
            for label in order:
                class_metric = epoch["metrics"]["classes"][label]
                class_rows.append({"epoch": epoch["epoch"], "label": label,
                                   "precision": class_metric["precision"], "recall": class_metric["recall"],
                                   "f1": class_metric["f1-score"], "support": class_metric["support"]})
        parts.append(f"### {mode}: epoch별 클래스 지표\n\n" + markdown(
            class_rows, ["epoch", "label", "precision", "recall", "f1", "support"]))
    parts.extend([
        "## Confusion matrix 해석\n\n" + "\n".join(
            f"- {row['loss_mode']}: neutral 정답 {row['neutral_to_neutral']}건, neutral→negative {row['neutral_to_negative']}건, neutral→positive {row['neutral_to_positive']}건, positive→neutral {row['positive_to_neutral']}건, negative→neutral {row['negative_to_neutral']}건, 전체 neutral 예측 {row['neutral_predicted']}건."
            for row in rows
        ) +
        f"\n\nMild는 기준선보다 neutral 정답 +{rows[1]['neutral_to_neutral']-base['neutral_to_neutral']}건, neutral→negative {rows[1]['neutral_to_negative']-base['neutral_to_negative']:+d}건, neutral→positive {rows[1]['neutral_to_positive']-base['neutral_to_positive']:+d}건이다. 대신 positive→neutral +{rows[1]['positive_to_neutral']-base['positive_to_neutral']}건, negative→neutral +{rows[1]['negative_to_neutral']-base['negative_to_neutral']}건이다. " +
        f"Balanced는 neutral 정답 +{rows[2]['neutral_to_neutral']-base['neutral_to_neutral']}건을 얻지만 전체 neutral 예측이 {base['neutral_predicted']}→{rows[2]['neutral_predicted']}건으로 늘고, positive→neutral +{rows[2]['positive_to_neutral']-base['positive_to_neutral']}건, negative→neutral +{rows[2]['negative_to_neutral']-base['negative_to_neutral']}건이 발생해 과다 예측으로 판단한다.",
        "## Precision/Recall 및 positive/negative trade-off\n\n" +
        f"Mild는 기준선 대비 neutral Precision {rows[1]['delta_neutral_precision']:+.6f} ({rows[1]['delta_neutral_precision']*100:+.4f}%p), Recall {rows[1]['delta_neutral_recall']:+.6f} ({rows[1]['delta_neutral_recall']*100:+.4f}%p), F1 {rows[1]['delta_neutral_f1']:+.6f} ({rows[1]['delta_neutral_f1']*100:+.4f}%p)이다. positive F1은 {rows[1]['positive_f1']-base['positive_f1']:+.6f}, negative F1은 {rows[1]['negative_f1']-base['negative_f1']:+.6f} 변했다. " +
        f"Balanced는 neutral Precision {rows[2]['delta_neutral_precision']:+.6f} ({rows[2]['delta_neutral_precision']*100:+.4f}%p), Recall {rows[2]['delta_neutral_recall']:+.6f} ({rows[2]['delta_neutral_recall']*100:+.4f}%p), F1 {rows[2]['delta_neutral_f1']:+.6f} ({rows[2]['delta_neutral_f1']*100:+.4f}%p)이며 positive F1 {rows[2]['positive_f1']-base['positive_f1']:+.6f}, negative F1 {rows[2]['negative_f1']-base['negative_f1']:+.6f}이다. Balanced의 추가 Recall은 큰 Precision·negative F1 손실과 함께 나타났다.",
        "## Epoch 2/3 과적합 가능성\n\nUnweighted는 epoch 2→3에서 Train loss가 0.209333→0.171893으로 감소했지만 Dev loss는 0.224793→0.237016으로 상승했고 Macro F1 증가는 +0.000394에 그쳐 약한 과적합 신호가 있다. " +
        "Mild는 epoch 2→3 Train weighted loss가 0.330758→0.271860으로 감소하고 Dev weighted loss는 0.341378→0.387064로 상승했지만, 공통 Dev unweighted loss는 0.262433→0.247299로 감소하고 Macro F1은 0.748173→0.753089로 상승했다. 따라서 전반적 과적합으로 단정하지 않되 neutral Recall/F1은 하락한 클래스별 trade-off가 있다. " +
        "Balanced는 epoch 1→2에서 Train loss 감소와 weighted Dev loss 개선에도 공통 unweighted Dev loss가 0.295792→0.319819로 악화되고 Macro F1이 0.742625→0.728412로 하락했다. epoch 3에서 Macro F1은 0.744507로 회복해 best가 됐지만 weighted Dev loss는 0.558208로 상승했다. 단조로운 과적합보다는 강한 가중치에 따른 클래스 경계 변동으로 해석한다.",
        "## 데이터·Test 봉인\n\nTrain/Dev/Test review_id overlap은 모두 0이고 Train/Dev target 결측은 0이다. Test는 파일·컬럼·행 수·클래스 분포·overlap만 확인했다. Test Dataset/DataLoader, prediction, loss, metric, classification report, confusion matrix, checkpoint 선택 및 hyperparameter 결정은 수행하지 않았다.",
        "## 재현성과 보존\n\nPython/NumPy/PyTorch/Transformers seed=42를 고정했지만 GPU bit-level 결정성은 보장하지 않는다. 각 결과의 시작/epoch GPU snapshot, 시간, peak allocator memory를 JSON에 저장했다. 기존 데이터·TF-IDF·Transformer 파일 전체의 size/mtime/SHA-256 manifest를 실험 전후 비교했고 두 실행 모두 일치했다. 기존 별도 `koelectra_aspect_cm.json`은 실제로 없어서, 기존 metrics JSON에 내장된 confusion matrix를 기준선으로 사용했으며 기존 파일은 추가·변경하지 않았다. 원문 오류 표본은 Git 제외 모델 경로에만 저장했다.",
        "## 대표 변화 사례\n\n[Dev 오류 분석](error_analysis.md)에 review ID·Aspect·label 변화와 유형을 원문 없이 정리했다. 원문 상세 파일은 Git 제외 경로에만 존재한다.",
        "## 다음 검증\n\n후보가 있으면 기존 unweighted와 선정 weighting에 대해 각 조건 총 3 seeds가 되도록 추가 seed 2개를 후속 단계에서 확정·실행한다. 평균·표준편차, seed별 Macro F1 및 neutral Precision/Recall/F1, 개선 방향 일관성을 비교하되 3 seeds만으로 강한 통계적 우월성을 주장하지 않는다.",
    ])
    (OUT / "koelectra_aspect_weighting_report.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")

    FIG.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.8))
    x = np.arange(3)
    width = 0.25
    for offset, key in enumerate(("macro_f1", "neutral_f1", "neutral_recall")):
        bars = axis.bar(x + (offset - 1) * width, [row[key] for row in rows], width, label=key)
        axis.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axis.set_xticks(x, [row["loss_mode"] for row in rows])
    axis.set_ylim(0, 1)
    axis.set_ylabel("Dev score")
    axis.set_title("KoELECTRA Aspect class weighting")
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIG / "koelectra_aspect_weighting_comparison.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    for mode, result in zip(MODES, (old, new["mild"], new["balanced"])):
        epochs = [item["epoch"] for item in result["history"]]
        axes[0].plot(epochs, [item.get("train_weighted_loss", item.get("train_loss")) for item in result["history"]], marker="o", label=mode)
        axes[1].plot(epochs, [item.get("dev_unweighted_loss", item.get("dev_loss")) for item in result["history"]], marker="o", label=mode)
        axes[2].plot(epochs, [item["metrics"]["macro_f1"] for item in result["history"]], marker="o", label=mode)
    for axis, title, ylabel in zip(axes, ("Train weighted loss", "Dev unweighted loss", "Dev Macro F1"), ("loss", "loss", "Macro F1")):
        axis.set(title=title, xlabel="epoch", ylabel=ylabel, xticks=[1, 2, 3])
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(FIG / "koelectra_aspect_epoch_curves.png", dpi=150)
    plt.close(figure)
    print(f"REPORT recommendation={recommendation}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss-mode", choices=MODES, default="unweighted")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    return parser.parse_args(argv)


def cli(argv=None):
    args = parse_args(argv)
    if args.preflight:
        preflight()
        return
    if args.report_only:
        generate_report()
        return
    if args.seed == 42:
        raise ValueError("Established seed 42 results must be reused, not retrained")
    if args.loss_mode not in ("unweighted", "mild"):
        raise ValueError("Multiseed validation is restricted to unweighted and mild")
    failures = []
    for batch_size in (32, 16, 8):
        try:
            result = run_experiment(args.loss_mode, batch_size, args.seed)
            result["oom_events"] = failures
            paths = experiment_paths(args.loss_mode, args.seed, batch_size)
            save(paths["metrics"], result)
            save(paths["oom"], failures)
            return
        except torch.OutOfMemoryError as error:
            failures.append({"batch_size": batch_size, "error": str(error)})
            save(experiment_paths(args.loss_mode, args.seed, batch_size)["oom"], failures)
            gc.collect()
            torch.cuda.empty_cache()
            print(f"OOM at batch={batch_size}; retrying smaller batch", flush=True)
    raise RuntimeError("OOM at batch sizes 32, 16, and 8")
