"""Reload and independently verify the four new multiseed checkpoints on Dev only."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.models.transformer.common import metrics, save
from src.models.transformer.multiseed import CONDITIONS, PAIR_METRICS, SEEDS, SUMMARY_METRICS, load_result
from src.models.transformer.weighted_common import (
    MULTISEED_FIG, MULTISEED_OUT, class_weights, confusion_details, evaluate,
    experiment_paths, load_data, loss_tensor, make_loader,
    multiseed_protected_manifest, read_contract,
)


def close(left: float, right: float, tolerance: float = 1e-12) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=tolerance)


def main() -> None:
    train, dev, audit = load_data()
    contract = read_contract()
    order = contract["label_order"]
    preflight = json.loads((MULTISEED_OUT / "preflight.json").read_text(encoding="utf-8"))
    protected = multiseed_protected_manifest()
    assert protected == preflight["protected_manifest_before_multiseed"]
    assert audit["test_evaluated"] is False

    checks = []
    for seed in (123, 2026):
        for mode in CONDITIONS:
            paths = experiment_paths(mode, seed, 32)
            result = json.loads(paths["metrics"].read_text(encoding="utf-8"))
            progress = json.loads(paths["progress"].read_text(encoding="utf-8"))
            cm_file = json.loads(paths["cm"].read_text(encoding="utf-8"))
            expected_weights = class_weights(train["aspect_sentiment"], mode, order)

            assert result["seed"] == seed and result["loss_mode"] == mode
            assert result["class_weights"] == expected_weights
            assert result["weight_tensor_order"] == order
            assert result["weight_tensor_dtype"] == "torch.float32"
            assert result["weight_tensor_device"] == "cuda:0"
            assert result["label2id"] == contract["label2id"]
            assert result["history"] == progress and len(progress) == 3
            best = max(progress, key=lambda item: item["metrics"]["macro_f1"])
            assert result["best_epoch"] == best["epoch"]
            assert result["metrics"] == best["metrics"]
            assert result["test_evaluated"] is False
            assert result["protected_manifest_before"] == protected
            assert result["protected_manifest_unchanged"] is True
            assert result["reload_identical"] is True
            assert result["batch_size"] == 32 and result["max_length"] == 128
            assert result["oom_events"] == []

            matrix = np.asarray(result["metrics"]["confusion_matrix"])
            support = sum(result["metrics"]["classes"][label]["support"] for label in order)
            assert matrix.shape == (3, 3) and int(matrix.sum()) == len(dev) == 5494
            assert int(support) == len(dev)
            assert cm_file["matrix"] == matrix.tolist() and cm_file["sum"] == len(dev)
            assert cm_file["details"] == confusion_details(matrix.tolist())

            checkpoint = Path(result["checkpoint"])
            assert checkpoint.is_dir() and (checkpoint / "model.safetensors").stat().st_size > 0
            config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
            assert config["label2id"] == contract["label2id"]
            stored_predictions = np.load(checkpoint.parent / "dev_predictions.npy", allow_pickle=False)
            assert len(stored_predictions) == len(dev)
            assert metrics(dev["aspect_sentiment"], stored_predictions) == result["metrics"]

            tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            loader = make_loader(dev, tokenizer, contract["label2id"], 32, False, seed=seed)
            model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).cuda()
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            weight = loss_tensor(expected_weights, order, torch.device("cuda"))
            weighted_loss, unweighted_loss, predictions = evaluate(model, loader, dtype, weight, order)
            assert np.array_equal(predictions, stored_predictions)
            assert metrics(dev["aspect_sentiment"], predictions) == result["metrics"]
            assert close(weighted_loss, result["best_dev_weighted_loss"])
            assert close(unweighted_loss, result["best_dev_unweighted_loss"])
            del model
            torch.cuda.empty_cache()

            assert paths["figure"].stat().st_size > 0
            checks.append({
                "loss_mode": mode, "seed": seed, "dev_rows": len(dev),
                "best_epoch": result["best_epoch"], "macro_f1": result["metrics"]["macro_f1"],
                "checkpoint_reload_identical": True, "confusion_sum": int(matrix.sum()),
                "support_sum": int(support), "weighted_loss_reproduced": True,
                "unweighted_loss_reproduced": True,
            })

    all_rows = pd.read_csv(MULTISEED_OUT / "multiseed_all_results.csv")
    epochs = pd.read_csv(MULTISEED_OUT / "multiseed_epoch_results.csv")
    summary = pd.read_csv(MULTISEED_OUT / "multiseed_summary.csv")
    paired = pd.read_csv(MULTISEED_OUT / "multiseed_paired_differences.csv")
    assert len(all_rows) == 6 and len(epochs) == 18 and len(paired) == 3
    assert len(summary) == len(CONDITIONS) * len(SUMMARY_METRICS)
    assert set(all_rows["seed"]) == set(SEEDS) and set(all_rows["condition"]) == set(CONDITIONS)
    for condition in CONDITIONS:
        for seed in SEEDS:
            result = load_result(condition, seed)
            row = all_rows[(all_rows.condition == condition) & (all_rows.seed == seed)].iloc[0]
            assert close(row["macro_f1"], result["metrics"]["macro_f1"], 1e-15)
        group = all_rows[all_rows.condition == condition]
        for metric_name in SUMMARY_METRICS:
            row = summary[(summary.condition == condition) & (summary.metric == metric_name)].iloc[0]
            assert close(row["mean"], group[metric_name].mean(), 1e-12)
            assert close(row["std"], group[metric_name].std(ddof=1), 1e-12)
            assert row["ddof"] == 1 and row["n"] == 3
    for _, row in paired.iterrows():
        for metric_name in PAIR_METRICS:
            assert close(row[f"delta_{metric_name}"], row[f"mild_{metric_name}"] - row[f"unweighted_{metric_name}"], 1e-14)

    for figure in ("paired_f1_by_seed.png", "neutral_recall_by_seed.png"):
        assert (MULTISEED_FIG / figure).stat().st_size > 0
    assert (MULTISEED_OUT / "koelectra_aspect_multiseed_report.md").stat().st_size > 0
    decision = json.loads((MULTISEED_OUT / "decision.json").read_text(encoding="utf-8"))
    assert isinstance(decision["selected"], bool) and len(decision["criteria"]) == 6

    verification = {
        "passed": True, "experiments": checks, "label_order": order,
        "protected_file_count": len(protected), "protected_manifest_unchanged": True,
        "test_evaluated": False,
        "data_overlap": {key: value for key, value in audit.items() if key.endswith("review_id_overlap")},
        "aggregate_files_match_metrics": True, "sample_standard_deviation_ddof": 1,
        "decision": decision,
    }
    save(MULTISEED_OUT / "verification.json", verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
