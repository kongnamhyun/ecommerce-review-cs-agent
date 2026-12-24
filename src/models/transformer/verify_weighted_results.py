"""Independently verify weighted checkpoints on Dev; Test remains metadata-only."""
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
from src.models.transformer.weighted_common import (
    FIG, MODEL_ROOT, OLD_REPORT, OUT, class_weights, confusion_details, evaluate,
    load_data, loss_tensor, make_loader, protected_manifest, read_contract,
)


def main():
    train, dev, audit = load_data()
    contract = read_contract()
    order = contract["label_order"]
    current = protected_manifest()
    preflight = json.loads((OUT / "preflight.json").read_text(encoding="utf-8"))
    assert current == preflight["protected_manifest_before_experiments"]
    checks = []
    for mode in ("mild", "balanced"):
        path = OUT / f"koelectra_aspect_{mode}_metrics.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        progress = json.loads((OUT / f"koelectra_aspect_{mode}_progress.json").read_text(encoding="utf-8"))
        cm_file = json.loads((OUT / f"koelectra_aspect_{mode}_cm.json").read_text(encoding="utf-8"))
        expected_weights = class_weights(train["aspect_sentiment"], mode, order)
        assert result["class_weights"] == expected_weights
        assert result["weight_tensor_order"] == order
        assert result["weight_tensor_dtype"] == "torch.float32"
        assert result["weight_tensor_device"] == "cuda:0"
        assert result["label2id"] == contract["label2id"]
        assert result["history"] == progress and len(progress) == 3
        best = max(progress, key=lambda item: item["metrics"]["macro_f1"])
        assert result["best_epoch"] == best["epoch"]
        assert result["metrics"] == best["metrics"]
        assert result["test_evaluated"] is False and audit["test_evaluated"] is False
        assert result["protected_manifest_before"] == current
        assert result["protected_manifest_unchanged"] is True
        assert result["reload_identical"] is True
        assert result["batch_size"] == 32 and result["max_length"] == 128
        assert result["oom_events"] == []
        matrix = np.asarray(result["metrics"]["confusion_matrix"])
        assert matrix.shape == (3, 3) and int(matrix.sum()) == len(dev)
        assert sum(result["metrics"]["classes"][label]["support"] for label in order) == len(dev)
        assert cm_file["matrix"] == matrix.tolist() and cm_file["sum"] == len(dev)
        assert cm_file["details"] == confusion_details(matrix.tolist())
        checkpoint = Path(result["checkpoint"])
        config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        assert config["label2id"] == contract["label2id"]
        assert (checkpoint / "model.safetensors").stat().st_size > 0
        stored_predictions = np.load(checkpoint.parent / "dev_predictions.npy", allow_pickle=False)
        assert metrics(dev["aspect_sentiment"], stored_predictions) == result["metrics"]

        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        loader = make_loader(dev, tokenizer, contract["label2id"], 32, False)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).cuda()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        weights = loss_tensor(expected_weights, order, torch.device("cuda"))
        weighted_loss, unweighted_loss, predictions = evaluate(model, loader, dtype, weights, order)
        assert np.array_equal(predictions, stored_predictions)
        assert metrics(dev["aspect_sentiment"], predictions) == result["metrics"]
        assert math.isclose(weighted_loss, result["best_dev_weighted_loss"], rel_tol=0, abs_tol=1e-12)
        assert math.isclose(unweighted_loss, result["best_dev_unweighted_loss"], rel_tol=0, abs_tol=1e-12)
        del model
        torch.cuda.empty_cache()
        for figure in (
            FIG / f"koelectra_aspect_{mode}_confusion_matrix.png",
            FIG / "koelectra_aspect_weighting_comparison.png",
            FIG / "koelectra_aspect_epoch_curves.png",
        ):
            assert figure.stat().st_size > 0
        checks.append({
            "loss_mode": mode, "dev_rows": len(dev), "best_epoch": result["best_epoch"],
            "macro_f1": result["metrics"]["macro_f1"], "checkpoint_reload_identical": True,
            "confusion_sum": int(matrix.sum()), "support_sum": int(sum(
                result["metrics"]["classes"][label]["support"] for label in order)),
        })

    comparison = pd.read_csv(OUT / "koelectra_aspect_weighting_comparison.csv")
    assert comparison.loss_mode.tolist() == ["unweighted", "mild", "balanced"]
    for mode in ("mild", "balanced"):
        result = json.loads((OUT / f"koelectra_aspect_{mode}_metrics.json").read_text(encoding="utf-8"))
        row = comparison.loc[comparison.loss_mode == mode].iloc[0]
        for key in ("accuracy", "macro_f1", "weighted_f1"):
            assert math.isclose(row[key], result["metrics"][key], rel_tol=0, abs_tol=1e-15)
    old = json.loads(OLD_REPORT.read_text(encoding="utf-8"))
    assert comparison.loc[comparison.loss_mode == "unweighted", "macro_f1"].iloc[0] == old["metrics"]["macro_f1"]
    verification = {
        "passed": True, "experiments": checks, "label_order": order,
        "protected_file_count": len(current), "protected_manifest_unchanged": True,
        "test_evaluated": False, "data_overlap": {
            key: value for key, value in audit.items() if key.endswith("review_id_overlap")
        },
        "comparison_csv_matches_metrics": True,
    }
    save(OUT / "verification.json", verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
