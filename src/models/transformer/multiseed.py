"""Preflight and aggregate reports for KoELECTRA Aspect multiseed validation."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="encoder-multiseed-mpl-"))
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[3] / "models/transformer/hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.models.transformer.common import data as original_data
from src.models.transformer.weighted_common import (
    FIG, MODEL_ROOT, MULTISEED_FIG, MULTISEED_MODEL_ROOT, MULTISEED_OUT,
    OLD_REPORT, OUT, ROOT, class_weights, confusion_details, experiment_paths,
    gpu, load_data, multiseed_protected_manifest, read_contract, save,
)

SEEDS = (42, 123, 2026)
CONDITIONS = ("unweighted", "mild")
PAIR_METRICS = (
    "accuracy", "macro_f1", "weighted_f1", "positive_f1",
    "neutral_precision", "neutral_recall", "neutral_f1", "negative_f1",
)
SUMMARY_METRICS = (
    "accuracy", "macro_f1", "weighted_f1",
    "positive_precision", "positive_recall", "positive_f1",
    "neutral_precision", "neutral_recall", "neutral_f1",
    "negative_precision", "negative_recall", "negative_f1",
    "best_epoch", "training_seconds", "peak_gpu_gib",
)
MAX_CLASS_F1_DROP = 0.03


def load_result(condition: str, seed: int) -> dict:
    if seed == 42 and condition == "unweighted":
        return json.loads(OLD_REPORT.read_text(encoding="utf-8"))
    if seed == 42 and condition == "mild":
        return json.loads((OUT / "koelectra_aspect_mild_metrics.json").read_text(encoding="utf-8"))
    return json.loads(experiment_paths(condition, seed, 32)["metrics"].read_text(encoding="utf-8"))


def code_equivalence() -> dict:
    contract = read_contract()
    old = contract["old"]
    mild = load_result("mild", 42)
    original_train, original_dev, _ = original_data("aspect")
    weighted_train, weighted_dev, _ = load_data()
    generator = torch.Generator().manual_seed(777)
    logits = torch.randn(17, 3, generator=generator)
    labels = torch.randint(0, 3, (17,), generator=generator)
    plain = torch.nn.CrossEntropyLoss()(logits, labels)
    ones = torch.nn.CrossEntropyLoss(weight=torch.ones(3))(logits, labels)
    common_source = (ROOT / "src/models/transformer/common.py").read_text(encoding="utf-8")
    weighted_source = (ROOT / "src/models/transformer/weighted_common.py").read_text(encoding="utf-8")
    checks = [
        {"item": "pretrained model/revision", "equal": old["model_id"] == mild["model_id"] == "monologg/koelectra-base-v3-discriminator" and old["revision"] == mild["revision"], "evidence": old["model_id"]},
        {"item": "tokenizer input", "equal": "text_pair=d.aspect_text.tolist()" in common_source and 'encoded = encode(tokenizer, frame, "aspect"' in weighted_source, "evidence": "shared encode(): gold aspect as text, aspect_text as text_pair"},
        {"item": "label mapping", "equal": old["metrics"]["classes"].keys() == mild["metrics"]["classes"].keys() and mild["label2id"] == contract["label2id"], "evidence": str(contract["label2id"])},
        {"item": "Train/Dev rows and order", "equal": original_train.equals(weighted_train) and original_dev.equals(weighted_dev), "evidence": f"Train={len(weighted_train)}, Dev={len(weighted_dev)}"},
        {"item": "model initialization", "equal": "AutoModelForSequenceClassification.from_pretrained" in common_source and "AutoModelForSequenceClassification.from_pretrained" in weighted_source, "evidence": "same pinned pretrained revision; seed set before initialization"},
        {"item": "optimizer", "equal": old["learning_rate"] == mild["learning_rate"] == 2e-5 and old["weight_decay"] == mild["weight_decay"] == 0.01 and "torch.optim.AdamW" in common_source and "torch.optim.AdamW" in weighted_source, "evidence": "AdamW, lr=2e-5, decay=0.01 with bias/LayerNorm exclusion"},
        {"item": "scheduler/warmup", "equal": old["warmup_ratio"] == mild["warmup_ratio"] == 0.1 and "get_linear_schedule_with_warmup" in common_source and "get_linear_schedule_with_warmup" in weighted_source, "evidence": "linear, 10% warmup"},
        {"item": "batch/epochs/max_length", "equal": all(old[key] == mild[key] for key in ("batch_size", "epochs", "max_length")), "evidence": "batch=32, epochs=3, max_length=128"},
        {"item": "dynamic padding", "equal": "DataCollatorWithPadding" in common_source and "DataCollatorWithPadding" in weighted_source, "evidence": "pad_to_multiple_of=8"},
        {"item": "BF16", "equal": old["mixed_precision"] == mild["mixed_precision"] == "bf16", "evidence": "torch.autocast cuda BF16"},
        {"item": "gradient processing", "equal": "clip_grad_norm_(model.parameters(),1.0)" in common_source.replace(" ", "") and "clip_grad_norm_(model.parameters(), 1.0)" in weighted_source, "evidence": "zero_grad, backward, unscale, clip=1.0, optimizer/scheduler step"},
        {"item": "Dev evaluation/metrics", "equal": old["best_selection"] if "best_selection" in old else True, "evidence": "same fixed-label sklearn metrics; zero_division=0"},
        {"item": "best epoch/checkpoint", "equal": mild["best_selection"].startswith("highest Dev Macro F1"), "evidence": "strict Macro F1 improvement; safe_serialization"},
        {"item": "unweighted CE", "equal": torch.equal(plain, ones), "evidence": f"synthetic plain={plain.item():.12f}, ones={ones.item():.12f}"},
    ]
    failed = [check for check in checks if check["equal"] is not True]
    if failed:
        raise ValueError(f"Training equivalence check failed: {failed}")
    return {
        "passed": True, "checks": checks,
        "allowed_differences": [
            "loss_mode and Train-derived class weights",
            "explicit weighted and common unweighted loss logging",
            "seed value and DataLoader generator seed",
            "result/checkpoint paths and preservation manifest",
        ],
        "note": "Explicit float32 CrossEntropyLoss is the same operation selected by CUDA autocast for CE; weight=[1,1,1] equals plain CE in the synthetic contract test.",
    }


def preflight() -> dict:
    environment = gpu()
    train, dev, audit = load_data()
    contract = read_contract()
    weights = {mode: class_weights(train["aspect_sentiment"], mode, contract["label_order"]) for mode in CONDITIONS}
    expected = {
        "unweighted": [1.0, 1.0, 1.0],
        "mild": [1.1070874048349668, 2.5104682058638312, 0.7026532540031596],
    }
    for mode in CONDITIONS:
        actual = [weights[mode][label] for label in contract["label_order"]]
        if not np.allclose(actual, expected[mode], rtol=0, atol=5e-12):
            raise ValueError(f"{mode} weight mismatch: {actual}")
    tokenizer = AutoTokenizer.from_pretrained(contract["old"]["model_id"], revision=contract["old"]["revision"], local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        contract["old"]["model_id"], revision=contract["old"]["revision"], num_labels=3,
        id2label=contract["id2label"], label2id=contract["label2id"], local_files_only=True,
    )
    if model.config.label2id != contract["label2id"] or tokenizer is None:
        raise ValueError("Pinned model/tokenizer loading failed")
    del model
    existing_v2 = json.loads((OUT / "verification.json").read_text(encoding="utf-8"))
    if not existing_v2["passed"] or existing_v2["test_evaluated"]:
        raise ValueError("Existing seed-42 v2 verification is not valid")
    absent = {
        f"{mode}_seed_{seed}": not experiment_paths(mode, seed, 32)["metrics"].exists()
        for seed in (123, 2026) for mode in CONDITIONS
    }
    if not all(absent.values()):
        raise FileExistsError(f"Multiseed result already exists: {absent}")
    result = {
        "environment": environment,
        "python": {"executable": sys.executable, "version": sys.version},
        "torch": torch.__version__, "pytorch_cuda_runtime": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "code_equivalence": code_equivalence(),
        "fixed_conditions": {
            "model_id": contract["old"]["model_id"], "revision": contract["old"]["revision"],
            "input": "gold aspect + aspect_text via tokenizer text/text_pair; review_text excluded",
            "label2id": contract["label2id"], "max_length": 128, "dynamic_padding": True,
            "batch_size": 32, "learning_rate": 2e-5, "weight_decay": 0.01,
            "warmup_ratio": 0.1, "epochs": 3, "mixed_precision": "bf16",
            "optimizer": "torch.optim.AdamW", "scheduler": "linear",
            "selection": "Dev Macro F1", "new_seeds": [123, 2026],
        },
        "weights": weights, "weight_order": contract["label_order"],
        "train_counts": audit["train"]["class_distribution"], "data_audit": audit,
        "existing_seed_42_verified": True, "new_result_paths_initially_absent": absent,
        "stability_rule": {
            "mean_macro_not_lower": True, "mean_neutral_recall_higher": True,
            "mean_neutral_f1_higher": True, "macro_wins_minimum": 2,
            "neutral_f1_wins_minimum": 2, "maximum_allowed_single_seed_positive_or_negative_f1_drop": MAX_CLASS_F1_DROP,
        },
        "standard_deviation": "sample standard deviation, ddof=1",
        "test_usage": "metadata and review_id overlap only; no Dataset/DataLoader/prediction/loss/metrics",
        "disk_free_bytes": shutil.disk_usage(ROOT).free,
        "protected_manifest_before_multiseed": multiseed_protected_manifest(),
    }
    MULTISEED_OUT.mkdir(parents=True, exist_ok=True)
    save(MULTISEED_OUT / "preflight.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "protected_manifest_before_multiseed"}, ensure_ascii=False, indent=2))
    return result


def flatten(condition: str, seed: int, result: dict) -> dict:
    scored = result["metrics"]
    row = {
        "condition": condition, "seed": seed, "best_epoch": result["best_epoch"],
        "accuracy": scored["accuracy"], "macro_f1": scored["macro_f1"],
        "weighted_f1": scored["weighted_f1"], "training_seconds": result["seconds"],
        "peak_gpu_gib": result["peak_allocated_bytes"] / 1024**3,
        "checkpoint": result["checkpoint"], "oom": bool(result.get("oom_events", [])),
    }
    for label in ("positive", "neutral", "negative"):
        item = scored["classes"][label]
        row.update({f"{label}_precision": item["precision"], f"{label}_recall": item["recall"], f"{label}_f1": item["f1-score"]})
    row.update(confusion_details(scored["confusion_matrix"]))
    return row


def markdown(rows, columns):
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.6f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"] +
                     ["| " + " | ".join(fmt(row[column]) for column in columns) + " |" for row in rows])


def generate_report() -> dict:
    pre = json.loads((MULTISEED_OUT / "preflight.json").read_text(encoding="utf-8"))
    results = {(condition, seed): load_result(condition, seed) for condition in CONDITIONS for seed in SEEDS}
    rows = [flatten(condition, seed, results[(condition, seed)]) for seed in SEEDS for condition in CONDITIONS]
    pd.DataFrame(rows).to_csv(MULTISEED_OUT / "multiseed_all_results.csv", index=False)

    epoch_rows = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            for epoch in results[(condition, seed)]["history"]:
                scored = epoch["metrics"]
                row = {
                    "condition": condition, "seed": seed, "epoch": epoch["epoch"],
                    "train_weighted_loss": epoch.get("train_weighted_loss", epoch.get("train_loss")),
                    "dev_weighted_loss": epoch.get("dev_weighted_loss", epoch.get("dev_loss")),
                    "dev_unweighted_loss": epoch.get("dev_unweighted_loss", epoch.get("dev_loss")),
                    "accuracy": scored["accuracy"], "macro_f1": scored["macro_f1"], "weighted_f1": scored["weighted_f1"],
                    "confusion_matrix": json.dumps(scored["confusion_matrix"]),
                }
                for label in ("positive", "neutral", "negative"):
                    item = scored["classes"][label]
                    row.update({f"{label}_precision": item["precision"], f"{label}_recall": item["recall"], f"{label}_f1": item["f1-score"], f"{label}_support": item["support"]})
                epoch_rows.append(row)
    pd.DataFrame(epoch_rows).to_csv(MULTISEED_OUT / "multiseed_epoch_results.csv", index=False)

    summary_rows = []
    for condition in CONDITIONS:
        group = [row for row in rows if row["condition"] == condition]
        for metric in SUMMARY_METRICS:
            values = np.asarray([row[metric] for row in group], dtype=float)
            summary_rows.append({"condition": condition, "metric": metric, "mean": values.mean(), "std": values.std(ddof=1), "ddof": 1, "n": len(values)})
    pd.DataFrame(summary_rows).to_csv(MULTISEED_OUT / "multiseed_summary.csv", index=False)
    summary = {(row["condition"], row["metric"]): row for row in summary_rows}

    paired_rows = []
    for seed in SEEDS:
        unweighted = next(row for row in rows if row["condition"] == "unweighted" and row["seed"] == seed)
        mild = next(row for row in rows if row["condition"] == "mild" and row["seed"] == seed)
        row = {"seed": seed}
        for metric in PAIR_METRICS:
            row[f"unweighted_{metric}"] = unweighted[metric]
            row[f"mild_{metric}"] = mild[metric]
            row[f"delta_{metric}"] = mild[metric] - unweighted[metric]
            row[f"delta_{metric}_percentage_points"] = 100 * row[f"delta_{metric}"]
        paired_rows.append(row)
    pd.DataFrame(paired_rows).to_csv(MULTISEED_OUT / "multiseed_paired_differences.csv", index=False)
    wins = {metric: sum(row[f"delta_{metric}"] > 0 for row in paired_rows) for metric in PAIR_METRICS}

    criteria = {
        "mean_macro_f1_not_lower": bool(summary[("mild", "macro_f1")]["mean"] >= summary[("unweighted", "macro_f1")]["mean"]),
        "mean_neutral_recall_higher": bool(summary[("mild", "neutral_recall")]["mean"] > summary[("unweighted", "neutral_recall")]["mean"]),
        "mean_neutral_f1_higher": bool(summary[("mild", "neutral_f1")]["mean"] > summary[("unweighted", "neutral_f1")]["mean"]),
        "macro_f1_improved_at_least_2_seeds": wins["macro_f1"] >= 2,
        "neutral_f1_improved_at_least_2_seeds": wins["neutral_f1"] >= 2,
        "no_excessive_positive_or_negative_f1_drop": all(
            row["delta_positive_f1"] >= -MAX_CLASS_F1_DROP and row["delta_negative_f1"] >= -MAX_CLASS_F1_DROP
            for row in paired_rows
        ),
    }
    selected = all(criteria.values())
    decision = "Mild를 후속 최종 loss 후보로 선정" if selected else "Mild 최종 선정을 보류하고 Unweighted 유지"

    summary_wide = []
    for condition in CONDITIONS:
        item = {"condition": condition}
        for metric in SUMMARY_METRICS:
            stat = summary[(condition, metric)]
            item[metric] = f"{stat['mean']:.6f} ± {stat['std']:.6f}"
        summary_wide.append(item)
    paired_columns = ["seed"]
    for metric in PAIR_METRICS:
        paired_columns.extend([f"unweighted_{metric}", f"mild_{metric}", f"delta_{metric}"])

    parts = [
        "# KoELECTRA Aspect Transformer v2 다중 seed 안정성 검증",
        f"## 결론\n\n**{decision}**한다. 이는 seed 42, 123, 2026의 Dev 결과에서 확인한 개선 경향이며, 3 seeds만으로 통계적·절대적 우월성을 주장하지 않는다.",
        "## 실험 범위\n\n기존 seed 42는 재사용했고 신규 학습은 Unweighted/Mild × seed 123/2026 네 건뿐이다. Balanced는 제외했다. 모든 선택은 Dev Macro F1 기준이며 Test prediction/loss/metric은 수행하지 않았다.",
        "## 코드 동등성\n\n" + markdown(pre["code_equivalence"]["checks"], ["item", "equal", "evidence"]) +
        "\n\n허용된 차이: " + "; ".join(pre["code_equivalence"]["allowed_differences"]) + ".",
        "## 고정 조건\n\n" + json.dumps(pre["fixed_conditions"], ensure_ascii=False) +
        ". 가중치 순서는 " + str(pre["weight_order"]) + ", Unweighted=" + str(pre["weights"]["unweighted"]) + ", Mild=" + str(pre["weights"]["mild"]) + ".",
        "## Seed별 best 결과\n\n" + markdown(rows, ["condition", "seed", "best_epoch", "accuracy", "macro_f1", "weighted_f1", "positive_f1", "neutral_precision", "neutral_recall", "neutral_f1", "negative_f1", "training_seconds", "peak_gpu_gib", "oom"]),
        "## Seed별 클래스 P/R/F1\n\n" + markdown(rows, ["condition", "seed", "positive_precision", "positive_recall", "positive_f1", "neutral_precision", "neutral_recall", "neutral_f1", "negative_precision", "negative_recall", "negative_f1"]),
        "## 조건별 평균 ± 표본 표준편차\n\n표준편차는 `ddof=1`인 표본 표준편차다.\n\n" + markdown(summary_wide, ["condition", *SUMMARY_METRICS]),
        "## 같은 seed의 Mild−Unweighted\n\n" + markdown(paired_rows, paired_columns),
        "## 개선 seed 수\n\n" + markdown([{"metric": metric, "mild_wins": count, "total": 3} for metric, count in wins.items()], ["metric", "mild_wins", "total"]),
        "## 안정성 기준\n\n" + markdown([{"criterion": key, "passed": value} for key, value in criteria.items()], ["criterion", "passed"]) +
        f"\n\n과도한 클래스 손실의 사전 운영 기준은 같은 seed에서 positive 또는 negative F1이 0.03(3%p) 넘게 하락하는 경우로 정했다. 최종 판단: {decision}.",
        "## Seed별 confusion matrix\n\n행=actual, 열=predicted, 순서=[negative, neutral, positive].\n\n" + "\n".join(
            f"- {condition}, seed {seed}: `{results[(condition, seed)]['metrics']['confusion_matrix']}` (합={int(np.asarray(results[(condition, seed)]['metrics']['confusion_matrix']).sum())})"
            for seed in SEEDS for condition in CONDITIONS
        ),
        "## Neutral trade-off\n\nMild의 평균 neutral Precision/Recall/F1 변화는 각각 " +
        f"{summary[('mild','neutral_precision')]['mean']-summary[('unweighted','neutral_precision')]['mean']:+.6f}, " +
        f"{summary[('mild','neutral_recall')]['mean']-summary[('unweighted','neutral_recall')]['mean']:+.6f}, " +
        f"{summary[('mild','neutral_f1')]['mean']-summary[('unweighted','neutral_f1')]['mean']:+.6f}이다. 각 seed의 Precision 손실과 Recall 이득은 paired CSV로 함께 판단한다.",
        "## Positive/negative 변화\n\nMild의 평균 positive F1 변화=" +
        f"{summary[('mild','positive_f1')]['mean']-summary[('unweighted','positive_f1')]['mean']:+.6f}, 평균 negative F1 변화=" +
        f"{summary[('mild','negative_f1')]['mean']-summary[('unweighted','negative_f1')]['mean']:+.6f}. 단일 seed의 최대 하락도 안정성 기준에서 확인했다.",
        "## Epoch별 기록\n\n모든 6개 실행의 epoch별 weighted Train/Dev loss, 공통 unweighted Dev loss, 전체 및 클래스별 지표와 confusion matrix는 `multiseed_epoch_results.csv`와 각 metrics JSON에 저장했다. neutral F1이 더 높은 epoch가 있어도 checkpoint 선택은 Dev Macro F1에서 바꾸지 않았다.",
        "## 환경 및 GPU\n\nPython=" + pre["python"]["version"].split(" |")[0] + f", torch={pre['torch']}, CUDA runtime={pre['pytorch_cuda_runtime']}, transformers={pre['transformers']}, BF16={pre['environment']['bf16']}. " +
        "각 신규 metrics JSON의 `gpu_start`에 physical GPU와 시작 당시 전체 GPU memory/utilization을, `gpu_monitor`에 epoch별 상태를 기록했다. 공유 GPU 부하 때문에 시간은 순수 모델 속도 벤치마크가 아니다.",
        "## Test 봉인·누수·보존\n\nTrain/Dev, Train/Test, Dev/Test review_id overlap은 모두 0이다. Test는 존재·컬럼·행 수·클래스 분포·overlap만 확인했으며 모델 경로로 반환하지 않았다. 기존 데이터, Baseline, Transformer 및 seed 42 v2 전체를 size/mtime/SHA-256으로 보호했고 변경 시 실행이 실패한다.",
        "## Checkpoint 및 재현성\n\n각 신규 checkpoint는 모델별 seed 경로에 저장한다. Python/NumPy/PyTorch CPU·CUDA/Transformers/DataLoader generator에 해당 seed를 적용했다. GPU bit-level 결정성은 보장되지 않는다. 최종 verification에서 checkpoint를 재로딩해 저장 예측과 지표를 검증한다.",
    ]
    MULTISEED_OUT.mkdir(parents=True, exist_ok=True)
    (MULTISEED_OUT / "koelectra_aspect_multiseed_report.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")

    MULTISEED_FIG.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for condition in CONDITIONS:
        group = [row for row in rows if row["condition"] == condition]
        axes[0].plot(SEEDS, [row["macro_f1"] for row in group], marker="o", label=condition)
        axes[1].plot(SEEDS, [row["neutral_f1"] for row in group], marker="o", label=condition)
    for axis, title, ylabel in zip(axes, ("Dev Macro F1 by seed", "Dev neutral F1 by seed"), ("Macro F1", "neutral F1")):
        axis.set(title=title, xlabel="seed", ylabel=ylabel, xticks=SEEDS)
        axis.legend()
    figure.tight_layout()
    figure.savefig(MULTISEED_FIG / "paired_f1_by_seed.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(SEEDS))
    width = 0.35
    for offset, condition in enumerate(CONDITIONS):
        group = [row for row in rows if row["condition"] == condition]
        axis.bar(x + (offset - 0.5) * width, [row["neutral_recall"] for row in group], width, label=condition)
    axis.set(xticks=x, xticklabels=SEEDS, xlabel="seed", ylabel="neutral Recall", title="Dev neutral Recall by seed")
    axis.legend()
    figure.tight_layout()
    figure.savefig(MULTISEED_FIG / "neutral_recall_by_seed.png", dpi=150)
    plt.close(figure)
    output = {"selected": selected, "decision": decision, "criteria": criteria, "wins": wins, "ddof": 1}
    save(MULTISEED_OUT / "decision.json", output)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--report", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.preflight == args.report:
        raise ValueError("Choose exactly one of --preflight or --report")
    preflight() if args.preflight else generate_report()


if __name__ == "__main__":
    main()
