"""Compare five frozen systems on the archived Dev68 input and scoring contract."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time


OLD = ("koelectra", "gemini", "qwen")
NEW = ("tfidf", "klue_bert")
MODELS = (*OLD, *NEW)
TASKS = ("overall", "extract")
METRICS = ("overall_macro_f1", "aspect_micro_f1", "aspect_sentiment_micro_f1")
ASSET_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "vocab.txt")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def file_hash(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file: {path}")
    with path.open("rb") as stream:
        return __import__("hashlib").file_digest(stream, "sha256").hexdigest()


def existing_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def point_scores(result):
    return dict(zip(METRICS, (result["overall"]["metrics"]["macro_f1"],
                             result["extract"]["aspect_presence"]["micro"]["f1"],
                             result["extract"]["aspect_sentiment"]["micro"]["f1"])))


def original_preflight(root, ref, hashes):
    runner_path = ref / "dev68_runner.py"
    config = load(ref / "config.json")
    for name, pin in (("dev68_runner.py", "runner_sha256"), ("selection_manifest.json", "selection_sha256"),
                      ("data/inputs.json", "inputs_sha256"), ("data/gold_scoring_only.json", "gold_sha256"),
                      ("data/targets.json", "targets_sha256")):
        require(hashes[ref / name] == config[pin], f"Archive hash mismatch: {name}")
    scorer = existing_module("archived_dev68_runner", runner_path)
    require(scorer.digest({k: v for k, v in config.items() if k != "fingerprint"}) == config["fingerprint"],
            "Dev68 configuration fingerprint mismatch")
    manifest = load(ref / "selection_manifest.json")
    ids, overall_ids = manifest["review_ids"], manifest["overall_review_ids"]
    original_inputs, original_gold = load(ref / "data/inputs.json"), load(ref / "data/gold_scoring_only.json")
    require(len(ids) == len(set(ids)) == 68
            and ids == [r["review_id"] for r in original_inputs] == [r["review_id"] for r in original_gold],
            "Frozen review identity/order mismatch")
    inputs = {r["review_id"]: r for r in original_inputs}
    gold = {r["review_id"]: r for r in original_gold}
    require(len(overall_ids) == 67 and overall_ids == [i for i in ids if gold[i]["overall"] is not None]
            and [i for i in ids if gold[i]["overall"] is None] == ["44676"]
            and Counter(gold[i]["overall"] for i in overall_ids) == {"positive": 43, "neutral": 14, "negative": 10},
            "Overall label denominator mismatch")
    require(len(scorer.ASPECTS) == 18 and set(scorer.ASPECTS) == set(config["defs"])
            and sum(len(g["aspects"]) for g in original_gold) == 240
            and all(f["aspect"] in scorer.ASPECTS and f["sentiment"] in scorer.LABELS
                    for g in original_gold for f in g["aspects"]), "Gold ontology mismatch")
    require(all(scorer.text_sha(r["review_text"]) == r["text_sha256"] for r in original_inputs),
            "Stored text hash mismatch")

    archive = load(ref / "main/metrics.json")
    require(archive["review_ids"] == ids and archive["config_fingerprint"] == config["fingerprint"],
            "Stored scores refer to a different sample")
    old_results, predictions = {}, {}
    for model in OLD:
        predictions[model] = {}
        for task, active in (("overall", overall_ids), ("extract", ids)):
            folder = ref / f"predictions/{model}/{task}"
            require({p.stem for p in folder.glob("*.json")} == set(active), f"Coverage mismatch: {folder}")
            records = {}
            for i in active:
                job = scorer.saved_job(config, model, task, inputs[i], [])
                require(job is not None and (model == "koelectra" or job["model_version"] == config[model]["model"]),
                        f"Missing or mixed prediction at {folder}/{i}.json")
                normalized = scorer.parse(task, scorer.canonical(job["prediction"]))
                require(normalized == job["prediction"], f"Stored prediction contract mismatch: {model}/{task}/{i}")
                records[i] = normalized
            predictions[model][task] = records
        result, _ = scorer.evaluate(config, ids, model)
        for task in TASKS:
            require(result[task] == archive["results"][model][task],
                    f"Original score reproduction mismatch: {model}/{task}")
        old_results[model] = result

    prior_rerun = root / ("data/processed/deliverable_reports/"
                        "windows_review_tool_koelectra_offline_20261208/dev68/predictions")
    detections = {}
    for i in ids:
        job = load(ref / scorer.job_name("koelectra", "extract", i))
        spans = job["model_version"]["spans"]
        findings = predictions["koelectra"]["extract"][i]["findings"]
        require(len(spans) == len(findings), f"KoELECTRA boundary metadata mismatch: {i}")
        rerun = load(prior_rerun / f"{i}.json")
        require(rerun["input_sha256"] == inputs[i]["text_sha256"] and rerun["prediction"] == job["prediction"],
                f"Boundary v2 independent archive mismatch: {i}")
        tuples = []
        for span, finding in zip(spans, findings):
            require(finding["aspect"] == span["aspect"] and 0 <= span["start"] < span["end"]
                    and inputs[i]["review_text"][span["start"]:span["end"]] == finding["evidence"],
                    f"Boundary v2 coordinates do not reconstruct evidence: {i}")
            tuples.append({k: finding[k] for k in ("aspect", "evidence")})
        detections[i] = tuples
    return scorer, config, ids, overall_ids, inputs, gold, predictions, old_results, detections


def model_files(root):
    tf_reports = {t: root / f"reports/baseline_v2/{t}_v2_metrics.json" for t in ("overall", "aspect")}
    bert_reports = {t: root / f"reports/transformer/klue_bert_{t}_metrics.json" for t in ("overall", "aspect")}
    tf_paths = {t: root / f"models/baseline_v2/{t}/best_{t}_v2.joblib" for t in tf_reports}
    bert_paths = {t: root / f"models/transformer/klue_bert/{t}/batch_32/best" for t in bert_reports}
    docs = [root / "src/models/baseline_v2_common.py", root / "src/models/transformer/common.py",
            root / "reports/transformer/transformer_vs_tfidf.md"]
    paths = [*docs, *tf_reports.values(), *tf_paths.values(), *bert_reports.values(),
             *(p / f for p in bert_paths.values() for f in ASSET_FILES)]
    return tf_reports, bert_reports, tf_paths, bert_paths, paths


def load_models(root, labels, files):
    import joblib
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tf_reports, bert_reports, tf_paths, bert_paths, _ = files
    sys.path.insert(0, str(root))
    module = __import__("src.models.baseline_v2_common", fromlist=["normalized_preprocessor"])
    encode = __import__("src.models.transformer.common", fromlist=["encode"]).encode

    tf, bert, settings = {}, {}, {}
    for task in ("overall", "aspect"):
        report = load(tf_reports[task])
        selected = report["candidates"][report["best"]]
        require(report["best"] == ("O-G1" if task == "overall" else "A-N1")
                and root / report["saved_model"] == tf_paths[task]
                and selected["config"]["input"] == "A", f"Unexpected baseline checkpoint selection: {task}")
        require(all(importlib.metadata.version(name) == value for name, value in report["versions"].items()),
                f"TF-IDF package-version mismatch: {task}")
        pipeline = joblib.load(tf_paths[task])
        tf[task] = pipeline
        vec, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["classifier"]
        expected_preprocessor = module.normalized_preprocessor if task == "aspect" else None
        require(vec.preprocessor is expected_preprocessor and list(vec.ngram_range) == selected["config"]["ngram"]
                and vec.analyzer == "char" and len(vec.vocabulary_) == selected["feature_count"]
                and list(clf.classes_) == labels and clf.class_weight == selected["actual_class_weights"],
                f"Serialized TF-IDF settings mismatch: {task}")
        settings[f"tfidf_{task}"] = {
            "artifact": str(tf_paths[task]), "report": str(tf_reports[task]), "selection": report["best"],
            "input": "review_text" if task == "overall" else "aspect + ' [SEP] ' + evidence",
            "training_config": selected["config"], "vectorizer": {
                "analyzer": vec.analyzer, "ngram_range": vec.ngram_range, "min_df": vec.min_df,
                "max_df": vec.max_df, "max_features": vec.max_features, "features": len(vec.vocabulary_),
                "use_idf": vec.use_idf, "smooth_idf": vec.smooth_idf, "norm": vec.norm,
                "lowercase": vec.lowercase, "sublinear_tf": vec.sublinear_tf, "dtype": str(vec.dtype),
                "custom_preprocessor": vec.preprocessor.__name__ if vec.preprocessor else None},
            "classifier": clf.get_params(), "classes": list(clf.classes_),
        }

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for task in ("overall", "aspect"):
        report = load(bert_reports[task])
        path = bert_paths[task]
        require(root / report["checkpoint"] == path and report["model_id"] == "klue/bert-base"
                and report["max_length"] == 128 and report["batch_size"] == 32,
                f"Unexpected KLUE-BERT checkpoint selection: {task}")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        model, info = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True, trust_remote_code=False, output_loading_info=True)
        require(not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
                and model.config.id2label == dict(enumerate(labels))
                and model.config.label2id == {s: i for i, s in enumerate(labels)} and tokenizer.is_fast
                and tokenizer.padding_side == tokenizer.truncation_side == "right",
                f"KLUE-BERT classifier contract mismatch: {task}")
        bert[task] = (model.cpu().eval(), tokenizer, report["max_length"], report["batch_size"])
        settings[f"klue_bert_{task}"] = {
            "artifact": str(path), "report": str(bert_reports[task]), "model_id": report["model_id"],
            "revision": report["revision"], "best_epoch": report["best_epoch"],
            "input": "text=review_text" if task == "overall" else "text=aspect, text_pair=evidence",
            "max_length": report["max_length"], "truncation": True, "batch_size": report["batch_size"],
            "dynamic_padding_multiple": 8, "tokenizer": type(tokenizer).__name__,
            "padding_side": tokenizer.padding_side, "truncation_side": tokenizer.truncation_side,
            "do_lower_case": tokenizer.do_lower_case, "id2label": model.config.id2label}
    return tf, bert, module.texts, encode, settings


def infer(inputs, tf, bert, tf_texts, encode):
    from threadpoolctl import threadpool_limits
    import torch
    from transformers import DataCollatorWithPadding

    results, elapsed = {}, {}
    for name in NEW:
        results[name], elapsed[name] = {}, {}
        for task, frame in inputs.items():
            started = time.perf_counter()
            if name == "tfidf":
                with threadpool_limits(limits=2):
                    predicted = tf[task].predict(tf_texts(frame, task, "A")).tolist()
            else:
                model, tokenizer, length, batch_size = bert[task]
                predicted = []
                collate = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
                with torch.inference_mode():
                    for pos in range(0, len(frame), batch_size):
                        chunk = frame.iloc[pos:pos + batch_size]
                        features = encode(tokenizer, chunk, task, truncation=True, max_length=length, padding=False)
                        batch = collate(
                            [{key: value[i] for key, value in features.items()} for i in range(len(chunk))])
                        logits = model(**batch).logits
                        require(list(logits.shape) == [len(chunk), 3] and bool(torch.isfinite(logits).all()),
                                f"Invalid logits: {name}/{task}")
                        predicted.extend(model.config.id2label[n] for n in logits.argmax(-1).tolist())
            require(len(predicted) == len(frame), f"Inference coverage mismatch: {name}/{task}")
            results[name][task] = predicted
            elapsed[name][task] = time.perf_counter() - started
    require(not torch.cuda.is_initialized(), "CUDA was initialized during CPU-only inference")
    return results, elapsed


def evaluated_predictions(scorer, archive, out, config, ids, overall_ids, inputs, predictions):
    # The archived scorer reads its ordinary job layout from a private temporary view.
    # The only in-memory extension is registering two names as overall/extract systems.
    with TemporaryDirectory(dir=out, prefix=".scoring-view-") as tmp:
        scorer.OUT = Path(tmp)
        (scorer.OUT / "data").symlink_to(archive / "data", target_is_directory=True)
        (scorer.OUT / "logs").symlink_to(archive / "logs", target_is_directory=True)
        for name in MODELS:
            if name in NEW:
                scorer.TASKS[name] = list(TASKS)
            for task, active in (("overall", overall_ids), ("extract", ids)):
                for rid in active:
                    target = scorer.OUT / scorer.job_name(name, task, rid)
                    if name in OLD:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.symlink_to(archive / scorer.job_name(name, task, rid))
                    else:
                        write(target, {"identity": scorer.job_identity(config, name, task, rid,
                               inputs[rid]["review_text"], []), "status": "success",
                               "prediction": predictions[name][task][rid]})
        scores = {name: scorer.evaluate(config, ids, name)[0] for name in MODELS}
        scorer.OUT = archive
    return scores


def paired_bootstrap(scorer, predictions, gold, ids, overall_ids, official):
    import numpy as np

    rng = np.random.default_rng(42)
    draws = {"overall": rng.integers(0, len(overall_ids), size=(10_000, len(overall_ids))),
             "extract": rng.integers(0, len(ids), size=(10_000, len(ids)))}
    replicates = {}
    y = [gold[rid]["overall"] for rid in overall_ids]
    labels = scorer.LABELS
    gold_pairs = [{(f["aspect"], f["sentiment"]) for f in gold[rid]["aspects"]} for rid in ids]
    gold_aspects = [{a for a, _ in row} for row in gold_pairs]

    def f1(counts):
        tp, fp, fn = np.moveaxis(counts, -1, 0)
        den = 2 * tp + fp + fn
        return np.divide(2 * tp, den, out=np.zeros_like(den, dtype=float), where=den != 0)

    for name, prediction in predictions.items():
        p = [prediction["overall"][i]["sentiment"] for i in overall_ids]
        counts = np.array([[(a == c and b == c, a != c and b == c, a == c and b != c)
                            for c in labels] for a, b in zip(y, p)], dtype=np.int64)
        overall_draws = draws["overall"]
        overall = f1(counts[overall_draws].sum(axis=1)).mean(axis=1)
        pair_sets = [{(f["aspect"], f["sentiment"]) for f in prediction["extract"][i]["findings"]}
                     for i in ids]
        aspect_sets = [{a for a, _ in row} for row in pair_sets]
        result = {METRICS[0]: overall}
        for key, truth, selected, universe in (
            (METRICS[1], gold_aspects, aspect_sets, scorer.ASPECTS),
            (METRICS[2], gold_pairs, pair_sets, [(a, s) for a in scorer.ASPECTS for s in labels]),
        ):
            row_counts = np.array([(len(a & b), len(b - a), len(a - b))
                                   for a, b in zip(truth, selected)], dtype=np.int64)
            extract_draws = draws["extract"]
            result[key] = f1(row_counts[extract_draws].sum(axis=1))
            require(abs(float(f1(row_counts.sum(axis=0))) - official[name][key]) < 1e-12,
                    "Vectorized bootstrap differs at original extract data")
            for row in range(10):
                sample = extract_draws[row]
                expected = scorer.set_metrics([truth[i] for i in sample], [selected[i] for i in sample], universe)
                require(abs(float(result[key][row]) - expected["micro"]["f1"]) < 1e-12,
                        "Bootstrap scorer mismatch on duplicate extract sample")
        require(abs(float(f1(counts.sum(axis=0)).mean()) - official[name][METRICS[0]]) < 1e-12,
                "Vectorized bootstrap differs at original overall data")
        for row in range(10):
            sample = overall_draws[row]
            require(abs(float(overall[row]) - scorer.class_metrics([y[i] for i in sample], [p[i] for i in sample])
                        ["macro_f1"]) < 1e-12, "Bootstrap scorer mismatch on duplicate overall sample")
        replicates[name] = result

    intervals = {}
    for name in MODELS[1:]:
        intervals[name] = {}
        for key in METRICS:
            diff = replicates[name][key] - replicates["koelectra"][key]
            lo, hi = np.quantile(diff, [0.025, 0.975], method="linear").tolist()
            intervals[name][key] = {"difference": official[name][key] - official["koelectra"][key],
                                    "lower_95": lo, "upper_95": hi}
    return {"seed": 42, "repetitions": 10000, "interval": "paired percentile",
            "sampling": "ordered review row indexes with replacement, duplicates retained",
            "review_counts": {"overall": len(overall_ids), "extract": len(ids)}, "against_koelectra": intervals}


def run(root, out):
    import pandas as pd

    ref = root / "models/llm_insight_prototype/dev68_three_model_actual_20261113_v2"
    need = ("config.json", "selection_manifest.json", "data/inputs.json", "data/gold_scoring_only.json",
            "data/targets.json", "dev68_runner.py", "main/metrics.json", "logs/attempts.jsonl")
    files = model_files(root)
    paths = [*(ref / name for name in need), *files[-1],
             *(p for name in OLD for task in TASKS for p in (ref / f"predictions/{name}/{task}").glob("*.json"))]
    missing = [str(p) for p in paths if not p.is_file()]
    dev = root / "data/processed/deliverable_reports/windows_review_tool_koelectra_offline_20261208/dev68/predictions"
    require(not missing, "Missing required files:\n" + "\n".join(missing))
    paths.extend(dev.glob("*.json"))
    checks = {p: file_hash(p) for p in paths}
    scorer, config, ids, overall_ids, inputs, gold, predictions, before, detections = original_preflight(root, ref, checks)
    label_order = scorer.LABELS
    require(sum(map(len, detections.values())) == 200, "Unexpected count of frozen extraction findings")
    common = [{"review_id": i, "findings": detections[i]} for i in ids]
    common_bytes = scorer.canonical(common).encode()
    common_sha = sha256(common_bytes).hexdigest()
    flat = [(i, f) for i in ids for f in detections[i]]
    full = pd.DataFrame({"review_text": [inputs[i]["review_text"] for i in overall_ids]})
    aspects = pd.DataFrame({"aspect": [f["aspect"] for _, f in flat], "aspect_text": [f["evidence"] for _, f in flat]})
    frames = {"overall": full, "aspect": aspects}
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (out / "common_boundary_v2_private.json").open("xb") as stream:
        stream.write(common_bytes)
    overall_sha = scorer.digest([{"review_id": i, "review_text": s} for i, s in zip(overall_ids, full.review_text)])
    tf, bert, tf_texts, encode, settings = load_models(root, label_order, files)
    write(out / "preflight.json", {"ids": ids, "overall_ids": overall_ids, "aspects": scorer.ASPECTS,
          "old_results_reproduced_before_inference": True, "frozen_config_fingerprint": config["fingerprint"],
          "overall_input_sha256": overall_sha, "frozen_detector_sha256": common_sha,
          "frozen_detector_rows": len(flat), "coordinate_and_archived_rerun_match": True,
          "artifact_hashes": {str(p): v for p, v in checks.items()}, "new_model_settings": settings})
    print("Preflight complete: all archives, original scores, models and input formats verified.", flush=True)
    new, elapsed = infer(frames, tf, bert, tf_texts, encode)
    for name in NEW:
        extract = {i: {"findings": []} for i in ids}
        for (rid, f), sentiment in zip(flat, new[name]["aspect"]):
            extract[rid]["findings"].append({**f, "sentiment": sentiment})
        predictions[name] = {"overall": {i: {"sentiment": s} for i, s in zip(overall_ids, new[name]["overall"])},
                             "extract": extract}
        require(scorer.digest([{"review_id": i, "findings": [
                   {k: f[k] for k in ("aspect", "evidence")} for f in extract[i]["findings"]]} for i in ids])
                == common_sha, f"Changed common detector evidence for {name}")

    scores = evaluated_predictions(scorer, ref, out, config, ids, overall_ids, inputs, predictions)
    for name in OLD:
        require(all(scores[name][t] == before[name][t] for t in TASKS), f"Archived scores diverged: {name}")
    for name in MODELS:
        require(scores[name]["overall"]["successful_reviews"] == 67
                and scores[name]["extract"]["successful_reviews"] == 68, f"Incomplete outcomes: {name}")
    for name in NEW:
        require(scores[name]["extract"]["aspect_presence"] == scores["koelectra"]["extract"]["aspect_presence"],
                f"Common detector score mismatch: {name}")
    points = {name: point_scores(s) for name, s in scores.items()}
    intervals = paired_bootstrap(scorer, predictions, gold, ids, overall_ids, points)
    require(all(file_hash(p) == value for p, value in checks.items()), "An original input or checkpoint changed")
    write(out / "predictions_private.json", [{"review_id": i,
          "predictions": {m: {t: predictions[m][t].get(i) for t in TASKS} for m in MODELS}} for i in ids])
    write(out / "scores.json", {"point_scores": points, "results": {name: {t: s[t] for t in TASKS}
           for name, s in scores.items()}, "original_scores_exact_match": True,
           "common_detector_match": True, "protected_inputs_unchanged": True})
    write(out / "bootstrap.json", intervals)
    write(out / "execution.json", {"python": sys.version, "python_executable": sys.executable,
           "packages": {n: importlib.metadata.version(n) for n in
                        ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "torch", "transformers", "tokenizers")},
           "new_inference_device": "CPU", "klue_bert_dtype": "float32", "gpu_used": False,
           "new_api_calls": 0, "new_training": False, "new_downloads": False, "test_accessed": False,
           "reused_predictions_from": list(OLD), "common_detector_inferred_again": False,
           "new_classifier_only_seconds_excluding_model_load": elapsed,
           "timing_comparison": "No full-pipeline runtime comparisons; all new extraction runs reuse detections.",
           "archived_model_settings": {m: config[m] for m in OLD}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")

    def guard(event, args):
        if event in {"socket.connect", "socket.getaddrinfo"}:
            raise PermissionError("Network is blocked for this experiment")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.fsdecode(args[0]).replace("\\", "/").lower()
            if "/validation/" in path or "/test/" in path or "_test.csv" in path:
                raise PermissionError("Final evaluation data is blocked")

    sys.addaudithook(guard)
    run(a.repo.resolve(), a.output.resolve())
