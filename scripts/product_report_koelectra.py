"""Offline inference using the frozen Dev68 KoELECTRA pipeline."""

from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import PurePosixPath
import time

from product_report_runtime import MODEL_FILES, check_cpu_environment, checkpoint_setting


REFERENCE = "models/llm_insight_prototype/dev68_three_model_actual_20261113_v2"
FROZEN_FILES = {
    "config.json": "5a7514dec7e8f7dbed05d4fe2fbad28035a5e237473bb64ed155963d0e2a7efe",
    "protected_before.json": "c02fafeda68fbb69d9278be815c2a9aa82bbc71ca053889be1f8727d3d6279c7",
}
BOUNDARY_CONFIG = "reports/aspect_extraction_v2/experiment_config.json"


def file_sha(path):
    if not path.is_file():
        raise ValueError(f"필요한 로컬 분석 파일이 없습니다. {path}")
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_config(root, settings_path=None):
    ref_dir = root / REFERENCE
    for name, digest in FROZEN_FILES.items():
        if file_sha(ref_dir / name) != digest:
            raise RuntimeError("DEV68_REFERENCE_CHANGED")
    reference = json.loads((ref_dir / "config.json").read_bytes())
    protected = json.loads((ref_dir / "protected_before.json").read_bytes())
    check_cpu_environment(reference["packages"])
    archived_root = PurePosixPath(reference["root"])

    def check_model_file(relative, local):
        frozen_name = str(archived_root / relative)
        if file_sha(local) != protected[frozen_name]["sha256"]:
            raise RuntimeError("DEV68_MODEL_OR_SOURCE_CHANGED")

    paths = {}
    for key in ("overall", "sentiment", "extractor"):
        relative = PurePosixPath(reference["koelectra"][key]).relative_to(archived_root)
        local = checkpoint_setting(settings_path) if key == "overall" and settings_path else root / relative
        if key == "extractor":
            check_model_file(relative, local)
        else:
            for name in MODEL_FILES:
                check_model_file(relative / name, local / name)
        paths[key] = str(local)

    check_model_file(BOUNDARY_CONFIG, root / BOUNDARY_CONFIG)
    boundary = json.loads((root / BOUNDARY_CONFIG).read_bytes())
    base = PurePosixPath(boundary["backbone_snapshot"])
    for name in ("config.json", "pytorch_model.bin", "tokenizer_config.json", "vocab.txt"):
        check_model_file(base / name, root / base / name)
    # Transformers prefers these files in some layouts. The evaluated revision
    # had neither, so reject an additional file capable of changing the loader.
    for name in ("model.safetensors", "model.safetensors.index.json", "tokenizer.json",
                 "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"):
        if (root / base / name).exists():
            raise RuntimeError("DEV68_BACKBONE_HAS_UNVERIFIED_FILES")
    source = PurePosixPath("src/models/aspect_extraction_v2")
    for name in ("__init__.py", "common.py", "train.py"):
        check_model_file(source / name, root / source / name)
    if file_sha(ref_dir / "ko_adapter.py") != reference["ko_adapter_sha256"]:
        raise RuntimeError("DEV68_CPU_ADAPTER_CHANGED")
    return {"koelectra": {**reference["koelectra"], **paths}, "defs": reference["defs"],
            "label_order": reference["koelectra"]["label_order"],
            "dev68_fingerprint": reference["fingerprint"], "boundary_fingerprint": boundary["fingerprint"]}


def load_adapter(root, config, output):
    source = root / REFERENCE / "ko_adapter.py"
    spec = importlib.util.spec_from_file_location("frozen_dev68_ko_adapter", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KoAdapter(root, config, output)


def infer(root, config, output, rows):
    """Yield the archived CPU adapter's outputs. Rows carry only ID and text."""
    adapter = load_adapter(root, config, output)
    try:
        for rid, text in rows:
            for task in ("overall", "extract"):
                started = time.perf_counter()
                prediction, metadata = adapter.predict(task, text)
                yield rid, task, prediction, metadata, time.perf_counter() - started
    finally:
        adapter.close()


def identity(config, row):
    return {"fingerprint": config["fingerprint"], "review_id": row["review_id"],
            "model_text_sha256": row["model_text_sha256"]}


def analyze_product(root, baseline, config, rows):
    source = {row["review_id"]: row for row in rows}
    for rid, task, prediction, metadata, seconds in infer(
        root, config, baseline.OUT, ((row["review_id"], row["model_text"]) for row in rows),
    ):
        baseline.save(f"predictions/koelectra/{task}/{rid}.json",
                      {"identity": identity(config, source[rid]), "status": "success",
                       "prediction": prediction, "metadata": metadata, "seconds": seconds}, True)
        print(baseline.canon({"KoELECTRA_success": task, "review_id": rid}), flush=True)
    return aggregate_saved(baseline, config, rows)


def aggregate_saved(baseline, config, rows):
    """Build the existing renderer's review-count and verified-finding fields."""
    overall = Counter()
    truncated = 0
    verified = []
    aspect_ids = {aspect: {s: set() for s in config["label_order"]} for aspect in config["defs"]}
    for row in rows:
        rid = row["review_id"]
        paths = [baseline.OUT / f"predictions/koelectra/{task}/{rid}.json" for task in ("overall", "extract")]
        whole, extraction = (baseline.load(path) for path in paths)
        baseline.require(all(job["identity"] == identity(config, row) and job["status"] == "success"
                             and job["metadata"]["device"] == "cpu" for job in (whole, extraction)),
                         "OFFLINE_SAVED_PREDICTION_MISMATCH")
        sentiment = whole["prediction"]["sentiment"]
        baseline.require(sentiment in config["label_order"], "OFFLINE_SENTIMENT_INVALID")
        overall[sentiment] += 1
        truncated += whole["metadata"]["truncated"]
        for index, finding in enumerate(extraction["prediction"]["findings"]):
            aspect, sentiment, quote = (finding[key] for key in ("aspect", "sentiment", "evidence"))
            check = baseline.support.evidence_check(row["model_text"], quote)
            baseline.require(check["valid"] and aspect in aspect_ids and sentiment in aspect_ids[aspect],
                             "OFFLINE_EXTRACTED_EVIDENCE_INVALID")
            fid = "F" + baseline.digest([rid, index, aspect, sentiment, quote])[:14]
            verified.append({"finding_id": fid, "review_id": rid, "aspect": aspect, "sentiment": sentiment,
                             "quote": quote, "quote_validation": check})
            aspect_ids[aspect][sentiment].add(rid)
    return {
        "overall": {"counts": {s: overall[s] for s in config["label_order"]},
                    "successful_reviews": sum(overall.values()), "truncated_reviews": truncated},
        "extraction_successful_reviews": len(rows),
        "verified_findings": verified, "rejected_findings": [],
        "aspect_counts": [
            {"aspect": aspect, "mentioned_reviews": len(set().union(*ids.values())),
             **{s: len(rids) for s, rids in ids.items()},
             "sentiment_review_ids": {s: sorted(rids) for s, rids in ids.items()}}
            for aspect, ids in aspect_ids.items()
        ],
    }
