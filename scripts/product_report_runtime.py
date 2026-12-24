"""Reuse the frozen analysis engine with a locally installed CPU checkpoint."""

import ast
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
from types import ModuleType
from zoneinfo import ZoneInfo


MODEL_FILES = (
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.txt",
)


def load_portable_reference(path):
    """Skip the archived standalone CLI's Unix lock import.

    The CSV runner manages its own new output directory. It never runs the
    archived CLI or uses its lock, so all of the analysis functions can stay
    byte-for-byte in the archived source.
    """
    tree = ast.parse(path.read_bytes(), filename=str(path))
    unix_imports = [node for node in tree.body if isinstance(node, ast.Import)
                    and any(alias.name == "fcntl" for alias in node.names)]
    if len(unix_imports) != 1:
        raise RuntimeError("REFERENCE_UNIX_IMPORT_CHANGED")
    imported = unix_imports[0]
    imported.names = [alias for alias in imported.names if alias.name != "fcntl"]
    if not imported.names:
        tree.body.remove(imported)
    module = ModuleType("product_analysis_adapter")
    module.__file__ = str(path)
    exec(compile(tree, str(path), "exec"), vars(module))
    return module


def checkpoint_setting(settings_path):
    settings = json.loads(settings_path.read_bytes())
    if (not isinstance(settings, dict) or set(settings) != {"koelectra_checkpoint"}
            or not isinstance(settings["koelectra_checkpoint"], str)
            or not settings["koelectra_checkpoint"].strip()):
        raise ValueError("설정 JSON의 koelectra_checkpoint에 모델 폴더를 지정해 주세요.")
    return (settings_path.parent / settings["koelectra_checkpoint"]).resolve()


def check_cpu_environment(packages, *, needs_quota=False):
    versions = packages.copy()
    if os.name == "nt":
        versions["torch"] = "2.6.0+cpu"
        if needs_quota:
            # The existing daily quota policy uses Pacific time on all platforms.
            ZoneInfo("America/Los_Angeles")
    try:
        versions_match = all(importlib.metadata.version(name) == version for name, version in versions.items())
    except importlib.metadata.PackageNotFoundError:
        versions_match = False
    if not versions_match:
        raise RuntimeError("LOCAL_MODEL_ENVIRONMENT_MISMATCH")


def configure_local_checkpoint(baseline, reference, protected, root, settings_path):
    checkpoint = checkpoint_setting(settings_path)
    check_cpu_environment(reference["packages"], needs_quota=True)
    assets = {
        baseline.PREVIOUS / "ko_adapter.py": root / baseline.PREVIOUS.relative_to(baseline.ROOT) / "ko_adapter.py",
        baseline.QUOTA: root / baseline.QUOTA.relative_to(baseline.ROOT),
    }
    # Archived path keys use POSIX separators, including on Windows.
    archived_checkpoint = PurePosixPath(reference["koelectra"]["overall"])
    assets.update({archived_checkpoint / name: checkpoint / name for name in MODEL_FILES})
    for original, local in assets.items():
        key = original.as_posix()
        expected = protected.get(key)
        if not local.is_file():
            raise ValueError(f"필요한 로컬 분석 파일이 없습니다. {local}")
        baseline.require(expected and baseline.sha(local) == expected["sha256"],
                         "REFERENCE_WEIGHTS_OR_ADAPTER_CHANGED")

    baseline.PREVIOUS = root / baseline.PREVIOUS.relative_to(baseline.ROOT)
    baseline.QUOTA = assets[baseline.QUOTA]
    baseline.ROOT = root
    return {"overall": str(checkpoint), "device": reference["koelectra"]["device"],
            "dtype": reference["koelectra"]["dtype"], "threads": reference["koelectra"]["threads"],
            "interop_threads": reference["koelectra"]["interop_threads"],
            "batch_size": reference["koelectra"]["batch_size"],
            "overall_max_length": reference["koelectra"]["overall_max_length"],
            "label_order": reference["koelectra"]["label_order"]}


class GeminiAspectExtractor:
    """Run attribute extraction through the existing payload, validator and journal."""

    def __init__(self, baseline, config, *, wait, client=None):
        self.baseline = baseline
        self.config = config
        self.client = baseline.Client(config, wait) if client is None else client

    def extract(self, row):
        baseline, config = self.baseline, self.config
        text = row["model_text"]
        saved = baseline.gem_job(config, self.client, row["review_id"], baseline.extraction_payload(config, text),
                                 lambda value: baseline.parse_extraction(config, value, text))
        version = saved.get("model_version")
        baseline.require(saved["status"] == "success" and isinstance(version, str)
                         and version.startswith(baseline.MODEL), "EXTRACTION_MODEL_OR_STATUS_MISMATCH")

    def aggregate(self, rows):
        return self.baseline.aggregate(self.config, rows)
