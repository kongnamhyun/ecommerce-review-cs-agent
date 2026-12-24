"""Build Train/Dev-only span extraction data without decoding Test review text."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    ASPECTS, BASE_SNAPSHOT, DERIVED, MODEL_ID, MODEL_REVISION, PUBLIC, ROOT,
    filtered_review_texts, load_tokenizer, match_annotation, sha256_file,
    token_span_for_annotation, tokenize_windows, write_json, write_jsonl,
)


def percentile(values, q):
    return float(np.percentile(np.asarray(values), q)) if values else 0.0


def main():
    if any(DERIVED.glob("*.jsonl")) or (PUBLIC / "experiment_config.json").exists():
        raise FileExistsError("Existing derived artifacts: validate/reuse them; do not rebuild blindly")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    DERIVED.mkdir(parents=True, exist_ok=True)
    frames = {}
    all_ids = set()
    for split in ("train", "dev"):
        frame = pd.read_csv(ROOT / f"data/model/aspect_sentiment_{split}.csv", dtype=str, keep_default_na=False)
        required = {"review_id", "aspect", "aspect_text", "aspect_sentiment", "model_split"}
        if not required.issubset(frame.columns) or set(frame.model_split) != {split}:
            raise ValueError(f"Unexpected {split} schema")
        if not set(frame.aspect) <= set(ASPECTS):
            raise ValueError("Unknown aspect")
        frames[split] = frame
        all_ids.update(frame.review_id)
    if set(frames["train"].review_id) & set(frames["dev"].review_id):
        raise ValueError("Train/Dev leakage")

    # Training archive contains both Train and Dev, never the held-out Test.
    import zipfile
    source_zip = ROOT / "Women's clothing data/Training/02.라벨링데이터/TL_쇼핑몰_01.패션_1-1.여성의류.zip"
    review_texts = {}
    with zipfile.ZipFile(source_zip) as archive:
        for name in archive.namelist():
            if not name.endswith(".json"):
                continue
            for record in json.loads(archive.read(name).decode("utf-8-sig")):
                rid = str(record["Index"])
                if rid in all_ids:
                    if rid in review_texts:
                        raise ValueError("Duplicate Training source ID")
                    review_texts[rid] = record["RawText"]
    assert set(review_texts) == all_ids
    assert frames["train"].review_id.nunique() == 13950
    assert frames["dev"].review_id.nunique() == 1550
    tokenizer = load_tokenizer()
    token_lengths = []
    character_lengths = []
    for review_id in sorted(set(frames["train"].review_id)):
        text = review_texts[review_id]
        character_lengths.append(len(text))
        token_lengths.append(len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]))
    p99 = percentile(token_lengths, 99)
    max_length = next((candidate for candidate in (128, 192, 256, 384, 512) if candidate >= p99), 512)
    stride = max_length // 4

    all_reviews = {"train": [], "dev": []}
    private_annotations = []
    initial_counts = {}
    for split, frame in frames.items():
        grouped = defaultdict(list)
        status_counts = Counter()
        for ordinal, row in enumerate(frame.to_dict("records")):
            match = match_annotation(review_texts[row["review_id"]], row["aspect_text"])
            status_counts[match["status"]] += 1
            annotation = {
                "annotation_id": f"{split}:{ordinal}",
                "source_ordinal": ordinal,
                "aspect": row["aspect"],
                "label_evidence": row["aspect_text"],
                "sentiment": row["aspect_sentiment"],
                **match,
            }
            grouped[row["review_id"]].append(annotation)
            private_annotations.append({"review_id": row["review_id"], "split": split, **annotation})
        for review_id in sorted(grouped, key=lambda value: int(value) if value.isdigit() else value):
            annotations = grouped[review_id]
            coordinate_resolved = all(item["start"] is not None for item in annotations)
            all_reviews[split].append({
                "review_id": review_id,
                "split": split,
                "review_text": review_texts[review_id],
                "coordinate_resolved": coordinate_resolved,
                "annotations": annotations,
            })
        initial_counts[split] = status_counts

    # Determine the longest gold token span from all uniquely located Train labels.
    train_span_lengths = []
    for review in all_reviews["train"]:
        if not review["coordinate_resolved"]:
            continue
        windows = [tokenizer(review["review_text"], truncation=False, return_offsets_mapping=True)]
        for annotation in review["annotations"]:
            candidates = token_span_for_annotation(windows, annotation["start"], annotation["end"])
            if candidates:
                train_span_lengths.append(min(item[3] for item in candidates))
    max_span_tokens = max(train_span_lengths) if train_span_lengths else 1
    max_span_tokens = min(max_span_tokens, max_length - 2)
    stride = max(stride, max_span_tokens - 1)

    audit = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "backbone_snapshot": str(BASE_SNAPSHOT.relative_to(ROOT)),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_fast": tokenizer.is_fast,
        "train_length_statistics": {
            "reviews": len(token_lengths),
            "characters_p50": percentile(character_lengths, 50),
            "characters_p95": percentile(character_lengths, 95),
            "characters_p99": percentile(character_lengths, 99),
            "characters_max": max(character_lengths),
            "tokens_p50": percentile(token_lengths, 50),
            "tokens_p95": percentile(token_lengths, 95),
            "tokens_p99": p99,
            "tokens_max": max(token_lengths),
        },
        "window_config": {"max_length": max_length, "stride": stride, "max_span_tokens": max_span_tokens},
        "gold_token_span_statistics": {
            "count": len(train_span_lengths),
            "p95": percentile(train_span_lengths, 95),
            "p99": percentile(train_span_lengths, 99),
            "max": max(train_span_lengths) if train_span_lengths else None,
        },
        "splits": {},
        "test_text_accessed": False,
    }

    manual_rows = []
    for split, reviews in all_reviews.items():
        usable = []
        excluded = []
        token_unrepresentable_annotations = 0
        span_constraint_annotations = 0
        window_count = 0
        supports = Counter()
        usable_supports = Counter()
        for review in reviews:
            for annotation in review["annotations"]:
                supports[annotation["aspect"]] += 1
            if not review["coordinate_resolved"]:
                review["usable"] = False
                review["exclusion_reason"] = "unresolved_annotation_location"
                excluded.append(review)
                manual_rows.append(review)
                continue
            windows = tokenize_windows(tokenizer, review["review_text"], max_length, stride)
            window_count += len(windows)
            representable = True
            for annotation in review["annotations"]:
                unrestricted = token_span_for_annotation(windows, annotation["start"], annotation["end"])
                constrained = token_span_for_annotation(windows, annotation["start"], annotation["end"], max_span_tokens)
                annotation["token_candidates"] = [list(item) for item in constrained]
                if not unrestricted:
                    token_unrepresentable_annotations += 1
                    representable = False
                elif not constrained:
                    span_constraint_annotations += 1
                    representable = False
            if not representable and split == "train":
                review["usable"] = False
                review["exclusion_reason"] = "token_or_window_unrepresentable_annotation"
                excluded.append(review)
                manual_rows.append(review)
                continue
            review["usable"] = True
            review["exclusion_reason"] = None
            usable.append(review)
            for annotation in review["annotations"]:
                usable_supports[annotation["aspect"]] += 1
        write_jsonl(DERIVED / f"{split}.jsonl", usable)
        write_jsonl(DERIVED / f"{split}_excluded.jsonl", excluded)
        audit["splits"][split] = {
            "total_reviews": len(reviews),
            "total_annotations": sum(len(review["annotations"]) for review in reviews),
            "match_status": dict(initial_counts[split]),
            "fully_coordinate_resolved_reviews": sum(review["coordinate_resolved"] for review in reviews),
            "usable_reviews": len(usable),
            "excluded_reviews": len(excluded),
            "usable_annotations": sum(len(review["annotations"]) for review in usable),
            "excluded_annotations": sum(len(review["annotations"]) for review in excluded),
            "annotation_coverage": sum(len(review["annotations"]) for review in usable) / sum(len(review["annotations"]) for review in reviews),
            "review_coverage": len(usable) / len(reviews),
            "token_unrepresentable_annotations": token_unrepresentable_annotations,
            "span_constraint_unrepresentable_annotations": span_constraint_annotations,
            "windows_for_resolved_reviews": window_count,
            "aspect_support_all": {aspect: supports[aspect] for aspect in ASPECTS},
            "aspect_support_usable": {aspect: usable_supports[aspect] for aspect in ASPECTS},
        }
    write_jsonl(DERIVED / "annotation_matches.jsonl", private_annotations)
    write_jsonl(DERIVED / "manual_review.jsonl", manual_rows)

    config = {
        "experiment": "koelectra_biaffine_span_baseline_v1",
        "seed": 42,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "backbone_snapshot": str(BASE_SNAPSHOT.relative_to(ROOT)),
        "aspects": ASPECTS,
        "architecture": {"type": "biaffine_globalpointer_style", "head_size": 64, "dropout": 0.1},
        "loss": "multilabel_categorical_crossentropy_over_valid_aspect_span_candidates",
        "decoding": {"threshold_probability": 0.5, "threshold_logit": 0.0, "duplicate_merge_key": ["aspect", "start", "end"], "duplicate_score": "max"},
        "window": audit["window_config"],
        "training": {"epochs": 3, "optimizer": "AdamW", "learning_rate": 2e-5, "weight_decay": 0.01, "warmup_ratio": 0.1, "effective_batch_size": 16, "micro_batch_size": 4, "gradient_accumulation": 4, "mixed_precision": "bf16", "gradient_clip": 1.0},
        "selection": {"primary": "dev_(aspect,start,end)_exact_micro_f1", "tie_break": ["lower_dev_loss", "earlier_epoch"]},
        "evaluation_subset": "all coordinate-resolved reviews; token/window-unrepresentable gold retained in Dev denominator",
        "test_access": False,
    }
    config["data_hashes"] = {
        "training_source_archive": sha256_file(source_zip),
        "aspect_train": sha256_file(ROOT / "data/model/aspect_sentiment_train.csv"),
        "aspect_dev": sha256_file(ROOT / "data/model/aspect_sentiment_dev.csv"),
        "derived_train": sha256_file(DERIVED / "train.jsonl"),
        "derived_dev": sha256_file(DERIVED / "dev.jsonl"),
    }
    config["fingerprint"] = __import__("hashlib").sha256(json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    write_json(PUBLIC / "data_audit.json", audit)
    write_json(PUBLIC / "experiment_config.json", config)

    lines = [
        "# 원문 리뷰 속성·근거 추출 데이터 구축 보고서", "",
        "AI Hub Training에서 만든 기존 review_id Train/Dev split만 사용했다. Test 원문은 decode·분석하지 않았다.", "",
        "|split|전체 리뷰|전체 주석|사용 리뷰|사용 주석|리뷰 커버리지|주석 커버리지|", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "dev"):
        item = audit["splits"][split]
        lines.append(f"|{split}|{item['total_reviews']:,}|{item['total_annotations']:,}|{item['usable_reviews']:,}|{item['usable_annotations']:,}|{item['review_coverage']:.2%}|{item['annotation_coverage']:.2%}|")
    lines += ["", "매칭 상태:", "", "|split|exact unique|normalized unique|multiple|unmatched|token/window 불가|", "|---|---:|---:|---:|---:|---:|"]
    for split in ("train", "dev"):
        item = audit["splits"][split]
        status = item["match_status"]
        lines.append(f"|{split}|{status.get('exact_unique',0):,}|{status.get('normalized_unique',0):,}|{status.get('multiple',0):,}|{status.get('unmatched',0):,}|{item['token_unrepresentable_annotations'] + item['span_constraint_unrepresentable_annotations']:,}|")
    lines += [
        "", f"Train token 길이 p99={p99:.1f}, max={max(token_lengths)}를 확인해 max_length={max_length}, stride={stride}를 고정했다.",
        f"확정 Train 근거의 token 길이 최대값에 따라 max_span_tokens={max_span_tokens}로 고정했다.",
        "", "위치 미확정 리뷰는 전체 제외한다. 토큰 표현 불가 리뷰는 Train에서만 제외하고 Dev 정답과 평가 분모는 모두 유지한다.",
        "정규화 매칭은 공백 run별 원문 범위를 보존해 역매핑하고, 원문 substring을 다시 정규화한 round-trip이 라벨 표현과 같은 경우만 확정했다.",
        "파생 JSONL에는 원문과 원래 라벨 표현이 포함되므로 Git 제외 경로에 저장했다. 공개 보고서에는 집계만 포함한다.",
    ]
    (PUBLIC / "data_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"built": True, "audit": audit, "config": config}, ensure_ascii=False))


if __name__ == "__main__":
    main()
