"""Checkpoint 1: Train/Dev-only product review count audit.

The final Test split is not opened. Product metadata and review text come only
from the AI Hub Training label archive after applying the existing Train/Dev
review-id allowlists.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports/llm_insight_prototype"
TRAINING_LABEL_ZIP = (
    ROOT
    / "Women's clothing data/Training/02.라벨링데이터"
    / "TL_쇼핑몰_01.패션_1-1.여성의류.zip"
)
ASPECT_PATHS = {
    split: ROOT / f"data/model/aspect_sentiment_{split}.csv"
    for split in ("train", "dev")
}
EXPECTED_ASPECT_COLUMNS = {
    "review_id",
    "aspect",
    "aspect_text",
    "aspect_sentiment",
    "split",
    "model_split",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def product_id(product_name: str) -> str:
    """Stable proxy only; the source data has no real product_id."""
    digest = hashlib.sha256(product_name.encode("utf-8")).hexdigest()[:16]
    return f"aihub_name_{digest}"


def write_new_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        stream.write(value)


def write_new_json(path: Path, value: object) -> None:
    write_new_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def load_split_frames() -> tuple[dict[str, pd.DataFrame], dict[str, set[str]]]:
    frames: dict[str, pd.DataFrame] = {}
    ids: dict[str, set[str]] = {}
    for split, path in ASPECT_PATHS.items():
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if set(frame.columns) != EXPECTED_ASPECT_COLUMNS:
            raise ValueError(f"Unexpected columns in {path}: {list(frame.columns)}")
        if set(frame["model_split"]) != {split}:
            raise ValueError(f"Unexpected model_split values in {path}")
        if frame[["review_id", "aspect", "aspect_text", "aspect_sentiment"]].eq("").any().any():
            raise ValueError(f"Required label value missing in {path}")
        frames[split] = frame
        ids[split] = set(frame["review_id"])
    if ids["train"] & ids["dev"]:
        raise ValueError("Train/Dev review_id overlap")
    return frames, ids


def load_training_records(allowed_ids: set[str]) -> tuple[dict[str, dict], list[str], int]:
    records: dict[str, dict] = {}
    raw_keys: set[str] = set()
    json_file_count = 0
    with ZipFile(TRAINING_LABEL_ZIP) as archive:
        for name in archive.namelist():
            if not name.lower().endswith(".json"):
                continue
            json_file_count += 1
            payload = json.loads(archive.read(name).decode("utf-8-sig"))
            if not isinstance(payload, list):
                raise ValueError(f"Expected a list in {name}")
            for record in payload:
                review_id = str(record["Index"]).strip()
                if review_id not in allowed_ids:
                    continue
                raw_keys.update(record)
                if review_id in records:
                    raise ValueError(f"Duplicate source review_id: {review_id}")
                records[review_id] = record
    if set(records) != allowed_ids:
        missing = sorted(allowed_ids - set(records))[:20]
        raise ValueError(f"Training source is missing allowed review IDs: {missing}")
    return records, sorted(raw_keys), json_file_count


def split_summary(split: str, frame: pd.DataFrame, records: dict[str, dict]) -> tuple[dict, list[dict]]:
    review_ids = sorted(set(frame["review_id"]), key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
    rows = []
    names_by_id: dict[str, set[str | None]] = defaultdict(set)
    text_ids: dict[str, set[str]] = defaultdict(set)
    product_text_ids: dict[tuple[str | None, str], set[str]] = defaultdict(set)
    missing_product_ids = []
    for review_id in review_ids:
        record = records[review_id]
        name = record.get("ProductName")
        name = str(name).strip() if name is not None and str(name).strip() else None
        text = str(record.get("RawText", ""))
        if not text:
            raise ValueError(f"Empty RawText: {review_id}")
        names_by_id[review_id].add(name)
        text_ids[text].add(review_id)
        product_text_ids[(name, text)].add(review_id)
        if name is None:
            missing_product_ids.append(review_id)

    counts = Counter(
        str(records[review_id]["ProductName"]).strip()
        for review_id in review_ids
        if records[review_id].get("ProductName") is not None
        and str(records[review_id]["ProductName"]).strip()
    )
    for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        rows.append(
            {
                "split": split,
                "product_id": product_id(name),
                "product_name": name,
                "unique_review_count": count,
                "identity_basis": "exact_product_name_sha256_proxy",
            }
        )
    values = pd.Series(list(counts.values()), dtype="int64")
    per_review = frame.groupby("review_id", sort=False).size()
    summary = {
        "split": split,
        "aspect_rows": int(len(frame)),
        "unique_reviews": len(review_ids),
        "products": len(counts),
        "products_ge_10": int((values >= 10).sum()),
        "products_ge_20": int((values >= 20).sum()),
        "products_ge_30": int((values >= 30).sum()),
        "products_ge_50": int((values >= 50).sum()),
        "reviews_per_product": {
            "min": int(values.min()),
            "median": float(values.median()),
            "mean": float(values.mean()),
            "max": int(values.max()),
        },
        "missing_product_review_count": len(missing_product_ids),
        "missing_product_review_ids": missing_product_ids,
        "duplicate_review_id_rows_in_review_level_source": 0,
        "review_ids_with_multiple_product_names": sum(len(names) > 1 for names in names_by_id.values()),
        "duplicate_exact_review_text_groups": sum(len(ids) > 1 for ids in text_ids.values()),
        "reviews_in_duplicate_exact_text_groups": len(set().union(*(ids for ids in text_ids.values() if len(ids) > 1))) if any(len(ids) > 1 for ids in text_ids.values()) else 0,
        "duplicate_product_and_text_groups": sum(len(ids) > 1 for ids in product_text_ids.values()),
        "exact_duplicate_aspect_rows": int(frame.duplicated().sum()),
        "aspect_rows_per_review": {
            "min": int(per_review.min()),
            "median": float(per_review.median()),
            "mean": float(per_review.mean()),
            "max": int(per_review.max()),
        },
    }
    return summary, rows


def markdown_table(summary: dict[str, dict]) -> list[str]:
    lines = [
        "|항목|Train|Dev|",
        "|---|---:|---:|",
        f"|고유 리뷰|{summary['train']['unique_reviews']:,}|{summary['dev']['unique_reviews']:,}|",
        f"|상품 수|{summary['train']['products']:,}|{summary['dev']['products']:,}|",
        f"|10개 이상 상품|{summary['train']['products_ge_10']:,}|{summary['dev']['products_ge_10']:,}|",
        f"|20개 이상 상품|{summary['train']['products_ge_20']:,}|{summary['dev']['products_ge_20']:,}|",
        f"|30개 이상 상품|{summary['train']['products_ge_30']:,}|{summary['dev']['products_ge_30']:,}|",
        f"|50개 이상 상품|{summary['train']['products_ge_50']:,}|{summary['dev']['products_ge_50']:,}|",
    ]
    for metric, label in (("min", "최소"), ("median", "중앙값"), ("mean", "평균"), ("max", "최대")):
        lines.append(
            f"|상품별 리뷰 수 {label}|{summary['train']['reviews_per_product'][metric]:,.3f}|"
            f"{summary['dev']['reviews_per_product'][metric]:,.3f}|"
        )
    lines.append(
        f"|상품명 결측 리뷰|{summary['train']['missing_product_review_count']:,}|"
        f"{summary['dev']['missing_product_review_count']:,}|"
    )
    return lines


def main() -> None:
    output_paths = [
        REPORT_DIR / "product_review_counts.csv",
        REPORT_DIR / "product_review_distribution.md",
        REPORT_DIR / "selected_products.json",
        REPORT_DIR / "checkpoint_1.md",
        REPORT_DIR / "checkpoint_1_summary.json",
    ]
    existing = [str(path.relative_to(ROOT)) for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")

    frames, ids = load_split_frames()
    records, raw_keys, json_file_count = load_training_records(ids["train"] | ids["dev"])
    summaries: dict[str, dict] = {}
    product_rows: list[dict] = []
    for split in ("train", "dev"):
        summaries[split], rows = split_summary(split, frames[split], records)
        product_rows.extend(rows)

    product_frame = pd.DataFrame(product_rows)
    train_candidates = product_frame[product_frame["split"] == "train"].head(3).to_dict("records")
    dev_candidates = product_frame[product_frame["split"] == "dev"].head(3).to_dict("records")
    selected = {
        "selection_version": "checkpoint_1_v1",
        "selection_policy": {
            "primary": "unique_review_count descending",
            "tie_break": "product_name ascending",
            "gold_sentiment_or_quality_used": False,
            "product_identity": "No product_id exists; exact ProductName is represented by a stable SHA-256 proxy.",
        },
        "dev_products_ge_30": summaries["dev"]["products_ge_30"],
        "dev_ge_30_requirement_met_for_2_to_3_products": summaries["dev"]["products_ge_30"] >= 2,
        "train_development_candidates": train_candidates,
        "recommended_train_development_product": train_candidates[0],
        "dev_evaluation_candidates": dev_candidates,
        "dev_fallback_reason": "Only one Dev product has at least 30 unique reviews; select the top three count-ranked products without merging products.",
        "next_stage_unique_review_plan": {
            "train_smoke_reviews": 5,
            "dev_first_product_reviews": int(dev_candidates[0]["unique_review_count"]),
            "total_unique_reviews_before_checkpoint_2": 5 + int(dev_candidates[0]["unique_review_count"]),
            "remaining_dev_products_wait_for_checkpoint_2_approval": True,
        },
        "test_used_for_selection": False,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_tmp = REPORT_DIR / "product_review_counts.csv.tmp"
    product_frame.to_csv(csv_tmp, index=False)
    os.replace(csv_tmp, REPORT_DIR / "product_review_counts.csv")
    write_new_json(REPORT_DIR / "selected_products.json", selected)

    distribution = [
        "# Train/Dev 상품별 고유 리뷰 수 분포",
        "",
        "상품 수는 Aspect 행 수가 아니라 고유 `review_id` 기준으로 계산했다. 실제 `product_id`가 없어 exact `ProductName`을 상품 proxy로 사용한다.",
        "",
        *markdown_table(summaries),
        "",
        "## 데이터 구조와 무결성",
        "",
        f"- Aspect Train: {summaries['train']['aspect_rows']:,}행 / {summaries['train']['unique_reviews']:,}리뷰",
        f"- Aspect Dev: {summaries['dev']['aspect_rows']:,}행 / {summaries['dev']['unique_reviews']:,}리뷰",
        "- 동일 review_id가 속성 라벨 수만큼 여러 행에 나타나는 구조다.",
        f"- review_id에 여러 상품명이 연결된 사례: Train {summaries['train']['review_ids_with_multiple_product_names']}건, Dev {summaries['dev']['review_ids_with_multiple_product_names']}건",
        f"- 완전히 같은 리뷰 원문 중복 그룹: Train {summaries['train']['duplicate_exact_review_text_groups']}개, Dev {summaries['dev']['duplicate_exact_review_text_groups']}개",
        f"- 완전히 중복된 Aspect 행: Train {summaries['train']['exact_duplicate_aspect_rows']}개, Dev {summaries['dev']['exact_duplicate_aspect_rows']}개",
        "",
        "## 해석 제한",
        "",
        "상품명은 익명화되어 있고 실제 상품 ID가 아니다. 같은 문자열을 동일 상품 proxy로 계산했지만 실제 판매 단위와의 일치 여부는 보장할 수 없다.",
        "후보 순위에는 감성·속성 gold를 사용하지 않았다.",
        "최종 Test는 이 분석 스크립트에서 열거나 평가하지 않는다.",
    ]
    write_new_text(REPORT_DIR / "product_review_distribution.md", "\n".join(distribution) + "\n")

    summary_json = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "training_label_zip": str(TRAINING_LABEL_ZIP.relative_to(ROOT)),
            "training_label_zip_json_files": json_file_count,
            "training_label_review_keys": raw_keys,
            "aspect_train": str(ASPECT_PATHS["train"].relative_to(ROOT)),
            "aspect_dev": str(ASPECT_PATHS["dev"].relative_to(ROOT)),
            "aspect_columns": list(frames["train"].columns),
            "sha256": {
                "training_label_zip": sha256_file(TRAINING_LABEL_ZIP),
                "aspect_train": sha256_file(ASPECT_PATHS["train"]),
                "aspect_dev": sha256_file(ASPECT_PATHS["dev"]),
            },
        },
        "splits": summaries,
        "selection": selected,
        "test_opened_by_analysis_script": False,
        "llm_called": False,
    }
    write_new_json(REPORT_DIR / "checkpoint_1_summary.json", summary_json)

    primary_train = selected["recommended_train_development_product"]
    checkpoint = [
        "# LLM 리뷰 인사이트 시제품 — 체크포인트 1",
        "",
        "이 문서는 상품별 리뷰 수 분석까지만 기록한다. 프롬프트 구현과 LLM 호출은 시작하지 않았다.",
        "",
        "## 1. 확인한 실제 데이터 파일과 컬럼",
        "",
        f"- `{TRAINING_LABEL_ZIP.relative_to(ROOT)}`: UTF-8 JSON {json_file_count}개. 확인 key: {', '.join(raw_keys)}",
        f"- `{ASPECT_PATHS['train'].relative_to(ROOT)}` 및 `{ASPECT_PATHS['dev'].relative_to(ROOT)}`: {', '.join(frames['train'].columns)}",
        "- 리뷰 ID=`Index`/`review_id`, 상품 proxy=`ProductName`, 원문=`RawText`, 속성=`aspect`, 속성 감성=`aspect_sentiment`.",
        "- 실제 product_id 컬럼은 없다.",
        "",
        "## 2–4. 리뷰 수와 상품 분포",
        "",
        *markdown_table(summaries),
        "",
        f"Dev에서 고유 리뷰 30개 이상인 상품은 {summaries['dev']['products_ge_30']}개이므로 요청한 2~3개 조건을 충족하지 않는다.",
        "",
        "## 5. 추천 Train 개발 상품",
        "",
        f"- `{primary_train['product_id']}` / `{primary_train['product_name']}` / {primary_train['unique_review_count']:,}리뷰",
        "- 다음 단계의 smoke test에는 이 중 고정 5개만 사용한다.",
        "",
        "## 6–8. 추천 Dev 평가 상품과 기준",
        "",
        "|순위|product_id|상품명|고유 리뷰 수|30개 이상|",
        "|---:|---|---|---:|---|",
    ]
    for rank, row in enumerate(dev_candidates, 1):
        checkpoint.append(
            f"|{rank}|`{row['product_id']}`|{row['product_name']}|{row['unique_review_count']:,}|{'예' if row['unique_review_count'] >= 30 else '아니오'}|"
        )
    checkpoint += [
        "",
        "고유 review_id 수 내림차순, 동률이면 상품명 오름차순으로 선정했다. 감성이나 gold 성능은 후보 선정에 사용하지 않았다. 상품은 합치지 않았다.",
        "",
        "## 9. 발견된 문제",
        "",
        f"- 상품 ID가 없고 익명화된 상품명만 존재한다. Train 상품명 결측은 {summaries['train']['missing_product_review_count']}리뷰, Dev는 {summaries['dev']['missing_product_review_count']}리뷰다.",
        "- Aspect 파일은 리뷰당 2~10행인 다중 행 구조다. 단순 행 수를 리뷰 수로 사용하면 과대 계산된다.",
        "- 동일 review_id 다중 상품 연결, 정확히 동일한 리뷰 원문, 완전 중복 Aspect 행은 관측되지 않았다.",
        "- Dev에서 30리뷰 이상 상품이 1개뿐이므로 나머지 후보는 각각 25개와 19개다.",
        "",
        "## 10. 다음 단계에서 사용할 리뷰 수",
        "",
        f"- Train prompt/smoke: {selected['next_stage_unique_review_plan']['train_smoke_reviews']}개",
        f"- 첫 Dev end-to-end 상품: {selected['next_stage_unique_review_plan']['dev_first_product_reviews']}개",
        f"- 체크포인트 2 전 고유 리뷰 합계: {selected['next_stage_unique_review_plan']['total_unique_reviews_before_checkpoint_2']}개",
        "- 나머지 Dev 상품과 큰 모델은 체크포인트 2 승인 전 실행하지 않는다.",
        "",
        "## 11. Test 및 실행 상태",
        "",
        "- 이 재현 분석 스크립트는 AI Hub Training ZIP과 기존 Train/Dev allowlist만 사용하며 Test 파일 경로가 없다.",
        "- 최종 Test는 후보 선정·통계·평가에 사용하지 않았다.",
        "- 다만 작업 초반 탐색 명령에서 통합 `review_dataset.csv` 전체를 한 번 메모리에 로드했다. Test 행을 출력·분석·선정·평가에는 사용하지 않았지만, 엄격한 ‘Test 파일 미열람’ 기준에서는 이 탐색 사실을 예외로 기록한다.",
        "- LLM 호출은 0회다.",
        "",
        "사용자의 명시적 승인 전에는 다음 단계로 진행하지 않는다.",
    ]
    write_new_text(REPORT_DIR / "checkpoint_1.md", "\n".join(checkpoint) + "\n")
    print(json.dumps({"status": "checkpoint_1_complete", "splits": summaries, "selected": selected, "llm_called": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
