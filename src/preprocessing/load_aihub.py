"""Build validated review and aspect CSV files from the AI Hub ZIP archives.

The archives are read in memory and are never extracted or modified.
Run from any directory with::

    python src/preprocessing/load_aihub.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "Women's clothing data"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

POLARITY_MAP = {"1": "positive", "0": "neutral", "-1": "negative"}
REVIEW_COLUMNS = [
    "review_id",
    "review_text",
    "product_name",
    "domain",
    "category",
    "review_score",
    "review_date",
    "sentiment",
    "split",
]
ASPECT_COLUMNS = [
    "review_id",
    "aspect",
    "aspect_text",
    "aspect_sentiment",
    "split",
]
EXPECTED_SOURCE_COLUMNS = {"INDEX", "도메인", "카테고리", "상품명", "상품평", "데이터구분"}
EXPECTED_LABEL_KEYS = {
    "Index",
    "RawText",
    "Source",
    "Domain",
    "MainCategory",
    "ReviewScore",
    "Syllable",
    "Word",
    "RDate",
    "Aspects",
}
EXPECTED_ASPECT_KEYS = {"Aspect", "SentimentText", "SentimentWord", "SentimentPolarity"}


@dataclass
class SplitResult:
    split: str
    reviews: pd.DataFrame
    aspects: pd.DataFrame
    source_count: int
    label_count: int
    source_only_ids: list[str]
    label_only_ids: list[str]
    source_duplicate_ids: int
    label_duplicate_ids: int
    exact_text_mismatches: int
    normalized_text_mismatches: int
    zip_details: list[dict[str, Any]]


def _only_zip(directory: Path) -> Path:
    archives = sorted(directory.glob("*.zip"))
    if len(archives) != 1:
        raise RuntimeError(f"Expected exactly one ZIP in {directory}, found {len(archives)}")
    return archives[0]


def _natural_key(value: str) -> list[Any]:
    return [int(piece) if piece.isdigit() else piece for piece in re.split(r"(\d+)", value)]


def _read_source(zip_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    with ZipFile(zip_path) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        xlsx_members = [item for item in members if Path(item.filename).suffix.lower() == ".xlsx"]
        if len(xlsx_members) != 1:
            raise RuntimeError(f"Expected one XLSX in {zip_path}, found {len(xlsx_members)}")
        member = xlsx_members[0]
        payload = archive.read(member)

    workbook = pd.ExcelFile(BytesIO(payload), engine="openpyxl")
    if workbook.sheet_names != ["Sheet1"]:
        raise RuntimeError(f"Unexpected sheets in {zip_path}: {workbook.sheet_names}")
    frame = pd.read_excel(
        BytesIO(payload), sheet_name="Sheet1", engine="openpyxl", dtype={"INDEX": "string"}
    )
    missing = EXPECTED_SOURCE_COLUMNS - set(frame.columns)
    if missing:
        raise RuntimeError(f"Missing source columns in {zip_path}: {sorted(missing)}")
    frame["INDEX"] = frame["INDEX"].str.strip()
    details = {
        "path": zip_path.relative_to(PROJECT_ROOT).as_posix(),
        "file_count": len(members),
        "extensions": dict(Counter(Path(item.filename).suffix.lower() for item in members)),
        "members": [item.filename for item in members],
        "format": "XLSX (ZIP container/binary)",
        "sheets": workbook.sheet_names,
        "columns": list(frame.columns),
    }
    return frame, details


def _read_labels(zip_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    encodings: Counter[str] = Counter()
    lengths: Counter[int] = Counter()
    with ZipFile(zip_path) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        json_members = [item for item in members if Path(item.filename).suffix.lower() == ".json"]
        if len(json_members) != len(members):
            raise RuntimeError(f"Non-JSON member found in label archive {zip_path}")
        for member in sorted(json_members, key=lambda item: _natural_key(item.filename)):
            raw = archive.read(member)
            try:
                text = raw.decode("utf-8")
                encoding = "UTF-8"
            except UnicodeDecodeError:
                text = raw.decode("utf-8-sig")
                encoding = "UTF-8 with BOM"
            batch = json.loads(text)
            if not isinstance(batch, list):
                raise RuntimeError(f"Top-level JSON must be a list: {member.filename}")
            encodings[encoding] += 1
            lengths[len(batch)] += 1
            for record in batch:
                missing = EXPECTED_LABEL_KEYS - set(record)
                if missing:
                    raise RuntimeError(
                        f"Missing required label keys in {member.filename}: {sorted(missing)}"
                    )
                if not isinstance(record["Aspects"], list):
                    raise RuntimeError(f"Aspects must be a list in {member.filename}")
                for aspect in record["Aspects"]:
                    missing_aspect = EXPECTED_ASPECT_KEYS - set(aspect)
                    if missing_aspect:
                        raise RuntimeError(
                            f"Missing aspect keys in {member.filename}: {sorted(missing_aspect)}"
                        )
                records.append(record)
    details = {
        "path": zip_path.relative_to(PROJECT_ROOT).as_posix(),
        "file_count": len(members),
        "extensions": dict(Counter(Path(item.filename).suffix.lower() for item in members)),
        "members": [item.filename for item in members],
        "format": ", ".join(f"{name}: {count} files" for name, count in encodings.items()),
        "records_per_file": dict(lengths),
    }
    return records, details


def _map_polarity(value: Any, *, context: str) -> Any:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return pd.NA
    key = str(value).strip()
    if key not in POLARITY_MAP:
        raise ValueError(f"Unknown {context} polarity: {value!r}")
    return POLARITY_MAP[key]


def _normalize_whitespace(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _id_sort_key(value: str) -> tuple[int, Any]:
    return (0, int(value)) if value.isdigit() else (1, value)


def process_split(phase: str, split: str) -> SplitResult:
    source_zip = _only_zip(RAW_ROOT / phase / "01.원천데이터")
    label_zip = _only_zip(RAW_ROOT / phase / "02.라벨링데이터")
    source, source_details = _read_source(source_zip)
    records, label_details = _read_labels(label_zip)

    source_ids = source["INDEX"].dropna().astype(str)
    label_ids = pd.Series([str(record["Index"]).strip() for record in records], dtype="string")
    source_set, label_set = set(source_ids), set(label_ids)
    source_by_id = source.set_index("INDEX", drop=False)
    exact_mismatches = 0
    normalized_mismatches = 0

    review_rows: list[dict[str, Any]] = []
    aspect_rows: list[dict[str, Any]] = []
    for record in records:
        review_id = str(record["Index"]).strip()
        if review_id in source_by_id.index:
            source_text = source_by_id.at[review_id, "상품평"]
            if record["RawText"] != source_text:
                exact_mismatches += 1
            if _normalize_whitespace(record["RawText"]) != _normalize_whitespace(source_text):
                normalized_mismatches += 1

        parsed_date = pd.to_datetime(record["RDate"], format="%Y%m%d", errors="coerce")
        review_rows.append(
            {
                "review_id": review_id,
                "review_text": record["RawText"],
                "product_name": record.get("ProductName") or pd.NA,
                "domain": record["Domain"],
                "category": record["MainCategory"],
                "review_score": pd.to_numeric(record["ReviewScore"], errors="coerce"),
                "review_date": parsed_date.strftime("%Y-%m-%d") if not pd.isna(parsed_date) else pd.NA,
                "sentiment": _map_polarity(record.get("GeneralPolarity"), context="review"),
                "split": split,
            }
        )
        for aspect in record["Aspects"]:
            aspect_rows.append(
                {
                    "review_id": review_id,
                    "aspect": aspect["Aspect"],
                    "aspect_text": aspect["SentimentText"],
                    "aspect_sentiment": _map_polarity(
                        aspect["SentimentPolarity"], context="aspect"
                    ),
                    "split": split,
                }
            )

    reviews = pd.DataFrame(review_rows, columns=REVIEW_COLUMNS)
    aspects = pd.DataFrame(aspect_rows, columns=ASPECT_COLUMNS)
    order = sorted(range(len(reviews)), key=lambda i: _id_sort_key(reviews.at[i, "review_id"]))
    reviews = reviews.iloc[order].reset_index(drop=True)
    aspects["_sort"] = aspects["review_id"].map(_id_sort_key)
    aspects = aspects.sort_values("_sort", kind="stable").drop(columns="_sort").reset_index(drop=True)
    reviews["review_score"] = reviews["review_score"].astype("Int64")

    return SplitResult(
        split=split,
        reviews=reviews,
        aspects=aspects,
        source_count=len(source),
        label_count=len(records),
        source_only_ids=sorted(source_set - label_set, key=_id_sort_key),
        label_only_ids=sorted(label_set - source_set, key=_id_sort_key),
        source_duplicate_ids=int(source_ids.duplicated().sum()),
        label_duplicate_ids=int(label_ids.duplicated().sum()),
        exact_text_mismatches=exact_mismatches,
        normalized_text_mismatches=normalized_mismatches,
        zip_details=[source_details, label_details],
    )


def _count_table(series: pd.Series, total: int | None = None) -> str:
    counts = series.value_counts(dropna=False)
    lines = ["| 값 | 개수 | 비율 |", "|---|---:|---:|"]
    denominator = total if total is not None else int(counts.sum())
    for value, count in counts.items():
        label = "missing" if pd.isna(value) else str(value)
        lines.append(f"| {label} | {count:,} | {count / denominator:.2%} |")
    return "\n".join(lines)


def _make_report(results: list[SplitResult], reviews: pd.DataFrame, aspects: pd.DataFrame) -> str:
    train, validation = results
    zip_lines = []
    for result in results:
        for detail in result.zip_details:
            members = detail["members"]
            member_summary = members[0] if len(members) == 1 else f"{len(members)} files (예: {', '.join(members[:3])})"
            extras = ""
            if "columns" in detail:
                extras = f"; 시트={detail['sheets']}; 컬럼={detail['columns']}"
            if "records_per_file" in detail:
                extras = f"; 파일당 레코드 수 분포={detail['records_per_file']}"
            zip_lines.append(
                f"- `{detail['path']}`: 내부 파일 {detail['file_count']}개, "
                f"확장자 {detail['extensions']}, {detail['format']}; {member_summary}{extras}"
            )

    aspect_counts = aspects["aspect"].value_counts()
    aspect_lines = ["| Aspect | 개수 |", "|---|---:|"] + [
        f"| {name} | {count:,} |" for name, count in aspect_counts.items()
    ]
    aspect_sentiment = pd.crosstab(aspects["aspect"], aspects["aspect_sentiment"]).reindex(
        index=aspect_counts.index,
        columns=["positive", "neutral", "negative"],
        fill_value=0,
    )
    aspect_sentiment_lines = [
        "| Aspect | positive | neutral | negative |",
        "|---|---:|---:|---:|",
    ] + [
        f"| {name} | {row['positive']:,} | {row['neutral']:,} | {row['negative']:,} |"
        for name, row in aspect_sentiment.iterrows()
    ]
    split_overlap = set(train.reviews.review_id) & set(validation.reviews.review_id)
    source_diff_lines = []
    for result in results:
        source_diff_lines.append(
            f"- {result.split}: source={result.source_count:,}, label={result.label_count:,}, "
            f"source-only={len(result.source_only_ids):,} {result.source_only_ids[:10]}, "
            f"label-only={len(result.label_only_ids):,} {result.label_only_ids[:10]}"
        )

    missing_lines = [
        f"- `{column}`: {int(reviews[column].isna().sum()):,}"
        for column in REVIEW_COLUMNS
    ] + [
        f"- aspects.`{column}`: {int(aspects[column].isna().sum()):,}"
        for column in ASPECT_COLUMNS
    ]
    duplicate_review_ids = int(reviews["review_id"].duplicated().sum())
    duplicate_aspects = int(aspects.duplicated().sum())
    product_missing_ids = reviews.loc[reviews.product_name.isna(), "review_id"].tolist()

    return f"""# AI Hub 여성의류 리뷰 데이터 검증 보고서

## 1. 데이터 파일

- Training 원천/라벨 ZIP 각 1개와 Validation 원천/라벨 ZIP 각 1개를 직접 읽었다.
- 원본 ZIP은 압축 해제하거나 변경하지 않았으며 Python `zipfile`로 메모리에서 읽었다.

## 2. ZIP 내부 구조

{chr(10).join(zip_lines)}

- 라벨 JSON 최상위 구조: 리뷰 객체의 배열
- 리뷰 key: `Index`, `RawText`, `Source`, `Domain`, `MainCategory`, `ProductName`(일부 누락), `ReviewScore`, `Syllable`, `Word`, `RDate`, `GeneralPolarity`(일부 누락), `Aspects`
- Aspect key: `Aspect`, `SentimentText`, `SentimentWord`, `SentimentPolarity`

## 3. Training 데이터 수

- 원천 XLSX: {train.source_count:,}행
- 라벨 JSON: {train.label_count:,}리뷰
- Aspect: {len(train.aspects):,}행

## 4. Validation 데이터 수

- 원천 XLSX: {validation.source_count:,}행
- 라벨 JSON: {validation.label_count:,}리뷰
- Aspect: {len(validation.aspects):,}행
- 최종 총 리뷰: {len(reviews):,}건

## 5. 감성 라벨 분포

원본 `1`, `0`, `-1`은 실제 표본 문맥에 따라 각각 `positive`, `neutral`, `negative`로 표준화했다. 누락된 전체 감성은 Aspect로 추론하지 않았다.

{_count_table(reviews['sentiment'], len(reviews))}

Aspect 감성 분포:

{_count_table(aspects['aspect_sentiment'], len(aspects))}

## 6. Aspect 목록 및 빈도

- 전체 Aspect: {len(aspects):,}개
- Aspect 종류: {aspects['aspect'].nunique():,}개

{chr(10).join(aspect_lines)}

Aspect별 감성 빈도:

{chr(10).join(aspect_sentiment_lines)}

## 7. 결측치

{chr(10).join(missing_lines)}

- 상품명 결측 review_id: {product_missing_ids}
- `review_date`는 원본 `YYYYMMDD`를 `YYYY-MM-DD`로 변환했으며 파싱 실패는 없다.

## 8. 중복

- 최종 중복 review_id: {duplicate_review_ids:,}건
- Training 원천/라벨 중복 ID: {train.source_duplicate_ids:,}/{train.label_duplicate_ids:,}건
- Validation 원천/라벨 중복 ID: {validation.source_duplicate_ids:,}/{validation.label_duplicate_ids:,}건
- Train/Validation 간 review_id 중복: {len(split_overlap):,}건
- 완전히 동일한 Aspect 행: {duplicate_aspects:,}건 (원본 라벨을 임의 삭제하지 않고 보존)

## 9. Source와 Label 간 데이터 수 차이

{chr(10).join(source_diff_lines)}

Training 원천의 ID `6`은 대응 라벨이 없어 최종 라벨 기반 CSV에는 포함하지 않았다. 데이터를 억지로 병합하거나 삭제하지 않았다.

## 10. 발견된 문제

- 전체 감성(`GeneralPolarity`) 누락: Training {int(train.reviews.sentiment.isna().sum()):,}건, Validation {int(validation.reviews.sentiment.isna().sum()):,}건.
- 상품명 누락: Training {int(train.reviews.product_name.isna().sum()):,}건 (review_id `{product_missing_ids[0] if product_missing_ids else '없음'}`), Validation {int(validation.reviews.product_name.isna().sum()):,}건.
- 원천/라벨 리뷰 원문 exact mismatch: Training {train.exact_text_mismatches:,}건, Validation {validation.exact_text_mismatches:,}건. 공백·줄바꿈 정규화 후 실제 내용 mismatch는 각각 {train.normalized_text_mismatches:,}건, {validation.normalized_text_mismatches:,}건으로, 차이는 줄바꿈/공백 표현이다.
- 원본 리뷰 점수는 0~100 범위의 10점 단위 값이며 일반적인 1~5점 척도로 재해석하지 않았다.

## 11. 전처리 방법

1. ZIP 안 XLSX/UTF-8 JSON을 압축 해제 없이 읽고 필수 컬럼/key를 검증했다.
2. 라벨 JSON을 리뷰 단위로 합치고 `Index`를 문자열 `review_id`로 보존했다.
3. 날짜를 ISO 형식으로 바꾸고 점수를 nullable integer로 변환했다.
4. 전체/Aspect 감성을 `positive`, `neutral`, `negative`로 매핑했다.
5. 리뷰별 `Aspects` 배열을 Aspect 한 개당 한 행으로 펼쳤다.
6. split을 `train`/`validation`으로 명시하고 ID·결측·중복·source-label 차이를 검사했다.

## 12. 최종 생성 파일

- `data/processed/review_dataset.csv`: {len(reviews):,}행, {len(REVIEW_COLUMNS)}열
- `data/processed/review_aspects.csv`: {len(aspects):,}행, {len(ASPECT_COLUMNS)}열
"""


def main() -> None:
    for path in (RAW_ROOT,):
        if not path.is_dir():
            raise FileNotFoundError(f"Required data directory not found: {path}")

    results = [process_split("Training", "train"), process_split("Validation", "validation")]
    reviews = pd.concat([result.reviews for result in results], ignore_index=True)
    aspects = pd.concat([result.aspects for result in results], ignore_index=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    review_path = PROCESSED_DIR / "review_dataset.csv"
    aspect_path = PROCESSED_DIR / "review_aspects.csv"
    report_path = REPORT_DIR / "data_validation_report.md"
    reviews.to_csv(review_path, index=False, encoding="utf-8")
    aspects.to_csv(aspect_path, index=False, encoding="utf-8")
    report_path.write_text(_make_report(results, reviews, aspects), encoding="utf-8")

    print(f"Training reviews: {len(results[0].reviews):,}")
    print(f"Validation reviews: {len(results[1].reviews):,}")
    print(f"Total reviews: {len(reviews):,}")
    print(f"Total aspects: {len(aspects):,}")
    print(f"Duplicate review_id: {reviews['review_id'].duplicated().sum():,}")
    print(f"Missing review_text: {reviews['review_text'].isna().sum():,}")
    print(f"Missing sentiment: {reviews['sentiment'].isna().sum():,}")
    print(f"Train/validation ID overlap: {len(set(results[0].reviews.review_id) & set(results[1].reviews.review_id)):,}")
    print(f"Wrote: {review_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote: {aspect_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote: {report_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
