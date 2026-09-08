"""Run EDA and create leakage-safe Train/Dev/Test CSV files.

AI Hub's original Validation split is reserved exclusively as final Test data.
No model is trained by this module.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPL_CACHE_DIR = Path(tempfile.gettempdir()) / "review-agent-matplotlib-cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(MPL_CACHE_DIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REVIEW_PATH = PROJECT_ROOT / "data" / "processed" / "review_dataset.csv"
ASPECT_PATH = PROJECT_ROOT / "data" / "processed" / "review_aspects.csv"
MODEL_DIR = PROJECT_ROOT / "data" / "model"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
REPORT_PATH = REPORT_DIR / "eda_report.md"
RANDOM_STATE = 42
DEV_RATIO = 0.10
SENTIMENT_ORDER = ["positive", "neutral", "negative"]

EXPECTED_REVIEW_COLUMNS = [
    "review_id", "review_text", "product_name", "domain", "category",
    "review_score", "review_date", "sentiment", "split",
]
EXPECTED_ASPECT_COLUMNS = [
    "review_id", "aspect", "aspect_text", "aspect_sentiment", "split",
]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    reviews = pd.read_csv(REVIEW_PATH, dtype={"review_id": "string"})
    aspects = pd.read_csv(ASPECT_PATH, dtype={"review_id": "string"})
    if reviews.columns.tolist() != EXPECTED_REVIEW_COLUMNS:
        raise ValueError(f"Unexpected review columns: {reviews.columns.tolist()}")
    if aspects.columns.tolist() != EXPECTED_ASPECT_COLUMNS:
        raise ValueError(f"Unexpected aspect columns: {aspects.columns.tolist()}")
    if reviews["review_id"].isna().any() or reviews["review_id"].duplicated().any():
        raise ValueError("review_dataset.csv must contain unique, non-missing review_id values")
    if aspects["review_id"].isna().any():
        raise ValueError("review_aspects.csv contains missing review_id values")
    if set(aspects["review_id"]) - set(reviews["review_id"]):
        raise ValueError("Aspect data contains review_id values absent from review data")
    if set(reviews["split"]) != {"train", "validation"}:
        raise ValueError(f"Unexpected review split values: {set(reviews['split'])}")
    if set(aspects["split"]) != {"train", "validation"}:
        raise ValueError(f"Unexpected aspect split values: {set(aspects['split'])}")
    return reviews, aspects


def stratified_id_split(training_reviews: pd.DataFrame) -> tuple[set[str], set[str]]:
    """Split review IDs by sentiment stratum, including missing as its own stratum."""
    work = training_reviews[["review_id", "sentiment"]].copy()
    work["stratum"] = work["sentiment"].fillna("__missing__")
    dev_ids: set[str] = set()
    for offset, (_, group) in enumerate(sorted(work.groupby("stratum"), key=lambda item: item[0])):
        dev_count = int(round(len(group) * DEV_RATIO))
        sampled = group.sample(n=dev_count, random_state=RANDOM_STATE + offset)
        dev_ids.update(sampled["review_id"].astype(str))
    all_ids = set(work["review_id"].astype(str))
    train_ids = all_ids - dev_ids
    if train_ids & dev_ids or train_ids | dev_ids != all_ids:
        raise AssertionError("Invalid Train/Dev ID partition")
    return train_ids, dev_ids


def attach_model_split(frame: pd.DataFrame, model_split: str) -> pd.DataFrame:
    result = frame.copy()
    result["model_split"] = model_split
    return result


def create_model_datasets(
    reviews: pd.DataFrame, aspects: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], dict[str, set[str]]]:
    source_train = reviews[reviews["split"] == "train"]
    source_validation = reviews[reviews["split"] == "validation"]
    train_ids, dev_ids = stratified_id_split(source_train)
    test_ids = set(source_validation["review_id"].astype(str))

    if (train_ids & dev_ids) or (train_ids & test_ids) or (dev_ids & test_ids):
        raise AssertionError("review_id leakage detected between Train/Dev/Test")

    labeled = reviews[reviews["sentiment"].notna()]
    datasets = {
        "overall_sentiment_train": attach_model_split(
            labeled[labeled["review_id"].isin(train_ids)], "train"
        ),
        "overall_sentiment_dev": attach_model_split(
            labeled[labeled["review_id"].isin(dev_ids)], "dev"
        ),
        "overall_sentiment_test": attach_model_split(
            labeled[labeled["review_id"].isin(test_ids)], "test"
        ),
        "aspect_sentiment_train": attach_model_split(
            aspects[aspects["review_id"].isin(train_ids)], "train"
        ),
        "aspect_sentiment_dev": attach_model_split(
            aspects[aspects["review_id"].isin(dev_ids)], "dev"
        ),
        "aspect_sentiment_test": attach_model_split(
            aspects[aspects["review_id"].isin(test_ids)], "test"
        ),
    }
    id_sets = {"train": train_ids, "dev": dev_ids, "test": test_ids}
    return datasets, id_sets


def save_model_datasets(datasets: dict[str, pd.DataFrame]) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in datasets.items():
        frame.to_csv(MODEL_DIR / f"{name}.csv", index=False, encoding="utf-8")


def add_length_features(reviews: pd.DataFrame) -> pd.DataFrame:
    result = reviews.copy()
    text = result["review_text"].astype("string")
    result["char_count"] = text.str.len().astype("Int64")
    result["word_count"] = text.str.count(r"\S+").astype("Int64")
    return result


def aspect_statistics(aspects: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = aspects["aspect"].value_counts().rename("total")
    cross = pd.crosstab(aspects["aspect"], aspects["aspect_sentiment"]).reindex(
        index=counts.index, columns=SENTIMENT_ORDER, fill_value=0
    )
    table = pd.concat([counts, cross], axis=1)
    table["negative_rate"] = table["negative"] / table["total"]
    table["dominant_class"] = table[SENTIMENT_ORDER].idxmax(axis=1)
    table["dominant_rate"] = table[SENTIMENT_ORDER].max(axis=1) / table["total"]
    low_resource = table[(table["total"] < 1000) | (table["dominant_rate"] >= 0.80)]
    return table, low_resource


def cooccurrence_statistics(aspects: pd.DataFrame) -> pd.Series:
    pairs: Counter[tuple[str, str]] = Counter()
    for names in aspects.groupby("review_id")["aspect"]:
        unique_names = sorted(set(names[1]))
        pairs.update(combinations(unique_names, 2))
    if not pairs:
        return pd.Series(dtype="int64", name="count")
    return pd.Series(pairs, name="count").sort_values(ascending=False)


def configure_plot() -> None:
    plt.rcParams.update({
        "figure.dpi": 130,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.family": "Noto Sans CJK KR",
        "axes.unicode_minus": False,
    })


def save_figures(reviews: pd.DataFrame, aspects: pd.DataFrame, aspect_table: pd.DataFrame) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot()
    colors = {"positive": "#4C9F70", "neutral": "#E0A458", "negative": "#C8553D", "missing": "#888888"}

    sentiment = reviews["sentiment"].fillna("missing").value_counts().reindex(
        SENTIMENT_ORDER + ["missing"], fill_value=0
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sentiment.plot.bar(ax=ax, color=[colors[x] for x in sentiment.index])
    ax.set(title="Overall Sentiment Distribution", xlabel="Sentiment", ylabel="Review count")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "01_sentiment_distribution.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    char_cap = reviews["char_count"].quantile(0.99)
    word_cap = reviews["word_count"].quantile(0.99)
    axes[0].hist(reviews["char_count"].clip(upper=char_cap), bins=50, color="#4C78A8")
    axes[0].set(title="Review Length (Characters; capped at P99)", xlabel="Characters", ylabel="Reviews")
    axes[1].hist(reviews["word_count"].clip(upper=word_cap), bins=50, color="#72B7B2")
    axes[1].set(title="Review Length (Words; capped at P99)", xlabel="Whitespace-separated words", ylabel="Reviews")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "02_review_length_distribution.png"); plt.close(fig)

    score = reviews["review_score"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    score.plot.bar(ax=ax, color="#4C78A8")
    ax.set(title="Review Score Distribution", xlabel="Original score (0-100)", ylabel="Review count")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "03_review_score_distribution.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    aspect_table["total"].sort_values().plot.barh(ax=ax, color="#59A14F")
    ax.set(title="Aspect Frequency", xlabel="Aspect rows", ylabel="Aspect")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "04_aspect_frequency.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    aspect_table[SENTIMENT_ORDER].sort_values("positive").plot.barh(
        stacked=True, ax=ax, color=[colors[x] for x in SENTIMENT_ORDER]
    )
    ax.set(title="Sentiment Counts by Aspect", xlabel="Aspect rows", ylabel="Aspect")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "05_aspect_sentiment_distribution.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    (aspect_table["negative_rate"].sort_values() * 100).plot.barh(ax=ax, color="#C8553D")
    ax.set(title="Negative Rate by Aspect", xlabel="Negative rate (%)", ylabel="Aspect", xlim=(0, 100))
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "06_aspect_negative_rate.png"); plt.close(fig)

    per_review = aspects.groupby("review_id").size()
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.arange(0.5, int(per_review.max()) + 1.5, 1)
    ax.hist(per_review, bins=bins, color="#B279A2", rwidth=0.85)
    ax.set(title="Aspects per Review", xlabel="Aspect count", ylabel="Reviews")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "07_aspects_per_review.png"); plt.close(fig)


def md_count_table(series: pd.Series, order: list[str] | None = None) -> str:
    values = series.fillna("missing")
    counts = values.value_counts()
    if order:
        counts = counts.reindex(order, fill_value=0)
    total = int(counts.sum())
    rows = ["| 클래스 | 개수 | 비율 |", "|---|---:|---:|"]
    rows.extend(f"| {key} | {value:,} | {value / total:.2%} |" for key, value in counts.items())
    return "\n".join(rows)


def md_dataframe(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    formats = formats or {}
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---:" for _ in columns) + "|"]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for column, value in zip(columns, row):
            if column in formats:
                values.append(format(value, formats[column]))
            elif isinstance(value, (int, np.integer)):
                values.append(f"{value:,}")
            elif isinstance(value, (float, np.floating)):
                values.append(f"{value:.2f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_report(
    reviews: pd.DataFrame,
    aspects: pd.DataFrame,
    datasets: dict[str, pd.DataFrame],
    id_sets: dict[str, set[str]],
    aspect_table: pd.DataFrame,
    low_resource: pd.DataFrame,
    cooccurrence: pd.Series,
) -> str:
    split_summary = pd.DataFrame([
        {
            "모델 split": name,
            "전체 감성 리뷰": len(datasets[f"overall_sentiment_{name}"]),
            "Aspect 행": len(datasets[f"aspect_sentiment_{name}"]),
            "고유 review_id": len(id_sets[name]),
            "원본 split": "validation" if name == "test" else "train",
        }
        for name in ("train", "dev", "test")
    ])
    overall_by_split = []
    for name in ("train", "dev", "test"):
        counts = datasets[f"overall_sentiment_{name}"]["sentiment"].value_counts()
        overall_by_split.append({"split": name, **{s: int(counts.get(s, 0)) for s in SENTIMENT_ORDER}})
    overall_by_split_df = pd.DataFrame(overall_by_split)

    length_summary = reviews[["char_count", "word_count"]].describe(
        percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]
    ).T.reset_index(names="기준").round(2)
    score_sentiment = pd.crosstab(reviews["review_score"], reviews["sentiment"]).reindex(
        columns=SENTIMENT_ORDER, fill_value=0
    ).reset_index()
    aspect_report = aspect_table.reset_index(names="aspect").copy()
    aspect_report["negative_rate_pct"] = (aspect_report["negative_rate"] * 100).round(2)
    aspect_report["dominant_rate_pct"] = (aspect_report["dominant_rate"] * 100).round(2)

    product = reviews.groupby("product_name", dropna=False).agg(
        review_count=("review_id", "size"), average_char_count=("char_count", "mean")
    ).sort_values(["review_count", "average_char_count"], ascending=False)
    product_top = product.head(15).reset_index().fillna("missing")
    product_top["average_char_count"] = product_top["average_char_count"].round(2)

    aspect_per_review = aspects.groupby("review_id").size()
    aspect_per_summary = aspect_per_review.describe(
        percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]
    ).to_frame("aspect_count").reset_index(names="통계").round(2)
    cooccur_rows = pd.DataFrame(
        [(left, right, int(count)) for (left, right), count in cooccurrence.head(15).items()],
        columns=["Aspect A", "Aspect B", "동시 출현 리뷰 수"],
    )

    missing = reviews[reviews["sentiment"].isna()]
    labeled = reviews[reviews["sentiment"].notna()]
    aspect_counts = aspects.groupby("review_id").size()
    missing_comparison = pd.DataFrame([
        {
            "그룹": "sentiment missing",
            "리뷰 수": len(missing),
            "평균 문자 수": missing["char_count"].mean(),
            "중앙 문자 수": missing["char_count"].median(),
            "평균 점수": missing["review_score"].mean(),
            "평균 Aspect 수": missing["review_id"].map(aspect_counts).mean(),
        },
        {
            "그룹": "sentiment labeled",
            "리뷰 수": len(labeled),
            "평균 문자 수": labeled["char_count"].mean(),
            "중앙 문자 수": labeled["char_count"].median(),
            "평균 점수": labeled["review_score"].mean(),
            "평균 Aspect 수": labeled["review_id"].map(aspect_counts).mean(),
        },
    ]).round(2)
    missing_aspect_sentiment = aspects[aspects["review_id"].isin(missing["review_id"])][
        "aspect_sentiment"
    ]

    overlap_td = len(id_sets["train"] & id_sets["dev"])
    overlap_tt = len(id_sets["train"] & id_sets["test"])
    overlap_dt = len(id_sets["dev"] & id_sets["test"])
    low_resource_report = low_resource.reset_index(names="aspect").copy()
    low_resource_report["dominant_rate_pct"] = (low_resource_report["dominant_rate"] * 100).round(2)

    return f"""# AI Hub 여성의류 리뷰 EDA 보고서

## 1. 데이터 개요

- 전체 리뷰: {len(reviews):,}건 (원본 Training {(reviews['split'] == 'train').sum():,}, 원본 Validation {(reviews['split'] == 'validation').sum():,})
- 전체 Aspect 행: {len(aspects):,}건, Aspect 종류: {aspects['aspect'].nunique()}개
- 분석 입력은 기존 `data/processed` CSV이며 이 파일들은 수정하지 않았다.

## 2. Train / Dev / Test 구성

{md_dataframe(split_summary)}

- Training 리뷰 ID를 감성별로 계층화했으며 전체 감성 결측도 별도 계층으로 처리했다.
- 각 계층에서 약 10%를 `random_state=42`로 Dev에 배정하고 나머지를 Train에 배정했다.
- 전체 감성 파일에서는 감성 결측 리뷰를 제외했다.
- Aspect 파일은 행이 아니라 동일한 리뷰 ID 배정을 사용했다.
- `test`의 원본 `split` 값은 `validation`이며 AI Hub Validation은 개발 분할에 사용하지 않았다.

전체 감성 모델 split별 클래스:

{md_dataframe(overall_by_split_df)}

## 3. 전체 감성 분포

{md_count_table(reviews['sentiment'], SENTIMENT_ORDER + ['missing'])}

## 4. 리뷰 길이

문자 수는 원문 전체 길이, 단어 수는 공백 기준 비공백 토큰 수로 계산했다. 그래프는 극단값 때문에 본 분포가 눌리지 않도록 P99에서 표시만 잘랐으며 실제 통계와 CSV는 자르지 않았다.

{md_dataframe(length_summary)}

## 5. 리뷰 점수

- 원본 점수 범위: {reviews['review_score'].min()}~{reviews['review_score'].max()}
- 평균: {reviews['review_score'].mean():.2f}, 중앙값: {reviews['review_score'].median():.2f}
- 점수는 0~100 원본 값을 유지했으며 1~5점으로 재해석하지 않았다.

ReviewScore와 sentiment 교차 빈도:

{md_dataframe(score_sentiment)}

## 6. Aspect 분포

{md_dataframe(aspect_report[['aspect', 'total', 'positive', 'neutral', 'negative']])}

리뷰 수가 많은 상품 상위 15개와 평균 문자 수:

{md_dataframe(product_top)}

Aspect 동시 출현 상위 조합(한 리뷰 안에서는 같은 Aspect를 한 번만 계산):

{md_dataframe(cooccur_rows)}

## 7. Aspect별 감성

전체 Aspect 감성:

{md_count_table(aspects['aspect_sentiment'], SENTIMENT_ORDER)}

Aspect별 감성과 우세 클래스:

{md_dataframe(aspect_report[['aspect', 'positive', 'neutral', 'negative', 'dominant_class', 'dominant_rate_pct']])}

## 8. Aspect별 부정률

{md_dataframe(aspect_report.sort_values('negative_rate', ascending=False)[['aspect', 'negative', 'total', 'negative_rate_pct']])}

## 9. 한 리뷰당 Aspect 수

모든 리뷰에 Aspect가 최소 1개 존재한다.

{md_dataframe(aspect_per_summary)}

## 10. 클래스 불균형

분석 표시 기준은 전체 1,000건 미만 또는 한 감성 클래스 비율 80% 이상이다. 현재 단계에서는 oversampling, undersampling, SMOTE를 적용하지 않았다.

{md_dataframe(low_resource_report[['aspect', 'total', 'dominant_class', 'dominant_rate_pct']])}

특히 `냄새`, `마감`, `제품구성`은 전체 표본 자체가 1,000건 미만이므로 Aspect별 성능의 변동성이 클 수 있다. 중립 클래스도 전체적으로 5%에 불과하다.

## 11. 결측 데이터

- 전체 감성 결측: {reviews['sentiment'].isna().sum():,}건
- 상품명 결측: {reviews['product_name'].isna().sum():,}건
- 리뷰 원문 결측: {reviews['review_text'].isna().sum():,}건
- Aspect 감성 결측: {aspects['aspect_sentiment'].isna().sum():,}건

전체 감성 결측 리뷰 특성 비교:

{md_dataframe(missing_comparison)}

결측 전체 감성 리뷰가 가진 Aspect 감성:

{md_count_table(missing_aspect_sentiment, SENTIMENT_ORDER)}

전체 감성 결측치는 Aspect 감성으로 임의 대체하지 않았으며 전체 감성 모델 파일에서만 제외했다. Aspect 라벨은 유효하므로 Aspect 모델 파일에는 유지했다.

## 12. 데이터 누수 방지 방식

- Train/Dev review_id 중복: {overlap_td}
- Train/Test review_id 중복: {overlap_tt}
- Dev/Test review_id 중복: {overlap_dt}
- Aspect 행을 직접 무작위 분할하지 않고 review_id를 먼저 나눴다.
- 원본 Validation review_id {len(id_sets['test']):,}개는 오직 Test에만 존재한다.
- 각 출력에는 `model_split` 컬럼을 추가했고, 기존 `split` 컬럼은 원본 출처를 보존한다.

## 13. 향후 평가 지표

전체 감성분석은 Accuracy, 클래스별 Precision/Recall/F1, Macro F1, Weighted F1, Confusion Matrix를 함께 사용한다. 클래스 불균형 때문에 Accuracy만으로 판단하지 않으며, 주 지표는 Macro F1로 권장한다.

Aspect 감성분석은 Macro F1, Weighted F1, Aspect별 F1 및 sentiment별 Precision/Recall/F1을 기록한다. 저빈도 Aspect는 전체 평균과 분리해 표본 수와 함께 보고한다.

## 14. 모델 개발 전 주의사항

- Test는 반복적인 모델 선택이나 임계값 조정에 사용하지 않는다.
- 동일 상품 문구나 유사 리뷰로 인한 간접 누수 가능성은 별도 중복/유사도 점검이 필요하다.
- 전체 감성 positive 비중과 Aspect neutral 희소성을 고려해 Macro F1을 우선한다.
- 결측 전체 감성과 상품명 1건을 임의 보간하지 않는다.
- 리뷰 길이 극단값은 모델 최대 길이 결정 전에 직접 점검한다.

## 15. 다음 단계 권장사항

1. 재현 가능한 split 무결성 테스트를 자동화한다.
2. 한글 텍스트 정규화 전후의 단순 Baseline을 비교한다.
3. 첫 Baseline은 전체 감성에 대해 TF-IDF word/character n-gram + class-weighted Logistic Regression을 권장한다.
4. Aspect 감성은 `aspect_text`와 Aspect 이름을 함께 입력하는 동일 계열 Baseline부터 시작한다.
5. 이후에만 사전학습 한국어 인코더와 비교하며 Test는 최종 1회 평가에 가깝게 보존한다.
"""


def validate_outputs(
    reviews: pd.DataFrame,
    aspects: pd.DataFrame,
    datasets: dict[str, pd.DataFrame],
    id_sets: dict[str, set[str]],
) -> None:
    expected_files = {f"{name}.csv" for name in datasets}
    actual_files = {path.name for path in MODEL_DIR.glob("*.csv")}
    if not expected_files <= actual_files:
        raise AssertionError(f"Missing model CSV files: {expected_files - actual_files}")
    if id_sets["train"] & id_sets["dev"]:
        raise AssertionError("Train/Dev review_id leakage")
    if id_sets["train"] & id_sets["test"]:
        raise AssertionError("Train/Test review_id leakage")
    if id_sets["dev"] & id_sets["test"]:
        raise AssertionError("Dev/Test review_id leakage")
    for name, frame in datasets.items():
        if frame.empty:
            raise AssertionError(f"Empty output: {name}")
        on_disk = pd.read_csv(MODEL_DIR / f"{name}.csv", dtype={"review_id": "string"})
        if len(on_disk) != len(frame) or on_disk.columns.tolist() != frame.columns.tolist():
            raise AssertionError(f"Output verification failed: {name}")
    validation_ids = set(reviews.loc[reviews["split"] == "validation", "review_id"])
    if validation_ids != id_sets["test"]:
        raise AssertionError("Original Validation IDs were not preserved as Test")
    test_aspect_ids = set(datasets["aspect_sentiment_test"]["review_id"])
    expected_aspect_test_ids = set(aspects.loc[aspects["split"] == "validation", "review_id"])
    if test_aspect_ids != expected_aspect_test_ids:
        raise AssertionError("Validation Aspect IDs were not preserved as Test")


def main() -> None:
    input_hashes_before = {path: file_hash(path) for path in (REVIEW_PATH, ASPECT_PATH)}
    reviews, aspects = load_inputs()
    reviews = add_length_features(reviews)
    datasets, id_sets = create_model_datasets(reviews[EXPECTED_REVIEW_COLUMNS], aspects)
    aspect_table, low_resource = aspect_statistics(aspects)
    cooccurrence = cooccurrence_statistics(aspects)

    save_model_datasets(datasets)
    save_figures(reviews, aspects, aspect_table)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        build_report(reviews, aspects, datasets, id_sets, aspect_table, low_resource, cooccurrence),
        encoding="utf-8",
    )
    validate_outputs(reviews, aspects, datasets, id_sets)

    input_hashes_after = {path: file_hash(path) for path in (REVIEW_PATH, ASPECT_PATH)}
    if input_hashes_before != input_hashes_after:
        raise AssertionError("A processed input CSV changed during EDA")

    print(f"Python EDA complete (random_state={RANDOM_STATE})")
    for name, frame in datasets.items():
        print(f"{name}: {len(frame):,} rows, {frame['review_id'].nunique():,} review IDs")
    print("ID overlap train/dev:", len(id_sets["train"] & id_sets["dev"]))
    print("ID overlap train/test:", len(id_sets["train"] & id_sets["test"]))
    print("ID overlap dev/test:", len(id_sets["dev"] & id_sets["test"]))
    print(f"Figures: {len(list(FIGURE_DIR.glob('*.png')))}")
    print(f"Report: {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print("Processed input hashes unchanged: PASS")


if __name__ == "__main__":
    main()
