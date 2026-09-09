# 이커머스 맞춤형 리뷰 분석 및 고객 응대 AI Agent

## 1. 프로젝트 소개

이 프로젝트는 이커머스 판매자가 대량의 고객 리뷰와 문의를 효율적으로 분석하고 고객 응대를 자동화할 수 있도록 지원하는 AI Agent 시스템입니다.

최종적으로 다음 기능을 목표로 합니다.

1. 고객 리뷰 전체 감성 분석
2. Aspect 기반 세부 감성 분석
3. 제품별 주요 불만 및 긍정 요소 분석
4. 기간별 리뷰 변화와 이상징후 탐지
5. 리뷰 기반 마케팅 인사이트 생성
6. 쇼핑몰 정책 문서 기반 RAG 고객응대
7. 주문·상품정보 Tool 연동
8. 고객문의 자동답변 또는 상담원 답변 추천
9. 판매자용 리뷰 분석 Dashboard

## 2. 문제 정의

이커머스 판매자는 매일 발생하는 많은 리뷰와 고객 문의를 직접 확인해야 합니다. 리뷰 속에서 반복적으로 발생하는 제품 불량, 사이즈 및 품질 문제, 배송 문제, 고객 선호 요소를 정량적으로 파악하기도 어렵습니다.

이 프로젝트는 리뷰 분석과 고객 응대를 AI Agent로 자동화하여 데이터 기반 제품 개선과 CS 효율화를 목표로 합니다.

## 3. 데이터

현재 실험에서는 AI Hub의 **속성기반 감정분석 데이터** 중 `쇼핑몰 > 패션 > 여성의류` 데이터를 사용합니다.

- 전체 리뷰: 17,500건
- AI Hub Training: 15,500건
- AI Hub Validation: 2,000건
- 전체 Aspect 행: 63,352건
- Aspect 종류: 18개

원본 AI Hub 데이터와 전처리된 CSV는 저작권, 개인정보 및 저장소 용량을 고려하여 GitHub 저장소에 포함하지 않습니다. 원본 데이터는 사용자가 AI Hub에서 직접 다운로드해야 합니다.

## 4. 현재 데이터 파이프라인

```text
AI Hub ZIP
  → ZIP 내부 구조 분석
  → 원본/라벨 검증
  → 리뷰 전처리
  → 리뷰 데이터셋 생성
  → Aspect 데이터셋 생성
  → EDA
  → Train / Dev / Test 분리
  → 모델 학습 준비
```

## 5. 데이터 전처리

전처리 파이프라인은 ZIP을 사용자가 직접 풀지 않고 내부 XLSX와 JSON을 읽습니다. 원본 파일은 수정하지 않습니다.

`review_dataset.csv` 주요 필드:

- `review_id`
- `review_text`
- `product_name`
- `domain`
- `category`
- `review_score`
- `review_date`
- `sentiment`
- `split`

`review_aspects.csv` 주요 필드:

- `review_id`
- `aspect`
- `aspect_text`
- `aspect_sentiment`
- `split`

전체 감성 및 Aspect 감성은 `positive`, `neutral`, `negative`로 표준화했습니다. 전체 감성 결측 297건은 임의로 추론하거나 대체하지 않았습니다.

## 6. 주요 Aspect

현재 데이터에서 다음 18개 Aspect를 확인했습니다.

- 사이즈, 기능, 디자인, 착용감, 가격, 소재
- 품질, 색상, 핏, 길이, 신축성, 두께
- 활용성, 무게, 촉감, 마감, 제품구성, 냄새

## 7. EDA 주요 결과

전체 감성 분포:

| 감성 | 개수 | 비율 |
|---|---:|---:|
| positive | 10,236 | 58.49% |
| neutral | 3,461 | 19.78% |
| negative | 3,506 | 20.03% |
| missing | 297 | 1.70% |

Aspect별 부정률 상위 항목:

| Aspect | 부정률 |
|---|---:|
| 냄새 | 91.91% |
| 마감 | 75.39% |
| 품질 | 67.26% |
| 사이즈 | 49.43% |
| 길이 | 46.21% |

- 평균 리뷰 길이는 68.92자, 중앙값은 57자입니다.
- 리뷰당 평균 Aspect 수는 3.62개입니다.
- Aspect 감성에서 neutral은 5.00%로 희소합니다.

위 결과는 전체 여성의류 데이터에 대한 통계이며 특정 상품 하나의 문제로 단정할 수 없습니다. 자세한 결과는 [`reports/eda_report.md`](reports/eda_report.md)에서 확인할 수 있습니다.

## 8. 데이터 분할

AI Hub Training 데이터만 이용해 모델 개발용 Train/Dev를 만들고, AI Hub Validation은 최종 Test로 보존했습니다. 전체 감성이 존재하는 Training 리뷰는 감성 계층별로 약 90%/10% 분리했으며 `random_state=42`를 사용했습니다.

| 모델 split | 전체 감성 리뷰 | Aspect 행 | 원본 split |
|---|---:|---:|---|
| Train | 13,706 | 50,407 | Training |
| Dev | 1,523 | 5,494 | Training |
| Test | 1,974 | 7,451 | Validation |

Aspect 데이터는 행 단위로 무작위 분할하지 않았습니다. `review_id`를 먼저 나눈 후 같은 리뷰의 모든 Aspect 행을 동일 split에 배치했습니다.

- Train / Dev review_id overlap: 0
- Train / Test review_id overlap: 0
- Dev / Test review_id overlap: 0

## 9. 프로젝트 구조

```text
Review Agent/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── load_aihub.py
│   └── analysis/
│       ├── __init__.py
│       └── eda_reviews.py
└── reports/
    ├── data_validation_report.md
    ├── eda_report.md
    └── figures/
        ├── 01_sentiment_distribution.png
        ├── 02_review_length_distribution.png
        ├── 03_review_score_distribution.png
        ├── 04_aspect_frequency.png
        ├── 05_aspect_sentiment_distribution.png
        ├── 06_aspect_negative_rate.png
        └── 07_aspects_per_review.png
```

`.venv/`, `Women's clothing data/`, `data/processed/`, `data/model/`과 향후 모델 가중치는 Git에서 제외됩니다.

## 10. 현재 진행상황

- [x] 프로젝트 기획
- [x] AI Hub 리뷰 데이터 확보
- [x] 데이터 구조 분석
- [x] 데이터 전처리
- [x] 데이터 검증
- [x] EDA
- [x] Train / Dev / Test 구성
- [x] TF-IDF Baseline 모델
- [ ] 한국어 사전학습 모델 비교
- [ ] LLM Review Analyzer
- [ ] 상품별 리뷰 분석
- [ ] Trend / Issue Detection
- [ ] Insight Agent
- [ ] 가상 쇼핑몰 데이터 구성
- [ ] 정책 RAG
- [ ] CS Agent
- [ ] Orchestrator
- [ ] Seller Dashboard
- [ ] 실제 쇼핑몰 API 연동

## 11. 실행 환경

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

현재 고정된 직접 의존성은 `pandas`, `openpyxl`, `matplotlib`, `scikit-learn`, `joblib`입니다.

## 12. 실행 방법

프로젝트 루트에서 실행합니다.

전처리:

```bash
python src/preprocessing/load_aihub.py
```

EDA 및 모델 평가용 split 생성:

```bash
python src/analysis/eda_reviews.py
```

전처리 코드는 다음 원본 경로 구조를 기대합니다.

```text
Women's clothing data/
├── Training/
│   ├── 01.원천데이터/*.zip
│   └── 02.라벨링데이터/*.zip
└── Validation/
    ├── 01.원천데이터/*.zip
    └── 02.라벨링데이터/*.zip
```

AI Hub 원본 ZIP과 실행으로 생성되는 데이터는 `.gitignore`에 의해 추적되지 않습니다.

## 13. 다음 개발 단계

TF-IDF + Logistic Regression 기반 Overall Sentiment 및 gold Aspect Sentiment Baseline을 구축했습니다.
Word(A), Character(B), Combined(C)를 Dev Macro F1으로 비교했고 두 과제 모두 Character(B)를 선택했습니다.
Overall Dev Macro F1은 0.7372, Aspect Dev Macro F1은 0.6948입니다. Test 예측·평가는 수행하지 않았습니다.
Aspect 모델은 주어진 Aspect와 구절의 감성을 분류하며 Aspect Detection은 구현하지 않았습니다.

상세 결과: [Baseline Summary](reports/baseline/baseline_summary.md).

```bash
python src/models/baseline_sentiment.py
python src/models/baseline_aspect_sentiment.py
```

선택 모델과 원문 오류 표본은 Git 제외 경로 `models/baseline/`에 저장됩니다.
재실행하면 해당 로컬 모델과 Baseline 보고서가 갱신됩니다.
다음 단계는 **Dev 오류 표본 수동 검토와 중립·저빈도 클래스 개선**입니다.

### TF-IDF Baseline 개선 실험 (v2)

각 과제에서 6개 후보만 비교하는 순차 ablation을 완료했습니다. 모든 선택은 Dev Macro F1 기준입니다.

| 과제 | v1 Macro F1 | best v2 Macro F1 | 절대 개선 | 최종 TF-IDF 설정 |
|---|---:|---:|---:|---|
| Overall | 0.737183 | 0.750458 | +1.3275%p | Character (2,4), mild weighting, raw |
| Aspect | 0.694818 | 0.708290 | +1.3472%p | 기존 aspect + aspect_text, Character (2,5), mild weighting, 최소 정규화 |

두 과제의 최종 추천은 v2입니다. Aspect 전체 리뷰 문맥 추가는 이번 실험에서 성능을 낮췄습니다.
Aspect neutral F1은 0.3781→0.3683으로 소폭 하락했으므로 neutral이 해결됐다고 해석하지 않습니다.
v1·데이터는 보존했고 Test 예측·평가는 하지 않았습니다. Transformer와 Aspect Detection은 아직 구현하지 않았습니다.

상세 결과: [v1 vs v2 비교](reports/baseline_v2/baseline_v1_vs_v2.md).

현재 서버 프로젝트 경로는 `~/ecommerce-review-cs-agent`입니다. 이동 전 경로가 남은 활성화 스크립트에 의존하지 않도록 다음처럼 프로젝트 Python을 직접 실행할 수 있습니다.

```bash
cd ~/ecommerce-review-cs-agent
.venv/bin/python src/models/baseline_v2_sentiment.py
.venv/bin/python src/models/baseline_v2_aspect_sentiment.py
```

v2 모델과 원문 오류 표본은 `models/baseline_v2/`에 로컬 저장하며 Git에서 제외됩니다.
재실행은 v2 산출물을 갱신합니다. 다음 한국어 모델 비교는 Overall Macro F1 > 0.750458,
Aspect Macro F1 > 0.708290을 기준으로 하되 neutral과 저빈도 Aspect도 함께 평가할 예정입니다.

향후에는 다음 순서로 확장할 예정입니다.

```text
Baseline
  → 한국어 사전학습 모델
  → LLM
  → Review Analyzer
  → Insight Agent
  → RAG CS Agent
```
