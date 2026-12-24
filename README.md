# 이커머스 리뷰 분석 및 정책 기반 CS Agent

상품 리뷰의 장단점을 빠르게 파악하고, 쇼핑몰 정책을 확인하며 고객 문의에 답할 수 있도록 만든 프로젝트입니다. 판매자용 Windows 후기 분석 앱과 상담사용 Streamlit 웹 데모를 구현했습니다.

| 결과물 | 입력 | 출력 |
| --- | --- | --- |
| Windows 후기 분석 앱 | 무신사 리뷰 HAR 또는 CSV | 리뷰 전체 감성, 18개 속성별 감성 집계, 원문 근거 요약을 담은 HTML 리포트 |
| Streamlit 웹 데모 | 사전 분석 상품 선택 또는 가상 고객 문의 | 상품별 리뷰 리포트 또는 정책 조항·인용을 포함한 고객 응대 초안 |

## 프로젝트 기록과 발표 자료

- 주차별 개발 기록(Notion): https://app.notion.com/p/3ddff9a7d739807681dad87bd5edfc94
- 최종 발표 자료: [docs/final_presentation.pdf](docs/final_presentation.pdf)

이 저장소에는 전처리·EDA·모델 실험 코드, Windows 앱 소스, Streamlit 데모, 평가 근거 보고서가 있습니다.

- **Streamlit 데모**는 저장소만으로 실행할 수 있습니다. Gemini 초안 기능에는 API 키가 필요합니다.
- **Windows 앱**은 모델 가중치가 없어서 저장소만으로는 실행되지 않습니다. 설치 파일(Setup.exe, 약 1.7GB)도 저장소에 포함하지 않습니다.

## 시스템 구성

```mermaid
flowchart LR
    subgraph R["리뷰 분석 (Windows 앱)"]
        A["리뷰 원문<br/>HAR → CSV 자동 변환"] --> B["① 전체 감성 분류<br/>KoELECTRA"]
        A --> C["② 속성 구간 탐지<br/>CharBoundaryExtractor v2"]
        C --> D["③ 속성별 감성 분류<br/>속성명 + 표현 문장 쌍"]
        B --> E["코드 집계<br/>고유 리뷰 기준"]
        D --> E
        E --> F["HTML 리포트<br/>원문·리뷰 ID 제외"]
    end
    subgraph S["정책 기반 CS (Streamlit 데모)"]
        Q["고객 문의"] --> G["가상 정책 16개 조항 + 문의<br/>Gemini API"]
        G --> H["초안·근거 조항 번호·인용"]
        H --> I["코드로 인용 확인"]
        I --> J["상담사 검토 후 게시"]
    end
```

## 리뷰 분석과 Windows 앱

리뷰 전체를 긍정·중립·부정으로 분류합니다. 동시에 문장에서 가격, 사이즈, 소재, 착용감 등 18개 속성을 나타내는 표현을 찾아 각 표현의 감성을 분류합니다. 예를 들어 “가격 대비 만족스럽지만 조금 무겁다”는 리뷰에 가격 긍정 의견과 무게 부정 의견이 함께 나타납니다. 리포트는 이런 결과를 집계하고 원문 근거를 바탕으로 요약해 HTML로 저장합니다.

1. **전체 감성 분류**: 리뷰 전체를 KoELECTRA에 넣고 `[CLS]` 위치 출력 벡터로 긍정·중립·부정 확률을 계산합니다. 전체 감성은 속성 감성의 평균이 아니라 리뷰 전체에 대해 따로 붙인 라벨입니다.
2. **속성 구간 탐지**: 18개 속성마다 각 토큰이 표현의 시작·끝일 점수를 계산해 구간을 고르고, 토큰 경계와 실제 글자 경계가 어긋나면 글자 단위로 보정합니다.
3. **속성별 감성 분류**: `[CLS] 속성명 [SEP] 탐지한 표현 [SEP]` 형태의 문장 쌍으로 해당 속성의 감성을 분류합니다. 2단계에서 찾지 못한 속성은 결과에 나타나지 않습니다.

- 사용 흐름: Setup.exe로 설치 → 시작 메뉴에서 앱 실행 → HAR 또는 CSV 선택 → 분석 → HTML 리포트 열기
- 로컬 분석: 앱이 무신사 HAR를 CSV로 자동 변환합니다. 후기 파일을 준비하면 인터넷 연결이나 API 키 없이 PC에서 분석할 수 있습니다.
- 리포트 작성: 요약 문장은 생성형 모델 없이 코드가 정해진 문장 틀에 집계값과 원문 근거를 채워 만듭니다.
- 다른 PC 설치 검증(발표 기록): 무신사 상품 7323122의 HAR 32페이지, 수집 후기 312건 중 312건을 다른 Windows PC에서 처리했습니다. 저장한 HTML은 앱이 설치되지 않은 PC에서도 열 수 있었습니다. 발표 당시의 기록이며 원본 결과 파일은 저장소에 없습니다. 이 수치는 처리 완료 건수이며 예측 정확도가 아닙니다.
- 소스: 앱은 [desktop_review/](desktop_review/), 분석과 리포트 생성은 [scripts/](scripts/), 설치 파일 빌드는 [installer/](installer/)에 있습니다.

### 리뷰 분석 시스템 비교

정답 속성이나 근거 구절 없이 같은 검증 리뷰 원문을 입력했습니다. 전체 감성은 정답 라벨이 있는 67건, 속성명 탐지와 속성×감성은 68건으로 평가했습니다. 분류기 기반 세 시스템은 동일한 CharBoundaryExtractor v2 탐지기 출력을 사용했으므로 속성명 탐지 점수가 같습니다.

<표 1> 리뷰 원문 기반 5개 시스템 비교 (Dev)

| 시스템 | 전체 감성 Macro F1 | 속성명 탐지 Micro F1 | 속성×감성 Micro F1 |
| --- | ---: | ---: | ---: |
| TF-IDF + 로지스틱 회귀 · 공통 탐지기 | 0.6717 | 0.7906 | 0.7222 |
| KLUE-BERT · 공통 탐지기 | 0.7538 | 0.7906 | 0.7291 |
| **KoELECTRA · 공통 탐지기** | **0.7733** | 0.7906 | **0.7411** |
| Gemini 3.5 Flash-Lite · 자체 추출 | 0.6468 | **0.8308** | 0.7390 |
| Qwen2.5 14B · 자체 추출 | 0.6906 | 0.7830 | 0.6927 |

이 표본에서 KoELECTRA 기반 구성은 전체 감성과 속성×감성 점수가 가장 높았고, Gemini는 속성명 탐지 점수가 가장 높았습니다. 속성×감성에서 두 구성의 차이는 0.0021로 작았고, 리뷰 단위 paired bootstrap 95% 구간(−0.0594 ~ +0.0560)이 0을 포함합니다. Windows 앱에는 검증 결과와 오프라인 실행 가능성을 함께 고려해 KoELECTRA 기반 구성을 적용했습니다. 이 표는 작은 Dev 표본에 대한 비교이며, 별도 보존한 최종 Test 결과가 아닙니다.

- 전체 감성은 세 감성에 같은 비중을 주는 Macro F1을 사용했습니다.
- 속성 관련 지표는 리뷰 전체의 맞힌 항목(TP)·잘못 찾은 항목(FP)·놓친 항목(FN)을 합산한 Micro F1 = 2TP / (2TP + FP + FN)입니다.
- 평가 근거: [비교 보고서](reports/dev68_comparison/REPORT.md), [bootstrap 결과](reports/dev68_comparison/bootstrap.json), [평가 코드](reports/dev68_comparison/run_comparison.py)

초기 실험은 정답 속성명과 구절을 준 상태에서 속성 감성을 분류했습니다. [TF-IDF 초기 실험](reports/baseline/baseline_summary.md), [TF-IDF v1·v2 비교](reports/baseline_v2/baseline_v1_vs_v2.md), [Transformer와 TF-IDF 비교](reports/transformer/transformer_vs_tfidf.md)는 위의 원문 기반 평가와 입력 조건이 다릅니다.

### 공개 웹 데모의 상품 리포트

Streamlit 데모는 무신사 상품 6710476의 후기 171건을 미리 분석해 저장한 결과를 보여 줍니다. 전체 감성은 KoELECTRA로 분류했고, 속성·감성·근거는 Gemini(`gemini-3.5-flash-lite`)로 추출했습니다. 속성까지 KoELECTRA로 분석하는 Windows 앱의 기본 모드와 구성이 다릅니다.

- 전체 감성: 긍정 153건, 중립 12건, 부정 6건
- 모델이 분류한 건수이며 사람이 정답을 확인한 결과가 아닙니다. 리뷰 원문과 리뷰 ID는 포함하지 않습니다.

## 정책 기반 고객 응대

배송·취소·교환·반품·환불에 관한 가상 쇼핑몰 정책 16개 조항을 작성했습니다. 초기 구현은 TF-IDF로 관련 정책 조항 검색 → Qwen2.5 14B로 답변 초안 작성 순서로 학교 서버에서 동작했습니다(검색 기반 RAG). 문의 40건 중 37건에서 초안 작성 또는 상담사 전달 경로가 기준과 일치했습니다. 이 수치는 처리 경로 평가이며 답변 내용의 정확도가 아닙니다. 기준 경로는 AI가 작성했고 사람이 검토하지 않은 개발용 기준입니다. 자세한 결과는 [CS 처리 경로 평가 보고서](reports/cs_route_eval/COMPLETION_REPORT.md)에 있습니다.

공개 웹 데모는 학교 GPU 서버를 상시 운영하지 않고 시연할 수 있도록 Gemini API를 사용합니다. 정책이 16개 조항으로 짧아 별도 검색 없이 전체 조항을 문의와 함께 전달합니다. Gemini가 답변 초안·근거 조항 번호·인용문을 반환하면, 코드가 인용 근거가 정책 원문에 있는지 확인합니다. 상담사가 초안을 검토한 뒤 답변을 게시합니다. 주문 확인이 필요하거나 근거가 부족한 문의는 상담사가 직접 처리합니다.

## 데이터

<데이터 1> AI Hub 속성기반 감정분석 데이터: 쇼핑몰 > 패션 > 여성의류

- 리뷰 17,500건: AI Hub Training 15,500건, Validation 2,000건
- 속성 라벨 63,352행, 속성 유형 18개
- Training을 Train/Dev로 나누고 Validation은 별도 Test로 보존했습니다. 같은 리뷰의 속성 행들은 동일한 분할에 배치했습니다. 전체 감성 라벨이 없는 297건은 임의로 채우지 않았습니다.
- AI Hub 원본 ZIP, 전처리 CSV, 실사용 HAR 및 고객 원문, 모델 가중치는 공개 대상에서 제외합니다. AI Hub 데이터는 [AI Hub](https://www.aihub.or.kr)에서 직접 신청해 받아야 합니다.

자세한 검증과 분포는 [데이터 검증 보고서](reports/data_validation_report.md)와 [EDA 보고서](reports/eda_report.md)에 있습니다.

## 저장소 구조

```text
├── src/
│   ├── preprocessing/load_aihub.py      # AI Hub 원천·라벨 ZIP → 리뷰·속성 CSV
│   ├── analysis/                        # EDA, 속성 구간 라벨 점검
│   ├── llm_insight/                     # Qwen2.5 리뷰 분석 실험
│   └── models/
│       ├── baseline_*.py                # TF-IDF + 로지스틱 회귀 (v1, v2)
│       ├── transformer/                 # KLUE-BERT·KoELECTRA 파인튜닝
│       ├── aspect_extraction/           # 속성 구간 탐지 v1
│       ├── aspect_extraction_v2/        # CharBoundaryExtractor v2
│       └── llm_absa/                    # LLM 속성 감성 분석 실험
├── desktop_review/                      # Windows 앱 화면·실행 소스
├── scripts/                             # HAR 변환, 분석 실행, HTML 리포트 생성
├── installer/                           # Setup.exe 빌드 스크립트
├── streamlit_cloud_demo_20261108/       # Streamlit 웹 데모, 가상 정책 16개 조항
├── configs/                             # LLM 실험·리포트 설정
├── examples/synthetic_reviews.jsonl     # 합성 리뷰 18건
├── docs/final_presentation.pdf          # 최종 발표 자료
├── tests/
├── reports/
│   ├── data_validation_report.md
│   ├── eda_report.md
│   ├── baseline/  baseline_v2/          # TF-IDF 실험 결과
│   ├── transformer/  transformer_v2/    # Transformer 실험 결과·오류 분석
│   ├── aspect_extraction*/              # 속성 구간 탐지 결과·점검
│   ├── llm_absa/  llm_insight_prototype/  # LLM 실험 결과
│   ├── absa_method_review/              # 속성 감성 분석 방법 검토
│   ├── dev68_comparison/                # 5개 시스템 비교 근거
│   ├── cs_route_eval/                   # CS 처리 경로 평가
│   └── figures/                         # EDA·혼동행렬·비교 그림
├── requirements.txt
└── requirements-llm-insight.txt
```

## 공개 코드 실행

전처리와 탐색적 데이터 분석(EDA)은 저장소 루트에서 실행합니다. AI Hub에서 받은 원천·라벨 ZIP은 `Women's clothing data/Training/`과 `Women's clothing data/Validation/` 아래에 각각 `01.원천데이터/`, `02.라벨링데이터/` 구조로 둡니다. ZIP을 수동으로 풀 필요는 없습니다.

<코드 1> 전처리·EDA 실행 (Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas openpyxl matplotlib
python src/preprocessing/load_aihub.py
python src/analysis/eda_reviews.py
```

<코드 2> 감성 분류 실험

```bash
python -m pip install -r requirements.txt
python src/models/baseline_v2_sentiment.py
python src/models/baseline_v2_aspect_sentiment.py
```

Transformer 학습은 GPU가 필요하며 실행 순서와 주의 사항은 [Transformer 실행 안내](reports/transformer/RUNNING.md)를 참고하세요.

<코드 3> Streamlit 데모

```bash
cd streamlit_cloud_demo_20261108
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

상품 리포트와 저장된 상담 시연은 API 키 없이 볼 수 있습니다. Gemini 초안 기능의 설정은 [데모 안내](streamlit_cloud_demo_20261108/README.md)와 [설정 예시](streamlit_cloud_demo_20261108/.streamlit/secrets.toml.example)를 참고하세요.

Windows 앱의 구성과 필요한 모델 파일은 [앱 안내](desktop_review/README.md)에 있습니다.

보고서의 `<project_root>`, `<gpu_uuid>` 등은 실험 서버의 경로와 장치 번호를 가린 표시입니다. 보고서가 언급하는 `models/`와 `data/`의 파일은 공개하지 않습니다.

## 한계와 향후 과제

- 5개 시스템 비교는 68건의 작은 Dev 표본 결과입니다. 보존한 AI Hub Test 2,000건으로 최종 평가가 필요합니다.
- 실제 무신사 후기에 대해서는 속성 누락·오탐·감성 오류를 사람 라벨로 검증하지 않았습니다.
- CS 초안은 처리 경로만 정량 평가했습니다. 실제 정책에서 답변의 정책 준수와 근거 적절성 평가가 필요합니다.
