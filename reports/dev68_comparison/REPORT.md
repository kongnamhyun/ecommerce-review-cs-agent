# Dev68 원문 기반 5개 시스템 비교 · 2026-12-12

> 공개본 안내: 이 폴더에는 보고서, bootstrap 결과, 발표용 표, 평가 코드만 있습니다. 아래에서 언급하는 `preflight.json`, `scores.json`, `execution.json`, 리뷰별 예측, 입력 데이터, 모델 가중치는 공개하지 않으므로 저장소만으로 재실행할 수 없습니다.

발표용 단일 표와 선정 문구는 [slide_table.md](slide_table.md)에 있다. 기존 TF-IDF·KLUE-BERT의 속성 감성 분류 입력은 사람 정답 구간에서 공통 탐지기의 예측 구간으로 바꿔 연결했다. 두 분류기의 학습 가중치와 전처리는 그대로 재사용했다.

## 데이터와 원래 점수 확인

- 원 실행 폴더 `models/llm_insight_prototype/dev68_three_model_actual_20261113_v2/`의 설정, Dev68 순서, 입력·골드·평가 대상 해시 및 시스템별 저장 예측을 대조했다. 상품명 그룹 개수는 25·19·7·10·7건으로 동일하다. 전체 감성은 67건이며 긍정 43·중립 14·부정 10이다. 44676의 전체 감성 정답은 없어서 추출 평가에만 들어간다.
- 공통 온톨로지 18개, 사람 주석 240행, 고유 리뷰×속성 220개와 리뷰×속성×감성 225개를 사용했다. 모든 시스템에서 전체 감성 67/67, 추출 68/68이 성공했다.
- KoELECTRA·Gemini·Qwen은 보관된 전체 감성과 추출 예측을 재사용했다. 원래 `dev68_runner.py`의 `evaluate()`로 새 추론 전에 기존 세 모델을 채점했고, 두 과제의 저장 지표·건수·인용 통계와 정확히 일치했다. 새 시스템도 같은 함수로 채점했다. TF-IDF·KLUE-BERT·KoELECTRA의 속성명 탐지 결과와 점수는 정확히 일치했다.
- 공통 탐지 결과는 KoELECTRA의 68건 저장 finding 순서를 유지하고, 모델 메타데이터의 문자 좌표로 원문을 잘라 속성 및 표현을 전부 대조했다. 기존 Linux CPU 재현 결과의 finding 목록과도 일치했다. 리뷰·finding 순서는 그대로 담고 JSON 키 순서와 직렬화 공백만 정규화했다.

| 해시 대상 | SHA-256 |
|---|---|
| 전체 감성 정규 입력 67건 · ID와 원문 | `3e1bddc61d4eddd5c62253f0305317b45fbc6436b870166b3a1413833ebf904f` |
| CharBoundaryExtractor v2 공통 탐지 68건 · ID 및 속성/근거 200행 | `9585485803ac6294ee404b0cb8118e9ed5956496c5bd8b4c9b84b4d718e8290e` |

## 사용 모델과 입력 방식

| 시스템 | 전체 감성 | 속성 감성·추출 |
|---|---|---|
| TF-IDF+로지스틱 회귀 v2 | `models/baseline_v2/overall/best_overall_v2.joblib` O-G1. 원문, 문자 2–4그램, 기본 소문자화, mild 가중치 | `models/baseline_v2/aspect/best_aspect_v2.joblib` A-N1. 속성 + ` [SEP] ` + 예측 근거, 문자 2–5그램, NFKC·공백 축약·양끝 공백 제거·소문자화, mild 가중치 |
| KLUE-BERT | `models/transformer/klue_bert/overall/batch_32/best/` epoch 3. 단일 원문 | `models/transformer/klue_bert/aspect/batch_32/best/` epoch 2. 저장된 fast BERT 토크나이저의 `text=속성`, `text_pair=예측 근거` |
| KoELECTRA | `models/transformer/koelectra/overall/batch_32/best/`의 저장 예측 | CharBoundaryExtractor v2 `models/aspect_extraction_v2/best.pt` + `models/transformer/koelectra/aspect/batch_32/best/` Unweighted seed 42의 저장 예측 |
| Gemini | `gemini-3.5-flash-lite` 저장 예측 | 동일 모델의 원문 기반 저장 추출 |
| Qwen | `qwen2.5:14b` 저장 예측 | 동일 모델의 원문 기반 저장 추출. 원 설정의 Ollama digest `7cdf5a0187d5c58cc5d369b255592f7841d1c4696d45a8c8a9489440385b22f6` |

TF-IDF v2 선택은 기존 `reports/transformer/transformer_vs_tfidf.md`에 맞췄다. 두 벡터라이저 모두 50,000차원, min_df=2, max_df=1.0, sublinear TF, L2 정규화이고, 로지스틱 회귀는 lbfgs, C=1.0이다. 클래스 배열은 negative, neutral, positive다. KLUE-BERT 두 체크포인트는 `klue/bert-base` revision `77c8b3d707df785034b4e50f2da5d37be5f0f546`, 최대 입력 128토큰, 동적 패딩 8의 배수, 클래스 ID 0/1/2가 각각 negative/neutral/positive다. 학습 당시 속성 감성 입력의 두 필드는 속성명과 속성 표현이며, 이번에는 두 필드 모두 동일한 탐지기가 낸 결과를 전달했다. 사람 정답은 채점에만 사용했다.

## KoELECTRA 대비 paired bootstrap 95% 구간

차이는 각 시스템의 점수에서 KoELECTRA 점수를 뺀 값이다. 리뷰 ID 단위로 복원 재표집 10,000회, NumPy seed 42를 사용했다. 전체 감성의 67건 표집과 추출의 68건 표집을 따로 생성하고 각 과제 안에서는 모든 모델에 같은 표본을 적용했다. 중복으로 뽑힌 리뷰는 매번 집계했다. 원 채점 함수로 점추정치를 계산했고, bootstrap 집계는 같은 산식으로 가속한 뒤 복원 표본을 원 함수와 대조했다. 구간은 차이 분포의 2.5·97.5백분위수다.

| 시스템 | 전체 감성 차이 [95% 구간] | 속성명 탐지 차이 [95% 구간] | 속성×감성 차이 [95% 구간] |
|---|---:|---:|---:|
| TF-IDF v2 | -0.1016 [-0.2453, +0.0314] | 0.0000 [0.0000, 0.0000] | -0.0189 [-0.0455, +0.0071] |
| KLUE-BERT | -0.0195 [-0.1155, +0.0757] | 0.0000 [0.0000, 0.0000] | -0.0120 [-0.0379, +0.0118] |
| Gemini | -0.1265 [-0.2428, -0.0238] | +0.0403 [-0.0091, +0.0905] | -0.0021 [-0.0594, +0.0560] |
| Qwen2.5 14B | -0.0827 [-0.2310, +0.0533] | -0.0076 [-0.0618, +0.0452] | -0.0485 [-0.1155, +0.0195] |

탐지기를 공유하는 세 시스템의 탐지 차이 [0, 0]은 실험 구성에서 생긴 결과다. Gemini의 탐지와 KoELECTRA의 속성×감성 순위는 점추정치이며 대응 차이 구간에 0이 포함됐다. 이 구간은 다중 비교 보정이 없는 소규모 Dev68 표본 안의 불확실성이다. 별도 상품군이나 최종 Test의 성능은 이 기록으로 확정할 수 없다.

## 실행 범위 및 재현

추가 두 시스템만 Linux CPU에서 실행했다. KLUE-BERT는 FP32, 배치 32이며 학습 당시 저장된 토크나이저 입력 형식을 유지했다. 새로운 GPU 실행, 모델 학습·다운로드, LLM·API 요청, 최종 Test 접근, Git 작업, PPT 수정은 없었다. 기존 평가 파일 및 가중치의 해시를 실행 전후에 확인했다. 측정한 시간은 탐지기를 생략한 분류 단계에 해당하므로 전체 처리 속도와 비교하지 않았다.

- `preflight.json` 입력·탐지 해시, 체크포인트·토크나이저 설정과 원본 파일 해시
- `scores.json` 반올림 전 점수, 원 채점 데이터 및 재현 검증
- `bootstrap.json` 반올림 전 구간
- `execution.json` Python 및 패키지, 실행 장치, 과거 시스템 설정과 단계별 시간
- `predictions_private.json`, `common_boundary_v2_private.json` 리뷰별 예측과 공통 탐지 목록

프로젝트 루트에서 새 출력 경로를 사용한다.

```bash
.venv/bin/python -X utf8 -B reports/dev68_comparison/run_comparison.py \
  --repo "$PWD" --output /tmp/dev68_five_system_repeat
```
