# overall Baseline v2 Dev ablation

## 환경과 보존

Python: `/home/a202192019/ecommerce-review-cs-agent/.venv/bin/python`. 패키지: {'scikit-learn': '1.9.0', 'pandas': '3.0.5', 'numpy': '2.5.2', 'scipy': '1.18.1', 'joblib': '1.6.0'}. v1과 모든 데이터 SHA-256 불변 확인. Test는 구조·ID 확인만 수행, 예측/평가 없음.

## v1 설정

{'tfidf': {'analyzer': 'char', 'ngram_range': [2, 5], 'min_df': 2, 'max_df': 1.0, 'max_features': 50000, 'sublinear_tf': True}, 'classifier': {'C': 1.0, 'solver': 'lbfgs', 'tol': 0.0001, 'max_iter': 2000, 'random_state': 42, 'class_weight': 'balanced'}}

## neutral 진단

v1 neutral Precision=0.510582, Recall=0.647651, F1=0.571006. 정답 298건에 neutral 예측 378건으로 총량 기준 과다 예측. 다만 neutral 누락도 존재한다. balanced 보정과 클래스 경계 모호성의 영향을 구분하기 위해 가중치만 바꾸는 실험을 먼저/별도로 수행했다.

## 실험 설계

Overall: 가중치 3개 → 최고 가중치에서 ngram (2,4)/(2,6) → 최고 raw 설정의 normalization 1개. Aspect: balanced에서 입력 A/B/C → 최고 입력에서 None/mild → 최고 raw 설정 normalization. 각 과제 6개 후보; 동률은 먼저 실행한 단순 후보 유지. 전체 탐색이 아닌 순차 ablation이므로 변수 간 모든 상호작용을 검증하지 않는다.

Mild = sqrt(N/(3*n_class)), Training 평균 sample weight가 1이 되도록 재조정. TF-IDF 기타 설정과 LR C는 고정. normalization은 NFKC와 공백 정리만 추가; lowercase는 v1 기본 동작과 동일. 부정·문장부호·반복·이모티콘을 삭제하지 않는다.

| experiment | input | weight | ngram | normalization | actual_weights |
|---|---|---|---|---|---|
| O-W1 | A | none | [2, 5] | raw | None |
| O-W2 | A | balanced | [2, 5] | raw | {'positive': 0.5443425076452599, 'neutral': 1.7021857923497268, 'negative': 1.7377963737796374} |
| O-W3 | A | mild | [2, 5] | raw | {'positive': 0.768419881636034, 'neutral': 1.3588325726468053, 'negative': 1.3729727304848767} |
| O-G1 | A | mild | [2, 4] | raw | {'positive': 0.768419881636034, 'neutral': 1.3588325726468053, 'negative': 1.3729727304848767} |
| O-G2 | A | mild | [2, 6] | raw | {'positive': 0.768419881636034, 'neutral': 1.3588325726468053, 'negative': 1.3729727304848767} |
| O-N1 | A | mild | [2, 4] | minimal | {'positive': 0.768419881636034, 'neutral': 1.3588325726468053, 'negative': 1.3729727304848767} |

## 모든 Dev 결과

| experiment | accuracy | macro_f1 | weighted_f1 | positive_f1 | neutral_f1 | negative_f1 | neutral_precision | neutral_recall | neutral_predicted | negative_to_neutral |
|---|---|---|---|---|---|---|---|---|---|---|
| O-W1 | 0.814183 | 0.734109 | 0.804517 | 0.903259 | 0.535104 | 0.763964 | 0.615721 | 0.473154 | 229 | 53 |
| O-W2 | 0.790545 | 0.737183 | 0.799117 | 0.885891 | 0.571006 | 0.754653 | 0.510582 | 0.647651 | 378 | 67 |
| O-W3 | 0.812213 | 0.745961 | 0.812146 | 0.904915 | 0.564274 | 0.768696 | 0.561462 | 0.567114 | 301 | 65 |
| O-G1 | 0.813526 | 0.750458 | 0.814787 | 0.904890 | 0.580750 | 0.765734 | 0.565079 | 0.597315 | 315 | 66 |
| O-G2 | 0.810900 | 0.744474 | 0.810463 | 0.902985 | 0.560403 | 0.770035 | 0.560403 | 0.560403 | 298 | 64 |
| O-N1 | 0.813526 | 0.749698 | 0.813826 | 0.903743 | 0.570481 | 0.774869 | 0.563934 | 0.577181 | 305 | 63 |

## v1 vs best v2

| experiment | accuracy | macro_f1 | weighted_f1 | positive_f1 | neutral_f1 | negative_f1 | neutral_precision | neutral_recall | neutral_predicted | negative_to_neutral |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.790545 | 0.737183 | 0.799117 | 0.885891 | 0.571006 | 0.754653 | 0.510582 | 0.647651 | 378 | 67 |
| O-G1 | 0.813526 | 0.750458 | 0.814787 | 0.904890 | 0.580750 | 0.765734 | 0.565079 | 0.597315 | 315 | 66 |

전체 후보 중 Dev Macro F1 최대인 O-G1 선택. 원정밀도 개선 +0.013275 (+1.3275%p). 요청한 반올림 기준 개선 +0.013258 (+1.3258%p).

최종 추천: v2. 작은 Dev 개선을 일반화 성능 향상으로 단정하지 않는다. 선택 모델 재학습 예측 전체 일치. 저장 경로: models/baseline_v2/overall/best_overall_v2.joblib.

neutral F1 0.571006 → 0.580750; negative→neutral 67 → 66.

## Normalization

동일 설정 raw(O-G1) 대비 minimal(O-N1) Macro F1 차이 -0.000760. 이 비교만 normalization 효과로 해석한다.

### O-W1 클래스별 성능

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.860330 | 0.950697 | 0.903259 | 933.000000 |
| neutral | 0.615721 | 0.473154 | 0.535104 | 298.000000 |
| negative | 0.806084 | 0.726027 | 0.763964 | 292.000000 |

Confusion matrix (행=정답, 열=예측; positive/neutral/negative): [[887, 35, 11], [117, 141, 40], [27, 53, 212]]

### O-W2 클래스별 성능

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.931442 | 0.844587 | 0.885891 | 933.000000 |
| neutral | 0.510582 | 0.647651 | 0.571006 | 298.000000 |
| negative | 0.745819 | 0.763699 | 0.754653 | 292.000000 |

Confusion matrix (행=정답, 열=예측; positive/neutral/negative): [[788, 118, 27], [56, 193, 49], [2, 67, 223]]

### O-W3 클래스별 성능

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.902023 | 0.907824 | 0.904915 | 933.000000 |
| neutral | 0.561462 | 0.567114 | 0.564274 | 298.000000 |
| negative | 0.780919 | 0.756849 | 0.768696 | 292.000000 |

Confusion matrix (행=정답, 열=예측; positive/neutral/negative): [[847, 67, 19], [86, 169, 43], [6, 65, 221]]

### O-G1 클래스별 성능

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.907328 | 0.902465 | 0.904890 | 933.000000 |
| neutral | 0.565079 | 0.597315 | 0.580750 | 298.000000 |
| negative | 0.782143 | 0.750000 | 0.765734 | 292.000000 |

Confusion matrix (행=정답, 열=예측; positive/neutral/negative): [[842, 71, 20], [79, 178, 41], [7, 66, 219]]

### O-G2 클래스별 성능

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.898197 | 0.907824 | 0.902985 | 933.000000 |
| neutral | 0.560403 | 0.560403 | 0.560403 | 298.000000 |
| negative | 0.783688 | 0.756849 | 0.770035 | 292.000000 |

Confusion matrix (행=정답, 열=예측; positive/neutral/negative): [[847, 67, 19], [89, 167, 42], [7, 64, 221]]

### O-N1 클래스별 성능

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.901814 | 0.905681 | 0.903743 | 933.000000 |
| neutral | 0.563934 | 0.577181 | 0.570481 | 298.000000 |
| negative | 0.790036 | 0.760274 | 0.774869 | 292.000000 |

Confusion matrix (행=정답, 열=예측; positive/neutral/negative): [[845, 70, 18], [85, 172, 41], [7, 63, 222]]

## 오류 변화

{'v1_to_best_v2': {'fixed': 64, 'regressed': 29}}

| comparison | direction | review_id | truth | v1 | new | hypotheses |
|---|---|---|---|---|---|---|
| v1_to_best_v2 | fixed | 1254 | positive | neutral | positive | ['약한 부정/간접 표현'] |
| v1_to_best_v2 | fixed | 3786 | positive | neutral | positive | ['부정어 범위'] |
| v1_to_best_v2 | fixed | 5671 | positive | neutral | positive | ['부정어 범위'] |
| v1_to_best_v2 | fixed | 5966 | positive | neutral | positive | ['복합 감정 가능성', '부정어 범위'] |
| v1_to_best_v2 | regressed | 879 | neutral | neutral | positive | ['복합 감정 가능성', '부정어 범위', '약한 부정/간접 표현', 'neutral 모호성'] |
| v1_to_best_v2 | regressed | 6580 | negative | negative | neutral | ['복합 감정 가능성', '부정어 범위'] |
| v1_to_best_v2 | regressed | 8089 | negative | negative | positive | ['부정어 범위'] |
| v1_to_best_v2 | regressed | 9062 | negative | negative | positive | ['대상/주변 표현 또는 라벨 문맥 확인 필요'] |

두 보고서 합계 최대 20개 사례를 제시한다. 원문 표본은 Git 제외 models/baseline_v2 아래 dev_comparison_samples.json에만 저장. 표본은 fixed/regressed 방향별 파일 순서에서 선택했으며 대표 빈도를 추정하지 않는다. 자동 분류는 규칙 기반 가설이다. [표본 직접 검토 의견](dev_error_review.md)을 별도로 기록했다. 문맥 비교는 최종 모델과 별개로 A→C 예측 변화도 기록한다.

## 다음 비교 기준과 한계

향후 Overall/Aspect 해당 과제 Transformer는 Dev Macro F1 > 0.750458를 넘어야 한다. neutral Precision/Recall/F1과 저빈도 Aspect 성능도 함께 비교한다. 반복적인 Dev 선택으로 과적합될 수 있으므로 Test는 최종 평가까지 보존한다. Aspect는 gold Aspect가 주어진 감성 분류이며 Aspect Detection은 아니다.
