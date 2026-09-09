# overall TF-IDF Baseline (Dev only)

Train 13,706, Dev 1,523. Test는 구조·분포·ID 검증만 수행했으며 예측/평가는 하지 않았다.

## 설정 및 비교

A: word (1,2), 30,000 features. B: character (2,5), 50,000 features.
C: 두 TF-IDF를 FeatureUnion으로 결합 (최대 80,000 features).
공통: min_df=2, max_df=1.0, sublinear_tf=True. Word token pattern은 한 글자 단어도 포함.
Logistic Regression: C=1.0, balanced, lbfgs, max_iter=2000, tol=1e-4, random_state=42.
Vocabulary/IDF와 classifier는 Train에만 fit. 모든 후보 수렴 경고 없이 완료.

| model | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|
| A | 0.7459 | 0.6831 | 0.7546 |
| B | 0.7905 | 0.7372 | 0.7991 |
| C | 0.7919 | 0.7355 | 0.7983 |

## 선택 및 클래스별 성능

Model B: Dev Macro F1 최대(0.7372)이므로 선택.
Accuracy는 다수 클래스의 영향을 크게 받으며 Macro F1은 세 클래스 F1을 동일 가중한다.
balanced 가중치는 Train 빈도로 결정되며 희소 클래스의 recall 개선과 precision 감소가 함께 발생할 수 있다.
Word는 단어와 어절 조합, Character는 활용형·띄어쓰기 변형을 포착하며 Combined는 두 표현을 결합한다.

### Model A

| sentiment | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.9083 | 0.8071 | 0.8547 | 933.0000 |
| neutral | 0.4670 | 0.5470 | 0.5039 | 298.0000 |
| negative | 0.6377 | 0.7534 | 0.6907 | 292.0000 |

Confusion matrix: rows=true, columns=predicted; order=['positive', 'neutral', 'negative']

[[753, 121, 59], [69, 163, 66], [7, 65, 220]]
### Model B

| sentiment | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.9314 | 0.8446 | 0.8859 | 933.0000 |
| neutral | 0.5106 | 0.6477 | 0.5710 | 298.0000 |
| negative | 0.7458 | 0.7637 | 0.7547 | 292.0000 |

Confusion matrix: rows=true, columns=predicted; order=['positive', 'neutral', 'negative']

[[788, 118, 27], [56, 193, 49], [2, 67, 223]]
### Model C

| sentiment | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.9174 | 0.8574 | 0.8864 | 933.0000 |
| neutral | 0.5140 | 0.6174 | 0.5610 | 298.0000 |
| negative | 0.7577 | 0.7603 | 0.7590 | 292.0000 |

Confusion matrix: rows=true, columns=predicted; order=['positive', 'neutral', 'negative']

[[800, 109, 24], [67, 184, 47], [5, 65, 222]]

## Aspect별 평가

해당 없음

Aspect Macro F1은 항상 세 클래스 고정, zero_division=0. 특정 클래스가 없는 작은 평가 집합도 포함하므로 표본 수와 함께 해석해야 한다.

## 오류 분석

가장 큰 혼동: positive → neutral, 118건.
최대 20개를 혼동 방향, 짧은 문장, 복합 표현 중심으로 선택했다. 다음 분류는 규칙 기반 검토 가설이며 확인된 원인이 아니고 전체 오류 빈도를 대표하지 않는다.

| review_id | truth | prediction | hypothesis |
|---|---|---|---|
| 4661 | positive | negative | 복합 감정 가능성 |
| 7896 | positive | negative | 부정어 처리 확인 필요 |
| 14293 | positive | negative | 복합 감정 가능성 |
| 24541 | negative | positive | 복합 감정 가능성 |
| 35854 | negative | positive | 복합 감정 가능성 |
| 141 | neutral | positive | 복합 감정 가능성 |
| 2626 | neutral | positive | 복합 감정 가능성 |
| 4989 | neutral | positive | 중립 표현 모호성 |
| 1504 | neutral | negative | 중립 표현 모호성 |
| 1610 | neutral | negative | 복합 감정 가능성 |
| 3717 | neutral | negative | 중립 표현 모호성 |
| 50656 | negative | neutral | 짧은 문장/문맥 부족 |
| 62468 | positive | neutral | 짧은 문장/문맥 부족 |
| 64121 | neutral | positive | 짧은 문장/문맥 부족 |
| 178 | negative | neutral | 짧은 문장/문맥 부족 |
| 593 | positive | neutral | 복합 감정 가능성 |
| 633 | positive | neutral | 복합 감정 가능성 |
| 773 | negative | neutral | 복합 감정 가능성 |
| 1084 | negative | neutral | 부정어 처리 확인 필요 |
| 942 | positive | neutral | 복합 감정 가능성 |

표본 가설 집계: {'복합 감정 가능성': 11, '부정어 처리 확인 필요': 2, '중립 표현 모호성': 3, '짧은 문장/문맥 부족': 4}
표본 직접 검토: ID 4661은 소재 만족과 색상에 대한 실망이 공존한다. ID 24541은 시원함을 나타내는 단어 뒤에 부정이 붙어 있어 부정 범위 처리가 필요하다. ID 7896은 포장 불만이 주를 이루지만 gold는 positive여서 평가 대상 또는 라벨의 모호성을 검토해야 한다. ID 1504는 편안함과 품질 불만이 함께 나타난다. ID 50656은 크기와 두께만 짧게 기술하여 평가 문맥이 부족하다. 이는 라벨 오류 확정이 아닌 수동 검토 의견이다.
원문 발췌는 Git 제외 경로 models/baseline/overall/dev_error_samples.json에서 최대 20개 확인 가능하다.

## 재현성 및 한계

선택 모델 재학습 후 Dev 예측 전체 일치; joblib 재로딩 예측 전체 일치.
Train/Dev/Test ID overlap 모두 0, target 결측 0. Test 사용은 검증으로 제한.
현재 Aspect Baseline은 gold Aspect가 제공되는 조건의 Aspect Sentiment Classification 모델이며, 리뷰 원문에서 Aspect 자체를 추출하는 모델은 아직 아니다.
TF-IDF는 어순과 장거리 문맥, 반어, 복합 감정 처리가 제한된다. 현재 review_id 검증은 유사 문장·상품 중복까지 제거한다는 뜻이 아니다.
다음 단계: Dev 오류 표본 수동 검토와 희소/중립 클래스 분석. Test는 향후 최종 평가까지 보존한다.
