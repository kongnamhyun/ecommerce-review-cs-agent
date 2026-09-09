# TF-IDF Baseline 결과

## 1. 실험 목적

TF-IDF + Logistic Regression의 첫 기준 성능. Dev Macro F1으로만 선택.

## 2. 데이터 구성

Train만 학습, Dev만 평가. Test는 ID/구조 검증에만 사용. 입력 SHA-256 불변.

## 3. Overall Sentiment 실험

| model | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|
| A | 0.7459 | 0.6831 | 0.7546 |
| B | 0.7905 | 0.7372 | 0.7991 |
| C | 0.7919 | 0.7355 | 0.7983 |

## 4. Overall 최종 선택 모델

Model B (Dev Macro F1 최대)

## 5. Aspect Sentiment 실험

| model | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|
| A | 0.7874 | 0.6300 | 0.8123 |
| B | 0.8449 | 0.6948 | 0.8586 |
| C | 0.8489 | 0.6904 | 0.8600 |

## 6. Aspect 최종 선택 모델

Model B (Dev Macro F1 최대)

## 7. 클래스별 성능

Overall

| sentiment | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.9314 | 0.8446 | 0.8859 | 933.0000 |
| neutral | 0.5106 | 0.6477 | 0.5710 | 298.0000 |
| negative | 0.7458 | 0.7637 | 0.7547 | 292.0000 |

Aspect

| sentiment | precision | recall | f1-score | support |
|---|---|---|---|---|
| positive | 0.9677 | 0.8975 | 0.9313 | 3707.0000 |
| neutral | 0.2882 | 0.5497 | 0.3781 | 302.0000 |
| negative | 0.7764 | 0.7737 | 0.7750 | 1485.0000 |

## 8. Aspect별 성능

| aspect | support | macro_f1 | accuracy |
|---|---|---|---|
| 냄새 | 28 | 0.2917 | 0.7500 |
| 제품구성 | 48 | 0.5478 | 0.9375 |
| 마감 | 83 | 0.5685 | 0.8795 |
| 두께 | 199 | 0.5693 | 0.6181 |
| 기능 | 523 | 0.6002 | 0.8853 |
| 가격 | 442 | 0.6170 | 0.9593 |
| 색상 | 359 | 0.6208 | 0.8635 |
| 활용성 | 217 | 0.6309 | 0.8479 |
| 착용감 | 430 | 0.6459 | 0.9256 |
| 사이즈 | 765 | 0.6608 | 0.7124 |
| 디자인 | 505 | 0.6747 | 0.8812 |
| 품질 | 349 | 0.6777 | 0.8653 |
| 소재 | 447 | 0.6800 | 0.8143 |
| 핏 | 330 | 0.6917 | 0.8606 |
| 길이 | 269 | 0.7051 | 0.7323 |
| 신축성 | 196 | 0.7332 | 0.9082 |
| 무게 | 165 | 0.7459 | 0.9394 |
| 촉감 | 139 | 0.8439 | 0.9424 |

## 9. 주요 오분류 사례

Overall 최대 혼동: {'truth': 'positive', 'prediction': 'neutral', 'count': 118}

Aspect 최대 혼동: {'truth': 'negative', 'prediction': 'neutral', 'count': 251}

각 상세 보고서에 최대 20개 오류 ID와 가설을 기록. 원문 표본은 models/baseline 아래 로컬 JSON에만 저장.

## 10. Baseline의 한계

현재 Aspect Baseline은 gold Aspect가 제공되는 조건의 Aspect Sentiment Classification 모델이며, 리뷰 원문에서 Aspect 자체를 추출하는 모델은 아직 아니다.

Accuracy만으로 판단하지 않는다. 희소 Aspect의 점수는 표본 수와 함께 해석한다. 오류 원인 분류는 자동 가설이며 수동 검토가 필요하다.

## 11. 다음 단계

Dev 오류 분석 및 중립 클래스 개선. Test 평가와 모델 확장은 이번 단계에서 수행하지 않았다.
