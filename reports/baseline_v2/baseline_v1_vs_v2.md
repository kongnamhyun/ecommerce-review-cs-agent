# Baseline v1 vs v2 (Dev only)

## overall

| experiment | accuracy | macro_f1 | weighted_f1 | positive_f1 | neutral_f1 | negative_f1 | neutral_precision | neutral_recall | neutral_predicted | negative_to_neutral |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.790545 | 0.737183 | 0.799117 | 0.885891 | 0.571006 | 0.754653 | 0.510582 | 0.647651 | 378 | 67 |
| O-G1 | 0.813526 | 0.750458 | 0.814787 | 0.904890 | 0.580750 | 0.765734 | 0.565079 | 0.597315 | 315 | 66 |

선택: O-G1, 설정 {'input': 'A', 'weight': 'mild', 'ngram': [2, 4], 'normalization': 'raw'}. 추천: v2.

원정밀도 개선 +0.013275 = +1.3275%p. 요청한 반올림 기준 개선 +0.013258 = +1.3258%p.

향후 Transformer 비교 기준: Dev Macro F1 > 0.750458.

[모든 설정·후보·오류 변화 보고서](overall_v2_report.md)

## aspect

| experiment | accuracy | macro_f1 | weighted_f1 | positive_f1 | neutral_f1 | negative_f1 | neutral_precision | neutral_recall | neutral_predicted | negative_to_neutral |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | 0.844922 | 0.694818 | 0.858644 | 0.931281 | 0.378132 | 0.775042 | 0.288194 | 0.549669 | 576 | 251 |
| A-N1 | 0.877685 | 0.708290 | 0.877256 | 0.945070 | 0.368330 | 0.811470 | 0.383513 | 0.354305 | 279 | 125 |

선택: A-N1, 설정 {'input': 'A', 'weight': 'mild', 'ngram': [2, 5], 'normalization': 'minimal'}. 추천: v2.

원정밀도 개선 +0.013472 = +1.3472%p. 요청한 반올림 기준 개선 +0.013490 = +1.3490%p.

향후 Transformer 비교 기준: Dev Macro F1 > 0.708290.

[모든 설정·후보·오류 변화 보고서](aspect_v2_report.md)

## 검증

두 과제 Train/Dev/Test ID overlap=0, target 결측=0. Test는 구조 검증만 수행. 선택 모델 재학습 예측 일치. v1 및 데이터 해시 불변. 원문 오류 표본과 모델은 Git 제외.

Aspect는 gold Aspect 감성분류이며 Aspect Detection은 미구현. 작은 Dev 개선은 통계적 유의성이나 최종 일반화 개선을 보장하지 않는다. 다음 단계는 neutral 과다 예측, 부정어 범위, 대상 Aspect와 주변 감정 분리의 개선이다.
