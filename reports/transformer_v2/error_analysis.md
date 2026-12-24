# KoELECTRA Aspect weighting Dev 오류 분석

대표 Dev 변화 사례만 수동 검토했다. 공개 파일에는 원문을 싣지 않고 review ID, Aspect, label 변화와 해석만 남긴다. 원문이 포함된 상세 표본은 Git 제외 경로 `models/transformer_v2/koelectra/aspect/<mode>/batch_32/dev_error_samples.json`에 저장했다.

| mode | review_id | Aspect | gold | unweighted → weighted | 유형 | 해석 |
|---|---|---|---|---|---|---|
| mild/balanced | 871 | 색상 | neutral | positive → neutral | 약한 평가·부정 범위 | 강한 긍정이 아닌 완곡한 평가를 neutral로 복구했다. |
| mild/balanced | 879 | 촉감 | neutral | negative → neutral | 복합 리뷰의 Aspect 경계 | 해당 Aspect의 약한 불만을 negative보다 neutral로 구분했다. |
| mild/balanced | 2767 | 사이즈 | neutral | negative → neutral | 짧은 정도 표현 | 정도 차이가 있는 사이즈 진술을 neutral로 복구했다. |
| mild/balanced | 2852 | 두께 | neutral | negative → neutral | 간접·약한 평가 | 단순 두께 관찰에 가까운 문구를 neutral로 복구했다. |
| mild/balanced | 3081 | 사이즈 | neutral | negative → neutral | 조건부 조언 | 구매 사이즈 조언을 곧바로 negative로 처리하던 오류를 수정했다. |
| mild/balanced | 9515 | 길이 | neutral | neutral → negative | neutral 회귀 | 아쉬움이 포함된 짧은 표현은 여전히 negative 경계로 이동했다. |
| mild/balanced | 43987 | 두께 | neutral | neutral → negative | neutral 회귀 | 비교·정도 표현에서 반대 방향 회귀가 남았다. |
| mild/balanced | 17 | 색상 | negative | negative → neutral | neutral false positive | 완곡한 불만을 neutral로 완화해 잘못 분류했다. |
| mild/balanced | 178 | 촉감 | negative | negative → neutral | 짧은 간접 불만 | 약한 강도의 촉감 불만을 neutral로 과도하게 흡수했다. |
| mild/balanced | 879 | 디자인 | positive | positive → neutral | 약한 긍정 | 강하지 않은 긍정 표현이 neutral로 이동했다. |
| mild | 6895 | 디자인 | negative | negative → neutral | 간접 불만 | 희망·아쉬움 형태의 간접 부정을 neutral로 잘못 완화했다. |
| balanced | 992 | 색상 | positive | positive → neutral | neutral 과다 예측 | 강도가 약한 긍정을 neutral로 흡수하는 Balanced 경향을 보여준다. |
| balanced | 1254 | 디자인 | positive | positive → neutral | neutral 과다 예측 | 약한 긍정을 neutral로 흡수하는 Balanced 경향을 보여준다. |

Weighting은 완곡한 neutral을 더 많이 찾았지만, 표현 강도가 약한 positive/negative까지 neutral로 이동시켰다. 집계에서도 이 현상이 확인된다. Mild best는 neutral true positive가 84→136으로 늘면서 false neutral이 104→199로 증가했고, Balanced best는 true positive가 172까지 늘었지만 false neutral도 327까지 증가했다. 따라서 Balanced의 높은 Recall만으로 더 좋은 모델이라고 판단하지 않는다.

이번 입력은 gold `aspect`와 `aspect_text`만 사용한다. 전체 리뷰 문맥이나 주변 Aspect 감정을 입력하지 않았으므로 주변 감정 혼입을 해결했다고 주장할 수 없고, Aspect Detection 성능과도 무관하다. 일부 짧은 구절은 라벨만 보면 의미가 모호하지만 원본 라벨을 오류로 단정하거나 수정하지 않았다.
