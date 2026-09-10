# Dev 오류 사례 검토

아래는 Dev 오류 중 대표 사례를 직접 읽은 정성 검토다. 유형별 전체 데이터에 수동 태그를 붙인 실험은 아니므로 특정 오류 유형 전체가 해결되었다고 일반화하지 않는다. 공개 보고서에는 원문 대신 ID와 해석을 기록한다. 원문은 Git 제외 `models/transformer/<model>/<task>/batch_32/dev_error_samples.json`에만 저장한다.

## Overall

| review_id | 유형 | TF-IDF v2 → KLUE-BERT / KoELECTRA | 해석 |
|---|---|---|---|
| 178 | 간접 불만 | neutral → negative / negative (정답 negative) | 재질·촉감의 불편함을 직접적인 강한 부정 단어 없이 표현한 사례에서 두 모델이 개선했다. |
| 773 | 복합 감정 | neutral → negative / negative (정답 negative) | 디자인 선호와 소재 불만이 공존하지만 주된 불만을 반영했다. |
| 879 | 복합 감정·neutral | positive → neutral / neutral (정답 neutral) | 여러 장단점이 섞인 리뷰를 단순 positive로 판단하던 오류를 수정했다. |
| 1084 | 부정어 범위 | neutral → negative / negative (정답 negative) | 착용의 편안함을 부정하는 표현을 두 모델이 negative로 분류했다. |
| 3060 | 짧은 표현·neutral | neutral → positive (KLUE-BERT, 정답 neutral) | 짧고 미지근한 평가를 긍정으로 과해석한 회귀 사례다. |
| 2852 | 복합 감정 | positive → neutral (KLUE-BERT, 정답 positive) | 부차적 단점 때문에 전체 긍정을 중립으로 낮추는 회귀도 남았다. |

Overall에서 두 Transformer는 neutral F1을 개선했지만, 서로 반대 방향의 오류도 남는다. Macro F1의 작은 모델 간 차이를 유의한 우위로 단정하지 않는다.

## Aspect: KLUE-BERT 대표 사례

| review_id / aspect | 유형 | TF-IDF v2 → KLUE-BERT | 해석 |
|---|---|---|---|
| 17 / 색상 | 부정어 범위 | neutral → negative (정답 negative) | 원하는 색상의 부재를 불만으로 구분했다. |
| 178 / 두께 | 짧은 표현·간접 불만 | neutral → negative (정답 negative) | 기대보다 얇다는 짧은 표현에서 개선했다. |
| 243 / 소재 | 부정 표현·비표준 표기 | negative → positive (정답 positive) | 불편함이 없다는 취지의 표현을 긍정으로 구분했다. |
| 330 / 사이즈 | 조건부 판단·neutral | positive → neutral (정답 neutral) | 조건부 착용 적합성 판단을 중립으로 수정했다. |
| 879 / 디자인 | 약한 긍정 | neutral → positive (정답 positive) | 무난하다는 평가를 라벨에 맞게 구분했다. |
| 879 / 촉감 | neutral 경계 | neutral → negative (정답 neutral) | 약한 촉감 불만을 더 강한 부정으로 판단했다. |
| 419 / 사이즈 | neutral 경계 | neutral → negative (정답 neutral) | 사이즈 선택 조언을 불만으로 과해석했다. |
| 223 / 디자인 | 입력·라벨 해석의 모호함 | positive → negative (정답 positive) | 분리 문구만 보면 부정으로도 읽힐 수 있다. 라벨 오류로 확정하거나 원본을 수정하지 않는다. |

### 주변 Aspect 감정 혼입의 해석 한계

review_id 879에는 서로 다른 Aspect 라벨이 존재하며 디자인은 개선됐지만 촉감은 악화됐다. 이번 입력은 gold aspect와 해당 aspect_text만 포함하므로 다른 Aspect 문장이나 전체 리뷰를 직접 읽지 않는다. 따라서 주변 문맥 혼입을 해결했다고 단정할 수 없다. 분리된 문구 자체의 모호함 및 neutral 경계 문제와 구분해야 한다. 전체 리뷰 문맥 추가나 Aspect Detection 실험은 수행하지 않았다.
