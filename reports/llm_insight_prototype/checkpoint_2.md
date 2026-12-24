# LLM 리뷰 인사이트 시제품 — 체크포인트 2

Qwen2.5 7B로 승인된 첫 Dev 상품 32개만 실행했다. 다른 Dev 상품과 큰 모델은 실행하지 않았다.

## 실행 요약

- 상품: `OO 프** 밍크 베스트` / `aihub_name_9386d4c91dacf392`
- 입력 리뷰: 32
- 프롬프트: `qwen25_7b_train_fewshot_v2` / `0d1de1022f9b2044d8370b20c8a17b2ffe5e1bbd3216897634fa19f9055e3057`
- 원문 예시가 포함된 전체 프롬프트: Git 제외 private 경로 `models/llm_insight_prototype/prompt_versions/frozen_prompt.txt`
- few-shot: True / IDs=['34851', '34859']
- 배치 수: 17
- 실제 prompt tokens: 18447
- 실제 output tokens: 6009
- 최초 커버리지: 100.00%
- 누락 ID: []
- recovery 결과: 0개
- 최종 커버리지: 100.00%
- 최초/최종 JSON schema 성공률: 100.00% / 100.00%

## 근거 검증

- exact_match: 58
- normalized_match: 5
- failed: 6
- 통과율: 91.30%

## Gold 자동 비교

- 속성 존재 P/R/F1: 0.8065 / 0.6098 / 0.6944
- 속성×감성 P/R/F1: 0.6613 / 0.4881 / 0.5616
- 매칭 속성 감성 일치율: 0.7885
- 상위 부정 K=3, required=2, gold=['마감', '품질', '길이'], predicted=['마감', '가격', '기능'], recovered=['마감']

## 판매자 리포트

- 자동 숫자 검사 통과: True
- 사람 검토 대기 주장: 5개
- 원문·대표 quote가 포함된 전체 판매자 리포트는 Git 제외 private 경로에 저장했다.

- 관찰: 가격 관련 평가에서 대부분의 고객들은 상품의 가격 대비 만족도를 긍정적으로 표현했습니다.
  - 제안: 가격 대비 만족도를 높이기 위해 고객 서비스에서 가격 혜택을 강조하고, 적립금이나 특가 정보를 더 자주 제공할 수 있습니다.
- 관찰: 사이즈 관련 평가에서 대부분의 고객들은 상품의 사이즈가 넉넉하다는 긍정적인 의견을 제시했습니다.
  - 제안: 사이즈에 대한 긍정적인 피드백을 바탕으로 사이즈 가이드를 더욱 자세히 제공하고, 고객들이 쉽게 사이즈를 선택할 수 있도록 도와줄 수 있습니다.
- 관찰: 디자인 관련 평가에서 대부분의 고객들은 디자인이 마음에 들었다는 긍정적인 의견을 제시했습니다.
  - 제안: 디자인에 대한 긍정적인 피드백을 바탕으로 고객들이 더욱 만족할 수 있도록 디자인 선택과 관련된 정보를 제공하고, 다양한 옵션을 추가할 수 있습니다.

## 실행 시간

- 추출 요청 누적: 194.590초
- 판매자 문장 생성: 28.911초
- 합계: 223.502초
- Dev 리뷰당 평균: 6.081초

## Smoke와 토큰 배치

- Train smoke review_id: `34851`, `34859`, `34872`, `34874`, `34876` (숫자 review_id 오름차순 첫 5개)
- zero-shot은 ID 중복 1건과 quote 실패 3건 때문에 Train-only few-shot으로 전환했다.
- few-shot ID: `34851`, `34859`; Dev/Test ID는 예시에 사용하지 않았다.
- 최종 smoke는 5/5 커버리지, JSON schema 100%, exact 11건·failed 1건이었다.
- 배치는 리뷰 수가 아니라 system/user prompt, JSON schema, 리뷰 UTF-8 길이, 예상 출력과 안전 여유를 포함한 보수 추정으로 분리했다.
- 최종 예산은 prompt 2,450 + output 1,150 + safety 496 = context 4,096이다. Ollama의 실제 `prompt_eval_count`와 `eval_count`도 전 배치에 저장했다.
- Dev 최대 실제 prompt+output은 1,628토큰으로 context를 넘지 않았다.

## 실행 환경과 검증

- endpoint: `http://127.0.0.1:11435`, Ollama `0.23.2`
- GPU: index 3, UUID `<gpu_uuid>`
- 실행 직후 Ollama runner 메모리: 5,266 MiB (`nvidia-smi` process query)
- 저장 지표·집계·ID 배치·모델 digest·prompt hash 독립 재검산: passed
- 단위 테스트: 23개 passed
- 통신 재시도: 0회; JSON repair: 0회; 누락 recovery: 0회

## 발견된 문제와 다음 권고

- quote 검증률 91.30%로 95% 기준에 미달했다. 실패 6건은 집계와 판매자 리포트에서 제외했다.
- 속성 존재 F1 0.6944로 0.70 기준에 소폭 미달했고, 상위 부정 속성은 3개 중 1개만 회수했다.
- 판매자 문장 5개는 모두 사람 검토 대기이며, 금지 표현이 감지된 1개는 최종 판매자 이슈에서 제외되어 4개만 채택됐다.
- 다음 단계에서는 이번 결과를 보존한 채 Train 전용 quote-copy 오류 분석과 프롬프트/후처리 개선안을 설계하고, 동일 첫 Dev 상품에서 변경 효과를 비교한 뒤 다른 상품으로 확장하는 것이 적절하다.

## 사전 합격 기준

- final_review_coverage: True
- unknown_review_ids: True
- final_schema_errors: True
- unverified_quotes_in_seller_report: True
- unverified_numbers_in_seller_report: True
- unsupported_claim_human_goal: pending human review
- evidence_validation_rate: False
- top_negative_required: False
- aspect_presence_micro_f1: False
- matched_aspect_sentiment_agreement: True

## 제한과 Test 상태

AI Hub Train/Dev 데이터로 Qwen을 별도 파인튜닝하지 않았다. 프롬프트 개발은 Train에서 수행했고 확정 프롬프트 평가는 Dev에서 수행했다.
Test 데이터는 상품 선정, 프롬프트 개발, 모델 입력, 평가에 사용하지 않았다. 초기 탐색에서 통합 파일을 한 차례 메모리에 로드한 예외는 유지하며, 체크포인트 2에서는 allowlist와 split fail-fast를 적용했다.
Gold는 LLM Dev 추출 완료 후 자동 평가에서만 불러왔다. Gold 불일치는 hallucination으로 단정하지 않고 human audit 대상으로 남겼다.

체크포인트 2에서 중지한다.
