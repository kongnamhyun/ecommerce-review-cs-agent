# LLM 리뷰 인사이트 시제품 — 체크포인트 1

이 문서는 상품별 리뷰 수 분석까지만 기록한다. 프롬프트 구현과 LLM 호출은 시작하지 않았다.

## 1. 확인한 실제 데이터 파일과 컬럼

- `Women's clothing data/Training/02.라벨링데이터/TL_쇼핑몰_01.패션_1-1.여성의류.zip`: UTF-8 JSON 155개. 확인 key: Aspects, Domain, GeneralPolarity, Index, MainCategory, ProductName, RDate, RawText, ReviewScore, Source, Syllable, Word
- `data/model/aspect_sentiment_train.csv` 및 `data/model/aspect_sentiment_dev.csv`: review_id, aspect, aspect_text, aspect_sentiment, split, model_split
- 리뷰 ID=`Index`/`review_id`, 상품 proxy=`ProductName`, 원문=`RawText`, 속성=`aspect`, 속성 감성=`aspect_sentiment`.
- 실제 product_id 컬럼은 없다.

## 2–4. 리뷰 수와 상품 분포

|항목|Train|Dev|
|---|---:|---:|
|고유 리뷰|13,950|1,550|
|상품 수|1,319|600|
|10개 이상 상품|393|17|
|20개 이상 상품|191|2|
|30개 이상 상품|116|1|
|50개 이상 상품|48|0|
|상품별 리뷰 수 최소|1.000|1.000|
|상품별 리뷰 수 중앙값|4.000|2.000|
|상품별 리뷰 수 평균|10.575|2.583|
|상품별 리뷰 수 최대|200.000|32.000|
|상품명 결측 리뷰|1|0|

Dev에서 고유 리뷰 30개 이상인 상품은 1개이므로 요청한 2~3개 조건을 충족하지 않는다.

## 5. 추천 Train 개발 상품

- `aihub_name_9386d4c91dacf392` / `OO 프** 밍크 베스트` / 200리뷰
- 다음 단계의 smoke test에는 이 중 고정 5개만 사용한다.

## 6–8. 추천 Dev 평가 상품과 기준

|순위|product_id|상품명|고유 리뷰 수|30개 이상|
|---:|---|---|---:|---|
|1|`aihub_name_9386d4c91dacf392`|OO 프** 밍크 베스트|32|예|
|2|`aihub_name_71e3b060a98727d0`|OO 여성 하** 쿨링 데님 3종|25|아니오|
|3|`aihub_name_63dcc5555c07eb5e`|OO 여성 오** 진 3종|19|아니오|

고유 review_id 수 내림차순, 동률이면 상품명 오름차순으로 선정했다. 감성이나 gold 성능은 후보 선정에 사용하지 않았다. 상품은 합치지 않았다.

## 9. 발견된 문제

- 상품 ID가 없고 익명화된 상품명만 존재한다. Train 상품명 결측은 1리뷰, Dev는 0리뷰다.
- Aspect 파일은 리뷰당 2~10행인 다중 행 구조다. 단순 행 수를 리뷰 수로 사용하면 과대 계산된다.
- 동일 review_id 다중 상품 연결, 정확히 동일한 리뷰 원문, 완전 중복 Aspect 행은 관측되지 않았다.
- Dev에서 30리뷰 이상 상품이 1개뿐이므로 나머지 후보는 각각 25개와 19개다.

## 10. 다음 단계에서 사용할 리뷰 수

- Train prompt/smoke: 5개
- 첫 Dev end-to-end 상품: 32개
- 체크포인트 2 전 고유 리뷰 합계: 37개
- 나머지 Dev 상품과 큰 모델은 체크포인트 2 승인 전 실행하지 않는다.

## 11. Test 및 실행 상태

- 이 재현 분석 스크립트는 AI Hub Training ZIP과 기존 Train/Dev allowlist만 사용하며 Test 파일 경로가 없다.
- 최종 Test는 후보 선정·통계·평가에 사용하지 않았다.
- 다만 작업 초반 탐색 명령에서 통합 `review_dataset.csv` 전체를 한 번 메모리에 로드했다. Test 행을 출력·분석·선정·평가에는 사용하지 않았지만, 엄격한 ‘Test 파일 미열람’ 기준에서는 이 탐색 사실을 예외로 기록한다.
- LLM 호출은 0회다.

사용자의 명시적 승인 전에는 다음 단계로 진행하지 않는다.
