# 체크포인트 2 사전 합격 기준

Dev 결과를 보기 전에 아래 기준을 고정했다. 상품 1개 규모 시제품의 잠정 기준이다.

- `final_review_coverage`: `1.0`
- `unknown_review_ids`: `0`
- `final_schema_errors`: `0`
- `unverified_quotes_in_seller_report`: `0`
- `unverified_numbers_in_seller_report`: `0`
- `evidence_validation_rate`: `0.95`
- `aspect_presence_micro_f1`: `0.7`
- `matched_aspect_sentiment_agreement`: `0.75`
- `top_negative_required`: `min(2, K)`

기준 변경 시 기존 값·변경 이유·시점을 별도 버전으로 기록한다. 이번 실행에서는 기준을 변경하지 않는다.
