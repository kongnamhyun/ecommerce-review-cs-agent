# Qwen2.5 7B vs 14B — frozen prompt 비교

| 지표 | 7B | 14B | 14B-7B | 우수 | 해석 |
|---|---:|---:|---:|---|---|
| input_review_count | 32 | 32 | 0 | tie | 동일 입력 |
| batch_count | 17 | 17 | 0 | tie | 동일 배치 |
| first_pass_coverage | 1.0 | 1.0 | 0.0 | tie | 최초 리뷰 커버리지 |
| final_coverage | 1.0 | 1.0 | 0.0 | tie | 최종 리뷰 커버리지 |
| json_schema_success_rate | 1.0 | 1.0 | 0.0 | tie | 최종 schema 성공률 |
| json_repair_count | 0 | 0 | 0 | tie | 낮을수록 안정적 |
| recovery_count | 0 | 0 | 0 | tie | 낮을수록 안정적 |
| finding_count | 69 | 71 | 2 | not_ranked | 많다고 반드시 우수하지 않음 |
| exact_match | 58 | 65 | 7 | 14B | 원문 exact quote |
| normalized_match | 5 | 5 | 0 | not_ranked | 정규화 후 quote |
| failed_quote | 6 | 1 | -5 | 14B | 낮을수록 우수 |
| quote_validation_rate | 0.9130434782608695 | 0.9859154929577465 | 0.07287201469687699 | 14B | 검증 근거 비율 |
| aspect_precision | 0.8064516129032258 | 0.855072463768116 | 0.04862085086489021 | 14B | 속성 존재 precision |
| aspect_recall | 0.6097560975609756 | 0.7195121951219512 | 0.1097560975609756 | 14B | 우선순위 2 |
| aspect_f1 | 0.6944444444444445 | 0.7814569536423841 | 0.08701250919793957 | 14B | 속성 존재 F1 |
| aspect_sentiment_precision | 0.6612903225806451 | 0.7714285714285715 | 0.11013824884792633 | 14B | 속성×감성 precision |
| aspect_sentiment_recall | 0.4880952380952381 | 0.6428571428571429 | 0.15476190476190482 | 14B | 속성×감성 recall |
| aspect_sentiment_f1 | 0.5616438356164384 | 0.7012987012987013 | 0.13965486568226293 | 14B | 우선순위 3 |
| sentiment_agreement | 0.7884615384615384 | 0.8709677419354839 | 0.08250620347394544 | 14B | 우선순위 5 |
| gold_top_negative | 마감\|품질\|길이 | 마감\|품질\|길이 | N/A | tie | 동일 gold |
| model_top_negative | 마감\|가격\|기능 | 마감\|디자인\|길이 | N/A | not_ranked | 고유 review_id 빈도 |
| top_negative_recovered | 1 | 2 | 1 | 14B | 우선순위 1 |
| extraction_seconds | 194.59042916540056 | 265.4890417046845 | 70.89861253928393 | 7B | 낮을수록 효율적 |
| seconds_per_review | 6.080950911418768 | 8.29653255327139 | 2.215581641852623 | 7B | 추출 기준 |
| seller_seconds | 28.911156070418656 | 36.47288788296282 | 7.561731812544167 | 7B | 판매자 문장 생성 |
| gpu_memory_mib | 5266 | 9862 | 4596 | 7B | runner 전용 메모리 |
