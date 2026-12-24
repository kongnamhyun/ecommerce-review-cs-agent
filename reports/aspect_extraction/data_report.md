# 원문 리뷰 속성·근거 추출 데이터 구축 보고서

AI Hub Training에서 만든 기존 review_id Train/Dev split만 사용했다. Test 원문은 decode·분석하지 않았다.

|split|전체 리뷰|전체 주석|사용 리뷰|사용 주석|리뷰 커버리지|주석 커버리지|
|---|---:|---:|---:|---:|---:|---:|
|train|13,950|50,407|8,323|27,150|59.66%|53.86%|
|dev|1,550|5,494|1,541|5,456|99.42%|99.31%|

매칭 상태:

|split|exact unique|normalized unique|multiple|unmatched|token/window 불가|
|---|---:|---:|---:|---:|---:|
|train|49,799|406|74|128|8,265|
|dev|5,441|44|3|6|970|

Train token 길이 p99=126.0, max=270를 확인해 max_length=128, stride=32를 고정했다.
확정 Train 근거의 token 길이 최대값에 따라 max_span_tokens=33로 고정했다.

위치 미확정 리뷰는 전체 제외한다. 토큰 표현 불가 리뷰는 Train에서만 제외하고 Dev 정답과 평가 분모는 모두 유지한다.
정규화 매칭은 공백 run별 원문 범위를 보존해 역매핑하고, 원문 substring을 다시 정규화한 round-trip이 라벨 표현과 같은 경우만 확정했다.
파생 JSONL에는 원문과 원래 라벨 표현이 포함되므로 Git 제외 경로에 저장했다. 공개 보고서에는 집계만 포함한다.
