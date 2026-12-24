# v2 문자 경계 subgroup 독립 재계산

저장된 Dev 예측을 변경하지 않고 fast-tokenizer offset과 원본 문자 좌표를 독립 대조했다.
동일 리뷰·subgroup에서 strict `(aspect,start,end)` 최대 일대일 매칭을 사용했다.

|경계 원인|support|TP|FN|recall|
|---|---:|---:|---:|---:|
|token 경계 일치|4,486|2,278|2,208|0.507802|
|공백·uncovered 경계|945|0|945|0.000000|
|실제 token 내부 경계|15|0|15|0.000000|
|기타 offset 경계|10|0|10|0.000000|

Token 비표현 gold 합계는 970개이며 strict TP는 0개다. v2 구조가 문자 좌표를 표현할 수 있다는 사실과 이번 학습에서 그 경계를 실제 복원했다는 사실은 구분해야 한다.

Test에는 접근하지 않았다.
