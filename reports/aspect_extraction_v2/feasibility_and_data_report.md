# v2 문자 경계 사전 타당성 및 데이터 보고서

Train 통계만으로 문자 후보 반경을 `16`자로 고정했다. 선택 규칙은 preset 중 위치 확정 Train 주석 99.9% 이상을 처음 만족하는 최소값이다.

|split|전체 리뷰/주석|위치 확정 리뷰/주석|proposal supervision|refinement supervision|refinement mask|
|---|---:|---:|---:|---:|---:|
|train|13,950/50,407|13,767/49,528|49,528|49,497|31|
|dev|1,550/5,494|1,541/5,456|5,456|5,453|3|

Gold-oracle Dev refinement 후보 coverage는 99.9450%, 기존 v1 예측 proposal의 반경 내 일대일 coverage는 67.0638%다. 전자는 구조 상한, 후자는 실제 proposal bottleneck으로 서로 다른 값이다.

위치 미확정 리뷰만 제외한다. 후보 범위 밖 gold는 proposal positive에는 쓰되 refinement loss에서 mask하며, 같은 리뷰의 다른 정상 gold는 보존한다. 원래 문자 gold는 변경하지 않는다.
Test에는 접근하지 않았다.
