# 체크포인트 2 독립 검증

- 상태: passed
- Test/Validation 경로 차단 및 Train/Dev split 검사: passed
- Train/Dev review_id 교집합: 0
- Dev 입력/배치 고유 review_id: 32/32
- Dev 최초/최종 커버리지: 100%/100%
- JSON schema 성공률: 100%
- quote 상태: {'exact_match': 58, 'failed': 6, 'normalized_match': 5}
- 저장 지표 재계산: passed
- 저장 집계 재계산: passed
- 요청 journal: 25건, 통신 재시도 0건, 모두 qwen2.5:7b
- 최대 실제 batch prompt+output: 1628 / 4096 tokens
- LLM 입력 리뷰 필드: review_id, text만 허용됨
- 판매자 숫자·source finding 검사: passed
- Test 데이터는 상품 선정·프롬프트 개발·모델 입력·평가에 사용하지 않음
- 초기 탐색에서 Test 포함 통합 파일을 한 차례 메모리에 로드했으나 Test 행 출력·실험 사용은 하지 않았음

체크포인트 2에서 중지한다.
