# Qwen2.5 7B zero-shot Pilot 결과

## 실행 결과

- 고정 표본: seed 42로 선택한 100개 리뷰의 전체 341개 Aspect 행
- 완료: 341/341행, INVALID 0건, 미해결 실패율 0.00%
- 운영 판정: **PASS** (기준: 미해결 실패율 1% 이하, 단일 지정 GPU, OOM/지속 timeout 없음, 행 대응 정상)
- 체크포인트 재개: 중단 전 정상 170행을 검증 후 재사용했고 171번째 Pilot 행부터 재개했다. 중복 final은 없다.
- 실제 시간: row 요청 합계 164.987초, 요청 전 검증 포함 활성 시간 266.637초(중단 대기 제외).

## 성능

|지표|값|
|---|---:|
|Accuracy|0.865103|
|Macro F1 (고정 3클래스)|0.663989|
|Weighted F1|0.882203|
|negative Recall|0.679012|
|neutral F1|0.269231|

|class|Precision|Recall|F1|support|
|---|---:|---:|---:|---:|
|negative|0.873016|0.679012|0.763889|81|
|neutral|0.189189|0.466667|0.269231|15|
|positive|0.966805|0.951020|0.958848|245|

혼동행렬의 행은 실제 `[negative, neutral, positive]`, 열은 예측 `[negative, neutral, positive, INVALID]`이다.

```text
[55, 21, 5, 0]
[5, 7, 3, 0]
[3, 9, 233, 0]
```

Pilot은 운영 안전성 확인용이며 neutral support가 15, 냄새 support가 0이므로 세부 성능 해석은 전체 Dev 결과를 우선한다. 성능을 보고 prompt·모델·표본을 변경하지 않았다.
