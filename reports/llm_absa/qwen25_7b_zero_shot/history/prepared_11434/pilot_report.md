# Qwen2.5 7B pilot 준비 및 실행 보류
2026-09-20. 상태: BLOCKED_BEFORE_INFERENCE.

고정 규칙: Dev의 고유 review_id 문자열을 정렬하고 Python random.Random(42).sample(...,100)으로 100개를 무작위 선택했다. 해당 리뷰의 모든 341 Aspect 행을 원본 순서로 포함했다. 이전 설계의 hash-sort 방식 대신 이번 명시 지시의 seed42 무작위 선정을 적용했다. 결과·오류에 기반한 표본 선택은 없다.

선정 ID·ordinal·정답·표현은 models/llm_absa/qwen25_7b_zero_shot/에 보관한다. 아직 추론 요청은 없다.

클래스 support: negative81, neutral15, positive245.
Aspect support: 사이즈45, 기능34, 디자인31, 착용감30, 색상26, 가격25, 소재24, 핏23, 품질19, 활용성18, 길이18, 신축성16, 촉감9, 두께9, 무게9, 마감3, 제품구성2, 냄새0.
작은 표본 특히 neutral15와 냄새0의 한계를 유지한다. 표본을 좋은 결과가 나오도록 교체하지 않는다.

- 실제 완료 Qwen 행: 0 / 341.
- 실패율, latency, token count, 전체 예상 시간: 미측정(null). 0% 실패나 성공으로 표현하지 않는다.
- Warmup: 미실행.
- 전체 Dev 진행: 보류. 운영 조건 미확인으로 gate를 평가할 수 없다.
- 미해결 실패율 1%는 운영 기준이며 모델 성능 선정 기준이 아니다.

KoELECTRA 6개 checkpoint의 저장 예측을 같은 341행에서 재집계했다. prepared_pilot_comparison.csv 및 prepared_pilot_encoder_summary.csv(ddof=1), prepared_pilot_per_aspect_metrics.csv를 참조한다. Qwen 결과는 없다.

차단 사유: endpoint 메타데이터는 읽을 수 있으나 현재 사용자는 UID1014, 관측 Ollama PID1299054의 소유자는 UID1025다. system/user ollama service unit 모두 not-found였다. /api/ps는 비어 있어 실제 runner GPU도 확인할 수 없다. 다른 사용자 환경변수/비공개 설정은 읽지 않았다. HTTP 접근성만으로 작업 허용과 단일 GPU 설정이 입증되지는 않는다.

필요 조치: 서비스 운영자가 이번 작업 사용 허용과 실행 중 daemon의 physical GPU UUID 한 개 제한 설정을 확인해 제공해야 한다. 서버 재시작·설정 변경을 임의 수행하지 않는다. 그 뒤 합성 warmup으로 schema/seed 지원과 실제 단일 GPU 배치를 확인한 후 pilot→조건부 full Dev를 진행한다.

