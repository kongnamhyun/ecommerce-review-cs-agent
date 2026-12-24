# 동일 gold 입력 감성분류 비교 준비 결과
2026-09-20. Qwen 생성 추론은 실행되지 않았다. 이 문서는 실행 보류 및 준비 결과 보고서이며 성능 비교 완료 보고서가 아니다.

## 모델·환경 확인
- endpoint: http://127.0.0.1:11434
- Ollama: 0.33.3
- 모델: qwen2.5:7b, GGUF Q4_K_M
- digest: 845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e
- 기존 조사 모델/양자화/version/digest와 일치.
- 실제 physical GPU 배치/개수: 미확인. 작업 사용 권한: 운영자 확인 미확보.
- 관측 GPU 메모리(MiB): GPU0 4297/40960, GPU1 19807/40960, GPU2 7830/40960, GPU3 21605/40960. 모두 A100-PCIE-40GB. 과거 보고서보다 GPU3 점유량이 증가했다. 이 값은 Ollama 점유량이나 PyTorch peak allocated가 아니다.
- metadata API만 호출. /api/chat 및 /api/generate 호출 0건. 기존 daemon PID1299054 UID1025는 현재 UID1014와 다르다. /api/ps models=[].
- 학교 서버의 다른 사용자는 계속 작업 중이며 이번 작업은 GPU model load를 요청하지 않았다.

## 고정 실험
prompt.txt는 한국어 zero-shot 단일 템플릿이다. 라벨 정의는 기존 Training 기반 라벨 감사와 가이드를 참고했다. Dev 결과로 prompt를 튜닝하지 않았다.
입력은 aspect, aspect_text 두 필드. review_id, 정답, 기존 예측, 통계, review_text는 요청 allow-list에 없다. 매 요청 system+user 두 message만 사용한다.
temperature0, seed42, num_ctx4096, num_predict64, stream=false, 동시 요청1, timeout120초. 동일 일시 오류는 추가2회 재시도, 형식 실패는 INVALID이며 정답 보정이나 오분류 재시도는 없다.
JSON schema는 코드에 고정돼 있다. 설치된 엔진에서 schema 및 seed가 실제 적용되는지는 GPU gate 미충족으로 합성 warmup을 실행하지 못해 아직 미검증이다.
prompt SHA256 및 template SHA256, 생성 설정, data hash, config fingerprint는 experiment_config.json에 기록했다. 고정 seed나 temperature0가 bit-level 결정성을 보장하지 않는다.

## 데이터·저장 대응
Dev5494행. 각 행을 CSV hash:logical ordinal로 식별하고 review_id/aspect/aspect_text/정답 tuple SHA256을 로컬에 보존했다. 같은 속성·표현도 ordinal이 다르면 유지한다.
기존 6개 metric의 원본 Dev hash와 현 CSV hash가 일치하며 각 예측은 5494행이다. 전체 Accuracy/Macro F1/Weighted F1 재계산도 기존 JSON과 일치했다. raw 예측에는 개별 행 key가 없지만 immutable CSV hash+ordinal+metric 재현으로 순서 대응을 검증했다.
pilot은 seed42의100리뷰341행이다. pilot valid 결과를 full Dev에서 재사용하도록 append-only journal과 resume 검증을 구현했다.

## 현재 결과
Qwen 완료 행 0/5494, pilot 완료0/341. Qwen Accuracy/F1/클래스별 성능/실패율/입력 잘림/속도/토큰/메모리 모두 미측정이다. dev_metrics.json은 실제 평가 전이므로 생성하지 않았다.
prepared_dev_comparison.csv 및 prepared_dev_encoder_summary.csv는 기존 encoder-only 재집계다.

|3-seed 평균|Unweighted|Mild|Qwen|
|---|---:|---:|---|
|Macro F1|0.730046|0.755989|미측정|
|Weighted F1|0.910485|0.909380|미측정|
|negative Precision|0.855377|0.879398|미측정|
|negative Recall|0.902581|0.833895|미측정|
|neutral F1|0.342137|0.443423|미측정|

seed별 전체/표본 점수와 표본표준편차(ddof=1), Aspect별 support/성능은 prepared_* CSV에 있다. Qwen과의 차이/순위는 계산하지 않았다. 양자화7B 단일 zero-shot 조건과 Train fine-tuning된 encoder의 차이를 유지하며 최종 모델을 자동 선정하지 않는다. 0.03 기준도 적용하지 않는다.

## 검증·한계
합성 테스트에서 INVALID의 전체분모·FN·3-class macro, 3×4 confusion matrix, JSON schema 검증, 요청 allow-list, format 무재시도, transient 재시도 최대2회, 완료행 재사용, 불확실한 in-flight 차단, 권한 미확인 차단을 검증했다. 실제 서버 E2E 및 중단 후 서버 수준 exactly-once는 아직 미검증이며 후자는 일반 HTTP에서 보장할 수 없다.

latency는 향후 load_duration/warmup과 실제 row 요청 시간을 나누고 p50/p95, 처리량, token counts, 재시도 포함 시간을 기록한다. NVIDIA 관측량과 allocator peak를 구분한다. encoder 추론시간은 미측정이며 저장 예측 읽기 시간이나 학습시간을 사용하지 않는다.
공개 파일에는 개별 입력/응답·pilot ID가 없으며 모두 기존 Git 제외 models/ 아래 저장했다.

## 보존·다음 조치
기존 README와 미커밋 소스/보고서는 변경하지 않았다. Test CSV, 통합 원문 CSV, 원본 Validation 데이터를 내용으로 열지 않았다. 기존 보존 manifest의 해당 파일은 size/mtime metadata로만 확인해 Test byte hash 재조회도 피한다. 나머지 기존 파일은 SHA256까지 대조한다. 상세 결과는 verification.json에 기록한다.
14B·32B 생성, 다운로드, 학습, 패키지 변경, 유료/외부 API, 공유 서비스 재시작, stage/commit/push는 수행하지 않았다.

서비스 운영자의 사용 허용과 서버측 단일 GPU UUID 제한 근거가 필요하다. 해당 확인 후 실제 schema·runner 배치를 합성 warmup으로 확인하고 고정 pilot의 운영 gate를 통과하면 추가 질문 없이 전체 Dev로 이어지도록 코드를 준비했다. 현재 요청에서 허용한 차단 분기에 따라 여기서 추론을 보류한다.

