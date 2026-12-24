# Qwen 7B 동일 입력 평가

현재 상태: 고정 Pilot 341행과 전체 Dev 5,494행 평가 및 검증 완료. INVALID 0건.

결과는 `reports/llm_absa/qwen25_7b_zero_shot/`에 있다. 과거 11434 준비·차단 상태는 그 아래 `history/prepared_11434/`에 보존했다. `prepare`와 완료된 `run`은 exclusive-create 출력으로 기존 결과를 덮어쓰지 않으므로 재실행하지 않는다. 재현이 필요하면 별도 실험 디렉터리에서 수행한다.

검증:

```bash
cd ~/ecommerce-review-cs-agent
.venv/bin/python -B -m unittest src.models.llm_absa.test_evaluate
```

평가에 사용한 환경:

```json
{
  "endpoint": "http://127.0.0.1:11435",
  "model": "qwen2.5:7b",
  "digest": "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e",
  "physical_gpu_uuid": "<gpu_uuid>"
}
```

중단 후 재개할 때는 운영자가 실제 endpoint의 사용 허용, 현재 server PID, 정확한 한 GPU UUID, 서버측 단일 GPU 제한과 유효 시간을 다시 확인해야 한다. PID를 과거 기록에서 복사하거나 클라이언트 `CUDA_VISIBLE_DEVICES`만으로 증거를 대체하지 않는다. 확인서는 Git 제외 경로에 둔다.

```bash
.venv/bin/python -B -m src.models.llm_absa.evaluate run \
  --operator-attestation models/llm_absa/qwen25_7b_zero_shot/operator_attestation.json
```

동시 요청은 1이다. `run`은 Pilot 341행을 먼저 수행하고 미해결 실패율 1% 이하, 지속 실패 없음, 메타데이터·GPU 검사 통과 시 전체 Dev 5,494행을 진행한다. Pilot 완료 행은 재사용한다.

행 ID는 원본 CSV SHA256 + 0-based CSV logical row ordinal이다. tuple SHA는 `review_id`, `aspect`, `aspect_text`, gold의 로컬 대응 검증용이며 서버로 보내지 않는다. `requests.jsonl`은 각 start, attempt, final을 fsync한다. 형식 실패는 재시도 없이 INVALID, 일시 통신/서버 오류만 추가 최대 2회다. pending start 또는 깨진 마지막 JSON 줄이 남으면 기록 검토 전 자동 재개하지 않는다. 서버가 처리했는지 알 수 없는 중단 요청에 exactly-once 보장은 불가능하다. GPU OOM은 halt 기록 후 중단한다.

재개 시 config, 데이터, 프롬프트, schema, options, digest, Ollama 버전·template을 확인한다. 완료된 행의 ID/tuple과 중복도 검사한다. 기존 데이터 및 모델은 수정하지 않는다. 모든 원문 입력·개별 응답·Pilot ID·row manifest는 Git 제외 `models/llm_absa/` 아래만 두고 공개 보고서에는 집계만 저장한다.

주요 생성 파일은 `pilot_metrics.json`, `dev_metrics.json`, `comparison.csv`, `per_aspect_metrics.csv`, `operational_metrics.json`, `verification.json`, `pilot_report.md`, `llm_vs_encoder_report.md`이다. `prepared_*` CSV는 실행 전 encoder-only 자료이고, `pilot_*`/`dev_*` CSV는 실제 Qwen 결과를 포함한다. encoder 3-seed 표본표준편차는 ddof=1이다.

입력 예산은 message UTF-8 bytes+전체 template bytes+특수 토큰 여유 256+출력 64를 context 4,096와 비교하는 보수적 상한으로 보호한다. 응답 `prompt_eval_count`도 검사한다. 전체 실행의 속도·토큰·GPU 관측값과 제한은 `operational_metrics.json` 및 최종 보고서에 기록했다.
