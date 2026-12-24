# 실행·재개 안내

작업 경로는 `<project_root>`다. `/tmp/aspect_extraction_src`는 과거 임시 초안이며 실행하거나 다시 복사하지 않는다.

## 확인 순서

1. `reports/aspect_extraction/execution_status.json`의 PID를 실제 `ps`와 대조한다. 다른 사용자의 프로세스는 건드리지 않는다.
2. 학습 완료 여부는 `final_metrics.json`, `progress.json`, `models/aspect_extraction/best.pt`로 확인한다. 완료됐다면 학습을 다시 실행하지 않는다.
3. 데이터는 이미 구축됐으며 `build_data`는 기존 파일이 있으면 중단한다. `audit`으로 config/data hash와 좌표를 검증하고 재사용한다.
4. 원래 `preservation_before.json`은 교체하지 않는다. 미완성 추출 소스의 허용 변경은 검증 보고서에 별도로 공개한다.

## 오프라인 실행

```bash
cd <project_root>
export OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# 실행 직전 nvidia-smi로 GPU 여유 확인. 아래는 이번에 사용한 UUID.
export CUDA_VISIBLE_DEVICES=<gpu_uuid>

.venv/bin/python -B -m unittest src.models.aspect_extraction.test_common src.models.aspect_extraction.test_runtime
.venv/bin/python -B -m src.models.aspect_extraction.audit

# 미완료 학습이 있을 때만 실행. last.pt optimizer/RNG/배치 위치부터 재개.
.venv/bin/python -B -m src.models.aspect_extraction.run train

# 완료 학습을 재사용. 완료된 리뷰 journal은 config/checkpoint 해시로 검증.
.venv/bin/python -B -m src.models.aspect_extraction.run predict-dev
.venv/bin/python -B -m src.models.aspect_extraction.run pipeline-dev
.venv/bin/python -B -m src.models.aspect_extraction.run verify
.venv/bin/python -B -m src.models.aspect_extraction.notes
git diff --check

# 아래 입력은 데이터셋에서 복사하지 않은 합성 예문.
.venv/bin/python -B -m src.models.aspect_extraction.predict analyze \
  --text '디자인은 예쁜데 소매가 너무 길어요.' --sentiment both
```

`run`은 flock으로 중복 실행을 막고 단계별 로그를 `models/aspect_extraction/*.log`에 append한다. 실행 명령·PID·시작/종료 시각·종료 코드는 `execution_status.json`에 기록한다. PID는 과거 기록일 수 있으므로 실제 실행 여부를 확인한다. `run_status.json`은 학습 중간 위치 또는 완료 상태다.

JSONL 중복 ID·손상 행·fingerprint 불일치는 조용히 버리지 않고 중단한다. 손상 파일이 발견되면 백업 후 원인을 먼저 확인해야 한다. 감성 연결은 조건별 완성 파일을 해시 확인 후 재사용하며, 중간에 중단된 조건은 다시 추론할 수 있다. 학습 강제중단/재개 GPU 일치 테스트는 수행하지 않았다.

## 산출물

- `reports/aspect_extraction/experiment_config.json`: 학습 전 고정 설정과 데이터 해시
- `data_audit.json`, `data_report.md`, `data_integrity.json`: 전체/사용/제외·매칭·속성 분포·좌표/보호 검증
- `progress.json`, `final_metrics.json`: epoch 결과, 최고 epoch, 재로딩 일치, 시간/GPU
- `dev_extraction_metrics.json`, `pipeline_metrics.json`, `error_analysis.json`: Dev 지표
- `verification.json`, `completion_details.json`: 재계산·행 대응·해시·제한점
- `experiment_report.md`, `resume_and_limitations.md`: 결과 해석과 커버리지
- `data/derived/aspect_extraction/`: 원문 포함 파생/제외 주석(Git 제외)
- `models/aspect_extraction/`: checkpoint·개별 예측·로그(Git 제외)

데이터 제외/경계 한계가 있으므로 전체 Dev 성능 또는 서비스 준비 완료로 해석하지 않는다. Test·추가 seed·튜닝은 이번 범위 밖이다.
