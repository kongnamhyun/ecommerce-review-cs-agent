# KoELECTRA token proposal + 문자 경계 보정 v2

기존 v1을 수정하지 않는 독립 실험이다. 입력은 `review_text`만 사용하고 `(aspect,evidence,start,end,score)`를 출력한다. 감성은 기존 Unweighted/Mild seed42 분류기를 별도로 연결한다.

## 고정 구조

1. 18속성별 GlobalPointer-style token span head가 rough proposal을 낸다.
2. proposal의 시작/끝 token hidden, aspect embedding, 상대 문자 위치와 문자 경계 특징을 조건으로 33×33 문자 boundary pair matrix를 점수화한다.
3. proposal logit≥0, refinement logit≥0을 고정하고 같은 `(aspect,start,end)`만 max score로 병합한다.

문자 후보 반경 16은 Train 위치 확정 gold의 preset coverage 99.9%를 처음 넘는 값으로 고정했다. 원래 문자 gold를 변경하지 않는다. 위치 미확정 리뷰만 제외하고 후보 밖 31개 Train 주석은 refinement loss에서 mask한다. 같은 리뷰의 proposal 및 다른 정상 주석은 유지한다.

## 재실행·재개

```bash
cd <project_root>
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

.venv/bin/python -B -m unittest src.models.aspect_extraction_v2.test_common

# 이미 data/config가 있으면 build_data는 덮어쓰지 않고 실패한다.
.venv/bin/python -B -m src.models.aspect_extraction_v2.build_data

# 실행 직전 nvidia-smi 확인 후 GPU UUID 한 장만 지정한다.
export CUDA_VISIBLE_DEVICES=<gpu_uuid>
.venv/bin/python -B -m src.models.aspect_extraction_v2.run train
.venv/bin/python -B -m src.models.aspect_extraction_v2.run predict-dev
.venv/bin/python -B -m src.models.aspect_extraction_v2.run pipeline-dev
unset CUDA_VISIBLE_DEVICES
.venv/bin/python -B -m src.models.aspect_extraction_v2.run verify

# 합성 원문 CLI
export CUDA_VISIBLE_DEVICES=<gpu_uuid>
.venv/bin/python -B -m src.models.aspect_extraction_v2.predict analyze \
  --text '디자인은 예쁜데 소매가 너무 길어요. ' --sentiment both
```

`run.py`는 flock으로 중복 실행을 막고 `execution_status.json`에 실제 child PID와 로그를 기록한다. `last.pt`는 100 optimizer step과 epoch 종료마다 모델·optimizer·scheduler·RNG·epoch/step을 저장한다. 같은 fingerprint의 checkpoint만 재개한다. Dev journal은 review_id 단위 append+fsync이며 checkpoint/config hash가 다른 행을 재사용하지 않는다.

재개 전에는 `execution_status.json`의 PID를 실제 `ps`와 대조한다. `final_metrics.json`이 있으면 학습을 다시 실행하지 않는다. 손상 JSONL이나 중복 ID는 삭제하지 말고 원인을 확인한다.

## 산출물

- 공개 코드·집계: `src/models/aspect_extraction_v2/`, `reports/aspect_extraction_v2/`
- 원문 포함 파생 데이터: `data/derived/aspect_extraction_v2/` (Git 제외)
- checkpoint·개별 예측·로그: `models/aspect_extraction_v2/` (Git 제외)

Test, 외부 API, 다운로드, 추가 seed, threshold 탐색은 이 실험 범위에 포함하지 않는다.
