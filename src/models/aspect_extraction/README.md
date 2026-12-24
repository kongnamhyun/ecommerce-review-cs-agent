# 원문 리뷰 속성·근거 추출 baseline

입력은 `review_text` 하나이며 출력은 `aspect`, `evidence`, `start`, `end`, `score` 목록이다. `score`는 보정 확률이 아닌 sigmoid 모델 점수다. 감성은 기존 KoELECTRA 분류기를 별도로 연결한다.

공개 코드·집계 보고서는 `src/models/aspect_extraction/`, `reports/aspect_extraction/`에 둔다. 원문이 포함된 파생 데이터·예측과 checkpoint는 Git 제외 경로 `data/derived/aspect_extraction/`, `models/aspect_extraction/`에 둔다.

```bash
cd ~/ecommerce-review-cs-agent

# Train/Dev 파생 데이터와 고정 config 생성
.venv/bin/python -B -m src.models.aspect_extraction.build_data

# 합성 검증
.venv/bin/python -B -m unittest src.models.aspect_extraction.test_common

# 실행 직전 GPU 상태를 보고 UUID 한 장만 노출
CUDA_VISIBLE_DEVICES=<GPU-UUID> .venv/bin/python -B -m src.models.aspect_extraction.train train

# 최고 checkpoint로 Dev 예측·재개 및 평가
CUDA_VISIBLE_DEVICES=<GPU-UUID> .venv/bin/python -B -m src.models.aspect_extraction.predict predict-dev

# 기존 Unweighted/Mild seed42 감성분류기 연결 평가
CUDA_VISIBLE_DEVICES=<GPU-UUID> .venv/bin/python -B -m src.models.aspect_extraction.predict pipeline-dev

# 저장 결과 재계산·무결성 검증·최종 보고서
.venv/bin/python -B -m src.models.aspect_extraction.verify

# 원문 한 건 분석
CUDA_VISIBLE_DEVICES=<GPU-UUID> .venv/bin/python -B -m src.models.aspect_extraction.predict analyze \
  --sentiment both --text '디자인은 예쁜데 소매가 너무 길어요.'
```

`last.pt`에는 optimizer, scheduler, RNG, shuffle generator, epoch/배치 위치가 저장돼 100 optimizer step 및 epoch 종료 지점에서 재개된다. `dev_predictions.jsonl`은 리뷰 단위 append-only journal이며 완료 ID를 재사용한다. 기존 완료 결과가 있으면 학습을 새로 시작하지 않는다.

첫 실험 설정은 seed 42, 3 epochs, AdamW, learning rate 2e-5, weight decay 0.01, warmup 0.1, BF16, effective batch 16이다. 상세 window·span 설정은 데이터 구축 시 Train 통계로 고정해 `reports/aspect_extraction/experiment_config.json`에 저장한다.
