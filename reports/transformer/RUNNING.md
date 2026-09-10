# Transformer 실험 실행 안내

프로젝트의 `.venv/bin/python`을 직접 사용한다. 기존 활성화 스크립트에는 이동 전 경로가 남아 있으므로 `source`에 의존하지 않는다.

```bash
cd ~/ecommerce-review-cs-agent
.venv/bin/python -m pip install -r requirements.txt
nvidia-smi
# 실행 직전 가장 여유 있는 GPU 번호로 지정한다. 아래의 3은 이번 실행 예시다.
export CUDA_VISIBLE_DEVICES=3
.venv/bin/python -B src/models/transformer/train_overall.py --prepare
.venv/bin/python -B src/models/transformer/train_overall.py --model klue_bert
.venv/bin/python -B src/models/transformer/train_overall.py --model koelectra
.venv/bin/python -B src/models/transformer/train_aspect.py --model klue_bert
.venv/bin/python -B src/models/transformer/train_aspect.py --model koelectra
```

네 작업은 동시에 실행하지 않는다. 각 학습 직전에 GPU 상태를 다시 확인한다. 완료된 metrics JSON이 있으면 코드는 재학습을 거부하여 기존 실험을 보호한다. 재실험은 결과를 별도 보존한 후 명시적으로 수행해야 하며 위 명령이 기존 결과를 자동 갱신하지 않는다. `--prepare`는 환경·길이 측정 보고서를 갱신하므로 기존 실험의 preparation.json도 먼저 보존한다.

모델 revision은 preparation.json에 고정되어 있고 학습에서는 준비된 로컬 캐시만 로딩한다. 매 epoch 최적 checkpoint를 같은 실험의 `batch_32/best`에 저장하며 optimizer/resume checkpoint는 저장하지 않는다. OOM 때만 batch 16, 8로 순차 재시작한다. 이 경우 배치 변경과 실패 내역은 `*_oom.json`에 기록된다.

입력 CSV는 수정하지 않는다. Test는 스키마·클래스·리뷰 ID 검사만 하고 Dataset/모델 평가에 전달하지 않는다. 학습 전후 데이터 CSV 및 기존 baseline 모델·보고서 SHA-256을 비교한다. Dev 최적 checkpoint를 다시 로딩해 예측 동일성까지 확인한다.

Native PyTorch 학습 루프를 사용하므로 accelerate/datasets는 설치하지 않았다. 기본 CE, AdamW, 3 epochs, seed 42이며 완전한 GPU bit-level 결정성은 보장하지 않는다. 공유 GPU의 다른 작업 때문에 학습 시간은 단독 하드웨어 벤치마크가 아니다.
