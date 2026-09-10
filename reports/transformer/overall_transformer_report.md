# overall Transformer Dev 비교

| model | accuracy | macro_f1 | weighted_f1 | negative_f1 | neutral_f1 | positive_f1 | best_epoch | seconds | peak_GiB |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF v2 | 0.813526 | 0.750458 | 0.814787 | 0.765734 | 0.580750 | 0.904890 | N/A | not measured | N/A |
| klue_bert | 0.854892 | 0.807376 | 0.856852 | 0.846287 | 0.649435 | 0.926407 | 3 | 100.733816 | 3.058544 |
| koelectra | 0.851609 | 0.807635 | 0.855570 | 0.848896 | 0.651017 | 0.922992 | 1 | 149.177415 | 3.568849 |

## klue_bert

| epoch | train_loss | dev_loss | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|---|
| 1 | 0.465449 | 0.350191 | 0.848982 | 0.798054 | 0.851073 |
| 2 | 0.273201 | 0.353090 | 0.849639 | 0.806756 | 0.854972 |
| 3 | 0.189839 | 0.404306 | 0.854892 | 0.807376 | 0.856852 |

### Epoch 1 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.845878 | 0.808219 | 0.826620 | 292.000000 |
| neutral | 0.615385 | 0.671141 | 0.642055 | 298.000000 |
| positive | 0.932535 | 0.918542 | 0.925486 | 933.000000 |

### Epoch 2 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.881679 | 0.791096 | 0.833935 | 292.000000 |
| neutral | 0.598383 | 0.744966 | 0.663677 | 298.000000 |
| positive | 0.944944 | 0.901393 | 0.922655 | 933.000000 |

### Epoch 3 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.853659 | 0.839041 | 0.846287 | 292.000000 |
| neutral | 0.626168 | 0.674497 | 0.649435 | 298.000000 |
| positive | 0.935519 | 0.917471 | 0.926407 | 933.000000 |

Dev Macro F1 하락 epoch: []. 과적합 가능성 또는 학습 변동으로 해석하며 단일 seed로 확정하지 않는다. 최적 epoch=3. TF-IDF 대비 개선 +0.056918 (+5.6918%p).

GPU 시작 상태: {'physical_gpu': '3', 'nvidia_smi': '0, GPU-91fcd142-3194-3d12-cd38-8bf19a53471e, NVIDIA A100-PCIE-40GB, 11746, 40960, 31\n1, GPU-6b30428b-75bf-71a8-3f01-f75579a72080, NVIDIA A100-PCIE-40GB, 21497, 40960, 0\n2, GPU-614d16c5-d6aa-b774-ee5e-a3a20ea3aa20, NVIDIA A100-PCIE-40GB, 9519, 40960, 46\n3, GPU-e56265ed-69de-738b-d683-52fbf895e538, NVIDIA A100-PCIE-40GB, 5681, 40960, 55\n', 'name': 'NVIDIA A100-PCIE-40GB', 'total_bytes': 42298834944, 'torch': '2.6.0+cu118', 'cuda': '11.8', 'cuda_available': True, 'bf16': True}. max_length=128, batch=32, precision=bf16. 학습 시간은 3 epoch 학습·Dev·저장을 포함하며 다운로드·tokenization은 제외한다. Peak allocated는 다른 프로세스 사용량을 제외한다. Checkpoint: `models/transformer/klue_bert/overall/batch_32/best`.

TF-IDF 오류 수정 148행, TF-IDF 정답 악화 85행. 원문은 Git 제외 checkpoint 인접 JSON에만 저장.

| row | review_id | aspect | direction | gold | tfidf | encoder |
|---|---|---|---|---|---|---|
| 5 | 178 |  | fixed | negative | neutral | negative |
| 25 | 773 |  | fixed | negative | neutral | negative |
| 31 | 879 |  | fixed | neutral | positive | neutral |
| 40 | 1084 |  | fixed | negative | neutral | negative |
| 41 | 1125 |  | fixed | negative | neutral | negative |
| 73 | 2852 |  | regressed | positive | positive | neutral |
| 74 | 3060 |  | regressed | neutral | neutral | positive |
| 80 | 3263 |  | regressed | positive | positive | neutral |
| 111 | 5244 |  | regressed | negative | negative | neutral |
| 129 | 5554 |  | regressed | neutral | neutral | negative |

## koelectra

| epoch | train_loss | dev_loss | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|---|
| 1 | 0.534651 | 0.341464 | 0.851609 | 0.807635 | 0.855570 |
| 2 | 0.282702 | 0.349583 | 0.847012 | 0.805809 | 0.853047 |
| 3 | 0.212512 | 0.373704 | 0.847012 | 0.792704 | 0.847828 |

### Epoch 1 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.841751 | 0.856164 | 0.848896 | 292.000000 |
| neutral | 0.609971 | 0.697987 | 0.651017 | 298.000000 |
| positive | 0.948023 | 0.899250 | 0.922992 | 933.000000 |

### Epoch 2 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.853659 | 0.839041 | 0.846287 | 292.000000 |
| neutral | 0.589674 | 0.728188 | 0.651652 | 298.000000 |
| positive | 0.953917 | 0.887460 | 0.919489 | 933.000000 |

### Epoch 3 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.816993 | 0.856164 | 0.836120 | 292.000000 |
| neutral | 0.612583 | 0.620805 | 0.616667 | 298.000000 |
| positive | 0.934426 | 0.916399 | 0.925325 | 933.000000 |

Dev Macro F1 하락 epoch: [2, 3]. 과적합 가능성 또는 학습 변동으로 해석하며 단일 seed로 확정하지 않는다. 최적 epoch=1. TF-IDF 대비 개선 +0.057177 (+5.7177%p).

GPU 시작 상태: {'physical_gpu': '3', 'nvidia_smi': '0, GPU-91fcd142-3194-3d12-cd38-8bf19a53471e, NVIDIA A100-PCIE-40GB, 11746, 40960, 8\n1, GPU-6b30428b-75bf-71a8-3f01-f75579a72080, NVIDIA A100-PCIE-40GB, 21145, 40960, 8\n2, GPU-614d16c5-d6aa-b774-ee5e-a3a20ea3aa20, NVIDIA A100-PCIE-40GB, 8501, 40960, 9\n3, GPU-e56265ed-69de-738b-d683-52fbf895e538, NVIDIA A100-PCIE-40GB, 4661, 40960, 7\n', 'name': 'NVIDIA A100-PCIE-40GB', 'total_bytes': 42298834944, 'torch': '2.6.0+cu118', 'cuda': '11.8', 'cuda_available': True, 'bf16': True}. max_length=128, batch=32, precision=bf16. 학습 시간은 3 epoch 학습·Dev·저장을 포함하며 다운로드·tokenization은 제외한다. Peak allocated는 다른 프로세스 사용량을 제외한다. Checkpoint: `models/transformer/koelectra/overall/batch_32/best`.

TF-IDF 오류 수정 149행, TF-IDF 정답 악화 91행. 원문은 Git 제외 checkpoint 인접 JSON에만 저장.

| row | review_id | aspect | direction | gold | tfidf | encoder |
|---|---|---|---|---|---|---|
| 5 | 178 |  | fixed | negative | neutral | negative |
| 25 | 773 |  | fixed | negative | neutral | negative |
| 31 | 879 |  | fixed | neutral | positive | neutral |
| 33 | 942 |  | fixed | positive | neutral | positive |
| 40 | 1084 |  | fixed | negative | neutral | negative |
| 11 | 330 |  | regressed | negative | negative | neutral |
| 73 | 2852 |  | regressed | positive | positive | neutral |
| 74 | 3060 |  | regressed | neutral | neutral | negative |
| 80 | 3263 |  | regressed | positive | positive | neutral |
| 93 | 3874 |  | regressed | positive | positive | neutral |

## 선택 및 한계

Dev Macro F1 추천: koelectra. seed=42를 Python/NumPy/PyTorch/Transformers에 고정했으나 GPU bit-level 결정성은 보장하지 않는다. 기본 CrossEntropyLoss, lr=2e-5, weight_decay=0.01(bias/LayerNorm 제외), warmup=10%, grad clip=1.0, 3 epochs로 고정. Test prediction/loss/metric은 없다. Aspect는 gold aspect+aspect_text pair만 사용하며 detection/전체 리뷰 문맥은 없다. TF-IDF Aspect v2의 최소 정규화와 encoder tokenizer 자체 정규화 차이는 비교 한계이다. Macro F1은 세 클래스 고정, zero_division=0이며 희소 Aspect는 support와 함께 해석한다.
