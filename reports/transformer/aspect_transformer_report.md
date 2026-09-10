# aspect Transformer Dev 비교

| model | accuracy | macro_f1 | weighted_f1 | negative_f1 | neutral_f1 | positive_f1 | best_epoch | seconds | peak_GiB |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF v2 | 0.877685 | 0.708290 | 0.877256 | 0.811470 | 0.368330 | 0.945070 | N/A | not measured | N/A |
| klue_bert | 0.910994 | 0.728417 | 0.905120 | 0.868734 | 0.351738 | 0.964778 | 2 | 366.733756 | 2.108370 |
| koelectra | 0.916090 | 0.729790 | 0.910187 | 0.876685 | 0.342857 | 0.969827 | 3 | 460.747785 | 2.143717 |

## klue_bert

| epoch | train_loss | dev_loss | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|---|
| 1 | 0.325635 | 0.258342 | 0.908264 | 0.683638 | 0.895251 |
| 2 | 0.209327 | 0.227045 | 0.910994 | 0.728417 | 0.905120 |
| 3 | 0.161520 | 0.249531 | 0.913360 | 0.727947 | 0.907414 |

### Epoch 1 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.815476 | 0.922559 | 0.865719 | 1485.000000 |
| neutral | 0.518072 | 0.142384 | 0.223377 | 302.000000 |
| positive | 0.958724 | 0.964931 | 0.961818 | 3707.000000 |

### Epoch 2 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.851325 | 0.886869 | 0.868734 | 1485.000000 |
| neutral | 0.459893 | 0.284768 | 0.351738 | 302.000000 |
| positive | 0.957979 | 0.971675 | 0.964778 | 3707.000000 |

### Epoch 3 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.851733 | 0.893603 | 0.872166 | 1485.000000 |
| neutral | 0.451613 | 0.278146 | 0.344262 | 302.000000 |
| positive | 0.961867 | 0.973024 | 0.967413 | 3707.000000 |

Dev Macro F1 하락 epoch: [3]. 과적합 가능성 또는 학습 변동으로 해석하며 단일 seed로 확정하지 않는다. 최적 epoch=2. TF-IDF 대비 개선 +0.020127 (+2.0127%p).

GPU 시작 상태: {'physical_gpu': '3', 'nvidia_smi': '0, GPU-91fcd142-3194-3d12-cd38-8bf19a53471e, NVIDIA A100-PCIE-40GB, 11748, 40960, 35\n1, GPU-6b30428b-75bf-71a8-3f01-f75579a72080, NVIDIA A100-PCIE-40GB, 21145, 40960, 33\n2, GPU-614d16c5-d6aa-b774-ee5e-a3a20ea3aa20, NVIDIA A100-PCIE-40GB, 8503, 40960, 34\n3, GPU-e56265ed-69de-738b-d683-52fbf895e538, NVIDIA A100-PCIE-40GB, 4663, 40960, 23\n', 'name': 'NVIDIA A100-PCIE-40GB', 'total_bytes': 42298834944, 'torch': '2.6.0+cu118', 'cuda': '11.8', 'cuda_available': True, 'bf16': True}. max_length=128, batch=32, precision=bf16. 학습 시간은 3 epoch 학습·Dev·저장을 포함하며 다운로드·tokenization은 제외한다. Peak allocated는 다른 프로세스 사용량을 제외한다. Checkpoint: `models/transformer/klue_bert/aspect/batch_32/best`.

| aspect | support | accuracy | macro_f1 |
|---|---|---|---|
| 가격 | 442 | 0.979638 | 0.764395 |
| 기능 | 523 | 0.957935 | 0.718334 |
| 길이 | 269 | 0.795539 | 0.723169 |
| 냄새 | 28 | 0.857143 | 0.533333 |
| 두께 | 199 | 0.778894 | 0.658908 |
| 디자인 | 505 | 0.926733 | 0.643667 |
| 마감 | 83 | 0.963855 | 0.905851 |
| 무게 | 165 | 0.963636 | 0.727989 |
| 사이즈 | 765 | 0.803922 | 0.689553 |
| 색상 | 359 | 0.935933 | 0.702774 |
| 소재 | 447 | 0.910515 | 0.738527 |
| 신축성 | 196 | 0.938776 | 0.620317 |
| 제품구성 | 48 | 0.937500 | 0.577695 |
| 착용감 | 430 | 0.974419 | 0.802009 |
| 촉감 | 139 | 0.949640 | 0.802252 |
| 품질 | 349 | 0.925501 | 0.703424 |
| 핏 | 330 | 0.948485 | 0.727174 |
| 활용성 | 217 | 0.907834 | 0.686530 |

TF-IDF 오류 수정 324행, TF-IDF 정답 악화 141행. 원문은 Git 제외 checkpoint 인접 JSON에만 저장.

| row | review_id | aspect | direction | gold | tfidf | encoder |
|---|---|---|---|---|---|---|
| 1 | 17 | 색상 | fixed | negative | neutral | negative |
| 13 | 178 | 두께 | fixed | negative | neutral | negative |
| 25 | 243 | 소재 | fixed | positive | negative | positive |
| 35 | 330 | 사이즈 | fixed | neutral | positive | neutral |
| 100 | 879 | 디자인 | fixed | positive | neutral | positive |
| 19 | 223 | 디자인 | regressed | positive | positive | negative |
| 44 | 419 | 사이즈 | regressed | neutral | neutral | negative |
| 89 | 871 | 디자인 | regressed | neutral | neutral | negative |
| 95 | 879 | 촉감 | regressed | neutral | neutral | negative |
| 225 | 2767 | 사이즈 | regressed | neutral | neutral | negative |

## koelectra

| epoch | train_loss | dev_loss | accuracy | macro_f1 | weighted_f1 |
|---|---|---|---|---|---|
| 1 | 0.360621 | 0.257411 | 0.913724 | 0.669161 | 0.897927 |
| 2 | 0.209333 | 0.224793 | 0.914452 | 0.729395 | 0.909296 |
| 3 | 0.171893 | 0.237016 | 0.916090 | 0.729790 | 0.910187 |

### Epoch 1 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.840796 | 0.910438 | 0.874232 | 1485.000000 |
| neutral | 0.436620 | 0.102649 | 0.166220 | 302.000000 |
| positive | 0.953342 | 0.981117 | 0.967030 | 3707.000000 |

### Epoch 2 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.856311 | 0.890909 | 0.873267 | 1485.000000 |
| neutral | 0.430693 | 0.288079 | 0.345238 | 302.000000 |
| positive | 0.964505 | 0.974912 | 0.969681 | 3707.000000 |

### Epoch 3 Dev

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| negative | 0.856684 | 0.897643 | 0.876685 | 1485.000000 |
| neutral | 0.446809 | 0.278146 | 0.342857 | 302.000000 |
| positive | 0.964267 | 0.975452 | 0.969827 | 3707.000000 |

Dev Macro F1 하락 epoch: []. 과적합 가능성 또는 학습 변동으로 해석하며 단일 seed로 확정하지 않는다. 최적 epoch=3. TF-IDF 대비 개선 +0.021500 (+2.1500%p).

GPU 시작 상태: {'physical_gpu': '3', 'nvidia_smi': '0, GPU-91fcd142-3194-3d12-cd38-8bf19a53471e, NVIDIA A100-PCIE-40GB, 11748, 40960, 22\n1, GPU-6b30428b-75bf-71a8-3f01-f75579a72080, NVIDIA A100-PCIE-40GB, 20497, 40960, 31\n2, GPU-614d16c5-d6aa-b774-ee5e-a3a20ea3aa20, NVIDIA A100-PCIE-40GB, 8497, 40960, 35\n3, GPU-e56265ed-69de-738b-d683-52fbf895e538, NVIDIA A100-PCIE-40GB, 4657, 40960, 22\n', 'name': 'NVIDIA A100-PCIE-40GB', 'total_bytes': 42298834944, 'torch': '2.6.0+cu118', 'cuda': '11.8', 'cuda_available': True, 'bf16': True}. max_length=128, batch=32, precision=bf16. 학습 시간은 3 epoch 학습·Dev·저장을 포함하며 다운로드·tokenization은 제외한다. Peak allocated는 다른 프로세스 사용량을 제외한다. Checkpoint: `models/transformer/koelectra/aspect/batch_32/best`.

| aspect | support | accuracy | macro_f1 |
|---|---|---|---|
| 가격 | 442 | 0.975113 | 0.661425 |
| 기능 | 523 | 0.946463 | 0.646608 |
| 길이 | 269 | 0.776952 | 0.674683 |
| 냄새 | 28 | 0.857143 | 0.561111 |
| 두께 | 199 | 0.728643 | 0.608183 |
| 디자인 | 505 | 0.948515 | 0.732169 |
| 마감 | 83 | 0.975904 | 0.918519 |
| 무게 | 165 | 0.957576 | 0.713702 |
| 사이즈 | 765 | 0.828758 | 0.728331 |
| 색상 | 359 | 0.955432 | 0.718617 |
| 소재 | 447 | 0.917226 | 0.728494 |
| 신축성 | 196 | 0.954082 | 0.766313 |
| 제품구성 | 48 | 0.979167 | 0.632442 |
| 착용감 | 430 | 0.981395 | 0.813576 |
| 촉감 | 139 | 0.942446 | 0.747815 |
| 품질 | 349 | 0.945559 | 0.757760 |
| 핏 | 330 | 0.945455 | 0.730113 |
| 활용성 | 217 | 0.898618 | 0.627179 |

TF-IDF 오류 수정 334행, TF-IDF 정답 악화 123행. 원문은 Git 제외 checkpoint 인접 JSON에만 저장.

| row | review_id | aspect | direction | gold | tfidf | encoder |
|---|---|---|---|---|---|---|
| 1 | 17 | 색상 | fixed | negative | neutral | negative |
| 13 | 178 | 두께 | fixed | negative | neutral | negative |
| 14 | 178 | 촉감 | fixed | negative | neutral | negative |
| 25 | 243 | 소재 | fixed | positive | negative | positive |
| 35 | 330 | 사이즈 | fixed | neutral | positive | neutral |
| 36 | 333 | 촉감 | regressed | negative | negative | neutral |
| 83 | 792 | 사이즈 | regressed | positive | positive | neutral |
| 90 | 871 | 색상 | regressed | neutral | neutral | positive |
| 95 | 879 | 촉감 | regressed | neutral | neutral | negative |
| 184 | 1732 | 가격 | regressed | negative | negative | neutral |

## 선택 및 한계

Dev Macro F1 추천: koelectra. seed=42를 Python/NumPy/PyTorch/Transformers에 고정했으나 GPU bit-level 결정성은 보장하지 않는다. 기본 CrossEntropyLoss, lr=2e-5, weight_decay=0.01(bias/LayerNorm 제외), warmup=10%, grad clip=1.0, 3 epochs로 고정. Test prediction/loss/metric은 없다. Aspect는 gold aspect+aspect_text pair만 사용하며 detection/전체 리뷰 문맥은 없다. TF-IDF Aspect v2의 최소 정규화와 encoder tokenizer 자체 정규화 차이는 비교 한계이다. Macro F1은 세 클래스 고정, zero_division=0이며 희소 Aspect는 support와 함께 해석한다.
