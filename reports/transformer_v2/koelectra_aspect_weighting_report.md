# KoELECTRA Aspect class weighting 실험 (Dev only)

## 결론

seed 42 우선 후보는 **mild**이다. 선택 조건은 기존 이상 Macro F1, 더 높은 neutral F1, 더 높은 neutral Recall을 동시에 요구했다. 단일 seed 결과이며 통계적 우월성을 주장하지 않는다.

## 통제 조건

KoELECTRA base discriminator, gold `aspect` + `aspect_text` tokenizer pair, max_length=128, dynamic padding, batch=32, lr=2e-5, weight decay=0.01, linear scheduler, warmup=10%, BF16, seed=42, 3 epochs, Dev Macro F1 선택을 고정했다. 각 조건은 동일 사전학습 checkpoint에서 새로 시작했다. 전체 review_text는 입력하지 않았다.

## 실행 환경과 GPU

Python=3.13.12, torch=2.6.0+cu118, PyTorch CUDA runtime=11.8, transformers=4.55.4. CUDA available=True, BF16=True. 두 신규 실험 모두 physical GPU 3 (NVIDIA A100-PCIE-40GB, 39.39 GiB)를 한 장만 노출했다. 각 실험 시작 직전 전체 GPU 상태(MiB, total MiB, utilization %)는 다음과 같다.

Mild:
```text
0, <gpu_uuid>, NVIDIA A100-PCIE-40GB, 7918, 40960, 0
1, <gpu_uuid>, NVIDIA A100-PCIE-40GB, 28429, 40960, 35
2, <gpu_uuid>, NVIDIA A100-PCIE-40GB, 23125, 40960, 31
3, <gpu_uuid>, NVIDIA A100-PCIE-40GB, 3991, 40960, 0
```
Balanced:
```text
0, <gpu_uuid>, NVIDIA A100-PCIE-40GB, 7918, 40960, 0
1, <gpu_uuid>, NVIDIA A100-PCIE-40GB, 28429, 40960, 40
2, <gpu_uuid>, NVIDIA A100-PCIE-40GB, 23125, 40960, 40
3, <gpu_uuid>, NVIDIA A100-PCIE-40GB, 3991, 40960, 0
```
공유 GPU 부하가 달라 training time은 순수 모델 속도 비교로 해석하지 않는다.

## Label 및 Train 가중치

label2id={"negative": 0, "neutral": 1, "positive": 2}, id2label={"0": "negative", "1": "neutral", "2": "positive"}. Tensor 순서=['negative', 'neutral', 'positive']. Train 분포={'negative': 13709, 'neutral': 2666, 'positive': 34032}.

| mode | negative | neutral | positive |
|---|---|---|---|
| unweighted | 1.000000 | 1.000000 | 1.000000 |
| mild | 1.107087 | 2.510468 | 0.702653 |
| balanced | 1.225643 | 6.302451 | 0.493722 |

Balanced=`N/(3*n_c)`, Mild=`sqrt(Balanced)`. TF-IDF v2 mild는 제곱근 계산 후 Train 평균 sample weight가 1이 되도록 공통 배율로 재조정했다. 이번 Transformer는 요청된 제곱근 공식 그대로 사용한다. 공통 배율은 이상적인 weighted CE의 평균 gradient에는 영향을 주지 않지만 표시 loss scale과 구현 공식은 달라진다.

## Best epoch 비교

| loss_mode | best_epoch | accuracy | macro_f1 | weighted_f1 | positive_f1 | neutral_f1 | negative_f1 | neutral_to_neutral | neutral_to_negative | neutral_to_positive | positive_to_neutral | negative_to_neutral | training_seconds | peak_gpu_GiB | oom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unweighted | 3 | 0.916090 | 0.729790 | 0.910187 | 0.969827 | 0.342857 | 0.876685 | 84 | 156 | 62 | 24 | 80 | 460.747785 | 2.143717 | False |
| mild | 3 | 0.909174 | 0.753089 | 0.910552 | 0.968813 | 0.427002 | 0.863451 | 136 | 123 | 43 | 54 | 145 | 230.745790 | 2.143718 | False |
| balanced | 3 | 0.892246 | 0.744507 | 0.900791 | 0.963196 | 0.429463 | 0.840862 | 172 | 100 | 30 | 104 | 223 | 240.444354 | 2.143718 | False |

## Best epoch 클래스별 지표

| loss_mode | positive_precision | positive_recall | positive_f1 | neutral_precision | neutral_recall | neutral_f1 | negative_precision | negative_recall | negative_f1 |
|---|---|---|---|---|---|---|---|---|---|
| unweighted | 0.964267 | 0.975452 | 0.969827 | 0.446809 | 0.278146 | 0.342857 | 0.856684 | 0.897643 | 0.876685 |
| mild | 0.969730 | 0.967899 | 0.968813 | 0.405970 | 0.450331 | 0.427002 | 0.871145 | 0.855892 | 0.863451 |
| balanced | 0.977235 | 0.949555 | 0.963196 | 0.344689 | 0.569536 | 0.429463 | 0.868629 | 0.814815 | 0.840862 |

## 기준선 대비 변화

변화량 소수와 percentage point(%p)를 별도 열로 표시한다. 예를 들어 0.023299는 2.3299%p이다.

| loss_mode | delta_macro_f1 | delta_macro_f1_percentage_points | delta_neutral_precision | delta_neutral_precision_percentage_points | delta_neutral_recall | delta_neutral_recall_percentage_points | delta_neutral_f1 | delta_neutral_f1_percentage_points |
|---|---|---|---|---|---|---|---|---|
| unweighted | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| mild | 0.023299 | 2.329883 | -0.040838 | -4.083836 | 0.172185 | 17.218543 | 0.084144 | 8.414443 |
| balanced | 0.014717 | 1.471716 | -0.102119 | -10.211913 | 0.291391 | 29.139073 | 0.086606 | 8.660603 |

## unweighted: epoch별 Dev

| epoch | train_weighted_loss | dev_weighted_loss | dev_unweighted_loss | accuracy | macro_f1 | weighted_f1 | neutral_precision | neutral_recall | neutral_f1 | neutral_to_neutral | neutral_to_negative | neutral_to_positive | positive_to_neutral | negative_to_neutral |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.360621 | 0.257411 | 0.257411 | 0.913724 | 0.669161 | 0.897927 | 0.436620 | 0.102649 | 0.166220 | 31 | 189 | 82 | 3 | 37 |
| 2 | 0.209333 | 0.224793 | 0.224793 | 0.914452 | 0.729395 | 0.909296 | 0.430693 | 0.288079 | 0.345238 | 87 | 157 | 58 | 28 | 87 |
| 3 | 0.171893 | 0.237016 | 0.237016 | 0.916090 | 0.729790 | 0.910187 | 0.446809 | 0.278146 | 0.342857 | 84 | 156 | 62 | 24 | 80 |

### unweighted: epoch별 클래스 지표

| epoch | label | precision | recall | f1 | support |
|---|---|---|---|---|---|
| 1 | negative | 0.840796 | 0.910438 | 0.874232 | 1485.000000 |
| 1 | neutral | 0.436620 | 0.102649 | 0.166220 | 302.000000 |
| 1 | positive | 0.953342 | 0.981117 | 0.967030 | 3707.000000 |
| 2 | negative | 0.856311 | 0.890909 | 0.873267 | 1485.000000 |
| 2 | neutral | 0.430693 | 0.288079 | 0.345238 | 302.000000 |
| 2 | positive | 0.964505 | 0.974912 | 0.969681 | 3707.000000 |
| 3 | negative | 0.856684 | 0.897643 | 0.876685 | 1485.000000 |
| 3 | neutral | 0.446809 | 0.278146 | 0.342857 | 302.000000 |
| 3 | positive | 0.964267 | 0.975452 | 0.969827 | 3707.000000 |

## mild: epoch별 Dev

| epoch | train_weighted_loss | dev_weighted_loss | dev_unweighted_loss | accuracy | macro_f1 | weighted_f1 | neutral_precision | neutral_recall | neutral_f1 | neutral_to_neutral | neutral_to_negative | neutral_to_positive | positive_to_neutral | negative_to_neutral |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.507181 | 0.395608 | 0.239953 | 0.906443 | 0.727001 | 0.903755 | 0.392000 | 0.324503 | 0.355072 | 98 | 141 | 63 | 32 | 120 |
| 2 | 0.330758 | 0.341378 | 0.262433 | 0.889880 | 0.748173 | 0.900085 | 0.342806 | 0.639073 | 0.446243 | 193 | 79 | 30 | 115 | 255 |
| 3 | 0.271860 | 0.387064 | 0.247299 | 0.909174 | 0.753089 | 0.910552 | 0.405970 | 0.450331 | 0.427002 | 136 | 123 | 43 | 54 | 145 |

### mild: epoch별 클래스 지표

| epoch | label | precision | recall | f1 | support |
|---|---|---|---|---|---|
| 1 | negative | 0.853918 | 0.865993 | 0.859913 | 1485.000000 |
| 1 | neutral | 0.392000 | 0.324503 | 0.355072 | 302.000000 |
| 1 | positive | 0.962012 | 0.970057 | 0.966017 | 3707.000000 |
| 2 | negative | 0.892119 | 0.785185 | 0.835244 | 1485.000000 |
| 2 | neutral | 0.342806 | 0.639073 | 0.446243 | 302.000000 |
| 2 | positive | 0.974062 | 0.952252 | 0.963034 | 3707.000000 |
| 3 | negative | 0.871145 | 0.855892 | 0.863451 | 1485.000000 |
| 3 | neutral | 0.405970 | 0.450331 | 0.427002 | 302.000000 |
| 3 | positive | 0.969730 | 0.967899 | 0.968813 | 3707.000000 |

## balanced: epoch별 Dev

| epoch | train_weighted_loss | dev_weighted_loss | dev_unweighted_loss | accuracy | macro_f1 | weighted_f1 | neutral_precision | neutral_recall | neutral_f1 | neutral_to_neutral | neutral_to_negative | neutral_to_positive | positive_to_neutral | negative_to_neutral |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.651469 | 0.515199 | 0.295792 | 0.883873 | 0.742625 | 0.894862 | 0.340463 | 0.632450 | 0.442642 | 191 | 85 | 26 | 112 | 258 |
| 2 | 0.464996 | 0.454685 | 0.319819 | 0.868766 | 0.728412 | 0.887352 | 0.291382 | 0.705298 | 0.412391 | 213 | 72 | 17 | 206 | 312 |
| 3 | 0.380394 | 0.558208 | 0.282074 | 0.892246 | 0.744507 | 0.900791 | 0.344689 | 0.569536 | 0.429463 | 172 | 100 | 30 | 104 | 223 |

### balanced: epoch별 클래스 지표

| epoch | label | precision | recall | f1 | support |
|---|---|---|---|---|---|
| 1 | negative | 0.855083 | 0.798653 | 0.825905 | 1485.000000 |
| 1 | neutral | 0.340463 | 0.632450 | 0.442642 | 302.000000 |
| 1 | positive | 0.981105 | 0.938495 | 0.959327 | 3707.000000 |
| 2 | negative | 0.886453 | 0.762290 | 0.819696 | 1485.000000 |
| 2 | neutral | 0.291382 | 0.705298 | 0.412391 | 302.000000 |
| 2 | positive | 0.983362 | 0.924737 | 0.953149 | 3707.000000 |
| 3 | negative | 0.868629 | 0.814815 | 0.840862 | 1485.000000 |
| 3 | neutral | 0.344689 | 0.569536 | 0.429463 | 302.000000 |
| 3 | positive | 0.977235 | 0.949555 | 0.963196 | 3707.000000 |

## Confusion matrix 해석

- unweighted: neutral 정답 84건, neutral→negative 156건, neutral→positive 62건, positive→neutral 24건, negative→neutral 80건, 전체 neutral 예측 188건.
- mild: neutral 정답 136건, neutral→negative 123건, neutral→positive 43건, positive→neutral 54건, negative→neutral 145건, 전체 neutral 예측 335건.
- balanced: neutral 정답 172건, neutral→negative 100건, neutral→positive 30건, positive→neutral 104건, negative→neutral 223건, 전체 neutral 예측 499건.

Mild는 기준선보다 neutral 정답 +52건, neutral→negative -33건, neutral→positive -19건이다. 대신 positive→neutral +30건, negative→neutral +65건이다. Balanced는 neutral 정답 +88건을 얻지만 전체 neutral 예측이 188→499건으로 늘고, positive→neutral +80건, negative→neutral +143건이 발생해 과다 예측으로 판단한다.

## Precision/Recall 및 positive/negative trade-off

Mild는 기준선 대비 neutral Precision -0.040838 (-4.0838%p), Recall +0.172185 (+17.2185%p), F1 +0.084144 (+8.4144%p)이다. positive F1은 -0.001014, negative F1은 -0.013234 변했다. Balanced는 neutral Precision -0.102119 (-10.2119%p), Recall +0.291391 (+29.1391%p), F1 +0.086606 (+8.6606%p)이며 positive F1 -0.006631, negative F1 -0.035824이다. Balanced의 추가 Recall은 큰 Precision·negative F1 손실과 함께 나타났다.

## Epoch 2/3 과적합 가능성

Unweighted는 epoch 2→3에서 Train loss가 0.209333→0.171893으로 감소했지만 Dev loss는 0.224793→0.237016으로 상승했고 Macro F1 증가는 +0.000394에 그쳐 약한 과적합 신호가 있다. Mild는 epoch 2→3 Train weighted loss가 0.330758→0.271860으로 감소하고 Dev weighted loss는 0.341378→0.387064로 상승했지만, 공통 Dev unweighted loss는 0.262433→0.247299로 감소하고 Macro F1은 0.748173→0.753089로 상승했다. 따라서 전반적 과적합으로 단정하지 않되 neutral Recall/F1은 하락한 클래스별 trade-off가 있다. Balanced는 epoch 1→2에서 Train loss 감소와 weighted Dev loss 개선에도 공통 unweighted Dev loss가 0.295792→0.319819로 악화되고 Macro F1이 0.742625→0.728412로 하락했다. epoch 3에서 Macro F1은 0.744507로 회복해 best가 됐지만 weighted Dev loss는 0.558208로 상승했다. 단조로운 과적합보다는 강한 가중치에 따른 클래스 경계 변동으로 해석한다.

## 데이터·Test 봉인

Train/Dev/Test review_id overlap은 모두 0이고 Train/Dev target 결측은 0이다. Test는 파일·컬럼·행 수·클래스 분포·overlap만 확인했다. Test Dataset/DataLoader, prediction, loss, metric, classification report, confusion matrix, checkpoint 선택 및 hyperparameter 결정은 수행하지 않았다.

## 재현성과 보존

Python/NumPy/PyTorch/Transformers seed=42를 고정했지만 GPU bit-level 결정성은 보장하지 않는다. 각 결과의 시작/epoch GPU snapshot, 시간, peak allocator memory를 JSON에 저장했다. 기존 데이터·TF-IDF·Transformer 파일 전체의 size/mtime/SHA-256 manifest를 실험 전후 비교했고 두 실행 모두 일치했다. 기존 별도 `koelectra_aspect_cm.json`은 실제로 없어서, 기존 metrics JSON에 내장된 confusion matrix를 기준선으로 사용했으며 기존 파일은 추가·변경하지 않았다. 원문 오류 표본은 Git 제외 모델 경로에만 저장했다.

## 대표 변화 사례

[Dev 오류 분석](error_analysis.md)에 review ID·Aspect·label 변화와 유형을 원문 없이 정리했다. 원문 상세 파일은 Git 제외 경로에만 존재한다.

## 다음 검증

후보가 있으면 기존 unweighted와 선정 weighting에 대해 각 조건 총 3 seeds가 되도록 추가 seed 2개를 후속 단계에서 확정·실행한다. 평균·표준편차, seed별 Macro F1 및 neutral Precision/Recall/F1, 개선 방향 일관성을 비교하되 3 seeds만으로 강한 통계적 우월성을 주장하지 않는다.
