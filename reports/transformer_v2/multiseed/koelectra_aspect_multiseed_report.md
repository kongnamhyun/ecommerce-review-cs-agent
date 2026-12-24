# KoELECTRA Aspect Transformer v2 다중 seed 안정성 검증

## 결론

**Mild 최종 선정을 보류하고 Unweighted 유지**한다. 이는 seed 42, 123, 2026의 Dev 결과에서 확인한 개선 경향이며, 3 seeds만으로 통계적·절대적 우월성을 주장하지 않는다.

## 실험 범위

기존 seed 42는 재사용했고 신규 학습은 Unweighted/Mild × seed 123/2026 네 건뿐이다. Balanced는 제외했다. 모든 선택은 Dev Macro F1 기준이며 Test prediction/loss/metric은 수행하지 않았다.

## 코드 동등성

| item | equal | evidence |
|---|---|---|
| pretrained model/revision | True | monologg/koelectra-base-v3-discriminator |
| tokenizer input | True | shared encode(): gold aspect as text, aspect_text as text_pair |
| label mapping | True | {'negative': 0, 'neutral': 1, 'positive': 2} |
| Train/Dev rows and order | True | Train=50407, Dev=5494 |
| model initialization | True | same pinned pretrained revision; seed set before initialization |
| optimizer | True | AdamW, lr=2e-5, decay=0.01 with bias/LayerNorm exclusion |
| scheduler/warmup | True | linear, 10% warmup |
| batch/epochs/max_length | True | batch=32, epochs=3, max_length=128 |
| dynamic padding | True | pad_to_multiple_of=8 |
| BF16 | True | torch.autocast cuda BF16 |
| gradient processing | True | zero_grad, backward, unscale, clip=1.0, optimizer/scheduler step |
| Dev evaluation/metrics | True | same fixed-label sklearn metrics; zero_division=0 |
| best epoch/checkpoint | True | strict Macro F1 improvement; safe_serialization |
| unweighted CE | True | synthetic plain=1.413261175156, ones=1.413261175156 |

허용된 차이: loss_mode and Train-derived class weights; explicit weighted and common unweighted loss logging; seed value and DataLoader generator seed; result/checkpoint paths and preservation manifest.

## 고정 조건

{"model_id": "monologg/koelectra-base-v3-discriminator", "revision": "68b30cd259f34a4b5aa8786392612ba2a2617fcc", "input": "gold aspect + aspect_text via tokenizer text/text_pair; review_text excluded", "label2id": {"negative": 0, "neutral": 1, "positive": 2}, "max_length": 128, "dynamic_padding": true, "batch_size": 32, "learning_rate": 2e-05, "weight_decay": 0.01, "warmup_ratio": 0.1, "epochs": 3, "mixed_precision": "bf16", "optimizer": "torch.optim.AdamW", "scheduler": "linear", "selection": "Dev Macro F1", "new_seeds": [123, 2026]}. 가중치 순서는 ['negative', 'neutral', 'positive'], Unweighted={'negative': 1.0, 'neutral': 1.0, 'positive': 1.0}, Mild={'negative': 1.1070874048349668, 'neutral': 2.5104682058638312, 'positive': 0.7026532540031596}.

## Seed별 best 결과

| condition | seed | best_epoch | accuracy | macro_f1 | weighted_f1 | positive_f1 | neutral_precision | neutral_recall | neutral_f1 | negative_f1 | training_seconds | peak_gpu_gib | oom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unweighted | 42 | 3 | 0.916090 | 0.729790 | 0.910187 | 0.969827 | 0.446809 | 0.278146 | 0.342857 | 0.876685 | 460.747785 | 2.143717 | False |
| mild | 42 | 3 | 0.909174 | 0.753089 | 0.910552 | 0.968813 | 0.405970 | 0.450331 | 0.427002 | 0.863451 | 230.745790 | 2.143718 | False |
| unweighted | 123 | 2 | 0.914998 | 0.725573 | 0.909197 | 0.969314 | 0.430851 | 0.268212 | 0.330612 | 0.876793 | 403.222200 | 2.146159 | False |
| mild | 123 | 2 | 0.898253 | 0.752294 | 0.905397 | 0.968293 | 0.361224 | 0.586093 | 0.446970 | 0.841619 | 402.863732 | 2.146159 | False |
| unweighted | 2026 | 3 | 0.918639 | 0.734774 | 0.912071 | 0.969859 | 0.482759 | 0.278146 | 0.352941 | 0.881523 | 375.534703 | 2.146159 | False |
| mild | 2026 | 3 | 0.909356 | 0.762585 | 0.912192 | 0.969426 | 0.412869 | 0.509934 | 0.456296 | 0.862034 | 417.055250 | 2.146159 | False |

## Seed별 클래스 P/R/F1

| condition | seed | positive_precision | positive_recall | positive_f1 | neutral_precision | neutral_recall | neutral_f1 | negative_precision | negative_recall | negative_f1 |
|---|---|---|---|---|---|---|---|---|---|---|
| unweighted | 42 | 0.964267 | 0.975452 | 0.969827 | 0.446809 | 0.278146 | 0.342857 | 0.856684 | 0.897643 | 0.876685 |
| mild | 42 | 0.969730 | 0.967899 | 0.968813 | 0.405970 | 0.450331 | 0.427002 | 0.871145 | 0.855892 | 0.863451 |
| unweighted | 123 | 0.967231 | 0.971405 | 0.969314 | 0.430851 | 0.268212 | 0.330612 | 0.849653 | 0.905724 | 0.876793 |
| mild | 123 | 0.972774 | 0.963852 | 0.968293 | 0.361224 | 0.586093 | 0.446970 | 0.890308 | 0.797980 | 0.841619 |
| unweighted | 2026 | 0.963278 | 0.976531 | 0.969859 | 0.482759 | 0.278146 | 0.352941 | 0.859795 | 0.904377 | 0.881523 |
| mild | 2026 | 0.972320 | 0.966550 | 0.969426 | 0.412869 | 0.509934 | 0.456296 | 0.876741 | 0.847811 | 0.862034 |

## 조건별 평균 ± 표본 표준편차

표준편차는 `ddof=1`인 표본 표준편차다.

| condition | accuracy | macro_f1 | weighted_f1 | positive_precision | positive_recall | positive_f1 | neutral_precision | neutral_recall | neutral_f1 | negative_precision | negative_recall | negative_f1 | best_epoch | training_seconds | peak_gpu_gib |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unweighted | 0.916576 ± 0.001868 | 0.730046 ± 0.004606 | 0.910485 ± 0.001460 | 0.964925 ± 0.002057 | 0.974463 ± 0.002702 | 0.969667 ± 0.000306 | 0.453473 ± 0.026588 | 0.274834 ± 0.005735 | 0.342137 ± 0.011182 | 0.855377 ± 0.005196 | 0.902581 ± 0.004329 | 0.878334 ± 0.002762 | 2.666667 ± 0.577350 | 413.168229 ± 43.468494 | 2.145345 ± 0.001410 |
| mild | 0.905594 ± 0.006358 | 0.755989 ± 0.005726 | 0.909380 ± 0.003546 | 0.971608 ± 0.001642 | 0.966100 ± 0.002060 | 0.968844 ± 0.000567 | 0.393354 ± 0.028038 | 0.515453 ± 0.068049 | 0.443423 ± 0.014966 | 0.879398 ± 0.009854 | 0.833895 ± 0.031364 | 0.855701 ± 0.012216 | 2.666667 ± 0.577350 | 350.221591 ± 103.712102 | 2.145345 ± 0.001410 |

## 같은 seed의 Mild−Unweighted

| seed | unweighted_accuracy | mild_accuracy | delta_accuracy | unweighted_macro_f1 | mild_macro_f1 | delta_macro_f1 | unweighted_weighted_f1 | mild_weighted_f1 | delta_weighted_f1 | unweighted_positive_f1 | mild_positive_f1 | delta_positive_f1 | unweighted_neutral_precision | mild_neutral_precision | delta_neutral_precision | unweighted_neutral_recall | mild_neutral_recall | delta_neutral_recall | unweighted_neutral_f1 | mild_neutral_f1 | delta_neutral_f1 | unweighted_negative_f1 | mild_negative_f1 | delta_negative_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.916090 | 0.909174 | -0.006917 | 0.729790 | 0.753089 | 0.023299 | 0.910187 | 0.910552 | 0.000364 | 0.969827 | 0.968813 | -0.001014 | 0.446809 | 0.405970 | -0.040838 | 0.278146 | 0.450331 | 0.172185 | 0.342857 | 0.427002 | 0.084144 | 0.876685 | 0.863451 | -0.013234 |
| 123 | 0.914998 | 0.898253 | -0.016746 | 0.725573 | 0.752294 | 0.026721 | 0.909197 | 0.905397 | -0.003800 | 0.969314 | 0.968293 | -0.001021 | 0.430851 | 0.361224 | -0.069627 | 0.268212 | 0.586093 | 0.317881 | 0.330612 | 0.446970 | 0.116357 | 0.876793 | 0.841619 | -0.035173 |
| 2026 | 0.918639 | 0.909356 | -0.009283 | 0.734774 | 0.762585 | 0.027811 | 0.912071 | 0.912192 | 0.000121 | 0.969859 | 0.969426 | -0.000433 | 0.482759 | 0.412869 | -0.069890 | 0.278146 | 0.509934 | 0.231788 | 0.352941 | 0.456296 | 0.103355 | 0.881523 | 0.862034 | -0.019489 |

## 개선 seed 수

| metric | mild_wins | total |
|---|---|---|
| accuracy | 0 | 3 |
| macro_f1 | 3 | 3 |
| weighted_f1 | 2 | 3 |
| positive_f1 | 0 | 3 |
| neutral_precision | 0 | 3 |
| neutral_recall | 3 | 3 |
| neutral_f1 | 3 | 3 |
| negative_f1 | 0 | 3 |

## 안정성 기준

| criterion | passed |
|---|---|
| mean_macro_f1_not_lower | True |
| mean_neutral_recall_higher | True |
| mean_neutral_f1_higher | True |
| macro_f1_improved_at_least_2_seeds | True |
| neutral_f1_improved_at_least_2_seeds | True |
| no_excessive_positive_or_negative_f1_drop | False |

과도한 클래스 손실의 사전 운영 기준은 같은 seed에서 positive 또는 negative F1이 0.03(3%p) 넘게 하락하는 경우로 정했다. 최종 판단: Mild 최종 선정을 보류하고 Unweighted 유지.

## Seed별 confusion matrix

행=actual, 열=predicted, 순서=[negative, neutral, positive].

- unweighted, seed 42: `[[1333, 80, 72], [156, 84, 62], [67, 24, 3616]]` (합=5494)
- mild, seed 42: `[[1271, 145, 69], [123, 136, 43], [65, 54, 3588]]` (합=5494)
- unweighted, seed 123: `[[1345, 77, 63], [162, 81, 59], [76, 30, 3601]]` (합=5494)
- mild, seed 123: `[[1185, 241, 59], [84, 177, 41], [62, 72, 3573]]` (합=5494)
- unweighted, seed 2026: `[[1343, 66, 76], [156, 84, 62], [63, 24, 3620]]` (합=5494)
- mild, seed 2026: `[[1259, 163, 63], [109, 154, 39], [68, 56, 3583]]` (합=5494)

## Neutral trade-off

Mild의 평균 neutral Precision/Recall/F1 변화는 각각 -0.060118, +0.240618, +0.101286이다. 각 seed의 Precision 손실과 Recall 이득은 paired CSV로 함께 판단한다.

## Positive/negative 변화

Mild의 평균 positive F1 변화=-0.000823, 평균 negative F1 변화=-0.022632. 단일 seed의 최대 하락도 안정성 기준에서 확인했다.

## Epoch별 기록

모든 6개 실행의 epoch별 weighted Train/Dev loss, 공통 unweighted Dev loss, 전체 및 클래스별 지표와 confusion matrix는 `multiseed_epoch_results.csv`와 각 metrics JSON에 저장했다. neutral F1이 더 높은 epoch가 있어도 checkpoint 선택은 Dev Macro F1에서 바꾸지 않았다.

## 환경 및 GPU

Python=3.13.12, torch=2.6.0+cu118, CUDA runtime=11.8, transformers=4.55.4, BF16=True. 각 신규 metrics JSON의 `gpu_start`에 physical GPU와 시작 당시 전체 GPU memory/utilization을, `gpu_monitor`에 epoch별 상태를 기록했다. 공유 GPU 부하 때문에 시간은 순수 모델 속도 벤치마크가 아니다.

## Test 봉인·누수·보존

Train/Dev, Train/Test, Dev/Test review_id overlap은 모두 0이다. Test는 존재·컬럼·행 수·클래스 분포·overlap만 확인했으며 모델 경로로 반환하지 않았다. 기존 데이터, Baseline, Transformer 및 seed 42 v2 전체를 size/mtime/SHA-256으로 보호했고 변경 시 실행이 실패한다.

## Checkpoint 및 재현성

각 신규 checkpoint는 모델별 seed 경로에 저장한다. Python/NumPy/PyTorch CPU·CUDA/Transformers/DataLoader generator에 해당 seed를 적용했다. GPU bit-level 결정성은 보장되지 않는다. 최종 verification에서 checkpoint를 재로딩해 저장 예측과 지표를 검증한다.
