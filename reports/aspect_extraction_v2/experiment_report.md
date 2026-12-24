# v2_char_boundary 최종 실험 보고서

## 1. 사전 타당성과 데이터

Train 통계만 사용해 문자 후보 반경 `16`을 고정했다. Gold-oracle proposal recall은 Train 100.0000%, Dev 100.0000%다. refinement 후보 coverage는 Train 99.9374%, Dev 99.9450%다.
기존 v1 예측이 Dev gold와 동일 rough token span을 제안한 coverage는 58.8893%, 반경 안 후보 coverage는 67.0638%다. Gold-oracle 상한과 실제 proposal 성능을 구분한다.

|split|전체 리뷰/주석|위치 확정 리뷰/주석|proposal 학습|refinement 학습|refinement mask|
|---|---:|---:|---:|---:|---:|
|train|13,950/50,407|13,767/49,528|49,528|49,497|31|
|dev|1,550/5,494|1,541/5,456|5,456|5,453|3|

위치 미확정 Train 183리뷰·879주석만 제외했다. 반경 밖 Train 31주석은 proposal positive로 유지하고 refinement loss에서만 mask했다. 같은 리뷰의 다른 주석은 학습에 사용했다. 원본 문자 gold, 반복·중첩 occurrence는 변경하거나 삭제하지 않았다.

## 2. 모델과 고정 설정

KoELECTRA encoder 위의 18속성별 rough token span matrix와, 각 rough proposal에 조건부인 33×33 문자 boundary-pair matrix를 함께 학습했다. start/end를 리뷰 전체에서 독립적으로 예측하지 않는다. 문자 head는 rough 시작·끝 token hidden, aspect embedding, 상대 위치, 공백·구두점·문장끝 특징을 사용한다.

`total loss = proposal multilabel CE + 1.0 × refinement multilabel CE`다. supervision 불가 target은 해당 loss에서 mask한다. proposal/refinement threshold는 모두 logit 0으로 사전 고정했다. 최종 score는 두 sigmoid 점수의 곱이며 보정 확률이 아니다.

seed 42, 3 epochs, AdamW, lr 2e-5, weight decay 0.01, warmup 0.1, BF16, effective batch 16을 사용했다. GPU UUID `<gpu_uuid>`. peak allocated 2.258 GiB, reserved 2.488 GiB.

## 3. Epoch 결과

|epoch|Train loss|Dev loss|Strict F1|Normalized F1|Relaxed F1|Proposal recall|seconds|
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|6.426321|2.659725|0.015925|0.021716|0.023887|0.012097|254.5|
|2|2.547895|1.985276|0.448564|0.546032|0.601971|0.472691|273.7|
|3|2.079240|1.820706|0.481607|0.584989|0.646089|0.508065|253.0|

최고 checkpoint는 epoch 3다. 선택 순서는 strict F1 → normalized F1 → 낮은 Dev loss → 이른 epoch이다. 총 학습·epoch 평가 시간은 790.5초다.

## 4. v1/v2 추출 비교

|모델|Train 리뷰/주석|Strict F1|Normalized F1|Relaxed F1|18속성 Macro F1|token 비표현 gold recall|
|---|---:|---:|---:|---:|---:|---:|
|v1|8,323/27,150|0.526055|0.636616|0.699227|0.419584|0.000000|
|v2_char_boundary|13,767/49,528|0.481607|0.584989|0.646089|0.343565|0.000000|

절대 변화는 strict -0.0444, normalized -0.0516, relaxed -0.0531이다. 단일 seed이며 v2는 학습 데이터 증가와 구조 변경이 동시에 들어가 두 효과를 분리할 수 없다.

Whitespace-normalized exact는 각 gold/prediction의 앞뒤 Unicode whitespace만 좌표에서 제거한다. 내부 whitespace와 원본 gold 파일은 바꾸지 않으며, strict와 섞지 않고 동일 review/aspect에서 최대 일대일 매칭한다. Relaxed도 동일 review/aspect의 IoU≥0.5 최대 일대일 매칭이다.

## 5. Pipeline 비교

|모델/감성기|Strict F1|Normalized F1|Relaxed+sentiment F1|
|---|---:|---:|---:|
|v1/unweighted|0.489202|0.590648|0.646919|
|v1/mild|0.485239|0.585893|0.641966|
|v2/unweighted|0.453066|0.549471|0.604863|
|v2/mild|0.449683|0.544820|0.598943|

감성분류기는 재학습하지 않았고 예측된 aspect+evidence만 입력했다. 추출 FP/FN을 pipeline FP/FN에 모두 포함했다.

v2 Unweighted의 strict exact 추출 TP 2278 중 pipeline TP는 2143다. 나머지는 감성 오분류이며, 추출 전 단계의 gold 누락과 별도로 집계했다.

## 6. 속성별 strict 변화

|Aspect|v1 F1|v2 F1|절대 변화|support|
|---|---:|---:|---:|---:|
|가격|0.611691|0.573805|-0.037886|438|
|기능|0.588561|0.562440|-0.026120|521|
|길이|0.527725|0.412214|-0.115511|268|
|냄새|0.000000|0.000000|+0.000000|28|
|두께|0.458599|0.194093|-0.264506|198|
|디자인|0.558442|0.561443|+0.003002|501|
|마감|0.000000|0.000000|+0.000000|83|
|무게|0.600000|0.566434|-0.033566|165|
|사이즈|0.533251|0.521220|-0.012031|763|
|색상|0.590846|0.580087|-0.010759|358|
|소재|0.481144|0.430279|-0.050865|442|
|신축성|0.515759|0.522727|+0.006968|193|
|제품구성|0.000000|0.000000|+0.000000|45|
|착용감|0.598389|0.569476|-0.028913|425|
|촉감|0.344828|0.014493|-0.330335|137|
|품질|0.358333|0.179028|-0.179305|346|
|핏|0.534014|0.496429|-0.037585|328|
|활용성|0.250923|0.000000|-0.250923|217|

## 7. 오류와 한계

- repeated_aspect: 496리뷰, strict F1 0.4236, normalized F1 0.5283, relaxed F1 0.5929
- overlapping: 166리뷰, strict F1 0.4679, normalized F1 0.6255, relaxed F1 0.6921
- length_q1: 403리뷰, strict F1 0.5932, normalized F1 0.6909, relaxed F1 0.7408
- length_q2: 382리뷰, strict F1 0.5119, normalized F1 0.6275, relaxed F1 0.6897
- length_q3: 380리뷰, strict F1 0.4697, normalized F1 0.5773, relaxed F1 0.6354
- length_q4: 376리뷰, strict F1 0.4020, normalized F1 0.4978, relaxed F1 0.5673
- evidence_short: 51리뷰, strict F1 0.5551, normalized F1 0.6540, relaxed F1 0.7072
- evidence_long: 603리뷰, strict F1 0.4059, normalized F1 0.5052, relaxed F1 0.5759

최종 substring round-trip 실패는 0건, Dev ID 중복·누락은 0건이다. 원문 끝 공백과 token 내부 경계를 출력할 수 있게 됐지만, proposal 누락은 refinement가 복구할 수 없다. 반경 밖 Dev 3주석도 구조적으로 refinement supervision 범위 밖이다.

이번 한 번의 실험으로 학습량 증가와 문자 head의 순수 효과를 분리하지 못한다. 추가 seed·threshold 조정·ablation은 하지 않았다. Test는 접근하거나 평가하지 않았다.

## 8. 재현과 검증

checkpoint reload 동일성 `True`, 저장 지표 독립 재계산, config/data/checkpoint hash, 원본 보호 manifest, raw review 공개 누출, `git diff --check`를 검증했다. 상세는 `verification.json`에 있다.
