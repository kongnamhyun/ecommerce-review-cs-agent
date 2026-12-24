# 재개 작업 및 오류·한계 상세

## 경로 및 코드

실패 원인은 고정 revision의 `f34b4a` 오타였다. 실제 캐시의 `f34a4b`로 수정했고 다른 revision으로 대체하지 않았다.
실제 revision: `68b30cd259f34a4b5aa8786392612ba2a2617fcc`. 경로: `models/transformer/hf_cache/hub/models--monologg--koelectra-base-v3-discriminator/snapshots/68b30cd259f34a4b5aa8786392612ba2a2617fcc`.
모델과 fast tokenizer 모두 local_files_only로 검증했다. /tmp 초안은 실행 기준이 아니며 모든 재현 코드는 src/models/aspect_extraction에 보존했다.
Test를 포함한 통합 CSV 대신 Training 라벨 ZIP의 RawText와 기존 Train/Dev ID를 연결했다. Test 파일 신규 해시는 계산하지 않았다.
원래 보호 manifest 288개는 교체하지 않았다. 그중 이 작업의 미완성 소스 8개는 수정 대상이며 변경 전후 해시를 verification.json에 공개했다. 나머지 280개 보호 파일은 보존했다.

## 데이터 제외와 평가 분모

|split|위치 불명 리뷰 제외|토큰 경계 리뷰 제외|사용 리뷰|
|---|---:|---:|---:|
|train|183|5444|8323|
|dev|9|0|1541|

Train은 경계 불일치 주석이 있는 리뷰를 통째로 제외해 거짓 음성 학습을 방지했다. 이로 인한 선택 편향과 학습량 감소가 크다.
Dev 1,541리뷰의 5,456주석에는 토큰 경계로 표현 불가한 970주석도 포함된다. 이를 정확 일치로 늘리거나 분모에서 삭제하지 않았다. 원래 Dev 1,550리뷰 전체 성능은 아니다.
원래 전체 Dev 5,494주석에서 경계 불일치는 976개이며, 위치 불명 리뷰 제외 후 970개가 남는다. 두 집계의 분모가 다르다.
정답 주석과 원래 감성·반복 속성·중첩은 파생 파일에 보존했다. 제외 리뷰와 주석은 *_excluded.jsonl, annotation_matches.jsonl, manual_review.jsonl에 남겼다.

## 속성별 전체/사용 주석

|속성|Train 전체|Train 사용|Dev 전체|Dev 평가|
|---|---:|---:|---:|---:|
|가격|4211|2436|442|438|
|기능|4804|2506|523|521|
|길이|2420|1265|269|268|
|냄새|302|168|28|28|
|두께|1831|928|199|198|
|디자인|4637|2637|505|501|
|마감|790|464|83|83|
|무게|1523|828|165|165|
|사이즈|7019|3669|765|763|
|색상|3212|1780|359|358|
|소재|3911|2114|447|442|
|신축성|2049|1003|196|193|
|제품구성|389|203|48|45|
|착용감|4080|2137|430|425|
|촉감|1249|696|139|137|
|품질|3245|1843|349|346|
|핏|2950|1468|330|328|
|활용성|1785|1005|217|217|

## 반복·중첩·길이별 오류

|그룹|리뷰|Exact P|Exact R|Exact F1|
|---|---:|---:|---:|---:|
|multiple_evidence|1541|0.5724|0.4866|0.5261|
|repeated_aspect|496|0.5274|0.4052|0.4583|
|overlapping_gold_spans|166|0.5230|0.4557|0.4870|
|length_q1|403|0.6824|0.6288|0.6545|
|length_q2|382|0.5864|0.5395|0.5620|
|length_q3|380|0.5498|0.4739|0.5090|
|length_q4|376|0.5065|0.3850|0.4375|

Dev 문자 길이 사분위 경계: [38.0, 55.0, 82.0]. 이 구간은 오류 분석용이며 모델 설정을 바꾸는 데 쓰지 않았다.
오류 집계: `{'missed_gold': 2801, 'false_positive': 1983, 'reviews_without_predictions': 47, 'same_aspect_overlapping_wrong_boundary': 1534, 'other_false_positive': 292, 'wrong_aspect_exact_boundary': 157}`. 공개 예시는 원문 없이 리뷰 ID만 남긴다: ['17', '139', '141', '179', '223'].
Exact와 relaxed의 차이는 경계 민감성을 보여주지만, 이것만으로 모든 오류 원인을 확정할 수는 없다.

## 구현 및 측정 방식

18개 속성별 시작/끝 선형 투영에 RoPE를 적용한 bilinear(GlobalPointer-style) span 점수다. 독립 BIO 태그 또는 별도 시작/끝 분류가 아니다. 원래 biaffine 초안의 구조를 유지했다.
Loss는 속성별 valid span 전체의 logsumexp 음성항과 양성항 합이다. 특수토큰·padding·역방향·길이 초과 span은 마스킹했다. threshold logit=0은 고정이며 sigmoid score는 보정 확률이 아니다.
max_length=128은 Train token p99=126으로 선택했고 최대 span=33, overlap stride=32는 Train 확정 경계 통계에서 고정했다. 동일 (aspect,start,end) window 중복만 max score로 합쳤다.
Dev loss는 표현 가능한 token targets 기준 진단값이며, 주 지표 exact/relaxed는 표현 불가 gold까지 포함한다. 선택 기준은 exact F1, 동률은 낮은 Dev loss와 이른 epoch다.
Relaxed TP는 같은 속성에서 IoU≥0.5를 간선으로 한 최대 일대일 매칭 수다. span-only 지표는 속성만 무시한 주석 단위 매칭이다. Macro F1은 고정 18개 속성 F1 평균(0 분모는 0)이다.
추론에 gold를 전달하지 않았다. 두 기존 seed42 감성 checkpoint에 예측 속성/근거 pair만 입력했고 각각의 weights hash를 저장했다. 두 후보 모두 유지한다.
감성 입력 128-token 잘림: Unweighted 0, Mild 0.
GPU UUID: `<gpu_uuid>`. torch peak allocated=2.227 GiB, reserved=2.477 GiB. 이는 프로세스 allocator 측정이며 카드 전체 사용량과 다르다.
학습+epoch 평가 시간 389.0초(최종 재로딩 검증·별도 예측 시간 제외). 실행 로그는 models/aspect_extraction/*.log에 있다.
100 optimizer step/epoch 종료 checkpoint에 optimizer·scheduler·RNG·shuffle generator·배치 위치를 저장한다. 강제 중단을 통한 GPU 재개 일치 실험은 별도 수행하지 않았다. 비정상 JSONL은 조용히 삭제하지 않고 오류로 중단한다.
단일 seed 첫 baseline이므로 일반화나 최종 채택을 확정하지 않는다. Test, 추가 학습, threshold 탐색, 다운로드·설치·LLM 호출은 수행하지 않았다.
