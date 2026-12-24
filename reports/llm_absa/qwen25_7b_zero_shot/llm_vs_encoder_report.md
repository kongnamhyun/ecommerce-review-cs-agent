# Qwen2.5 7B zero-shot와 KoELECTRA 비교 결과

## 결론

고정 Dev 5,494행에서 Qwen2.5 7B zero-shot 평가를 완료했다. 전체 분모에 INVALID를 포함했으며, prompt·모델·설정은 Pilot 성능을 본 뒤 변경하지 않았다. Test에는 접근하거나 평가하지 않았다.

|모델|Accuracy|Macro F1|Weighted F1|negative Recall|neutral F1|
|---|---:|---:|---:|---:|---:|
|KoELECTRA Unweighted 3-seed mean|0.916576|0.730046|0.910485|0.902581|0.342137|
|KoELECTRA Mild 3-seed mean|0.905594|0.755989|0.909380|0.833895|0.443423|
|Qwen2.5 7B zero-shot|0.837095|0.670406|0.855554|0.726599|0.297436|


Qwen의 Macro F1 차이는 Unweighted 대비 -0.059640, Mild 대비 -0.085584이다. 비교 대상 KoELECTRA 값은 동일 Dev gold와 저장 예측을 재생한 3개 seed(42, 123, 2026)의 평균이며 표준편차는 `reports/transformer_v2/multiseed/multiseed_summary.csv`에 있다. Qwen은 Q4_K_M 7B zero-shot 생성 모델이고 KoELECTRA는 Train으로 fine-tuning한 encoder이므로 학습 조건과 추론 구조가 다르다. 이 비교만으로 모델을 자동 선정하지 않는다. 기존 ablation 결정대로 Mild의 최종 채택은 보류되고 Unweighted가 유지된다.

## Qwen 전체 지표

- 완료: 5,494/5,494행
- INVALID: 0건 (0.00%)
- Accuracy: 0.837095
- Macro F1 (고정 3클래스): 0.670406
- Weighted F1: 0.855554
- negative Recall: 0.726599
- neutral F1: 0.297436

|class|Precision|Recall|F1|support|
|---|---:|---:|---:|---:|
|negative|0.851618|0.726599|0.784157|1485|
|neutral|0.215453|0.480132|0.297436|302|
|positive|0.949634|0.910440|0.929624|3707|


혼동행렬 행=`[negative, neutral, positive]`, 열=`[negative, neutral, positive, INVALID]`:

```text
[1079, 293, 113, 0]
[91, 145, 66, 0]
[97, 235, 3375, 0]
```

## Aspect별 Qwen 지표

|Aspect|n|Accuracy|Macro F1|negative Recall|neutral F1|INVALID|
|---|---:|---:|---:|---:|---:|---:|
|사이즈|765|0.711111|0.645191|0.635097|0.387352|0|
|기능|523|0.868069|0.670382|0.702703|0.295455|0|
|디자인|505|0.900990|0.681505|0.853333|0.254545|0|
|소재|447|0.767338|0.643444|0.701389|0.285714|0|
|가격|442|0.954751|0.666567|0.818182|0.285714|0|
|착용감|430|0.960465|0.706422|0.933333|0.222222|0|
|색상|359|0.891365|0.676596|0.728814|0.260870|0|
|품질|349|0.873926|0.713791|0.850877|0.297872|0|
|핏|330|0.890909|0.659047|0.805556|0.222222|0|
|길이|269|0.639405|0.578786|0.593750|0.256881|0|
|활용성|217|0.838710|0.615070|0.461538|0.311111|0|
|두께|199|0.623116|0.562629|0.644737|0.328358|0|
|신축성|196|0.887755|0.649113|1.000000|0.090909|0|
|무게|165|0.884848|0.654040|0.615385|0.333333|0|
|촉감|139|0.877698|0.647131|0.739130|0.210526|0|
|마감|83|0.819277|0.602678|0.806452|0.000000|0|
|제품구성|48|0.812500|0.526020|0.500000|0.000000|0|
|냄새|28|0.785714|0.626016|0.818182|0.333333|0|


## 운영 측정

- 최초 합성 warmup: 5.213초. 재시작 뒤 동일 합성 요청으로 runner 배치를 다시 확인했다.
- 실제 row 요청 합계(재시도 포함): 2828.152초, 행당 0.5148초, 1.943행/초.
- 중단 간격을 제외한 요청 전 사전검증 포함 활성 구간 합계: 4520.391초 (2개 구간).
- Pilot 통과 뒤 전체 Dev continuation stage wall: 4253.845초.
- latency p50/p95: 0.5116/0.5879초.
- prompt/eval token 수: 1,562,681/38,458; 재시도 0건, transient 실패 0건.
- GPU: 각 요청 직전 `nvidia-smi`로 전체 device와 Ollama server descendant compute process를 관측했다. 지정 UUID `<gpu_uuid>` 한 장만 사용했으며 runner 메모리는 5,262~5,270 MiB였다. 이는 프레임워크 allocator peak가 아니다.

## 재개·검증

중단 시점 journal의 170개 결과는 모두 정상 JSON이고 `start/attempt/final`이 1:1이며, 고정 Pilot 순서의 정확한 접두 구간이었다. 손상 마지막 행, 중복 final, 미완료 요청은 없었다. 종료된 전용 Ollama 서버는 동일 사용자·실행 파일·모델 경로·endpoint·GPU UUID 제한으로 재시작했으며 모델 digest와 prompt/config fingerprint가 일치하는 결과만 재사용했다.

최종 검증에서 5,494행의 row_id·tuple hash·요청 payload·응답 재파싱·GPU 배치·지표·18개 Aspect 합계를 독립 재계산했다. 보호 manifest 266개 파일은 size/mtime이 모두 동일했고 기존 SHA-256 검증도 유지된다. 상세 값은 `verification.json`, `operational_metrics.json`, `error_analysis.json`, `comparison.csv`, `per_aspect_metrics.csv`에 있다.

## 제한점

- temperature 0과 seed 42는 엔진 수준의 bit-exact 결정성을 보장하지 않는다.
- HTTP 요청이 프로세스 종료와 정확히 겹치면 서버 수준 exactly-once를 보장할 수 없다. 이번 체크포인트에는 미완료 요청이 없었다.
- 생성형 zero-shot과 fine-tuned encoder의 계산비용·학습조건이 달라 성능과 속도의 직접 비교에는 한계가 있다. KoELECTRA 추론시간은 이번 저장 예측 비교에서 재측정하지 않았다.
- 공개 보고서에는 원문을 넣지 않았고 오류 예시는 Git 제외 비공개 경로에만 저장했다.
