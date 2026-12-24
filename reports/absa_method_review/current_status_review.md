# 현재 실험 상태 및 선정 기준 검토
검토일: 2026-09-19 (Asia/Seoul). 조사·로컬 집계·설계만 수행했다.

## 실제 결과 확인
Overall metric JSON의 Dev Macro F1은 KLUE-BERT 0.8073760665020177, KoELECTRA 0.8076353160874645이다. 전달 요약은 소수 여섯 자리 반올림과 일치한다. 작은 차이만으로 유의한 우월성을 주장할 수 없다.

Aspect는 seed 42, 123, 2026의 기존 best checkpoint 결과이며 집계 표준편차는 ddof=1이다.

|지표|Unweighted 평균|Mild 평균|
|---|---:|---:|
|Macro F1|0.7300457021|0.7559893214|
|neutral F1|0.3421368547|0.4434225210|
|negative Recall|0.9025813692|0.8338945006|
|negative Precision|0.8553771658|0.8793978686|
|neutral Precision|0.4534727317|0.3933544239|
|neutral Recall|0.2748344371|0.5154525386|
|Weighted F1|0.9104850740|0.9093802749|

전달된 여섯 자리 요약과 불일치 없음. 원본은 reports/transformer/*overall_metrics.json 및 reports/transformer_v2/multiseed/multiseed_summary.csv이다. 후자의 집계값을 각 seed metric JSON과 대조했다. 저장된 6개 dev_predictions.npy를 현재 Dev 순서에 대입해 Macro F1도 모두 재현했다. 새로운 예측은 생성하지 않았다.

Mild는 최고 Macro F1 및 neutral 성능 후보로 유지한다. Unweighted는 부정 Recall 우선 후보로 유지한다. Mild의 negative Recall 평균 손실은 약 6.87%p, neutral Precision 손실은 약 6.01%p이며 neutral Recall 이득은 약 24.06%p다. 목적에 따른 비용 판단이 필요하며 이번에 최종 모델을 자동 선정하지 않는다.

## 0.03 기준의 출처
- src/models/transformer/multiseed.py:47의 MAX_CLASS_F1_DROP = 0.03.
- 같은 파일 preflight()가 stability_rule.maximum_allowed_single_seed_positive_or_negative_f1_drop에 기록한다.
- generate_report()가 각 seed positive/negative F1 차이를 -0.03과 비교한다.
- reports/transformer_v2/multiseed/preflight.json, decision.json, 기존 다중 seed 보고서와 README에 해당 기준/판정이 남아 있다.
- 이전 사용자 지시문(첨부 5a60589d-5bef-4ebf-8d59-58efb72f0700/pasted-text.txt)은 “과도하게 하락하지 않음”이라고만 정했다. 숫자 0.03은 없다. 이는 당시 구현자가 수치화한 운영 기준이며 사용자 합의값이나 보편적 연구 기준이 아니다.
- 기존 보고서는 “사전 운영 기준”이라 쓰지만 구현자가 정했다는 점과 사용자 합의 여부를 충분히 구분하지 않았다. 보완이 필요하다.

확인한 mtime(KST):
|파일|mtime|
|---|---|
|preflight.json|2026-09-15 16:33:38|
|unweighted seed123 metrics|2026-09-15 16:41:38|
|mild seed123 metrics|2026-09-15 16:49:50|
|unweighted seed2026 metrics|2026-09-15 16:57:27|
|mild seed2026 metrics|2026-09-15 17:05:44|
|multiseed.py|2026-09-15 17:08:14|

preflight의 저장 시각과 이전 실행 대화 기록은 신규 학습 완료 전에 0.03이 기록됐다는 점을 뒷받침한다. 그러나 파일 mtime은 변경 가능하고 이 코드/보고서는 현재 untracked여서 Git 이력으로 최초 도입 시점이나 당시 정확한 코드를 독립 입증할 수 없다. 또한 seed42 결과는 이미 알려져 있었으므로 모든 결과에 앞선 사전등록이라고 부를 수 없다. 현재 소스 mtime만 보고 결과 후에 기준을 만들었다고 단정하는 것도 부적절하다.

## 완료·미완료 기능과 보완 제안
완료: ZIP 전처리, EDA, review_id 기반 split, TF-IDF v1/v2, 한국어 encoder Overall/Aspect 분류, class-weight ablation, 3-seed 안정성 검증.
미완료: 원문에서 속성/감정표현 추출, LLM 비교, end-to-end 검증, 상품·기간 집계 검증 및 서비스 연결. 기존 모델은 gold aspect 및 gold aspect_text를 제공받는다.

기존 “Unweighted 유지” 판정은 구현자의 0.03 기준에 조건부인 결과로 읽어야 한다. README와 이전 보고서의 문구는 이번 작업에서 수정하지 않았다. 향후 수정한다면 “두 후보 유지; 목적과 오탐·누락 비용 합의 후 선정”으로 보완할 것을 제안한다.

원본/데이터/모델/기존 보고서/소스 및 README 등 266개 파일의 size, mtime, SHA-256 보존은 preservation_check.json으로 확인했다. Test 내용 분석·평가, 학습, 다운로드, 패키지 변경, 서버 조작, commit/push는 수행하지 않았다.
