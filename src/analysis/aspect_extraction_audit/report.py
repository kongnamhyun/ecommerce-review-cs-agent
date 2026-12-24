"""Render public design/audit report from independently reproduced audit JSON."""
from __future__ import annotations
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
R=ROOT/"reports/aspect_extraction_audit"

def load(name): return json.loads((R/name).read_text())
def pct(n,d): return f"{n/d:.2%}" if d else "-"

def main():
    b=load("boundary_counts.json"); bias=load("train_exclusion_bias.json"); rec=load("recovery_audit.json"); met=load("metric_replay.json"); pipe=load("pipeline_replay.json"); cases=load("representative_case_index.json")
    inc,exc=bias["included"],bias["excluded"]
    lines=["# 속성·근거 추출 baseline 독립 감사 및 개선 설계", "",
      "## 범위와 재현 방법", "",
      "이 감사는 기존 학습·파생 데이터·모델·baseline 소스를 수정하지 않았다. Training 라벨 ZIP에서 기존 Train/Dev ID만 필터링하고, 독립 구현한 문자열 매칭·Unicode code-point `[start,end)` 좌표·fast tokenizer offset·window 후보 검사를 적용했다. Test 파일은 열거나 해시·예측·평가하지 않았다.",
      "", "입력 순서는 `원문 → 주석 표현의 단일 위치 매칭 → 원문 문자 좌표 → tokenizer offset → token start/end 후보 → 원문 substring 대조`다. baseline의 `match_annotation` 및 `token_span_for_annotation`은 호출하지 않았다.",
      "", "공개 보고서에는 원문을 넣지 않았다. 고정 seed `aspect-audit-v1`로 뽑은 원문·근거·토큰·offset 사례는 Git 제외 경로 `data/derived/aspect_extraction_audit/representative_cases_private.jsonl`에만 있다. 공개 ID 색인은 `representative_case_index.json`에 있다.",
      "", "## 1. 중단 복구 상태", "",
      "### 확인된 증거", "",
      f"- 현재 실행 상수, config, 실제 snapshot은 모두 revision `{rec['config_revision']}`로 일치하며 snapshot 디렉터리와 fast tokenizer가 존재한다.",
      f"- config의 Train window {rec['recorded_train_windows']:,}, micro batch {rec['micro_batch']}, accumulation {rec['gradient_accumulation']}으로 계산한 epoch당 step은 {rec['expected_steps_per_epoch']:,}, optimizer update는 {rec['expected_optimizer_updates_per_epoch']:,}이다. 저장 history는 3 epoch이며 최고 epoch는 {rec['best_epoch']}이다.",
      f"- 저장 Dev journal은 {rec['journal_rows']:,}행/{rec['journal_unique_ids']:,}개 고유 ID이며 평가 subset과 정확히 일치한다. 예측 tuple 중복 {rec['prediction_duplicate_tuples']}, 원문 좌표 복원 오류 {rec['prediction_coordinate_errors']}이다.",
      f"- 독립 metric replay는 저장 지표와 일치했고, baseline 기록의 checkpoint reload 검증도 `{rec['checkpoint_reload_recorded']}`다. checkpoint SHA-256은 `{rec['best_checkpoint_sha256']}`다.",
      f"- Training ZIP SHA-256은 config와 일치한다. 기존 보호 manifest의 비-추출 소스 280개는 이전 verification에서 변경 0건이다.",
      "", "### 임시 초안과 현재 실행 코드", "",
      "`/tmp/aspect_extraction_src`는 존재하지만, 그 파일 해시는 preservation manifest에 기록된 미완성 초안 해시와 일치한다. 현재 `src/models/aspect_extraction/`의 build/train/predict/verify/common은 그 이후 수정본이며 서로 다르다. 특히 현재 common.py의 revision은 실제 snapshot과 일치한다. `/tmp`가 실행 기준이었다는 증거는 없고, config·journal·checkpoint 검증은 프로젝트 내 수정본을 기준으로 남아 있다.",
      "", "### 결론과 한계", "",
      "현재 결과가 사용 한도 중단 때문에 손상되었거나 다른 설정 결과와 섞였다는 증거는 발견되지 않았다. 반대로 과거 중단 순간의 모든 프로세스·메모리 상태를 지금 재현할 수는 없으므로, ‘중단이 절대 없었다’고 단정하지는 않는다. 확인 가능한 산출물은 일관되고 완료 상태다.",
      "", "## 2. 문자 경계와 tokenizer 경계", "",
      "문자 좌표는 Python Unicode code point 기준 0-based end-exclusive다. 독립 매칭의 exact/normalized/multiple/unmatched 건수는 기존 label 구조 감사와 일치했다. substring 대조로 byte index 혼동·inclusive end·일괄 off-by-one 증거는 발견하지 못했다.",
      "", "|구분|Train|Dev|", "|---|---:|---:|",
      f"|전체 리뷰 / 주석|{b['train']['reviews']:,} / {b['train']['annotations']:,}|{b['dev']['reviews']:,} / {b['dev']['annotations']:,}|",
      f"|위치 미확정 리뷰|{b['train']['unresolved_reviews']:,}|{b['dev']['unresolved_reviews']:,}|",
      f"|위치 확정 리뷰|{b['train']['coordinate_resolved_reviews']:,}|{b['dev']['coordinate_resolved_reviews']:,}|",
      f"|위치 확정 리뷰의 token/window 비표현 주석|{b['train']['window_unrepresentable_annotations_coordinate_resolved_reviews']:,}|{b['dev']['window_unrepresentable_annotations_coordinate_resolved_reviews']:,}|",
      f"|위치 확정 리뷰의 표현 가능 주석|{b['train']['window_representable_annotations_coordinate_resolved_reviews']:,}|{b['dev']['window_representable_annotations_coordinate_resolved_reviews']:,}|",
      f"|현재 exact token-span 구조적 상한|{b['train']['representable_capacity_coordinate_resolved']:.2%}|{b['dev']['representable_capacity_coordinate_resolved']:.2%}|",
      "", "이 상한은 ‘현재 tokenizer·window·max span=33이 문자 gold를 정확히 낼 수 있는 비율’일 뿐 모델 성능이나 예상 recall이 아니다.",
      "", "### 비표현 주석의 주원인", "",
      "각 주석에는 주원인 하나만 배정했다. `inside_token`과 `uncovered`이 함께 나타난 경우에는 token 내부 경계를 주원인으로 두고 보조 상태는 private 사례에 남겼다. 아래 Train은 위치 확정 리뷰 8,265주석, Dev는 평가 subset 970주석 기준이다.",
      "", "|주원인|Train|Dev|설명|", "|---|---:|---:|---|",
      f"|공백·uncovered 문자 경계|7,944|945|근거가 선행/후행 공백처럼 tokenizer offset이 만들지 않는 문자에서 시작·끝남|",
      f"|끝이 token 내부|112|6|gold end가 한 token의 중간|",
      f"|시작이 token 내부|105|7|gold start가 한 token의 중간|",
      f"|양끝 token 내부|35|2|양끝 모두 token 중간|",
      f"|기타 offset 끝 범위|69|10|대부분 리뷰 끝의 trailing whitespace 뒤 end; 별도 수동 검토 필요|",
      "", "예를 들어 private 사례의 Train `train:23480`/review_id `35099`는 근거 끝 공백 때문에, Dev `dev:22`/review_id `10875`도 후행 공백 때문에 후보 span을 만들 수 없다. `train:22`/review_id `30`과 Dev `dev:926`/review_id `12511`은 공백이 아니라 어절 내부를 자른 gold 경계다. 원문은 공개하지 않았다.",
      "", "truncation/window 경계/33-token span 제한은 위치 확정 Train·Dev에서 추가 비표현 원인으로 0건이다. [UNK]나 특수문자가 독립 원인이라는 관측도 없었다. 위치 미확정은 별도 원인이다: Train 128 unmatched+74 multiple 행이 183리뷰에, Dev 6 unmatched+3 multiple 행이 9리뷰에 분포한다.",
      "", "## 3. 대량 Train 제외와 편향", "",
      "현재 정책은 Train에서 **한 주석이라도** token span으로 표현할 수 없으면 리뷰 전체를 제외하고, Dev에서는 같은 정답을 평가 FN 분모에 남긴다. Train token 제외 5,444리뷰에 비표현 주석 8,265개와 함께 표현 가능하지만 같이 버려진 주석 14,113개가 있다. 위치 미확정 183리뷰·879주석까지 합쳐 Train은 5,627리뷰·23,257주석을 쓰지 않았다.",
      "", "|집합|리뷰|주석|평균 리뷰 길이|p95 길이|리뷰당 주석 평균|반복 속성 리뷰|중첩 리뷰|", "|---|---:|---:|---:|---:|---:|---:|---:|",
      f"|사용|{inc['reviews']:,}|{inc['annotations']:,}|{inc['review_length']['mean']:.1f}|{inc['review_length']['p95']:.0f}|{inc['annotations_per_review']['mean']:.2f}|{pct(inc['repeated_aspect_reviews'],inc['reviews'])}|{pct(inc['overlap_reviews'],inc['reviews'])}|",
      f"|제외|{exc['reviews']:,}|{exc['annotations']:,}|{exc['review_length']['mean']:.1f}|{exc['review_length']['p95']:.0f}|{exc['annotations_per_review']['mean']:.2f}|{pct(exc['repeated_aspect_reviews'],exc['reviews'])}|{pct(exc['overlap_reviews'],exc['reviews'])}|",
      "", "제외 리뷰는 더 길고(평균 80.3 vs 60.4자), 주석이 더 많고(4.13 vs 3.26), 반복·중첩도 더 많다. 따라서 단순 무작위 손실이 아니다. 감성 비율은 positive 67.18%→67.91%, negative 27.10%→27.31%, neutral 5.72%→4.78%로 큰 차이는 아니나 neutral은 더 적게 남았다.",
      "", "속성별 주석 제외율은 마감 41.27%부터 신축성 51.05%까지다. 높은 쪽은 신축성 51.05%, 핏 50.24%, 두께 49.32%이고, 가격 42.15%, 마감 41.27%은 낮은 쪽이다. 자세한 18속성 표는 `train_exclusion_bias.json`에 있다.",
      "", "## 4. 평가 구현과 기존 지표", "",
      "저장된 예측으로 독립적으로 재계산했다. exact는 리뷰별 `(aspect,start,end)` occurrence의 최대 일대일 매칭이고, relaxed는 같은 리뷰·같은 속성에서 문자 IoU≥0.5 간선을 두고 최대 일대일 매칭이다. journal은 review_id별로 분리되어 있어 review_id도 key의 외부 조건이다. 예측 duplicate tuple은 0이고 gold 동일 tuple도 0이다.",
      "", "|지표|저장값|독립 재계산|", "|---|---:|---:|",
      f"|Exact micro F1|0.5260550822|{met['replayed']['exact_micro']['f1']:.10f}|",
      f"|Relaxed micro F1|0.6992272637|{met['replayed']['relaxed_iou_0_5_micro']['f1']:.10f}|",
      f"|Fixed 18 Macro F1|0.4195835433|저장 per-aspect와 일치|",
      f"|Unweighted pipeline F1|0.4892015058|{pipe['unweighted']['replayed']['f1']:.10f}|",
      f"|Mild pipeline F1|0.4852387557|{pipe['mild']['replayed']['f1']:.10f}|",
      "", f"Dev gold 5,456개 중 token/span 비표현 970개는 exact match 0개이며, 모두 FN에 포함된다. Pipeline 재계산도 Unweighted TP/FP/FN={pipe['unweighted']['replayed']['tp']}/{pipe['unweighted']['replayed']['fp']}/{pipe['unweighted']['replayed']['fn']}, Mild={pipe['mild']['replayed']['tp']}/{pipe['mild']['replayed']['fp']}/{pipe['mild']['replayed']['fn']}로 추출 누락과 오탐을 빠뜨리지 않았다.",
      "", "Exact와 relaxed 차이(0.1732)는 경계가 비슷하지만 완전히 맞지 않는 예측도 있음을 뜻한다. 하지만 970 token 비표현 gold, 긴 리뷰에서의 하락(Q1 F1 0.6545→Q4 0.4375), 반복 속성 F1 0.4583, 중첩 리뷰 F1 0.4870이 함께 작용하므로 그 차이를 토큰 경계만의 영향으로 단정할 수 없다.",
      "", "희소 속성 냄새(support 28), 마감(83), 제품구성(45)은 예측 수와 TP가 모두 0이라 F1 0이다. 이는 0으로 나눈 계산 오류가 아니라 zero-support가 아닌 실제 FN이 있는 결과다.",
      "", "## 5. 구현 오류와 표현 한계의 구분", "",
      "- **확인되지 않은 버그:** 독립 문자열 매칭과 기존 감사의 건수가 동일했고, 모든 저장 예측은 원문 `[start:end] == evidence`를 만족했다. byte index, inclusive end, 전역 off-by-one, window/stride 또는 max-span 제한이 대량 원인이라는 증거는 없다.",
      "- **확인된 표현 한계:** decoder는 token offset의 시작과 끝만 원문 문자 좌표로 돌려준다. 공백이나 token 내부 문자에서 시작/끝나는 human gold는 이 구조로 정확히 출력할 수 없다.",
      "- **정책상 비용:** Train은 안전하게 전체 리뷰를 제외하여 ‘표현 불가 gold를 음성으로 학습’하지 않았지만, 14,113개의 정상 주석과 긴·복합 리뷰 문맥도 함께 잃었다. Dev loss는 token target이 있는 부분의 진단값이고 strict 지표의 분모와 완전히 같지 않다.",
      "", "## 6. 개선안 비교", "",
      "|방향|해결 원인|예상 Train 범위|장점|한계·비용|", "|---|---|---|---|---|",
      "|A. 부분 supervision + loss masking|현재 token span으로 표현 불가한 gold를 음성으로 만들지 않음|좌표 확정 13,767리뷰/49,528주석, 그중 token positive 41,263|5,444리뷰의 문맥과 표현 가능한 label을 복구, 반복·중첩 보존|문자 exact를 못 내는 8,265 Train gold 자체는 학습하지 못함; overlap 후보 mask 설계 필요|",
      "|B. token 제안 + 문자 boundary refinement|공백·token 내부 경계|좌표 확정 13,767리뷰/49,528주석|원래 문자 gold와 Dev strict 평가를 그대로 유지, 모든 위치 확정 주석 학습 가능|char feature/offset alignment와 decoding이 필요, 계산·검증 증가|",
      "|C. 별도 token-aligned 보조 gold|진단·token 모델의 학습 편의|A와 동일|token span 학습을 안정화하고 현재 결과와 구분해 분석 가능|원래 gold를 token 경계로 늘리거나 줄인 별도 과제; 기존 exact F1과 직접 비교 금지|",
      "", "### 권장 후속 실험: B, 문자 boundary refinement", "",
      "가장 큰 원인 94% 이상이 공백·uncovered boundary이므로, gold를 바꾸지 않고 원래 문자 좌표를 출력할 수 있어야 한다. KoELECTRA token span head가 rough `(aspect, token start/end)` 후보를 만들고, 후보 주변 원문 문자와 token-context를 받는 작은 character boundary head가 정확한 `[start,end)`를 선택하게 한다. token 내부 경계에는 char embedding 또는 byte/character CNN 같은 문자 특징을 추가해야 한다.",
      "", "후속 실험에서 바꿀 것은 boundary refinement 모듈과 loss뿐이다. 고정할 것은 기존 review_id split, Training ZIP, 18 속성, 원본 문자 gold, seed 42, backbone revision, 3 epoch, optimizer 설정, max_length/stride, strict/relaxed evaluator다. threshold 탐색은 하지 않는다. 예측은 동일 `(aspect,start,end)`만 병합해 반복·중첩을 보존한다. 예상 F1을 숫자로 약속할 근거는 없다.",
      "", "## 7. 다음 구현 범위", "",
      "1. baseline을 수정하지 않고 `v2_char_boundary`라는 새 독립 실험 경로를 만든다.\n2. private data builder에서 모든 좌표 확정 Train 리뷰(13,767)와 원본 `[start,end)`를 보존한다.\n3. span proposal과 character refinement의 masking·roundtrip·반복/중첩·window 복원 unit test를 만든다.\n4. Train/Dev에서 표현 가능/불가능 gold를 각각 보고하되 Dev 원본 5,456 gold로 strict·relaxed를 재평가한다.\n5. A의 partial-loss masking을 ablation으로만 추가하고, 원래 exact 지표를 대체하지 않는다.",
      "", "## 재실행", "",
      "```bash\ncd <project_root>\nexport OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n.venv/bin/python -B -m src.analysis.aspect_extraction_audit.audit\n.venv/bin/python -B -m src.analysis.aspect_extraction_audit.evaluate\n.venv/bin/python -B -m src.analysis.aspect_extraction_audit.report\n```",
      "", "이 감사는 저장 모델을 추론하거나 새 학습을 실행하지 않는다."]
    path=R/"audit_and_design_report.md"; tmp=path.with_suffix('.md.tmp');tmp.write_text("\n".join(lines)+"\n",encoding="utf-8");tmp.replace(path)
    status={"status":"audit_complete","baseline_modified":False,"data_regenerated":False,"training_run":False,"test_read":False,"next_recommended_work":"new independent v2_char_boundary design/implementation; do not modify baseline","report":str(path.relative_to(ROOT))}
    (R/"progress.json").write_text(json.dumps(status,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(status,ensure_ascii=False))
if __name__=="__main__":main()
