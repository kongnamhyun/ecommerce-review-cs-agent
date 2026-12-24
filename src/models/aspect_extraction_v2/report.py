"""Render final public v1/v2 reports from verified aggregate JSON."""
from __future__ import annotations
import json
from pathlib import Path
from .common import ROOT,PUBLIC,ASPECTS,write_json
def load(name):return json.loads((PUBLIC/name).read_text())
def row(m):return f"{m['precision']:.6f}|{m['recall']:.6f}|{m['f1']:.6f}|{m['tp']}|{m['fp']}|{m['fn']}"
def main():
    config=load('experiment_config.json');audit=load('data_audit.json');feas=load('feasibility.json');final=load('final_metrics.json');dev=load('dev_metrics.json');pipeline=load('pipeline_metrics.json');compare=load('comparison_metrics.json');verify=load('verification.json');errors=load('error_analysis.json');v1=compare['v1'];v2=compare['v2']
    lines=['# v2_char_boundary 최종 실험 보고서','',
      '## 1. 사전 타당성과 데이터','',
      f"Train 통계만 사용해 문자 후보 반경 `{config['architecture']['character_radius']}`을 고정했다. Gold-oracle proposal recall은 Train {feas['gold_oracle']['train_proposal_recall']:.4%}, Dev {feas['gold_oracle']['dev_proposal_recall']:.4%}다. refinement 후보 coverage는 Train {feas['gold_oracle']['train_refinement_candidate_recall']:.4%}, Dev {feas['gold_oracle']['dev_refinement_candidate_recall']:.4%}다.",
      f"기존 v1 예측이 Dev gold와 동일 rough token span을 제안한 coverage는 {feas['v1_predicted_proposals_on_dev']['exact_rough_coverage']:.4%}, 반경 안 후보 coverage는 {feas['v1_predicted_proposals_on_dev']['within_refinement_range_coverage']:.4%}다. Gold-oracle 상한과 실제 proposal 성능을 구분한다.",'',
      '|split|전체 리뷰/주석|위치 확정 리뷰/주석|proposal 학습|refinement 학습|refinement mask|','|---|---:|---:|---:|---:|---:|']
    for s in ('train','dev'):
        x=audit['splits'][s];lines.append(f"|{s}|{x['total_reviews']:,}/{x['total_annotations']:,}|{x['coordinate_resolved_reviews']:,}/{x['coordinate_resolved_annotations']:,}|{x['proposal_supervised_annotations']:,}|{x['refinement_supervised_annotations']:,}|{x['masked_refinement_annotations']:,}|")
    lines += ['', '위치 미확정 Train 183리뷰·879주석만 제외했다. 반경 밖 Train 31주석은 proposal positive로 유지하고 refinement loss에서만 mask했다. 같은 리뷰의 다른 주석은 학습에 사용했다. 원본 문자 gold, 반복·중첩 occurrence는 변경하거나 삭제하지 않았다.','',
      '## 2. 모델과 고정 설정','',
      'KoELECTRA encoder 위의 18속성별 rough token span matrix와, 각 rough proposal에 조건부인 33×33 문자 boundary-pair matrix를 함께 학습했다. start/end를 리뷰 전체에서 독립적으로 예측하지 않는다. 문자 head는 rough 시작·끝 token hidden, aspect embedding, 상대 위치, 공백·구두점·문장끝 특징을 사용한다.','',
      '`total loss = proposal multilabel CE + 1.0 × refinement multilabel CE`다. supervision 불가 target은 해당 loss에서 mask한다. proposal/refinement threshold는 모두 logit 0으로 사전 고정했다. 최종 score는 두 sigmoid 점수의 곱이며 보정 확률이 아니다.','',
      f"seed 42, 3 epochs, AdamW, lr 2e-5, weight decay 0.01, warmup 0.1, BF16, effective batch 16을 사용했다. GPU UUID `{final['gpu_start']['physical_gpu_uuid']}`. peak allocated {final['peak_allocated_bytes']/1024**3:.3f} GiB, reserved {final['peak_reserved_bytes']/1024**3:.3f} GiB.",'',
      '## 3. Epoch 결과','',
      '|epoch|Train loss|Dev loss|Strict F1|Normalized F1|Relaxed F1|Proposal recall|seconds|','|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in final['history']:
        m=x['metrics'];lines.append(f"|{x['epoch']}|{x['train_loss']:.6f}|{x['dev_loss']['total']:.6f}|{m['strict_micro']['f1']:.6f}|{m['whitespace_normalized_micro']['f1']:.6f}|{m['relaxed_micro']['f1']:.6f}|{m['proposal_exact_micro']['recall']:.6f}|{x['seconds']:.1f}|")
    lines += ['',f"최고 checkpoint는 epoch {final['best_epoch']}다. 선택 순서는 strict F1 → normalized F1 → 낮은 Dev loss → 이른 epoch이다. 총 학습·epoch 평가 시간은 {final['training_seconds']:.1f}초다.",'',
      '## 4. v1/v2 추출 비교','',
      '|모델|Train 리뷰/주석|Strict F1|Normalized F1|Relaxed F1|18속성 Macro F1|token 비표현 gold recall|','|---|---:|---:|---:|---:|---:|---:|']
    for name,x in [('v1',v1),('v2_char_boundary',v2)]:
        m=x['extraction'];lines.append(f"|{name}|{x['training_reviews']:,}/{x['training_annotations']:,}|{m['strict_micro']['f1']:.6f}|{m['whitespace_normalized_micro']['f1']:.6f}|{m['relaxed_micro']['f1']:.6f}|{m['strict_macro_f1_fixed_18']:.6f}|{m['token_adjusted_recall']['recall']:.6f}|")
    d=lambda key:v2['extraction'][key]['f1']-v1['extraction'][key]['f1']
    lines += ['',f"절대 변화는 strict {d('strict_micro'):+.4f}, normalized {d('whitespace_normalized_micro'):+.4f}, relaxed {d('relaxed_micro'):+.4f}이다. 단일 seed이며 v2는 학습 데이터 증가와 구조 변경이 동시에 들어가 두 효과를 분리할 수 없다.",'',
      'Whitespace-normalized exact는 각 gold/prediction의 앞뒤 Unicode whitespace만 좌표에서 제거한다. 내부 whitespace와 원본 gold 파일은 바꾸지 않으며, strict와 섞지 않고 동일 review/aspect에서 최대 일대일 매칭한다. Relaxed도 동일 review/aspect의 IoU≥0.5 최대 일대일 매칭이다.','',
      '## 5. Pipeline 비교','',
      '|모델/감성기|Strict F1|Normalized F1|Relaxed+sentiment F1|','|---|---:|---:|---:|']
    for version,x in [('v1',pipeline['v1_conditions']),('v2',pipeline['conditions'])]:
        for condition in ('unweighted','mild'):
            m=x[condition]['metrics'];lines.append(f"|{version}/{condition}|{m['strict_micro']['f1']:.6f}|{m['normalized_micro']['f1']:.6f}|{m['relaxed_micro']['f1']:.6f}|")
    lines += ['', '감성분류기는 재학습하지 않았고 예측된 aspect+evidence만 입력했다. 추출 FP/FN을 pipeline FP/FN에 모두 포함했다.','',
      f"v2 Unweighted의 strict exact 추출 TP {pipeline['conditions']['unweighted']['metrics']['error_contribution']['extraction_exact_tp']} 중 pipeline TP는 {pipeline['conditions']['unweighted']['metrics']['error_contribution']['pipeline_exact_tp']}다. 나머지는 감성 오분류이며, 추출 전 단계의 gold 누락과 별도로 집계했다.",'',
      '## 6. 속성별 strict 변화','',
      '|Aspect|v1 F1|v2 F1|절대 변화|support|','|---|---:|---:|---:|---:|']
    for a in ASPECTS:
        old=v1['extraction']['per_aspect'][a];new=v2['extraction']['per_aspect'][a];lines.append(f"|{a}|{old['f1']:.6f}|{new['f1']:.6f}|{new['f1']-old['f1']:+.6f}|{new['support']}|")
    lines += ['', '## 7. 오류와 한계','']
    for name,x in errors['groups'].items():lines.append(f"- {name}: {x['reviews']}리뷰, strict F1 {x['strict']['f1']:.4f}, normalized F1 {x['normalized']['f1']:.4f}, relaxed F1 {x['relaxed']['f1']:.4f}")
    lines += ['',f"최종 substring round-trip 실패는 {verify['coordinate_roundtrip_failures']}건, Dev ID 중복·누락은 0건이다. 원문 끝 공백과 token 내부 경계를 출력할 수 있게 됐지만, proposal 누락은 refinement가 복구할 수 없다. 반경 밖 Dev 3주석도 구조적으로 refinement supervision 범위 밖이다.",'',
      '이번 한 번의 실험으로 학습량 증가와 문자 head의 순수 효과를 분리하지 못한다. 추가 seed·threshold 조정·ablation은 하지 않았다. Test는 접근하거나 평가하지 않았다.','',
      '## 8. 재현과 검증','',
      f"checkpoint reload 동일성 `{final['reload_identical']}`, 저장 지표 독립 재계산, config/data/checkpoint hash, 원본 보호 manifest, raw review 공개 누출, `git diff --check`를 검증했다. 상세는 `verification.json`에 있다."]
    (PUBLIC/'experiment_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(PUBLIC/'progress.json',{'status':'complete_verified','best_epoch':final['best_epoch'],'checkpoint':'models/aspect_extraction_v2/best.pt','predictions':'models/aspect_extraction_v2/dev_predictions.jsonl','report':'reports/aspect_extraction_v2/experiment_report.md','next_command':'.venv/bin/python -B -m src.models.aspect_extraction_v2.run verify','test_accessed':False})
    print(json.dumps({'complete':True,'best_epoch':final['best_epoch'],'strict_f1':v2['extraction']['strict_micro']['f1'],'report':'reports/aspect_extraction_v2/experiment_report.md'}))
if __name__=='__main__':main()
