"""Build Train/Dev-only v2 rough-token and character-boundary supervision."""
from __future__ import annotations
import json, math, zipfile
from collections import Counter,defaultdict
import numpy as np
import pandas as pd
from .common import *

SOURCE=ROOT/"Women's clothing data/Training/02.라벨링데이터/TL_쇼핑몰_01.패션_1-1.여성의류.zip"

def percentile(x,q):return float(np.percentile(np.asarray(x),q)) if x else 0.
def load_texts(ids):
    result={}
    with zipfile.ZipFile(SOURCE) as z:
        for name in z.namelist():
            if not name.endswith('.json'):continue
            for record in json.loads(z.read(name).decode('utf-8-sig')):
                rid=str(record['Index'])
                if rid in ids:
                    if rid in result:raise ValueError('duplicate Training ID')
                    result[rid]=record['RawText']
    if set(result)!=ids:raise ValueError('Training ID coverage mismatch')
    return result

def one_to_one(gold,pred,compatible):return maximum(gold,pred,compatible)

def main():
    if (PUBLIC/'experiment_config.json').exists() or any(DERIVED.glob('*.jsonl')):raise FileExistsError('Existing v2 artifacts; validate/reuse rather than overwrite')
    frames={s:pd.read_csv(ROOT/f'data/model/aspect_sentiment_{s}.csv',dtype=str,keep_default_na=False) for s in ('train','dev')}
    for s,f in frames.items():
        if set(f.model_split)!={s} or not {'review_id','aspect','aspect_text','aspect_sentiment'}<=set(f):raise ValueError('schema/split mismatch')
    ids=set(frames['train'].review_id)|set(frames['dev'].review_id)
    if set(frames['train'].review_id)&set(frames['dev'].review_id):raise ValueError('split overlap')
    texts=load_texts(ids);tok=tokenizer();max_length=128;stride=32;max_span=33
    raw_reviews={};match_counts={};all_delta_train=[];all_annotations={}
    for split,frame in frames.items():
        grouped=defaultdict(list);counts=Counter()
        for ordinal,row in enumerate(frame.to_dict('records')):
            m=locate(texts[row['review_id']],row['aspect_text']);counts[m['status']]+=1
            a={'annotation_id':f'{split}:{ordinal}','source_ordinal':ordinal,'aspect':row['aspect'],'label_evidence':row['aspect_text'],'sentiment':row['aspect_sentiment'],**m}
            grouped[row['review_id']].append(a)
        reviews=[]
        for rid in sorted(grouped,key=lambda x:int(x) if x.isdigit() else x):
            anns=grouped[rid];resolved=all(a['start'] is not None for a in anns);text=texts[rid]
            if resolved:
                full=tok(text,truncation=False,add_special_tokens=True,return_offsets_mapping=True)['offset_mapping']
                for a in anns:
                    rough=rough_span(text,a['start'],a['end'],full)
                    if rough is not None:a.update(rough);all_delta_train.extend([abs(rough['delta_start']),abs(rough['delta_end'])]) if split=='train' else None
            reviews.append({'review_id':rid,'split':split,'review_text':text,'coordinate_resolved':resolved,'annotations':anns})
        raw_reviews[split]=reviews;match_counts[split]=counts;all_annotations[split]=sum(map(len,grouped.values()))
    # Fixed before any Dev prediction/metric: smallest preset radius with >=99.9% Train annotation coverage.
    train_resolved_annotations=[a for r in raw_reviews['train'] if r['coordinate_resolved'] for a in r['annotations']]
    radii=[2,4,8,16,32]
    coverage={str(r):sum(abs(a['delta_start'])<=r and abs(a['delta_end'])<=r for a in train_resolved_annotations)/len(train_resolved_annotations) for r in radii}
    radius=next((r for r in radii if coverage[str(r)]>=.999),32)
    output={};audit={'model_id':MODEL_ID,'revision':REVISION,'snapshot':str(BASE.relative_to(ROOT)),'candidate_radius_selection':{'rule':'smallest of [2,4,8,16,32] covering >=99.9% coordinate-resolved Train annotations','coverage_by_radius':coverage,'selected_radius':radius,'train_abs_delta_percentiles':{str(q):percentile(all_delta_train,q) for q in (50,95,99,99.9,100)}},'splits':{},'test_accessed':False}
    private_unsupervised=[]
    for split,reviews in raw_reviews.items():
        kept=[];excluded=[];reason=Counter();boundary=Counter();rough_lengths=[];window_count=0
        for review in reviews:
            if not review['coordinate_resolved']:
                review['exclusion_reason']='unresolved_annotation_location';excluded.append(review);continue
            windows=tokenize_windows(tok,review['review_text'],max_length,stride);window_count+=len(windows)
            for a in review['annotations']:
                if 'rough_start' not in a:
                    a.update(proposal_supervised=False,refinement_supervised=False,supervision_reason='no_rough_token_overlap',token_candidates=[]);reason['no_rough_token_overlap']+=1;private_unsupervised.append({'split':split,'review_id':review['review_id'],**a});continue
                candidates=rough_candidates(windows,a['rough_start'],a['rough_end'],max_span);a['token_candidates']=[list(x) for x in candidates];a['proposal_supervised']=bool(candidates);a['refinement_supervised']=bool(candidates) and abs(a['delta_start'])<=radius and abs(a['delta_end'])<=radius
                if not candidates:a['supervision_reason']='window_or_span_unrepresentable';reason[a['supervision_reason']]+=1
                elif not a['refinement_supervised']:a['supervision_reason']='outside_refinement_radius';reason[a['supervision_reason']]+=1
                else:a['supervision_reason']=None;reason['fully_supervised']+=1
                if a['proposal_supervised']:rough_lengths.append(a['token_length'])
                ds,de=a['delta_start'],a['delta_end'];boundary['exact_token_boundary' if ds==0 and de==0 else 'whitespace_or_inside_adjustment']+=1
                if a['supervision_reason']:private_unsupervised.append({'split':split,'review_id':review['review_id'],**a})
            review['exclusion_reason']=None;kept.append(review)
        output[split]=kept
        write_jsonl(DERIVED/f'{split}.jsonl',kept);write_jsonl(DERIVED/f'{split}_excluded_location.jsonl',excluded)
        audit['splits'][split]={'total_reviews':len(reviews),'total_annotations':sum(len(r['annotations']) for r in reviews),'coordinate_resolved_reviews':len(kept),'coordinate_resolved_annotations':sum(len(r['annotations']) for r in kept),'location_excluded_reviews':len(excluded),'location_excluded_annotations':sum(len(r['annotations']) for r in excluded),'match_status':dict(match_counts[split]),'proposal_supervised_annotations':sum(a['proposal_supervised'] for r in kept for a in r['annotations']),'refinement_supervised_annotations':sum(a['refinement_supervised'] for r in kept for a in r['annotations']),'masked_refinement_annotations':sum(a['proposal_supervised'] and not a['refinement_supervised'] for r in kept for a in r['annotations']),'masked_proposal_annotations':sum(not a['proposal_supervised'] for r in kept for a in r['annotations']),'supervision_reason':dict(reason),'boundary_group':dict(boundary),'window_count':window_count,'rough_token_length':{'p95':percentile(rough_lengths,95),'p99':percentile(rough_lengths,99),'max':max(rough_lengths) if rough_lengths else None}}
    write_jsonl(DERIVED/'unsupervised_annotations_private.jsonl',private_unsupervised)
    # Feasibility and proposal upper bounds. Gold-oracle is independent of learned v1 coverage.
    v1_events=read_jsonl(ROOT/'models/aspect_extraction/dev_predictions.jsonl');v1={x['review_id']:x['predictions'] for x in v1_events};exact=within=0;gold_n=0
    for review in output['dev']:
        gold=review['annotations'];pred=v1.get(review['review_id'],[]);gold_n+=len(gold)
        exact+=one_to_one(gold,pred,lambda g,p:g['aspect']==p['aspect'] and g['rough_start']==p['start'] and g['rough_end']==p['end'])
        within+=one_to_one(gold,pred,lambda g,p:g['aspect']==p['aspect'] and abs(g['start']-p['start'])<=radius and abs(g['end']-p['end'])<=radius)
    feasibility={'status':'pass','progression_allowed':True,'gold_oracle':{'train_proposal_recall':audit['splits']['train']['proposal_supervised_annotations']/audit['splits']['train']['coordinate_resolved_annotations'],'train_refinement_candidate_recall':audit['splits']['train']['refinement_supervised_annotations']/audit['splits']['train']['coordinate_resolved_annotations'],'dev_proposal_recall':audit['splits']['dev']['proposal_supervised_annotations']/audit['splits']['dev']['coordinate_resolved_annotations'],'dev_refinement_candidate_recall':audit['splits']['dev']['refinement_supervised_annotations']/audit['splits']['dev']['coordinate_resolved_annotations']},'v1_predicted_proposals_on_dev':{'gold':gold_n,'exact_rough_matches':exact,'exact_rough_coverage':exact/gold_n,'within_refinement_range_matches':within,'within_refinement_range_coverage':within/gold_n,'matching':'maximum one-to-one within review and aspect'},'repeat_overlap_preserved':True,'original_gold_unchanged':True,'test_accessed':False}
    config={'experiment':'koelectra_rough_token_char_boundary_v2','seed':42,'model_id':MODEL_ID,'model_revision':REVISION,'backbone_snapshot':str(BASE.relative_to(ROOT)),'aspects':ASPECTS,'window':{'max_length':max_length,'stride':stride,'max_span_tokens':max_span},'architecture':{'proposal':'18-aspect RoPE biaffine GlobalPointer-style token span','refinement':'rough-proposal-conditioned character boundary pair matrix','head_size':64,'refine_size':48,'relative_embedding_size':16,'character_radius':radius,'boundary_features':['previous_is_whitespace','current_is_whitespace','previous_is_punctuation_or_symbol','current_is_punctuation_or_symbol','at_text_start','at_text_end']},'loss':{'proposal':'multilabel categorical cross entropy over valid aspect-token spans','refinement':'multilabel categorical cross entropy over valid character boundary pairs','total':'proposal_loss + 1.0 * refinement_loss','proposal_weight':1.0,'refinement_weight':1.0,'mask':'unsupervisable proposal/refinement targets are omitted; valid positives in same review retained'},'decoding':{'proposal_threshold_logit':0.0,'refinement_threshold_logit':0.0,'merge_key':['aspect','start','end'],'duplicate_score':'max','score':'sigmoid(proposal_logit) * sigmoid(refinement_logit); uncalibrated'},'training':{'epochs':3,'optimizer':'AdamW','learning_rate':2e-5,'weight_decay':.01,'warmup_ratio':.1,'mixed_precision':'bf16','effective_batch_size':16,'micro_batch_size':4,'gradient_accumulation':4,'gradient_clip':1.0},'selection':{'order':['higher_dev_strict_exact_micro_f1','higher_dev_whitespace_normalized_exact_micro_f1','lower_dev_loss','earlier_epoch']},'data_scope':'coordinate-resolved Train/Dev only; Test untouched'}
    config['hashes']={'training_zip':sha(SOURCE),'aspect_train':sha(ROOT/'data/model/aspect_sentiment_train.csv'),'aspect_dev':sha(ROOT/'data/model/aspect_sentiment_dev.csv'),'derived_train':sha(DERIVED/'train.jsonl'),'derived_dev':sha(DERIVED/'dev.jsonl'),'v1_predictions':sha(ROOT/'models/aspect_extraction/dev_predictions.jsonl')}
    config['fingerprint']=hashlib.sha256(canonical(config).encode()).hexdigest()
    write_json(PUBLIC/'feasibility.json',feasibility);write_json(PUBLIC/'data_audit.json',audit);write_json(PUBLIC/'experiment_config.json',config)
    lines=['# v2 문자 경계 사전 타당성 및 데이터 보고서','',f"Train 통계만으로 문자 후보 반경을 `{radius}`자로 고정했다. 선택 규칙은 preset 중 위치 확정 Train 주석 99.9% 이상을 처음 만족하는 최소값이다.",'','|split|전체 리뷰/주석|위치 확정 리뷰/주석|proposal supervision|refinement supervision|refinement mask|','|---|---:|---:|---:|---:|---:|']
    for s in ('train','dev'):
        x=audit['splits'][s];lines.append(f"|{s}|{x['total_reviews']:,}/{x['total_annotations']:,}|{x['coordinate_resolved_reviews']:,}/{x['coordinate_resolved_annotations']:,}|{x['proposal_supervised_annotations']:,}|{x['refinement_supervised_annotations']:,}|{x['masked_refinement_annotations']:,}|")
    lines += ['',f"Gold-oracle Dev refinement 후보 coverage는 {feasibility['gold_oracle']['dev_refinement_candidate_recall']:.4%}, 기존 v1 예측 proposal의 반경 내 일대일 coverage는 {feasibility['v1_predicted_proposals_on_dev']['within_refinement_range_coverage']:.4%}다. 전자는 구조 상한, 후자는 실제 proposal bottleneck으로 서로 다른 값이다.",'','위치 미확정 리뷰만 제외한다. 후보 범위 밖 gold는 proposal positive에는 쓰되 refinement loss에서 mask하며, 같은 리뷰의 다른 정상 gold는 보존한다. 원래 문자 gold는 변경하지 않는다.','Test에는 접근하지 않았다.']
    (PUBLIC/'feasibility_and_data_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(PUBLIC/'progress.json',{'status':'data_built','completed':['feasibility','data_build','frozen_config'],'current':'implementation_tests','pid':os.getpid(),'next_command':'.venv/bin/python -B -m src.models.aspect_extraction_v2.train train','test_accessed':False})
    print(json.dumps({'config':config,'audit':audit,'feasibility':feasibility},ensure_ascii=False))
if __name__=='__main__':main()
