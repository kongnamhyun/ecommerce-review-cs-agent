"""Resumable v2 prediction, enhanced evaluation, sentiment pipelines, and CLI."""
from __future__ import annotations
import argparse,json,os,time
from collections import Counter,defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from .common import *
from .train import WindowDataset,Collator,decode,gold_by_review,merge,proposal_metrics

SENTIMENT={'unweighted':ROOT/'models/transformer/koelectra/aspect/batch_32/best','mild':ROOT/'models/transformer_v2/koelectra/aspect/mild/batch_32/best'}
def load_model():
    c=json.loads((PUBLIC/'experiment_config.json').read_text());ck=torch.load(PRIVATE/'best.pt',map_location='cpu',weights_only=False)
    if ck['config_fingerprint']!=c['fingerprint']:raise RuntimeError('checkpoint config mismatch')
    m=CharBoundaryExtractor(c['architecture']['character_radius'],head_size=c['architecture']['head_size'],dropout=.1,refine_size=c['architecture']['refine_size'],rel_size=c['architecture']['relative_embedding_size']);m.load_state_dict(ck['model']);return m.cuda().eval(),c
def read_journal(path,fingerprint,checkpoint_hash):
    out={}
    if not path.exists():return out
    with path.open(encoding='utf-8') as f:
        for line_no,line in enumerate(f,1):
            x=json.loads(line)
            if x['config_fingerprint']!=fingerprint or x['checkpoint_sha256']!=checkpoint_hash:raise RuntimeError('mixed journal')
            if x['review_id'] in out:raise RuntimeError(f'duplicate journal ID line {line_no}')
            out[x['review_id']]=x
    return out
def append(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:f.write(canonical(x)+'\n');f.flush();os.fsync(f.fileno())
@torch.inference_mode()
def infer(model,c,reviews):
    tok=tokenizer();data=WindowDataset(reviews,tok,c,False);loader=DataLoader(data,batch_size=1,shuffle=False,collate_fn=Collator(tok,c,False),num_workers=0,pin_memory=True);rows=[];props=defaultdict(list)
    for batch in loader:
        inp={k:batch[k].cuda(non_blocking=True) for k in ('input_ids','attention_mask','token_type_ids','span_mask')}
        with torch.autocast('cuda',dtype=torch.bfloat16):logits,h=model(**inp)
        decoded,p=decode(model,logits,h,batch,c);rows.extend(decoded)
        for rid,x in p.items():props[rid].extend(x)
    return merge(rows),dict(props)
def subset_metrics(reviews,pred):
    gold=gold_by_review(reviews);texts={r['review_id']:r['review_text'] for r in reviews};lengths=np.array([len(r['review_text']) for r in reviews]);q=np.percentile(lengths,[25,50,75])
    def repeated(r):return len({a['aspect'] for a in r['annotations']})<len(r['annotations'])
    def overlap(r):
        spans=[(a['start'],a['end']) for a in r['annotations']];return any(max(a[0],b[0])<min(a[1],b[1]) for i,a in enumerate(spans) for b in spans[i+1:])
    groups={'repeated_aspect':[r for r in reviews if repeated(r)],'overlapping':[r for r in reviews if overlap(r)],'length_q1':[r for r in reviews if len(r['review_text'])<=q[0]],'length_q2':[r for r in reviews if q[0]<len(r['review_text'])<=q[1]],'length_q3':[r for r in reviews if q[1]<len(r['review_text'])<=q[2]],'length_q4':[r for r in reviews if len(r['review_text'])>q[2]],'evidence_short':[r for r in reviews if max(len(a['label_evidence']) for a in r['annotations'])<=8],'evidence_long':[r for r in reviews if max(len(a['label_evidence']) for a in r['annotations'])>=20]}
    result={'length_quartiles':q.tolist(),'groups':{}}
    for name,rows in groups.items():
        ids={r['review_id'] for r in rows};m=extraction_metrics({i:gold[i] for i in ids},{i:pred.get(i,[]) for i in ids},{i:texts[i] for i in ids});result['groups'][name]={'reviews':len(ids),'strict':m['strict_micro'],'normalized':m['whitespace_normalized_micro'],'relaxed':m['relaxed_micro']}
    return result
def predict_dev():
    model,c=load_model();ch=sha(PRIVATE/'best.pt');reviews=read_jsonl(DERIVED/'dev.jsonl');path=PRIVATE/'dev_predictions.jsonl';done=read_journal(path,c['fingerprint'],ch);started=time.monotonic()
    for i,r in enumerate(reviews,1):
        if r['review_id'] in done:continue
        p,prop=infer(model,c,[{'review_id':r['review_id'],'review_text':r['review_text'],'annotations':[]}]);event={'review_id':r['review_id'],'predictions':p.get(r['review_id'],[]),'proposals':prop.get(r['review_id'],[]),'config_fingerprint':c['fingerprint'],'checkpoint_sha256':ch};append(path,event);done[r['review_id']]=event
        if i==1 or i%100==0 or i==len(reviews):print(json.dumps({'done':len(done),'total':len(reviews),'elapsed':time.monotonic()-started}),flush=True)
    ids=[r['review_id'] for r in reviews]
    if set(done)!=set(ids):raise RuntimeError('journal alignment')
    pred={rid:done[rid]['predictions'] for rid in ids};props={rid:done[rid]['proposals'] for rid in ids};gold=gold_by_review(reviews);texts={r['review_id']:r['review_text'] for r in reviews};metrics=extraction_metrics(gold,pred,texts);metrics['proposal_exact_micro']=proposal_metrics(gold,props);metrics['refinement_conditional_exact_accuracy']=metrics['strict_micro']['tp']/metrics['proposal_exact_micro']['tp'] if metrics['proposal_exact_micro']['tp'] else 0.
    # Boundary-specific recall with maximum one-to-one matching.
    for name,cond in [('token_aligned',lambda x:x['start']==x['rough_start'] and x['end']==x['rough_end']),('token_adjusted',lambda x:not(x['start']==x['rough_start'] and x['end']==x['rough_end'])),('candidate_unsupported',lambda x:not x['refinement_supervised'])]:
        tp=fn=0
        for rid,items in gold.items():
            g=[x for x in items if cond(x)];m=maximum(g,pred.get(rid,[]),lambda a,b:(a['aspect'],a['start'],a['end'])==(b['aspect'],b['start'],b['end']));tp+=m;fn+=len(g)-m
        metrics[name+'_recall']={'recall':tp/(tp+fn) if tp+fn else 0.,'tp':tp,'fn':fn,'support':tp+fn}
    categories=defaultdict(list)
    for r in reviews:
        rid=r['review_id'];pp=pred.get(rid,[]);rp=props.get(rid,[])
        for g in gold[rid]:
            exact=any((g['aspect'],g['start'],g['end'])==(p['aspect'],p['start'],p['end']) for p in pp)
            rough=any((g['aspect'],g['rough_start'],g['rough_end'])==(p['aspect'],p['start'],p['end']) for p in rp)
            if not rough:categories['proposal_miss'].append(rid)
            elif not exact and (g['start']!=g['rough_start'] or g['end']!=g['rough_end']):categories['token_adjusted_refinement_miss'].append(rid)
            if not exact and any(g['aspect']==p['aspect'] and iou((g['start'],g['end']),(p['start'],p['end']))>0 for p in pp):categories['same_aspect_boundary_error'].append(rid)
        if any(not any((g['aspect'],g['start'],g['end'])==(p['aspect'],p['start'],p['end']) for g in gold[rid]) for p in pp):categories['false_positive_review'].append(rid)
    selected={k:sorted(set(v),key=lambda rid:hashlib.sha256(('v2-error-42:'+k+':'+rid).encode()).hexdigest())[:5] for k,v in categories.items()}
    chosen=set().union(*selected.values()) if selected else set()
    write_jsonl(PRIVATE/'dev_error_cases_private.jsonl',[{'review_id':r['review_id'],'review_text':r['review_text'],'gold':gold[r['review_id']],'predictions':pred.get(r['review_id'],[]),'proposals':props.get(r['review_id'],[])} for r in reviews if r['review_id'] in chosen])
    write_json(PUBLIC/'error_case_index.json',{'selection':'SHA256(v2-error-42:category:review_id), first five; raw text only in Git-excluded private file','category_review_counts':{k:len(set(v)) for k,v in categories.items()},'selected_review_ids':selected})
    result={'reviews':len(reviews),'predicted_spans':sum(map(len,pred.values())),'predicted_proposals':sum(map(len,props.values())),'metrics':metrics,'seconds_this_run':time.monotonic()-started,'journal':'models/aspect_extraction_v2/dev_predictions.jsonl','journal_sha256':sha(path),'checkpoint_sha256':ch,'config_fingerprint':c['fingerprint'],'test_evaluated':False};write_json(PUBLIC/'dev_metrics.json',result);write_json(PUBLIC/'error_analysis.json',subset_metrics(reviews,pred));print(json.dumps(result,ensure_ascii=False))

@torch.inference_mode()
def sentiment_predict(items,condition):
    if not items:return []
    path=SENTIMENT[condition];tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True);model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).cuda().eval()
    if set(model.config.id2label.values())!={'negative','neutral','positive'}:raise RuntimeError('sentiment labels')
    out=[]
    for begin in range(0,len(items),32):
        batch=items[begin:begin+32];e=tok([x['aspect'] for x in batch],text_pair=[x['evidence'] for x in batch],truncation=True,max_length=128,padding=True,return_tensors='pt');e={k:v.cuda() for k,v in e.items()}
        with torch.autocast('cuda',dtype=torch.bfloat16):ids=model(**e).logits.argmax(-1).cpu().tolist()
        out.extend([{**x,'sentiment':model.config.id2label[i]} for x,i in zip(batch,ids)])
    return out
def pipeline_metrics(gold,pred,texts):
    boxes={k:[0,0,0] for k in ('strict','normalized','relaxed')};classes={s:[0,0,0] for s in ('negative','neutral','positive')};extraction_tp=0
    for rid,gg in gold.items():
        pp=pred.get(rid,[]);text=texts[rid];extraction_tp+=maximum(gg,pp,lambda g,p:(g['aspect'],g['start'],g['end'])==(p['aspect'],p['start'],p['end']))
        funcs={'strict':lambda g,p:(g['aspect'],g['start'],g['end'],g['sentiment'])==(p['aspect'],p['start'],p['end'],p['sentiment']),'normalized':lambda g,p:g['aspect']==p['aspect'] and g['sentiment']==p['sentiment'] and trim_coords(text,g['start'],g['end'])==trim_coords(text,p['start'],p['end']),'relaxed':lambda g,p:g['aspect']==p['aspect'] and g['sentiment']==p['sentiment'] and iou((g['start'],g['end']),(p['start'],p['end']))>=.5}
        for k,f in funcs.items():m=maximum(gg,pp,f);boxes[k][0]+=m;boxes[k][1]+=len(pp)-m;boxes[k][2]+=len(gg)-m
        for s in classes:
            g=[x for x in gg if x['sentiment']==s];p=[x for x in pp if x['sentiment']==s];m=maximum(g,p,funcs['strict']);classes[s][0]+=m;classes[s][1]+=len(p)-m;classes[s][2]+=len(g)-m
    return {**{k+'_micro':prf(*v) for k,v in boxes.items()},'per_sentiment_strict':{k:prf(*v) for k,v in classes.items()},'error_contribution':{'gold':sum(len(x) for x in gold.values()),'extraction_exact_tp':extraction_tp,'pipeline_exact_tp':boxes['strict'][0],'gold_missed_before_sentiment':sum(len(x) for x in gold.values())-extraction_tp,'sentiment_errors_on_exact_extractions':extraction_tp-boxes['strict'][0],'pipeline_false_positives':boxes['strict'][1]}}
def load_predictions(path):return {x['review_id']:x['predictions'] for x in read_jsonl(path)}
def pipeline_dev():
    c=json.loads((PUBLIC/'experiment_config.json').read_text());ch=sha(PRIVATE/'best.pt');events=read_journal(PRIVATE/'dev_predictions.jsonl',c['fingerprint'],ch);reviews=read_jsonl(DERIVED/'dev.jsonl');gold=gold_by_review(reviews);texts={r['review_id']:r['review_text'] for r in reviews};ids=[r['review_id'] for r in reviews];report={'conditions':{},'v1_conditions':{},'test_evaluated':False}
    flat=[];owner=[]
    for rid in ids:
        for x in events[rid]['predictions']:flat.append(x);owner.append(rid)
    for condition in ('unweighted','mild'):
        path=PRIVATE/f'pipeline_predictions_{condition}.jsonl';weights=sorted(SENTIMENT[condition].glob('*.safetensors'))+sorted(SENTIMENT[condition].glob('pytorch_model*.bin'));wh={x.name:sha(x) for x in weights}
        if path.exists():
            rows=read_jsonl(path)
            if [x['review_id'] for x in rows]!=ids or not all(x['config_fingerprint']==c['fingerprint'] and x['classifier_hashes']==wh for x in rows):raise RuntimeError('pipeline reuse mismatch')
            by={x['review_id']:x['predictions'] for x in rows}
        else:
            predicted=sentiment_predict(flat,condition);by=defaultdict(list)
            for rid,x in zip(owner,predicted):by[rid].append(x)
            write_jsonl(path,[{'review_id':rid,'predictions':by.get(rid,[]),'config_fingerprint':c['fingerprint'],'classifier_hashes':wh} for rid in ids])
        report['conditions'][condition]={'checkpoint':str(SENTIMENT[condition].relative_to(ROOT)),'classifier_hashes':wh,'metrics':pipeline_metrics(gold,by,texts)}
        v1=load_predictions(ROOT/f'models/aspect_extraction/pipeline_predictions_{condition}.jsonl');report['v1_conditions'][condition]={'metrics':pipeline_metrics(gold,v1,texts),'source':f'models/aspect_extraction/pipeline_predictions_{condition}.jsonl'}
    write_json(PUBLIC/'pipeline_metrics.json',report);print(json.dumps(report,ensure_ascii=False))
def analyze(text,condition):
    model,c=load_model();p,_=infer(model,c,[{'review_id':'cli','review_text':text,'annotations':[]}]);items=p.get('cli',[])
    return {x:sentiment_predict(items,x) for x in ('unweighted','mild')} if condition=='both' else sentiment_predict(items,condition)
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True);sub.add_parser('predict-dev');sub.add_parser('pipeline-dev');a=sub.add_parser('analyze');a.add_argument('--text',required=True);a.add_argument('--sentiment',choices=['unweighted','mild','both'],default='both');x=p.parse_args()
    if x.command=='predict-dev':predict_dev()
    elif x.command=='pipeline-dev':pipeline_dev()
    else:print(json.dumps(analyze(x.text,x.sentiment),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
