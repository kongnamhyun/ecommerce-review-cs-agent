"""Replay v1/v2 extraction and pipeline metrics and verify v2 artifacts."""
from __future__ import annotations
import hashlib,json,subprocess
from pathlib import Path
import torch
from .common import *
from .predict import read_journal,load_predictions,pipeline_metrics
from .train import gold_by_review

def file_record(path):
    p=ROOT/path
    if not p.exists():return None
    s=p.stat();return [s.st_size,s.st_mtime_ns,sha(p)]
def boundary_recalls(gold,pred):
    result={}
    for name,cond in [('token_aligned',lambda x:x['start']==x['rough_start'] and x['end']==x['rough_end']),('token_adjusted',lambda x:not(x['start']==x['rough_start'] and x['end']==x['rough_end'])),('candidate_unsupported',lambda x:not x['refinement_supervised'])]:
        tp=fn=0
        for rid,items in gold.items():
            g=[x for x in items if cond(x)];m=maximum(g,pred.get(rid,[]),lambda a,b:(a['aspect'],a['start'],a['end'])==(b['aspect'],b['start'],b['end']));tp+=m;fn+=len(g)-m
        result[name]={'recall':tp/(tp+fn) if tp+fn else 0.,'tp':tp,'fn':fn,'support':tp+fn}
    return result
def main():
    c=json.loads((PUBLIC/'experiment_config.json').read_text());unsigned={k:v for k,v in c.items() if k!='fingerprint'}
    if hashlib.sha256(canonical(unsigned).encode()).hexdigest()!=c['fingerprint']:raise AssertionError('config fingerprint')
    for s in ('train','dev'):
        if sha(DERIVED/f'{s}.jsonl')!=c['hashes'][f'derived_{s}']:raise AssertionError('data hash')
    final=json.loads((PUBLIC/'final_metrics.json').read_text());dev_saved=json.loads((PUBLIC/'dev_metrics.json').read_text());pipe_saved=json.loads((PUBLIC/'pipeline_metrics.json').read_text());reviews=read_jsonl(DERIVED/'dev.jsonl');gold=gold_by_review(reviews);texts={r['review_id']:r['review_text'] for r in reviews};ids=set(gold);ch=sha(PRIVATE/'best.pt')
    if ch!=final['checkpoint_sha256']:raise AssertionError('checkpoint hash')
    ck=torch.load(PRIVATE/'best.pt',map_location='cpu',weights_only=False)
    if ck['config_fingerprint']!=c['fingerprint'] or ck['epoch']!=final['best_epoch']:raise AssertionError('checkpoint metadata')
    events=read_journal(PRIVATE/'dev_predictions.jsonl',c['fingerprint'],ch)
    if set(events)!=ids or len(events)!=len(ids):raise AssertionError('journal rows')
    pred={rid:x['predictions'] for rid,x in events.items()};dups=coord=0
    for rid,rows in pred.items():
        keys=[(x['aspect'],x['start'],x['end']) for x in rows];dups+=len(keys)-len(set(keys))
        coord+=sum(not(0<=x['start']<x['end']<=len(texts[rid])) or texts[rid][x['start']:x['end']]!=x['evidence'] for x in rows)
    if dups or coord:raise AssertionError('prediction integrity')
    v2=extraction_metrics(gold,pred,texts)
    for k in ('strict_micro','whitespace_normalized_micro','relaxed_micro','span_only_micro','presence_micro'):
        if v2[k]!=dev_saved['metrics'][k]:raise AssertionError('v2 metric replay '+k)
    v1pred=load_predictions(ROOT/'models/aspect_extraction/dev_predictions.jsonl');v1=extraction_metrics(gold,v1pred,texts);v1.update({x+'_recall':y for x,y in boundary_recalls(gold,v1pred).items()});v2.update({x+'_recall':y for x,y in boundary_recalls(gold,pred).items()})
    pipeline_replay={'v2':{},'v1':{}}
    for condition in ('unweighted','mild'):
        for version,path in [('v2',PRIVATE/f'pipeline_predictions_{condition}.jsonl'),('v1',ROOT/f'models/aspect_extraction/pipeline_predictions_{condition}.jsonl')]:
            rows=read_jsonl(path)
            if len(rows)!=len(reviews) or len({x['review_id'] for x in rows})!=len(reviews):raise AssertionError('pipeline rows')
            measured=pipeline_metrics(gold,{x['review_id']:x['predictions'] for x in rows},texts);pipeline_replay[version][condition]=measured
            stored=pipe_saved['conditions' if version=='v2' else 'v1_conditions'][condition]['metrics']
            if measured!=stored:raise AssertionError('pipeline replay')
    # Reuse the original preservation baseline; compare unfinished v1 task sources to the already disclosed post-completion hashes.
    original=json.loads((ROOT/'models/aspect_extraction/preservation_before.json').read_text());v1verify=json.loads((ROOT/'reports/aspect_extraction/verification.json').read_text());authorized=v1verify['authorized_unfinished_task_source_changes'];changed=[]
    for path,before in original.items():
        expected=authorized[path]['after'] if path in authorized else before
        if file_record(path)!=expected:changed.append(path)
    if changed:raise AssertionError('protected existing files changed '+repr(changed[:5]))
    public='\n'.join(p.read_text(encoding='utf-8') for p in PUBLIC.glob('*.md'));leaks=sum(bool(x) and x in public for x in texts.values())
    if leaks:raise AssertionError('raw Dev leak')
    diff=subprocess.run(['git','diff','--check'],cwd=ROOT,capture_output=True,text=True)
    if diff.returncode:raise AssertionError(diff.stdout+diff.stderr)
    comparison={'v1':{'training_reviews':8323,'training_annotations':27150,'masked_refinement_annotations':None,'extraction':v1,'pipeline':pipeline_replay['v1'],'training_seconds':json.loads((ROOT/'reports/aspect_extraction/final_metrics.json').read_text())['training_seconds_this_run'],'prediction_seconds':json.loads((ROOT/'reports/aspect_extraction/dev_extraction_metrics.json').read_text())['seconds_this_run'],'peak_allocated_bytes':json.loads((ROOT/'reports/aspect_extraction/final_metrics.json').read_text())['peak_allocated_bytes']},'v2':{'training_reviews':final['train_reviews'],'training_annotations':json.loads((PUBLIC/'data_audit.json').read_text())['splits']['train']['coordinate_resolved_annotations'],'masked_refinement_annotations':json.loads((PUBLIC/'data_audit.json').read_text())['splits']['train']['masked_refinement_annotations'],'extraction':v2,'pipeline':pipeline_replay['v2'],'training_seconds':final['training_seconds'],'prediction_seconds':dev_saved['seconds_this_run'],'peak_allocated_bytes':final['peak_allocated_bytes']}}
    write_json(PUBLIC/'comparison_metrics.json',comparison)
    verification={'status':'complete_verified','config_fingerprint':c['fingerprint'],'best_checkpoint_sha256':ch,'best_checkpoint_epoch':ck['epoch'],'best_checkpoint_reload_identical':final['reload_identical'],'dev_reviews':len(reviews),'journal_rows':len(events),'duplicate_review_ids':0,'duplicate_prediction_tuples':dups,'coordinate_roundtrip_failures':coord,'metrics_recalculated':True,'pipeline_metrics_recalculated':True,'protected_original_manifest_entries':len(original),'protected_existing_changes':changed,'public_raw_review_leaks':leaks,'git_diff_check':True,'test_accessed_or_evaluated':False}
    write_json(PUBLIC/'verification.json',verification);print(json.dumps(verification,ensure_ascii=False))
if __name__=='__main__':main()
