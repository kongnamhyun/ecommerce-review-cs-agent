"""Train the fixed seed-42 rough-token + character-boundary v2 experiment."""
from __future__ import annotations
import argparse,gc,hashlib,json,math,os,subprocess,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from transformers import get_linear_schedule_with_warmup
from .common import *

class WindowDataset(Dataset):
    def __init__(self,reviews,tok,config,with_labels=True):
        self.records=[];w=config['window'];radius=config['architecture']['character_radius']
        for review in reviews:
            windows=tokenize_windows(tok,review['review_text'],w['max_length'],w['stride']);groups=defaultdict(lambda:{'char_targets':[]})
            if with_labels:
                for a in review['annotations']:
                    for wi,ts,te in a.get('token_candidates',[]):
                        key=(wi,A2I[a['aspect']],ts,te,a['rough_start'],a['rough_end'])
                        g=groups[key];g.update(window_index=wi,aspect_index=A2I[a['aspect']],token_start=ts,token_end=te,rough_start=a['rough_start'],rough_end=a['rough_end'])
                        if a.get('refinement_supervised'):g['char_targets'].append((a['delta_start']+radius,a['delta_end']+radius,a['annotation_id']))
            for wi,window in enumerate(windows):
                self.records.append({**window,'review_id':review['review_id'],'review_text':review['review_text'],'window_index':wi,'proposal_groups':[v for k,v in groups.items() if k[0]==wi]})
    def __len__(self):return len(self.records)
    def __getitem__(self,i):return self.records[i]

class Collator:
    def __init__(self,tok,config,with_labels=True):self.tok=tok;self.config=config;self.with_labels=with_labels
    def __call__(self,rows):
        features=[{k:r[k] for k in ('input_ids','attention_mask','token_type_ids')} for r in rows];enc=self.tok.pad(features,padding=True,pad_to_multiple_of=8,return_tensors='pt');length=enc['input_ids'].shape[1];masks=[];offsets=[]
        for r in rows:
            off=list(r['offset_mapping'])+[(0,0)]*(length-len(r['offset_mapping']));att=list(r['attention_mask'])+[0]*(length-len(r['attention_mask']));offsets.append(off);masks.append(make_span_mask(off,att,self.config['window']['max_span_tokens']))
        out={**enc,'span_mask':torch.stack(masks),'offsets':offsets,'review_ids':[r['review_id'] for r in rows],'review_texts':[r['review_text'] for r in rows],'window_indices':[r['window_index'] for r in rows]}
        if not self.with_labels:return out
        labels=torch.zeros((len(rows),len(ASPECTS),length,length),dtype=torch.bool);radius=self.config['architecture']['character_radius'];c=2*radius+1;ref=[]
        for bi,r in enumerate(rows):
            for g in r['proposal_groups']:
                labels[bi,g['aspect_index'],g['token_start'],g['token_end']]=True
                if not g['char_targets']:continue
                sp,sv,sf=candidate_boundaries(r['review_text'],g['rough_start'],radius);ep,ev,ef=candidate_boundaries(r['review_text'],g['rough_end'],radius);target=torch.zeros((c,c),dtype=torch.bool)
                for si,ei,_ in g['char_targets']:
                    if 0<=si<c and 0<=ei<c:target[si,ei]=True
                pair=torch.tensor([[sv[i] and ev[j] and sp[i]<ep[j] for j in range(c)] for i in range(c)],dtype=torch.bool)
                if not torch.any(target&pair):raise RuntimeError('Refinement target masked unexpectedly')
                ref.append({'batch_index':bi,**{k:g[k] for k in ('aspect_index','token_start','token_end')},'start_features':sf,'end_features':ef,'start_valid':sv,'end_valid':ev,'pair_valid':pair,'target':target})
        out['labels']=labels;out['refinement']=ref;return out

def refinement_tensors(ref,device):
    if not ref:return None
    return {'batch_index':torch.tensor([x['batch_index'] for x in ref],device=device),'aspect_index':torch.tensor([x['aspect_index'] for x in ref],device=device),'token_start':torch.tensor([x['token_start'] for x in ref],device=device),'token_end':torch.tensor([x['token_end'] for x in ref],device=device),'start_features':torch.tensor([x['start_features'] for x in ref],device=device),'end_features':torch.tensor([x['end_features'] for x in ref],device=device),'start_valid':torch.tensor([x['start_valid'] for x in ref],device=device),'end_valid':torch.tensor([x['end_valid'] for x in ref],device=device),'pair_valid':torch.stack([x['pair_valid'] for x in ref]).to(device),'target':torch.stack([x['target'] for x in ref]).to(device)}

def gold_by_review(reviews):return {r['review_id']:[{k:a[k] for k in ('aspect','start','end','sentiment','rough_start','rough_end','refinement_supervised')} for a in r['annotations']] for r in reviews}

def merge(rows):
    unique={}
    for x in rows:
        key=(x['review_id'],x['aspect'],x['start'],x['end'])
        if key not in unique or x['score']>unique[key]['score']:unique[key]=x
    out=defaultdict(list)
    for x in unique.values():out[x['review_id']].append({k:x[k] for k in ('aspect','evidence','start','end','score','proposal_score','refinement_score','rough_start','rough_end')})
    for rid in out:out[rid].sort(key=lambda x:(x['start'],x['end'],x['aspect']))
    return dict(out)

def decode(model,token_logits,hidden,batch,config):
    device=hidden.device;radius=config['architecture']['character_radius'];c=2*radius+1;selected=[]
    for bi in range(token_logits.shape[0]):
        idx=torch.nonzero((token_logits[bi]>=config['decoding']['proposal_threshold_logit'])&batch['span_mask'][bi,None].to(token_logits.device),as_tuple=False)
        for ai,ts,te in idx.tolist():
            off=batch['offsets'][bi];selected.append({'batch_index':bi,'aspect_index':ai,'token_start':ts,'token_end':te,'rough_start':off[ts][0],'rough_end':off[te][1],'proposal_logit':float(token_logits[bi,ai,ts,te])})
    if not selected:return [],{}
    all_rows=[];proposals=defaultdict(list)
    for begin in range(0,len(selected),512):
        chunk=selected[begin:begin+512];sf=[];ef=[];sv=[];ev=[];pair=[];spos=[];epos=[]
        for x in chunk:
            text=batch['review_texts'][x['batch_index']];sp,a,b=candidate_boundaries(text,x['rough_start'],radius);ep,d,e=candidate_boundaries(text,x['rough_end'],radius);spos.append(sp);epos.append(ep);sf.append(b);ef.append(e);sv.append(a);ev.append(d);pair.append([[a[i] and d[j] and sp[i]<ep[j] for j in range(c)] for i in range(c)])
        args=[torch.tensor([x[k] for x in chunk],device=device) for k in ('batch_index','aspect_index','token_start','token_end')]
        with torch.autocast('cuda',dtype=torch.bfloat16):ref_logits,mask=model.refine(hidden,*args,torch.tensor(sf,device=device),torch.tensor(ef,device=device),torch.tensor(sv,device=device),torch.tensor(ev,device=device))
        valid=mask&torch.tensor(pair,device=device);hits=torch.nonzero((ref_logits>=config['decoding']['refinement_threshold_logit'])&valid,as_tuple=False)
        for local,si,ei in hits.tolist():
            x=chunk[local];bi=x['batch_index'];start=spos[local][si];end=epos[local][ei];text=batch['review_texts'][bi]
            ps=float(torch.sigmoid(torch.tensor(x['proposal_logit'])).item());rs=float(torch.sigmoid(ref_logits[local,si,ei].float()).item())
            all_rows.append({'review_id':batch['review_ids'][bi],'aspect':ASPECTS[x['aspect_index']],'evidence':text[start:end],'start':start,'end':end,'score':ps*rs,'proposal_score':ps,'refinement_score':rs,'rough_start':x['rough_start'],'rough_end':x['rough_end']})
        for x in chunk:
            bi=x['batch_index'];proposals[batch['review_ids'][bi]].append({'aspect':ASPECTS[x['aspect_index']],'start':x['rough_start'],'end':x['rough_end']})
    return all_rows,dict(proposals)

def proposal_metrics(gold,pred):
    counts=[0,0,0]
    for rid,g in gold.items():
        p=pred.get(rid,[]);m=maximum(g,p,lambda x,y:x['aspect']==y['aspect'] and x['rough_start']==y['start'] and x['rough_end']==y['end']);counts[0]+=m;counts[1]+=len(p)-m;counts[2]+=len(g)-m
    return prf(*counts)

@torch.inference_mode()
def evaluate(model,loader,reviews,config):
    model.eval();loss_sum=proposal_sum=refine_sum=0.;batches=0;rows=[];proposal_rows=defaultdict(list)
    for batch in loader:
        inp={k:batch[k].cuda(non_blocking=True) for k in ('input_ids','attention_mask','token_type_ids','span_mask')}
        with torch.autocast('cuda',dtype=torch.bfloat16):token_logits,hidden=model(**inp);pl=token_multilabel_loss(batch['labels'].cuda(),token_logits,inp['span_mask']);rt=refinement_tensors(batch['refinement'],hidden.device)
        if rt:
            with torch.autocast('cuda',dtype=torch.bfloat16):rl,rm=model.refine(hidden,rt['batch_index'],rt['aspect_index'],rt['token_start'],rt['token_end'],rt['start_features'],rt['end_features'],rt['start_valid'],rt['end_valid'])
            rlss=multilabel_loss(rt['target'],rl,rm&rt['pair_valid'])
        else:rlss=torch.zeros((),device=hidden.device)
        loss=pl+rlss
        if not torch.isfinite(loss):raise RuntimeError('nonfinite Dev loss')
        decoded,props=decode(model,token_logits,hidden,batch,config);rows.extend(decoded)
        for rid,x in props.items():proposal_rows[rid].extend(x)
        loss_sum+=float(loss);proposal_sum+=float(pl);refine_sum+=float(rlss);batches+=1
    pred=merge(rows);gold=gold_by_review(reviews);texts={r['review_id']:r['review_text'] for r in reviews};metrics=extraction_metrics(gold,pred,texts);metrics['proposal_exact_micro']=proposal_metrics(gold,proposal_rows);metrics['refinement_conditional_exact_accuracy']=metrics['strict_micro']['tp']/metrics['proposal_exact_micro']['tp'] if metrics['proposal_exact_micro']['tp'] else 0.
    for name,condition in [('token_aligned',lambda x:x['start']==x['rough_start'] and x['end']==x['rough_end']),('token_adjusted',lambda x:not(x['start']==x['rough_start'] and x['end']==x['rough_end'])),('refinement_candidate_supported',lambda x:x['refinement_supervised']),('refinement_candidate_unsupported',lambda x:not x['refinement_supervised'])]:
        gg={rid:[x for x in items if condition(x)] for rid,items in gold.items()};tp=fn=0
        for rid,g in gg.items():m=maximum(g,pred.get(rid,[]),lambda x,y:(x['aspect'],x['start'],x['end'])==(y['aspect'],y['start'],y['end']));tp+=m;fn+=len(g)-m
        metrics[name+'_recall']={'recall':tp/(tp+fn) if tp+fn else 0.,'tp':tp,'fn':fn,'support':tp+fn}
    return {'total':loss_sum/batches,'proposal':proposal_sum/batches,'refinement':refine_sum/batches},metrics,pred

def optimizer_groups(model,wd):
    yes=[];no=[]
    for n,p in model.named_parameters():
        if p.requires_grad:(no if 'bias' in n or 'LayerNorm.weight' in n else yes).append(p)
    return [{'params':yes,'weight_decay':wd},{'params':no,'weight_decay':0.}]
def atomic_save(x,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(x,tmp);os.replace(tmp,path)
def state_cpu(model):return {k:v.detach().cpu() for k,v in model.state_dict().items()}
def rng_state():return {'python':__import__('random').getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def restore_rng(x):__import__('random').setstate(x['python']);np.random.set_state(x['numpy']);torch.set_rng_state(x['torch']);torch.cuda.set_rng_state_all(x['cuda'])
def gpu_snapshot():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True);visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible or ',' in visible or torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly one physical GPU UUID')
    line=[x for x in raw.splitlines() if visible in x]
    if len(line)!=1:raise RuntimeError('GPU UUID not found')
    return {'physical_gpu_uuid':visible,'selected_nvidia_smi':line[0],'all_gpus_nvidia_smi':raw,'torch_name':torch.cuda.get_device_name(0),'bf16_supported':torch.cuda.is_bf16_supported()}

def train():
    if (PUBLIC/'final_metrics.json').exists():raise FileExistsError('Completed v2 result exists')
    config=json.loads((PUBLIC/'experiment_config.json').read_text());reviews=read_jsonl(DERIVED/'train.jsonl');dev=read_jsonl(DERIVED/'dev.jsonl');tok=tokenizer();settings=config['training'];set_seed(config['seed']);gpu=gpu_snapshot()
    if not gpu['bf16_supported']:raise RuntimeError('BF16 unavailable')
    train_data=WindowDataset(reviews,tok,config,True);dev_data=WindowDataset(dev,tok,config,True);collate=Collator(tok,config,True);dev_loader=DataLoader(dev_data,batch_size=1,shuffle=False,collate_fn=collate,num_workers=0,pin_memory=True)
    model=CharBoundaryExtractor(config['architecture']['character_radius'],head_size=config['architecture']['head_size'],dropout=.1,refine_size=config['architecture']['refine_size'],rel_size=config['architecture']['relative_embedding_size']).cuda();opt=torch.optim.AdamW(optimizer_groups(model,settings['weight_decay']),lr=settings['learning_rate'])
    batches=math.ceil(len(train_data)/settings['micro_batch_size']);updates_epoch=math.ceil(batches/settings['gradient_accumulation']);total_updates=updates_epoch*settings['epochs'];sched=get_linear_schedule_with_warmup(opt,math.ceil(total_updates*settings['warmup_ratio']),total_updates)
    last=PRIVATE/'last.pt';history=[];best={'strict_f1':-1.,'normalized_f1':-1.,'loss':float('inf'),'epoch':None};global_step=0;start_epoch=1;resume_step=0;resume_loss=0.;elapsed_before=0.
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        if ck['config_fingerprint']!=config['fingerprint']:raise RuntimeError('resume fingerprint mismatch')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);history=ck['history'];best=ck['best'];global_step=ck['global_step'];start_epoch=ck['resume_epoch'];resume_step=ck['resume_step'];resume_loss=ck['loss_sum'];elapsed_before=ck.get('elapsed_seconds',0.);restore_rng(ck['rng'])
        print(json.dumps({'resumed_epoch':start_epoch,'resume_step':resume_step,'global_step':global_step}),flush=True)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic();print(json.dumps({'start':True,'gpu':gpu,'train_reviews':len(reviews),'train_windows':len(train_data),'dev_reviews':len(dev),'dev_windows':len(dev_data),'steps_per_epoch':batches}),flush=True)
    for epoch in range(start_epoch,settings['epochs']+1):
        generator=torch.Generator().manual_seed(config['seed']+epoch);loader=DataLoader(train_data,batch_size=settings['micro_batch_size'],shuffle=True,generator=generator,collate_fn=collate,num_workers=0,pin_memory=True);model.train();opt.zero_grad(set_to_none=True);loss_sum=resume_loss;proposal_sum=refine_sum=0.;epoch_started=time.monotonic()
        for step,batch in enumerate(loader,1):
            if step<=resume_step:continue
            inp={k:batch[k].cuda(non_blocking=True) for k in ('input_ids','attention_mask','token_type_ids','span_mask')};labels=batch['labels'].cuda(non_blocking=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):token_logits,hidden=model(**inp);pl=token_multilabel_loss(labels,token_logits,inp['span_mask']);rt=refinement_tensors(batch['refinement'],hidden.device)
            if rt:
                with torch.autocast('cuda',dtype=torch.bfloat16):rl,rm=model.refine(hidden,rt['batch_index'],rt['aspect_index'],rt['token_start'],rt['token_end'],rt['start_features'],rt['end_features'],rt['start_valid'],rt['end_valid'])
                rloss=multilabel_loss(rt['target'],rl,rm&rt['pair_valid'])
            else:rloss=torch.zeros((),device=hidden.device)
            loss=pl+rloss
            if not torch.isfinite(loss):raise RuntimeError('nonfinite train loss')
            group_start=((step-1)//settings['gradient_accumulation'])*settings['gradient_accumulation'];group_size=min(settings['effective_batch_size'],len(train_data)-group_start*settings['micro_batch_size']);(loss*len(batch['review_ids'])/group_size).backward();loss_sum+=float(loss.detach());proposal_sum+=float(pl.detach());refine_sum+=float(rloss.detach())
            if step%settings['gradient_accumulation']==0 or step==len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(),settings['gradient_clip']);opt.step();sched.step();opt.zero_grad(set_to_none=True);global_step+=1
                if global_step%100==0:
                    atomic_save({'model':state_cpu(model),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'resume_epoch':epoch,'resume_step':step,'loss_sum':loss_sum,'history':history,'best':best,'global_step':global_step,'rng':rng_state(),'elapsed_seconds':elapsed_before+time.monotonic()-started,'config_fingerprint':config['fingerprint']},last)
                    write_json(PUBLIC/'progress.json',{'status':'training','epoch':epoch,'step':step,'steps':len(loader),'global_step':global_step,'pid':os.getpid(),'log':'models/aspect_extraction_v2/train.log','checkpoint':'models/aspect_extraction_v2/last.pt','resume_command':f"CUDA_VISIBLE_DEVICES={gpu['physical_gpu_uuid']} .venv/bin/python -B -m src.models.aspect_extraction_v2.train train"})
            if step%500==0:print(json.dumps({'epoch':epoch,'step':step,'steps':len(loader),'loss':loss_sum/step,'proposal_loss':proposal_sum/step,'refinement_loss':refine_sum/step}),flush=True)
        losses,metrics,_=evaluate(model,dev_loader,dev,config);result={'epoch':epoch,'train_loss':loss_sum/len(loader),'dev_loss':losses,'metrics':metrics,'seconds':time.monotonic()-epoch_started};history.append(result);sf=metrics['strict_micro']['f1'];nf=metrics['whitespace_normalized_micro']['f1'];improved=sf>best['strict_f1']+1e-12 or (abs(sf-best['strict_f1'])<=1e-12 and (nf>best['normalized_f1']+1e-12 or (abs(nf-best['normalized_f1'])<=1e-12 and losses['total']<best['loss']-1e-12)))
        if improved:best={'strict_f1':sf,'normalized_f1':nf,'loss':losses['total'],'epoch':epoch};atomic_save({'model':state_cpu(model),'epoch':epoch,'config_fingerprint':config['fingerprint']},PRIVATE/'best.pt')
        write_json(PUBLIC/'epoch_history.json',{'history':history,'best':best,'config_fingerprint':config['fingerprint']});atomic_save({'model':state_cpu(model),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'resume_epoch':epoch+1,'resume_step':0,'loss_sum':0.,'history':history,'best':best,'global_step':global_step,'rng':rng_state(),'elapsed_seconds':elapsed_before+time.monotonic()-started,'config_fingerprint':config['fingerprint']},last);resume_step=0;resume_loss=0.;print(json.dumps({'epoch_complete':epoch,'strict_f1':sf,'normalized_f1':nf,'relaxed_f1':metrics['relaxed_micro']['f1'],'proposal_recall':metrics['proposal_exact_micro']['recall'],'best':best}),flush=True)
    seconds=elapsed_before+time.monotonic()-started;peak_a=torch.cuda.max_memory_allocated();peak_r=torch.cuda.max_memory_reserved();del model,opt,sched;gc.collect();torch.cuda.empty_cache();ck=torch.load(PRIVATE/'best.pt',map_location='cpu',weights_only=False);model=CharBoundaryExtractor(config['architecture']['character_radius'],head_size=config['architecture']['head_size'],dropout=.1,refine_size=config['architecture']['refine_size'],rel_size=config['architecture']['relative_embedding_size']).cuda();model.load_state_dict(ck['model']);losses,metrics,_=evaluate(model,dev_loader,dev,config);selected=next(x for x in history if x['epoch']==best['epoch'])
    if metrics!=selected['metrics'] or losses!=selected['dev_loss']:raise RuntimeError('best reload mismatch')
    final={'best_epoch':best['epoch'],'metrics':metrics,'dev_loss':losses,'history':history,'training_seconds':seconds,'peak_allocated_bytes':peak_a,'peak_reserved_bytes':peak_r,'gpu_start':gpu,'train_reviews':len(reviews),'train_windows':len(train_data),'dev_reviews':len(dev),'dev_windows':len(dev_data),'checkpoint':'models/aspect_extraction_v2/best.pt','checkpoint_sha256':sha(PRIVATE/'best.pt'),'reload_identical':True,'config_fingerprint':config['fingerprint'],'test_evaluated':False};write_json(PUBLIC/'final_metrics.json',final);print(json.dumps({'complete':True,'best_epoch':best['epoch'],'metrics':metrics,'seconds':seconds,'peak_gib':peak_a/1024**3}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train']);a=p.parse_args();train()
if __name__=='__main__':main()
