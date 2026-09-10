"""Single-GPU fixed three-epoch experiments, Train fitting and Dev selection only."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
ROOT=Path(__file__).resolve().parents[3]
os.environ.setdefault('HF_HOME',str(ROOT/'models/transformer/hf_cache'))
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='encoder-mpl-'))
import numpy as np
import pandas as pd
import torch
import joblib
from torch.utils.data import DataLoader,Dataset
from transformers import AutoTokenizer,AutoModelForSequenceClassification,DataCollatorWithPadding,get_linear_schedule_with_warmup,set_seed
from huggingface_hub import HfApi
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'reports/transformer'
FIG=ROOT/'reports/figures/transformer'
IDS={'klue_bert':'klue/bert-base','koelectra':'monologg/koelectra-base-v3-discriminator'}
LABELS=['negative','neutral','positive']
L2I={s:i for i,s in enumerate(LABELS)}
I2L={i:s for s,i in L2I.items()}

def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def hashes():
    paths=list((ROOT/'data').rglob('*.csv'))
    for folder in ['models/baseline','models/baseline_v2','reports/baseline','reports/baseline_v2']:
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def data(task):
    keep={};audit={}
    for kind,target in [('overall','sentiment'),('aspect','aspect_sentiment')]:
        ids={}
        for s in ['train','dev','test']:
            d=pd.read_csv(ROOT/f'data/model/{kind}_sentiment_{s}.csv',dtype={'review_id':'string'})
            req={'review_id',target,'split','model_split'}|({'review_text'} if kind=='overall' else {'aspect','aspect_text'})
            if not req.issubset(d) or d.review_id.isna().any() or d[target].isna().any(): raise ValueError('Schema/null failure')
            if set(d[target])!=set(LABELS): raise ValueError('Classes differ')
            if set(d.model_split)!={s} or set(d['split'])!=({'validation'} if s=='test' else {'train'}): raise ValueError('Split metadata')
            if kind=='overall' and not d.review_id.is_unique: raise ValueError('Duplicate IDs')
            ids[s]=set(d.review_id);audit[kind+'_'+s]={'rows':len(d),'columns':list(d),'target_missing':0}
            if kind==task and s!='test': keep[s]=d
        for a,b in [('train','dev'),('train','test'),('dev','test')]:
            audit[kind+':'+a+'/'+b]=len(ids[a]&ids[b])
            if ids[a]&ids[b]: raise ValueError('ID leakage')
    return keep['train'],keep['dev'],audit

def gpu():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible or ',' in visible or not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise RuntimeError('Expose exactly one working CUDA GPU')
    torch.set_num_threads(4)
    return {'physical_gpu':visible,'nvidia_smi':raw,'name':torch.cuda.get_device_name(0),'total_bytes':torch.cuda.get_device_properties(0).total_memory,
            'torch':torch.__version__,'cuda':torch.version.cuda,'cuda_available':True,'bf16':torch.cuda.is_bf16_supported()}

def encode(tok,d,task,**kw):
    return tok(d.review_text.tolist(),**kw) if task=='overall' else tok(d.aspect.tolist(),text_pair=d.aspect_text.tolist(),**kw)

def prepare():
    g=gpu();result={'python':sys.executable,'gpu':g,'models':{},'max_length':{}}
    if shutil.disk_usage(ROOT).free<8*1024**3: raise RuntimeError('Disk free <8GiB')
    for alias,mid in IDS.items():
        rev=HfApi().model_info(mid).sha
        tok=AutoTokenizer.from_pretrained(mid,revision=rev,trust_remote_code=False)
        set_seed(42)
        model=AutoModelForSequenceClassification.from_pretrained(mid,revision=rev,num_labels=3,id2label=I2L,label2id=L2I,trust_remote_code=False)
        spec={'id':mid,'revision':rev,'model_class':type(model).__name__,'lengths':{}}
        del model;gc.collect()
        for task in ['overall','aspect']:
            tr,_,_=data(task);lengths=np.array([len(x) for x in encode(tok,tr,task,truncation=False,padding=False)['input_ids']])
            spec['lengths'][task]={'p95':float(np.percentile(lengths,95)),'p99':float(np.percentile(lengths,99)),
                'max':int(lengths.max()),'over128':float(np.mean(lengths>128)),'over256':float(np.mean(lengths>256))}
        result['models'][alias]=spec
        print('PREPARED',alias,spec,flush=True)
    for task in ['overall','aspect']: result['max_length'][task]=128 if max(x['lengths'][task]['p99'] for x in result['models'].values())<=128 else 256
    save(OUT/'preparation.json',result)
    (OUT/'environment_report.md').write_text('# Transformer 환경\n\n```json\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n```\n\n'+
        '기존 Python 3.13 .venv, torch CUDA 11.8 wheel 사용. 시스템 CUDA/driver 변경 없음. native PyTorch loop이므로 accelerate/datasets 설치 불필요. Train p99로 두 tokenizer 공통 max_length를 정하고 dynamic padding 사용.\n\n'+
        '[PyTorch 공식 설치 안내](https://docs.pytorch.org/get-started/previous-versions/) · [KLUE-BERT](https://huggingface.co/klue/bert-base) · [KoELECTRA](https://huggingface.co/monologg/koelectra-base-v3-discriminator)\n',encoding='utf-8')

class Encoded(Dataset):
    def __init__(self,enc,y): self.enc,self.y=enc,y
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return {**{k:v[i] for k,v in self.enc.items()},'labels':int(self.y[i])}

def metrics(y,p):
    cr=classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0)
    return {'accuracy':float(np.mean(np.asarray(y)==p)),'macro_f1':cr['macro avg']['f1-score'],'weighted_f1':cr['weighted avg']['f1-score'],
            'classes':{s:cr[s] for s in LABELS},'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}

@torch.inference_mode()
def evaluate(model,loader,dtype):
    model.eval();loss=0.;total=0;pred=[]
    for b in loader:
        b={k:v.cuda(non_blocking=True) for k,v in b.items()}
        with torch.autocast('cuda',dtype=dtype): o=model(**b)
        n=len(b['labels']);loss+=float(o.loss)*n;total+=n;pred.extend(o.logits.argmax(-1).cpu().tolist())
    return loss/total,np.array([I2L[i] for i in pred])

def train(task,alias,bs):
    if (OUT/f'{alias}_{task}_metrics.json').exists():
        raise FileExistsError('Completed experiment exists; preserve it before an explicit rerun')
    g=gpu();before=hashes();torch.cuda.set_per_process_memory_fraction(0.5,0)
    manifest=json.loads((OUT/'preparation.json').read_text());spec=manifest['models'][alias];length=manifest['max_length'][task]
    local=ROOT/f'models/transformer/{alias}/{task}/batch_{bs}';local.mkdir(parents=True,exist_ok=True)
    tr,dv,audit=data(task);target='sentiment' if task=='overall' else 'aspect_sentiment'
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);set_seed(42);torch.backends.cudnn.benchmark=False
    tok=AutoTokenizer.from_pretrained(spec['id'],revision=spec['revision'],local_files_only=True)
    collate=DataCollatorWithPadding(tok,pad_to_multiple_of=8)
    def loader(d,shuffle):
        enc=encode(tok,d,task,truncation=True,max_length=length,padding=False)
        return DataLoader(Encoded(enc,d[target].map(L2I).to_numpy()),batch_size=bs,shuffle=shuffle,
            generator=torch.Generator().manual_seed(42),collate_fn=collate,num_workers=0,pin_memory=True)
    tl,dl=loader(tr,True),loader(dv,False)
    model=AutoModelForSequenceClassification.from_pretrained(spec['id'],revision=spec['revision'],num_labels=3,id2label=I2L,label2id=L2I,local_files_only=True).cuda()
    groups=[{'params':[p for n,p in model.named_parameters() if not ('bias' in n or 'LayerNorm.weight' in n)],'weight_decay':0.01},
            {'params':[p for n,p in model.named_parameters() if 'bias' in n or 'LayerNorm.weight' in n],'weight_decay':0.0}]
    opt=torch.optim.AdamW(groups,lr=2e-5);sched=get_linear_schedule_with_warmup(opt,math.ceil(len(tl)*3*.1),len(tl)*3)
    dtype=torch.bfloat16 if g['bf16'] else torch.float16;scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    torch.cuda.reset_peak_memory_stats();start=time.monotonic();history=[];best=-1.;monitor=[]
    print('START',alias,task,'gpu',g,'max_length',length,'batch',bs,flush=True)
    for epoch in range(1,4):
        model.train();loss_sum=0.;total=0;et=time.monotonic()
        for step,b in enumerate(tl,1):
            b={k:v.cuda(non_blocking=True) for k,v in b.items()};opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=dtype): o=model(**b)
            loss=o.loss
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt);scaler.update();sched.step()
            n=len(b['labels']);loss_sum+=float(loss.detach())*n;total+=n
            if step%200==0: print(alias,task,'epoch',epoch,'step',step,'/',len(tl),'loss',round(loss_sum/total,4),flush=True)
        dl_loss,p=evaluate(model,dl,dtype);m=metrics(dv[target],p)
        history.append({'epoch':epoch,'train_loss':loss_sum/total,'dev_loss':dl_loss,'metrics':m,'seconds':time.monotonic()-et})
        monitor.append({'epoch':epoch,'gpu':gpu()})
        if m['macro_f1']>best:
            best=m['macro_f1'];best_epoch=epoch;best_pred=p.copy();best_metrics=m
            model.save_pretrained(local/'best',safe_serialization=True);tok.save_pretrained(local/'best')
        save(OUT/f'{alias}_{task}_progress.json',history)
        print('EPOCH',alias,task,epoch,'train_loss',loss_sum/total,'dev_loss',dl_loss,'macro_f1',m['macro_f1'],flush=True)
        if shutil.disk_usage(ROOT).free<2*1024**3: raise RuntimeError('Disk <2GiB')
    torch.cuda.synchronize();seconds=time.monotonic()-start;peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
    del model,opt,sched,o,loss,b;gc.collect();torch.cuda.empty_cache()
    model=AutoModelForSequenceClassification.from_pretrained(local/'best',local_files_only=True).cuda()
    _,p=evaluate(model,dl,dtype)
    if not np.array_equal(p,best_pred): raise RuntimeError('Checkpoint reload mismatch')
    old=json.loads((ROOT/f'reports/baseline_v2/{task}_v2_metrics.json').read_text())
    with threadpool_limits(limits=2):
        baseline=joblib.load(ROOT/old['saved_model']);bp=baseline.predict(dv.review_text if task=='overall' else dv.aspect+' [SEP] '+dv.aspect_text)
    bm=metrics(dv[target],bp)
    if abs(bm['macro_f1']-old['candidates'][old['best']]['metrics']['macro_f1'])>1e-10: raise RuntimeError('Baseline replay mismatch')
    yy=dv[target].to_numpy();errors=[]
    for name,idx in [('fixed',np.flatnonzero((bp!=yy)&(p==yy))),('regressed',np.flatnonzero((bp==yy)&(p!=yy)))]:
        for i in idx[:5]: errors.append({'row':int(i),'review_id':str(dv.iloc[i].review_id),'direction':name,'gold':str(yy[i]),'tfidf':str(bp[i]),'encoder':str(p[i]),
            'aspect':dv.iloc[i].get('aspect',''),'text':dv.iloc[i].review_text if task=='overall' else dv.iloc[i].aspect_text})
    save(local/'dev_error_samples.json',errors);np.save(local/'dev_predictions.npy',p)
    am=[]
    if task=='aspect':
        for a,idx in dv.groupby('aspect').indices.items(): am.append({'aspect':a,'support':len(idx),'metrics':metrics(yy[idx],p[idx])})
    if hashes()!=before: raise RuntimeError('Protected files changed')
    r={'model':alias,'model_id':spec['id'],'revision':spec['revision'],'task':task,'gpu_start':g,'gpu_monitor':monitor,
       'max_length':length,'batch_size':bs,'epochs':3,'seed':42,'mixed_precision':'bf16' if g['bf16'] else 'fp16',
       'learning_rate':2e-5,'weight_decay':0.01,'warmup_ratio':0.1,'loss':'unweighted CrossEntropyLoss','best_epoch':best_epoch,
       'metrics':best_metrics,'history':history,'seconds':seconds,'peak_allocated_bytes':peak,'peak_reserved_bytes':reserved,
       'checkpoint':str((local/'best').relative_to(ROOT)),'tfidf_metrics':bm,'gain_macro_f1':best-bm['macro_f1'],'aspect_metrics':am,
       'audit':audit,'preserved_hashes':before,'reload_identical':True,'test_evaluated':False,
       'errors_public':[{k:v for k,v in x.items() if k!='text'} for x in errors],
       'fixed':int(np.sum((bp!=yy)&(p==yy))),'regressed':int(np.sum((bp==yy)&(p!=yy)))}
    save(OUT/f'{alias}_{task}_metrics.json',r);FIG.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(6,5));ConfusionMatrixDisplay(np.array(best_metrics['confusion_matrix']),display_labels=LABELS).plot(ax=ax,colorbar=False)
    ax.set_title(f'{alias} {task}: Dev epoch {best_epoch}');fig.tight_layout();fig.savefig(FIG/f'{alias}_{task}_confusion_matrix.png',dpi=150);plt.close(fig)
    reports();print('DONE',alias,task,'best',best_epoch,'Macro F1',best,'seconds',seconds,'peak GiB',peak/1024**3,flush=True)

def table(rows,cols):
    def fmt(x): return f'{x:.6f}' if isinstance(x,float) else str(x).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']+['| '+' | '.join(fmt(r[c]) for c in cols)+' |' for r in rows])

def reports():
    summary=[]
    for task in ['overall','aspect']:
        rr=[json.loads(p.read_text()) for a in IDS if (p:=OUT/f'{a}_{task}_metrics.json').exists()]
        if not rr: continue
        def row(name,m,ep,sec,mem): return {'model':name,**{k:m[k] for k in ['accuracy','macro_f1','weighted_f1']},**{s+'_f1':m['classes'][s]['f1-score'] for s in LABELS},'best_epoch':ep,'seconds':sec,'peak_GiB':mem}
        rows=[row('TF-IDF v2',rr[0]['tfidf_metrics'],'N/A','not measured','N/A')]+[row(r['model'],r['metrics'],r['best_epoch'],r['seconds'],r['peak_allocated_bytes']/1024**3) for r in rr]
        comp=table(rows,list(rows[0]));parts=[f'# {task} Transformer Dev 비교',comp]
        for r in rr:
            parts += ['## '+r['model'],table([{'epoch':x['epoch'],'train_loss':x['train_loss'],'dev_loss':x['dev_loss'],**{k:x['metrics'][k] for k in ['accuracy','macro_f1','weighted_f1']}} for x in r['history']],['epoch','train_loss','dev_loss','accuracy','macro_f1','weighted_f1'])]
            for x in r['history']: parts.append(f"### Epoch {x['epoch']} Dev\n\n"+table([{'label':s,**x['metrics']['classes'][s]} for s in LABELS],['label','precision','recall','f1-score','support']))
            declines=[x['epoch'] for prev,x in zip(r['history'],r['history'][1:]) if x['metrics']['macro_f1']<prev['metrics']['macro_f1']]
            parts.append(f"Dev Macro F1 하락 epoch: {declines}. 과적합 가능성 또는 학습 변동으로 해석하며 단일 seed로 확정하지 않는다. 최적 epoch={r['best_epoch']}. TF-IDF 대비 개선 {r['gain_macro_f1']:+.6f} ({r['gain_macro_f1']*100:+.4f}%p).")
            parts.append(f"GPU 시작 상태: {r['gpu_start']}. max_length={r['max_length']}, batch={r['batch_size']}, precision={r['mixed_precision']}. 학습 시간은 3 epoch 학습·Dev·저장을 포함하며 다운로드·tokenization은 제외한다. Peak allocated는 다른 프로세스 사용량을 제외한다. Checkpoint: `{r['checkpoint']}`.")
            if task=='aspect': parts.append(table([{'aspect':a['aspect'],'support':a['support'],'accuracy':a['metrics']['accuracy'],'macro_f1':a['metrics']['macro_f1']} for a in r['aspect_metrics']],['aspect','support','accuracy','macro_f1']))
            parts.append(f"TF-IDF 오류 수정 {r['fixed']}행, TF-IDF 정답 악화 {r['regressed']}행. 원문은 Git 제외 checkpoint 인접 JSON에만 저장.\n\n"+table(r['errors_public'],['row','review_id','aspect','direction','gold','tfidf','encoder']))
        winner=max(rows,key=lambda x:x['macro_f1'])['model']
        parts.append(f'## 선택 및 한계\n\nDev Macro F1 추천: {winner}. seed=42를 Python/NumPy/PyTorch/Transformers에 고정했으나 GPU bit-level 결정성은 보장하지 않는다. 기본 CrossEntropyLoss, lr=2e-5, weight_decay=0.01(bias/LayerNorm 제외), warmup=10%, grad clip=1.0, 3 epochs로 고정. Test prediction/loss/metric은 없다. Aspect는 gold aspect+aspect_text pair만 사용하며 detection/전체 리뷰 문맥은 없다. TF-IDF Aspect v2의 최소 정규화와 encoder tokenizer 자체 정규화 차이는 비교 한계이다. Macro F1은 세 클래스 고정, zero_division=0이며 희소 Aspect는 support와 함께 해석한다.')
        (OUT/f'{task}_transformer_report.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
        summary.append(f'## {task}\n\n'+comp+f'\n\nDev 추천: {winner}. [상세 결과]({task}_transformer_report.md)')
        fig,ax=plt.subplots(figsize=(7,4))
        bars=ax.bar([r['model'] for r in rows],[r['macro_f1'] for r in rows])
        ax.bar_label(bars,fmt='%.6f',padding=3)
        ax.set(title=f'{task}: Dev Macro F1',ylim=(0,1),ylabel='Macro F1')
        fig.tight_layout();fig.savefig(FIG/f'{task}_model_comparison.png',dpi=150);plt.close(fig)
    (OUT/'transformer_vs_tfidf.md').write_text('# Transformer vs TF-IDF (Dev only)\n\n'+'\n\n'.join(summary)+'\n\nTest는 구조·ID 확인만 수행. 가중치/원문 표본은 Git 제외. GPU 한 장, 기본 CrossEntropyLoss, seed 42. 단일 seed이며 통계적 유의성 검증은 수행하지 않았다.\n',encoding='utf-8')

def cli(task):
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--model',choices=list(IDS));args=p.parse_args()
    if args.prepare: prepare();return
    if not args.model: p.error('--model required')
    failures=[]
    for bs in [32,16,8]:
        try:
            train(task,args.model,bs);save(OUT/f'{args.model}_{task}_oom.json',failures);return
        except torch.OutOfMemoryError as e:
            failures.append({'batch':bs,'error':str(e)});save(OUT/f'{args.model}_{task}_oom.json',failures)
            gc.collect();torch.cuda.empty_cache();print('OOM retry smaller batch',bs,flush=True)
    raise RuntimeError('OOM at all allowed batch sizes')
