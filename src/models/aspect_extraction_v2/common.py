"""Shared utilities for KoELECTRA rough-token + character-boundary extraction v2."""
from __future__ import annotations
import hashlib, json, math, os, random, unicodedata
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

ROOT=Path(__file__).resolve().parents[3]
PUBLIC=ROOT/"reports/aspect_extraction_v2"
PRIVATE=ROOT/"models/aspect_extraction_v2"
DERIVED=ROOT/"data/derived/aspect_extraction_v2"
REVISION="68b30cd259f34a4b5aa8786392612ba2a2617fcc"
BASE=ROOT/f"models/transformer/hf_cache/hub/models--monologg--koelectra-base-v3-discriminator/snapshots/{REVISION}"
MODEL_ID="monologg/koelectra-base-v3-discriminator"
ASPECTS=["가격","기능","길이","냄새","두께","디자인","마감","무게","사이즈","색상","소재","신축성","제품구성","착용감","촉감","품질","핏","활용성"]
A2I={x:i for i,x in enumerate(ASPECTS)}

def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()
def write_json(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");os.replace(tmp,path)
def write_jsonl(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        for x in rows:f.write(canonical(x)+"\n")
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:return [json.loads(x) for x in f if x.strip()]
def tokenizer():
    t=AutoTokenizer.from_pretrained(BASE,local_files_only=True,use_fast=True)
    if not t.is_fast:raise RuntimeError("Fast tokenizer required")
    return t
def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False

def positions(text,phrase):
    if not phrase:return []
    out=[];i=0
    while True:
        i=text.find(phrase,i)
        if i<0:return out
        out.append((i,i+len(phrase)));i+=1
def normalize_map(text):
    chars=[];mapping=[];i=0
    while i<len(text):
        if text[i].isspace():
            j=i+1
            while j<len(text) and text[j].isspace():j+=1
            if chars and j<len(text):chars.append(" ");mapping.append((i,j))
            i=j
        else:chars.append(text[i]);mapping.append((i,i+1));i+=1
    return "".join(chars),mapping
def locate(text,phrase):
    exact=positions(text,phrase)
    if len(exact)==1:return {"status":"exact_unique","start":exact[0][0],"end":exact[0][1],"candidate_count":1}
    if len(exact)>1:return {"status":"multiple","start":None,"end":None,"candidate_count":len(exact)}
    nt,mapping=normalize_map(text);np_,_=normalize_map(phrase);hits=[]
    for a,b in positions(nt,np_):
        if a<len(mapping) and b>a and b<=len(mapping):
            x=(mapping[a][0],mapping[b-1][1])
            if normalize_map(text[x[0]:x[1]])[0]==np_:hits.append(x)
    hits=sorted(set(hits))
    if len(hits)==1:return {"status":"normalized_unique","start":hits[0][0],"end":hits[0][1],"candidate_count":1}
    return {"status":"multiple" if hits else "unmatched","start":None,"end":None,"candidate_count":len(hits)}

def tokenize_windows(tok,text,max_length,stride):
    e=tok(text,truncation=True,max_length=max_length,stride=stride,return_overflowing_tokens=True,return_offsets_mapping=True,padding=False)
    out=[]
    for i,ids in enumerate(e["input_ids"]):
        out.append({"input_ids":ids,"attention_mask":e["attention_mask"][i],"token_type_ids":e.get("token_type_ids",[[0]*len(x) for x in e["input_ids"]])[i],"offset_mapping":[tuple(x) for x in e["offset_mapping"][i]]})
    return out
def rough_span(text,start,end,offsets):
    core_start=start
    while core_start<end and text[core_start].isspace():core_start+=1
    core_end=end
    while core_end>core_start and text[core_end-1].isspace():core_end-=1
    if core_start>=core_end:return None
    valid=[(i,a,b) for i,(a,b) in enumerate(offsets) if b>a and b>core_start and a<core_end]
    if not valid:return None
    first,last=valid[0],valid[-1]
    return {"token_start":first[0],"token_end":last[0],"rough_start":first[1],"rough_end":last[2],"core_start":core_start,"core_end":core_end,"delta_start":start-first[1],"delta_end":end-last[2],"token_length":last[0]-first[0]+1}
def rough_candidates(windows,rough_start,rough_end,max_span):
    out=[]
    for wi,w in enumerate(windows):
        ss=[i for i,(a,b) in enumerate(w["offset_mapping"]) if b>a and a==rough_start]
        ee=[i for i,(a,b) in enumerate(w["offset_mapping"]) if b>a and b==rough_end]
        for s in ss:
            for e in ee:
                if s<=e and e-s+1<=max_span:out.append((wi,s,e))
    return out

def boundary_features(text,positions):
    def punct(c):return bool(c) and unicodedata.category(c)[0] in "PS"
    rows=[]
    for p in positions:
        prev=text[p-1] if p>0 else "";cur=text[p] if p<len(text) else ""
        rows.append([float(bool(prev) and prev.isspace()),float(bool(cur) and cur.isspace()),float(punct(prev)),float(punct(cur)),float(p==0),float(p==len(text))])
    return rows
def candidate_boundaries(text,base,radius):
    pos=[base+d for d in range(-radius,radius+1)];valid=[0<=x<=len(text) for x in pos]
    clipped=[min(max(x,0),len(text)) for x in pos]
    return pos,valid,boundary_features(text,clipped)
def make_span_mask(offsets,attention,max_span):
    n=len(offsets);valid=torch.tensor([bool(attention[i]) and b>a for i,(a,b) in enumerate(offsets)],dtype=torch.bool);idx=torch.arange(n)
    return valid[:,None]&valid[None,:]&(idx[:,None]<=idx[None,:])&((idx[None,:]-idx[:,None]+1)<=max_span)

class CharBoundaryExtractor(nn.Module):
    def __init__(self,radius,num_aspects=18,head_size=64,dropout=.1,refine_size=48,rel_size=16):
        super().__init__();self.encoder=AutoModel.from_pretrained(BASE,local_files_only=True);h=self.encoder.config.hidden_size
        self.dropout=nn.Dropout(dropout);self.projection=nn.Linear(h,num_aspects*head_size*2);self.num_aspects=num_aspects;self.head_size=head_size;self.radius=radius
        self.aspect_embedding=nn.Embedding(num_aspects,64);self.relative_embedding=nn.Embedding(2*radius+1,rel_size)
        d=2*h+64+rel_size+6
        self.start_refiner=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Dropout(dropout),nn.Linear(128,refine_size))
        self.end_refiner=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Dropout(dropout),nn.Linear(128,refine_size))
    @staticmethod
    def rope(x):
        l=x.shape[1];d=x.shape[-1];p=torch.arange(l,device=x.device,dtype=x.dtype);f=torch.pow(10000.,-torch.arange(0,d,2,device=x.device,dtype=x.dtype)/d);a=torch.einsum("l,d->ld",p,f)
        sin=torch.repeat_interleave(a.sin(),2,-1)[None,:,None,:];cos=torch.repeat_interleave(a.cos(),2,-1)[None,:,None,:];rot=torch.stack((-x[...,1::2],x[...,::2]),-1).reshape_as(x)
        return x*cos+rot*sin
    def forward(self,input_ids,attention_mask,token_type_ids=None,span_mask=None):
        hidden=self.dropout(self.encoder(input_ids=input_ids,attention_mask=attention_mask,token_type_ids=token_type_ids).last_hidden_state);b,l,_=hidden.shape
        x=self.projection(hidden).view(b,l,self.num_aspects,2,self.head_size);q=self.rope(x[...,0,:]);k=self.rope(x[...,1,:]);logits=torch.einsum("blah,bmah->balm",q,k)/math.sqrt(self.head_size)
        if span_mask is not None:logits=logits.masked_fill(~span_mask[:,None],-1e4)
        return logits,hidden
    def refine(self,hidden,batch_index,aspect_index,token_start,token_end,start_features,end_features,start_valid,end_valid):
        # Each row is one unique rough proposal; multiple character pairs remain multi-label.
        hs=hidden[batch_index,token_start];he=hidden[batch_index,token_end];a=self.aspect_embedding(aspect_index);base=torch.cat([hs,he,a],-1)
        c=2*self.radius+1;rel=self.relative_embedding(torch.arange(c,device=hidden.device))[None].expand(len(batch_index),-1,-1);expanded=base[:,None].expand(-1,c,-1)
        sr=self.start_refiner(torch.cat([expanded,rel,start_features],-1));er=self.end_refiner(torch.cat([expanded,rel,end_features],-1));logits=torch.einsum("ncd,ned->nce",sr,er)/math.sqrt(sr.shape[-1])
        mask=start_valid[:,:,None]&end_valid[:,None,:]
        return logits.masked_fill(~mask,-1e4),mask

def multilabel_loss(labels,logits,mask):
    y=labels.to(torch.float32);x=logits.to(torch.float32).masked_fill(~mask,-1e4);y=y.flatten(1);x=x.flatten(1);z=(1-2*y)*x
    neg=z-y*1e12;pos=z-(1-y)*1e12;zero=torch.zeros_like(z[:,:1])
    return (torch.logsumexp(torch.cat([neg,zero],-1),-1)+torch.logsumexp(torch.cat([pos,zero],-1),-1)).mean()
def token_multilabel_loss(labels,logits,mask):
    b,a,l,_=logits.shape;return multilabel_loss(labels.flatten(0,1),logits.flatten(0,1),mask[:,None].expand(-1,a,-1,-1).flatten(0,1))

def trim_coords(text,start,end):
    while start<end and text[start].isspace():start+=1
    while end>start and text[end-1].isspace():end-=1
    return start,end
def iou(a,b):
    x=max(0,min(a[1],b[1])-max(a[0],b[0]));u=max(a[1],b[1])-min(a[0],b[0]);return x/u if u else 0.
def maximum(gold,pred,compatible):
    graph=[[j for j,g in enumerate(gold) if compatible(g,p)] for p in pred];owner={}
    def visit(i,seen):
        for j in graph[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or visit(owner[j],seen):owner[j]=i;return True
        return False
    return sum(visit(i,set()) for i in range(len(pred)))
def prf(tp,fp,fn):
    p=tp/(tp+fp) if tp+fp else 0.;r=tp/(tp+fn) if tp+fn else 0.
    return {"precision":p,"recall":r,"f1":2*p*r/(p+r) if p+r else 0.,"tp":tp,"fp":fp,"fn":fn,"support":tp+fn}
def extraction_metrics(gold,pred,texts):
    counters={k:[0,0,0] for k in ("strict","whitespace_normalized","relaxed","span_only","presence")};per={a:[0,0,0] for a in ASPECTS};empty=0
    for rid,gg in gold.items():
        pp=pred.get(rid,[]);text=texts[rid]
        def norm(x):
            nonlocal empty
            s,e=trim_coords(text,x["start"],x["end"]);empty+=s>=e;return s,e
        matches={
          "strict":maximum(gg,pp,lambda g,p:(g["aspect"],g["start"],g["end"])==(p["aspect"],p["start"],p["end"])),
          "whitespace_normalized":maximum(gg,pp,lambda g,p:g["aspect"]==p["aspect"] and norm(g)==norm(p)),
          "relaxed":maximum(gg,pp,lambda g,p:g["aspect"]==p["aspect"] and iou((g["start"],g["end"]),(p["start"],p["end"]))>=.5),
          "span_only":maximum(gg,pp,lambda g,p:(g["start"],g["end"])==(p["start"],p["end"])),
        }
        for k,m in matches.items():counters[k][0]+=m;counters[k][1]+=len(pp)-m;counters[k][2]+=len(gg)-m
        ga={x["aspect"] for x in gg};pa={x["aspect"] for x in pp};counters["presence"][0]+=len(ga&pa);counters["presence"][1]+=len(pa-ga);counters["presence"][2]+=len(ga-pa)
        for a in ASPECTS:
            g=[x for x in gg if x["aspect"]==a];p=[x for x in pp if x["aspect"]==a];m=maximum(g,p,lambda x,y:(x["start"],x["end"])==(y["start"],y["end"]));per[a][0]+=m;per[a][1]+=len(p)-m;per[a][2]+=len(g)-m
    result={k+"_micro":prf(*v) for k,v in counters.items()};result["per_aspect"]={a:prf(*v) for a,v in per.items()};result["strict_macro_f1_fixed_18"]=float(np.mean([result["per_aspect"][a]["f1"] for a in ASPECTS]));result["canonical_empty_events"]=empty
    return result
