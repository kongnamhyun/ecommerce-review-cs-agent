"""Train/Dev-only label audit. No model load or inference."""
import csv, hashlib, io, json, re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent

def save(name,obj):
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)

def manifest():
    paths=[]
    for folder in ['src','data','models','reports',"Women's clothing data"]:
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and not p.is_relative_to(OUT) and '__pycache__' not in p.parts)
    paths.extend(ROOT/n for n in ['README.md','requirements.txt','.gitignore'])
    result={}
    for p in paths:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        s=p.stat();result[str(p.relative_to(ROOT))]=[s.st_size,s.st_mtime_ns,h.hexdigest()]
    return result

def filtered_csv(path,ids):
    # Frame records as bytes; reject by first-field review_id before decoding text.
    allowed={i.encode() for i in ids};rows=[]
    with path.open('rb') as f:
        header=next(csv.reader([f.readline().decode('utf-8-sig')]))
        assert header[0]=='review_id'
        buf=bytearray();parity=0
        for line in f:
            buf.extend(line);parity^=line.count(b'"')%2
            if parity:continue
            raw=bytes(buf);buf.clear()
            if raw.split(b',',1)[0].strip(b'"') in allowed:
                rows.append(dict(zip(header,next(csv.reader(io.StringIO(raw.decode('utf-8')))))))
        assert not buf
    return header,rows

def positions(text,phrase):
    if not phrase.strip():return []
    found=[];start=0
    while True:
        p=text.find(phrase,start)
        if p<0:return found
        found.append((p,p+len(phrase)));start=p+1

def normalized(s):return re.sub(r'\s+',' ',s).strip()

def main():
    before=manifest();save('preservation_before.json',before)
    frames={s:pd.read_csv(ROOT/f'data/model/aspect_sentiment_{s}.csv',dtype=str,keep_default_na=False) for s in ['train','dev']}
    ids={s:set(f.review_id) for s,f in frames.items()}
    for s in ids:
        ids[s].update(pd.read_csv(ROOT/f'data/model/overall_sentiment_{s}.csv',usecols=['review_id'],dtype=str).review_id)
    assert not ids['train']&ids['dev']
    allowed=ids['train']|ids['dev']
    rc,reviews=filtered_csv(ROOT/'data/processed/review_dataset.csv',allowed)
    ac,processed=filtered_csv(ROOT/'data/processed/review_aspects.csv',allowed)
    texts={r['review_id']:r['review_text'] for r in reviews};assert set(texts)==allowed
    archives=list((ROOT/"Women's clothing data/Training/02.라벨링데이터").glob('*.zip'));assert len(archives)==1
    raw={}
    with ZipFile(archives[0]) as z:
        for name in z.namelist():
            if name.endswith('.json'):
                for r in json.loads(z.read(name).decode('utf-8-sig')):
                    rid=str(r['Index']).strip()
                    if rid in allowed:
                        assert rid not in raw;raw[rid]=r
    assert set(raw)==allowed
    mapping={'1':'positive','0':'neutral','-1':'negative'}
    fields=['review_id','aspect','aspect_text','aspect_sentiment']
    expected=Counter((rid,a['Aspect'],a['SentimentText'],mapping[str(a['SentimentPolarity'])]) for rid,r in raw.items() for a in r['Aspects'])
    assert all(texts[k]==r['RawText'] for k,r in raw.items())
    assert expected==Counter(tuple(r[k] for k in fields) for r in processed)
    assert expected==Counter(tuple(r[k] for k in fields) for f in frames.values() for r in f.to_dict('records'))
    summaries=[];supports=[]
    for split,f in frames.items():
        counts=Counter();groups=defaultdict(list);sentiments=defaultdict(set)
        for idx,r in enumerate(f.to_dict('records')):
            rid=r['review_id'];phrase=r['aspect_text'];occ=positions(texts[rid],phrase)
            for prefix,text,expr in [('exact',texts[rid],phrase),('whitespace',normalized(texts[rid]),normalized(phrase))]:
                n=len(positions(text,expr));kind='empty' if not expr.strip() else 'unique' if n==1 else 'multiple' if n>1 else 'unmatched'
                counts[prefix+'_'+kind]+=1
            if phrase.strip() and not occ and positions(normalized(texts[rid]),normalized(phrase)):counts['whitespace_recovered']+=1
            if len(occ)==1:groups[rid].append((idx,r['aspect'],r['aspect_sentiment'],occ[0]))
            sentiments[(rid,r['aspect'])].add(r['aspect_sentiment'])
        involved=defaultdict(set)
        for rid,entries in groups.items():
            for a,b in combinations(entries,2):
                if max(a[3][0],b[3][0])<min(a[3][1],b[3][1]):
                    counts['overlap_pairs']+=1;involved['overlap_rows'].update([a[0],b[0]]);involved['overlap_reviews'].add(rid)
                    if a[3]==b[3]:
                        counts['identical_span_pairs']+=1
                        if a[1]!=b[1]:
                            counts['same_span_multi_aspect_pairs']+=1;involved['same_span_multi_aspect_rows'].update([a[0],b[0]]);involved['same_span_multi_aspect_reviews'].add(rid)
                    else:counts['proper_overlap_pairs']+=1;involved['proper_overlap_reviews'].add(rid)
        repeats=f.groupby(['review_id','aspect']).size()
        mixed=[k for k,v in sentiments.items() if len(v)>1]
        pn=[k for k,v in sentiments.items() if {'positive','negative'}<=v]
        d={'split':split,'reviews':len(ids[split]),'aspect_rows':len(f),'aspect_types':f.aspect.nunique(),'zero_aspect_reviews':len(ids[split]-set(f.review_id)),'multi_aspect_row_reviews':int((f.groupby('review_id').size()>1).sum()),'multiple_distinct_aspect_reviews':int((f.groupby('review_id').aspect.nunique()>1).sum()),'repeated_same_aspect_groups':int((repeats>1).sum()),'repeated_same_aspect_reviews':len({k[0] for k in repeats[repeats>1].index}),'mixed_sentiment_groups':len(mixed),'mixed_sentiment_reviews':len({k[0] for k in mixed}),'positive_negative_groups':len(pn),'positive_negative_reviews':len({k[0] for k in pn})}
        for prefix in ['exact','whitespace']:
            for kind in ['unique','multiple','unmatched','empty']:d[prefix+'_'+kind]=counts[prefix+'_'+kind]
        for k in ['whitespace_recovered','overlap_pairs','identical_span_pairs','same_span_multi_aspect_pairs','proper_overlap_pairs']:d[k]=counts[k]
        for k in ['overlap_rows','overlap_reviews','same_span_multi_aspect_rows','same_span_multi_aspect_reviews','proper_overlap_reviews']:d[k]=len(involved[k])
        assert sum(d['exact_'+k] for k in ['unique','multiple','unmatched','empty'])==len(f)
        summaries.append(d)
        for (a,s),n in f.groupby(['aspect','aspect_sentiment']).size().items():supports.append({'split':split,'aspect':a,'sentiment':s,'support':int(n)})
    pd.DataFrame(summaries).to_csv(OUT/'label_match_summary.csv',index=False)
    pd.DataFrame(supports).to_csv(OUT/'aspect_class_support.csv',index=False)
    result={'summaries':summaries,'review_columns':rc,'aspect_columns':ac,'model_columns':list(frames['train'].columns),'raw_review_keys':sorted(set().union(*(r.keys() for r in raw.values()))),'raw_aspect_keys':sorted(set().union(*(a.keys() for r in raw.values() for a in r['Aspects']))),'aspects':sorted(set(frames['train'].aspect)|set(frames['dev'].aspect)),'polarity_map':mapping,'raw_processed_model_exact_equal':True,'training_zip':str(archives[0].relative_to(ROOT)),'train_dev_overlap':0,'test_text_decoded_or_analyzed':False,'product_id_present':'product_id' in rc,'product_name_missing':sum(not r['product_name'] for r in reviews),'date_missing':sum(not r['review_date'] for r in reviews)}
    save('label_audit_summary.json',result)
    assert before==manifest()
    save('preservation_check.json',{'passed':True,'files':len(before),'size_mtime_sha256_unchanged':True,'note':'Opaque byte hashing verifies preservation; Test review text is not decoded or analyzed.'})
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
