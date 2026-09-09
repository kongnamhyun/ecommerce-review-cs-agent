"""Shared v2 experiment runner, auditing, and reporting.

Fixed sequential ablation: Overall weights -> ngrams -> normalization;
Aspect inputs -> weights -> normalization. No Cartesian grid, no Test scoring.
All learning (vocabulary, IDF, class weights, classifier) uses Train only.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
import warnings
from collections import Counter
from importlib.metadata import version

os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='baseline-v2-mpl-'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / 'reports/baseline_v2'
LABELS = ['positive', 'neutral', 'negative']
BASE = dict(input='A', weight='balanced', ngram=[2, 5], normalization='raw')

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def snapshot():
    paths = list((ROOT/'data').rglob('*.csv'))
    for folder in ['models/baseline', 'reports/baseline', 'reports/figures/baseline']:
        paths += [p for p in (ROOT/folder).rglob('*') if p.is_file()]
    paths += [ROOT/'src/models'/name for name in ['baseline_sentiment.py', 'baseline_aspect_sentiment.py']]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))}

def validate_inputs(task):
    retained, audit = {}, {}
    for kind, target in [('overall', 'sentiment'), ('aspect', 'aspect_sentiment')]:
        ids = {}
        for split in ['train', 'dev', 'test']:
            p = ROOT/f'data/model/{kind}_sentiment_{split}.csv'
            # Test read is confined here; it is never returned to the runner.
            d = pd.read_csv(p, dtype={'review_id': 'string'})
            expected = ['review_id', 'review_text', 'product_name', 'domain', 'category',
                        'review_score', 'review_date', 'sentiment', 'split', 'model_split'] if kind == 'overall' else [
                        'review_id', 'aspect', 'aspect_text', 'aspect_sentiment', 'split', 'model_split']
            if list(d) != expected:
                raise ValueError(f'Unexpected schema: {p.name}')
            if d.review_id.isna().any() or d[target].isna().any():
                raise ValueError(f'Missing ID/target: {p.name}')
            if set(d.model_split) != {split} or set(d['split']) != ({'validation'} if split == 'test' else {'train'}):
                raise ValueError(f'Incorrect source split: {p.name}')
            if kind == 'overall' and not d.review_id.is_unique:
                raise ValueError('Overall duplicate IDs')
            if split != 'test' and set(d[target]) != set(LABELS):
                raise ValueError('Missing training/development class')
            ids[split] = set(d.review_id)
            audit[p.name] = dict(rows=len(d), columns=list(d), target_missing=0)
            if kind == task and split != 'test':
                retained[split] = d
        for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
            n = len(ids[a] & ids[b])
            audit[f'{kind}:{a}/{b}:overlap'] = n
            if n:
                raise ValueError(f'ID leakage: {kind} {a} {b}')
    if task == 'aspect':
        # Use only source rows belonging to this task's Train/Dev IDs.
        context = pd.read_csv(ROOT/'data/processed/review_dataset.csv',
                              dtype={'review_id': 'string'}, usecols=['review_id', 'review_text', 'split'])
        if context.review_id.isna().any() or not context.review_id.is_unique:
            raise ValueError('Context ID not unique')
        allowed = set(retained['train'].review_id) | set(retained['dev'].review_id)
        context = context[context.review_id.isin(allowed)].rename(columns={'split': 'context_split'})
        for split, d in retained.items():
            m = d.merge(context, on='review_id', how='left', sort=False, validate='many_to_one', indicator=True)
            if len(m) != len(d) or not m.review_id.equals(d.review_id):
                raise ValueError('Join changed rows/order')
            if not m['_merge'].eq('both').all() or m.review_text.isna().any() or not m.context_split.eq('train').all():
                raise ValueError('Missing/cross-split context')
            retained[split] = m.drop(columns=['_merge', 'context_split'])
            audit[f'context:{split}:missing'] = 0
    return retained['train'], retained['dev'], audit

def normalized_preprocessor(text):
    """Preserve punctuation/emotion/negation; mirror vectorizer default lowercase."""
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip().lower()

def texts(d, task, mode):
    if task == 'overall':
        result = d.review_text
    elif mode == 'A':
        result = d.aspect + ' [SEP] ' + d.aspect_text
    elif mode == 'B':
        result = d.aspect + ' [SEP] ' + d.review_text
    else:
        result = d.aspect + ' [SEP] ' + d.aspect_text + ' [CTX] ' + d.review_text
    if result.isna().any() or result.str.strip().eq('').any():
        raise ValueError('Empty model input')
    return result

def weights(y, mode):
    balanced = {label: len(y)/(3*int((y==label).sum())) for label in LABELS}
    if mode == 'none':
        return None
    if mode == 'balanced':
        return 'balanced'
    # sqrt inverse frequency, rescaled to mean sample weight = 1.
    mild = {s: float(np.sqrt(w)) for s, w in balanced.items()}
    mean = sum(mild[s]*int((y==s).sum()) for s in LABELS)/len(y)
    return {s: w/mean for s,w in mild.items()}

def make_pipeline(cfg, y):
    return Pipeline([
        ('tfidf', TfidfVectorizer(analyzer='char', ngram_range=tuple(cfg['ngram']),
            min_df=2, max_df=1.0, max_features=50000, sublinear_tf=True,
            dtype=np.float64, preprocessor=normalized_preprocessor if cfg['normalization']=='minimal' else None)),
        ('classifier', LogisticRegression(C=1.0, class_weight=weights(y,cfg['weight']),
            solver='lbfgs', tol=1e-4, max_iter=2000, random_state=42))])

def score(y, p):
    report = classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0)
    cm = confusion_matrix(y,p,labels=LABELS)
    return dict(accuracy=float(np.mean(np.asarray(y)==p)), macro_f1=report['macro avg']['f1-score'],
        weighted_f1=report['weighted avg']['f1-score'], classes={s:report[s] for s in LABELS},
        confusion_matrix=cm.tolist(), neutral_predicted=int(cm[:,1].sum()),
        neutral_gold=int(cm[1,:].sum()), negative_to_neutral=int(cm[2,1]))

def aspects(d, y, p):
    result=[]
    for name, idx in d.groupby('aspect').indices.items():
        m=score(y.iloc[idx],p[idx])
        result.append(dict(aspect=name, support=len(idx), accuracy=m['accuracy'], macro_f1=m['macro_f1'],
                           classes=m['classes']))
    return result

def write_json(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def markdown(rows, columns):
    def cell(v):
        return f'{v:.6f}' if isinstance(v,float) else str(v).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']+
                     ['| '+' | '.join(cell(r[c]) for c in columns)+' |' for r in rows])

def flattened(name,m):
    return dict(experiment=name, **{k:m[k] for k in ['accuracy','macro_f1','weighted_f1']},
        positive_f1=m['classes']['positive']['f1-score'], neutral_f1=m['classes']['neutral']['f1-score'],
        negative_f1=m['classes']['negative']['f1-score'], neutral_precision=m['classes']['neutral']['precision'],
        neutral_recall=m['classes']['neutral']['recall'], neutral_predicted=m['neutral_predicted'],
        negative_to_neutral=m['negative_to_neutral'])

COLUMNS=['experiment','accuracy','macro_f1','weighted_f1','positive_f1','neutral_f1','negative_f1',
         'neutral_precision','neutral_recall','neutral_predicted','negative_to_neutral']

def hypothesis(row):
    t = str(row.get('aspect_text', row.get('review_text','')))
    found=[]
    if len(t.strip())<20: found.append('짧은 문장/문맥 부족')
    if re.search('지만|는데|그래도',t): found.append('복합 감정 가능성')
    if re.search('않|안 |못|없|아니',t): found.append('부정어 범위')
    if re.search('그다지|별로|아쉽|그냥|무난',t): found.append('약한 부정/간접 표현')
    if row['truth']=='neutral': found.append('neutral 모호성')
    return found or ['대상/주변 표현 또는 라벨 문맥 확인 필요']

def error_comparison(dev, y, p1, p2, ctx=None):
    samples=[]; transitions={}
    comparisons=[('v1_to_best_v2',p2)] + ([('v1_to_context_C',ctx)] if ctx is not None else [])
    for name, pred in comparisons:
        fixed=np.flatnonzero((p1!=y)&(pred==y))
        broken=np.flatnonzero((p1==y)&(pred!=y))
        transitions[name]=dict(fixed=len(fixed),regressed=len(broken))
        for direction, indices in [('fixed',fixed),('regressed',broken)]:
            for i in indices[:5]:
                row=dict(row_index=int(i), review_id=str(dev.iloc[i].review_id),
                    comparison=name, direction=direction, truth=str(y[i]),v1=str(p1[i]),new=str(pred[i]),
                    review_text=dev.iloc[i].get('review_text',''),aspect=dev.iloc[i].get('aspect',''),
                    aspect_text=dev.iloc[i].get('aspect_text',dev.iloc[i].get('review_text','')))
                row['hypotheses']=hypothesis(row); samples.append(row)
    return samples[:20],transitions

def run(task):
    if task not in {'overall','aspect'}: raise ValueError(task)
    before=snapshot()
    train,dev,audit=validate_inputs(task)
    target='sentiment' if task=='overall' else 'aspect_sentiment'
    y,yd=train[target],dev[target]
    local=ROOT/f'models/baseline_v2/{task}'
    local.mkdir(parents=True,exist_ok=True); REPORTS.mkdir(parents=True,exist_ok=True)
    v1=joblib.load(ROOT/f'models/baseline/{task}/best_{task}_baseline.joblib')
    tf=v1.named_steps['tfidf'];lr=v1.named_steps['classifier']
    expected={'analyzer':'char','ngram_range':(2,5),'min_df':2,'max_df':1.0,'max_features':50000,'sublinear_tf':True}
    if any(tf.get_params()[k]!=v for k,v in expected.items()): raise ValueError('v1 settings changed')
    if lr.class_weight!='balanced' or lr.random_state!=42: raise ValueError('v1 classifier changed')
    old_report=json.loads((ROOT/f'reports/baseline/{task}_metrics.json').read_text())
    with threadpool_limits(limits=2):
        p1=v1.predict(texts(dev,task,'A'))
    v1m=score(yd,p1)
    if not np.isclose(v1m['macro_f1'],old_report['candidates']['B']['macro_f1'],atol=1e-12,rtol=0):
        raise ValueError('v1 replay does not match recorded results')
    results={}; predictions={}; best_pipeline=None; best_name=None; cache={}
    def experiment(name, cfg):
        nonlocal best_pipeline,best_name
        key=json.dumps(cfg,sort_keys=True)
        if key in cache: return cache[key]
        model=make_pipeline(cfg,y)
        with threadpool_limits(limits=2), warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            model.fit(texts(train,task,cfg['input']),y)
            pred=model.predict(texts(dev,task,cfg['input']))
        m=score(yd,pred)
        actual=weights(y,cfg['weight'])
        if actual=='balanced': actual={s:len(y)/(3*int((y==s).sum())) for s in LABELS}
        results[name]=dict(config=cfg,actual_class_weights=actual,metrics=m,
            iterations=model.named_steps['classifier'].n_iter_.tolist(), feature_count=len(model.named_steps['tfidf'].vocabulary_))
        if task=='aspect': results[name]['aspects']=aspects(dev,yd,pred)
        predictions[name]=pred;cache[key]=name
        if best_name is None or m['macro_f1']>results[best_name]['metrics']['macro_f1']:
            best_name,best_pipeline=name,model
        write_json(REPORTS/f'{task}_v2_progress.json',results)
        print(task,name,'macro_f1',round(m['macro_f1'],6),'neutral_f1',round(m['classes']['neutral']['f1-score'],6),flush=True)
        return name
    if task=='overall':
        weight_names=[experiment('O-W'+str(i),dict(BASE,weight=w)) for i,w in enumerate(['none','balanced','mild'],1)]
        weight_best=max(weight_names,key=lambda n:results[n]['metrics']['macro_f1'])
        cfg=results[weight_best]['config']
        for i,ng in enumerate([[2,4],[2,6]],1): experiment('O-G'+str(i),dict(cfg,ngram=ng))
        pre_normal=best_name
        experiment('O-N1',dict(results[pre_normal]['config'],normalization='minimal'))
        selection_stages=dict(weight_best=weight_best,normalization_raw_reference=pre_normal)
    else:
        input_names=[experiment('A-I'+s,dict(BASE,input=s)) for s in ['A','B','C']]
        input_best=max(input_names,key=lambda n:results[n]['metrics']['macro_f1'])
        for i,w in enumerate(['none','mild'],1): experiment('A-W'+str(i),dict(results[input_best]['config'],weight=w))
        pre_normal=best_name
        experiment('A-N1',dict(results[pre_normal]['config'],normalization='minimal'))
        selection_stages=dict(input_best=input_best,normalization_raw_reference=pre_normal)
    # Same-setting retraining verifies the selected result independently.
    cfg=results[best_name]['config'];p2=predictions[best_name]
    with threadpool_limits(limits=2), warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        repeat=make_pipeline(cfg,y).fit(texts(train,task,cfg['input']),y)
        if not np.array_equal(repeat.predict(texts(dev,task,cfg['input'])),p2): raise ValueError('Reproducibility failure')
    best_m=results[best_name]['metrics'];gain=best_m['macro_f1']-v1m['macro_f1']
    saved=None
    if gain>1e-12:
        path=local/f'best_{task}_v2.joblib';joblib.dump(best_pipeline,path,compress=3)
        with threadpool_limits(limits=2):
            if not np.array_equal(joblib.load(path).predict(texts(dev,task,cfg['input'])),p2): raise ValueError('Reload failure')
        saved=str(path.relative_to(ROOT))
    samples,transitions=error_comparison(dev,yd.to_numpy(),p1,p2,predictions.get('A-IC'))
    write_json(local/'dev_comparison_samples.json',samples)
    result=dict(task=task,python=sys.executable,versions={p:version(p) for p in ['scikit-learn','pandas','numpy','scipy','joblib']},
        v1=v1m,v1_settings=dict(tfidf=expected,classifier={k:lr.get_params()[k] for k in ['C','solver','tol','max_iter','random_state','class_weight']}),
        candidates=results,best=best_name,stages=selection_stages,gain_exact=gain,
        gain_from_requested_rounded=best_m['macro_f1']-({'overall':0.7372,'aspect':0.6948}[task]),
        recommended='v2' if saved else 'v1',saved_model=saved,transitions=transitions,
        selected_retraining_identical=True,test_evaluated=False,audit=audit,
        preserved_hashes=before,error_samples_public=[{k:v for k,v in r.items() if k not in ['review_text','aspect_text']} for r in samples])
    if task=='aspect': result['v1_aspects']=aspects(dev,yd,p1)
    if snapshot()!=before: raise ValueError('v1/data modified')
    result['preservation_verified']=True
    write_json(REPORTS/f'{task}_v2_metrics.json',result)
    write_report(result)
    figdir=ROOT/'reports/figures/baseline_v2';figdir.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay(np.array(best_m['confusion_matrix']),display_labels=LABELS).plot(ax=ax,colorbar=False)
    ax.set_title(f'{task} v2: Dev ({best_name})');fig.tight_layout()
    fig.savefig(figdir/f'{task}_v2_confusion_matrix.png',dpi=150);plt.close(fig)
    summary()
    print(task,'BEST',best_name,'gain',gain,'saved',saved,'integrity/retrain PASS',flush=True)

def write_report(r):
    task=r['task'];v1=r['v1'];best=r['candidates'][r['best']]['metrics']
    rows=[flattened(n,x['metrics']) for n,x in r['candidates'].items()]
    config_rows=[dict(experiment=n,**x['config'],actual_weights=x['actual_class_weights']) for n,x in r['candidates'].items()]
    parts=[f'# {task} Baseline v2 Dev ablation',
        '## 환경과 보존\n\n'+f"Python: `{r['python']}`. 패키지: {r['versions']}. v1과 모든 데이터 SHA-256 불변 확인. Test는 구조·ID 확인만 수행, 예측/평가 없음.",
        '## v1 설정\n\n'+str(r['v1_settings']),
        '## neutral 진단\n\n'+f"v1 neutral Precision={v1['classes']['neutral']['precision']:.6f}, Recall={v1['classes']['neutral']['recall']:.6f}, F1={v1['classes']['neutral']['f1-score']:.6f}. 정답 {v1['neutral_gold']}건에 neutral 예측 {v1['neutral_predicted']}건으로 총량 기준 과다 예측. 다만 neutral 누락도 존재한다. balanced 보정과 클래스 경계 모호성의 영향을 구분하기 위해 가중치만 바꾸는 실험을 먼저/별도로 수행했다.",
        '## 실험 설계\n\nOverall: 가중치 3개 → 최고 가중치에서 ngram (2,4)/(2,6) → 최고 raw 설정의 normalization 1개. Aspect: balanced에서 입력 A/B/C → 최고 입력에서 None/mild → 최고 raw 설정 normalization. 각 과제 6개 후보; 동률은 먼저 실행한 단순 후보 유지. 전체 탐색이 아닌 순차 ablation이므로 변수 간 모든 상호작용을 검증하지 않는다.\n\nMild = sqrt(N/(3*n_class)), Training 평균 sample weight가 1이 되도록 재조정. TF-IDF 기타 설정과 LR C는 고정. normalization은 NFKC와 공백 정리만 추가; lowercase는 v1 기본 동작과 동일. 부정·문장부호·반복·이모티콘을 삭제하지 않는다.',
        markdown(config_rows,['experiment','input','weight','ngram','normalization','actual_weights']),
        '## 모든 Dev 결과\n\n'+markdown(rows,COLUMNS),
        '## v1 vs best v2\n\n'+markdown([flattened('v1',v1),flattened(r['best'],best)],COLUMNS),
        f"전체 후보 중 Dev Macro F1 최대인 {r['best']} 선택. 원정밀도 개선 {r['gain_exact']:+.6f} ({100*r['gain_exact']:+.4f}%p). 요청한 반올림 기준 개선 {r['gain_from_requested_rounded']:+.6f} ({100*r['gain_from_requested_rounded']:+.4f}%p).\n\n최종 추천: {r['recommended']}. 작은 Dev 개선을 일반화 성능 향상으로 단정하지 않는다. 선택 모델 재학습 예측 전체 일치. 저장 경로: {r['saved_model']}.",
        f"neutral F1 {v1['classes']['neutral']['f1-score']:.6f} → {best['classes']['neutral']['f1-score']:.6f}; negative→neutral {v1['negative_to_neutral']} → {best['negative_to_neutral']}."]
    norm=r['stages']['normalization_raw_reference'];norm_name='O-N1' if task=='overall' else 'A-N1'
    norm_gain=r['candidates'][norm_name]['metrics']['macro_f1']-r['candidates'][norm]['metrics']['macro_f1']
    parts.append(f'## Normalization\n\n동일 설정 raw({norm}) 대비 minimal({norm_name}) Macro F1 차이 {norm_gain:+.6f}. 이 비교만 normalization 효과로 해석한다.')
    for n,x in r['candidates'].items():
        parts.append('### '+n+' 클래스별 성능\n\n'+markdown([dict(label=s,**x['metrics']['classes'][s]) for s in LABELS],['label','precision','recall','f1-score','support'])+'\n\nConfusion matrix (행=정답, 열=예측; positive/neutral/negative): '+str(x['metrics']['confusion_matrix']))
        if task=='aspect': parts.append(markdown(x['aspects'],['aspect','support','accuracy','macro_f1']))
    if task=='aspect':
        a=r['candidates']['A-IA']['metrics']['macro_f1']
        b=r['candidates']['A-IB']['metrics']['macro_f1'];c=r['candidates']['A-IC']['metrics']['macro_f1']
        parts.append(f'## 문맥 추가 효과\n\nbalanced 고정: B−A={b-a:+.6f}, C−A={c-a:+.6f}. 입력 선택={r["stages"]["input_best"]}. 전체 리뷰에 다른 Aspect의 감정이 섞여 있어 단순 문자열 결합이 항상 유익하지는 않다. 부정어 범위/대상 지정 효과를 TF-IDF가 충분히 모델링하지 못할 수 있다.')
        old={x['aspect']:x for x in r['v1_aspects']}
        changes=[dict(aspect=x['aspect'],support=x['support'],v1=old[x['aspect']]['macro_f1'],v2=x['macro_f1'],gain=x['macro_f1']-old[x['aspect']]['macro_f1']) for x in r['candidates'][r['best']]['aspects']]
        parts.append('## Aspect별 변화\n\n'+markdown(sorted(changes,key=lambda x:-x['gain']),['aspect','support','v1','v2','gain'])+'\n\nMacro F1은 세 클래스 고정 및 zero_division=0. 냄새(28), 제품구성(48), 마감(83)은 특히 작은 Dev 표본이다. 제품구성 Dev에는 중립 정답이 0건이다. 표본이 적은 점수를 과도하게 일반화하지 않는다.')
    # Public reports together show at most 20 examples: overall 8 + aspect 12.
    grouped=Counter(); public=[]
    for row in r['error_samples_public']:
        key=(row['comparison'],row['direction'])
        if grouped[key] < (4 if task=='overall' else 3):
            public.append(row); grouped[key]+=1
    parts.append('## 오류 변화\n\n'+str(r['transitions'])+'\n\n'+markdown(public,['comparison','direction','review_id','truth','v1','new','hypotheses'])+'\n\n두 보고서 합계 최대 20개 사례를 제시한다. 원문 표본은 Git 제외 models/baseline_v2 아래 dev_comparison_samples.json에만 저장. 표본은 fixed/regressed 방향별 파일 순서에서 선택했으며 대표 빈도를 추정하지 않는다. 자동 분류는 규칙 기반 가설이다. [표본 직접 검토 의견](dev_error_review.md)을 별도로 기록했다. 문맥 비교는 최종 모델과 별개로 A→C 예측 변화도 기록한다.')
    parts.append('## 다음 비교 기준과 한계\n\n'+f"향후 Overall/Aspect 해당 과제 Transformer는 Dev Macro F1 > {max(best['macro_f1'],v1['macro_f1']):.6f}를 넘어야 한다. neutral Precision/Recall/F1과 저빈도 Aspect 성능도 함께 비교한다. 반복적인 Dev 선택으로 과적합될 수 있으므로 Test는 최종 평가까지 보존한다. Aspect는 gold Aspect가 주어진 감성 분류이며 Aspect Detection은 아니다.")
    (REPORTS/f'{task}_v2_report.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')

def summary():
    paths=[REPORTS/f'{t}_v2_metrics.json' for t in ['overall','aspect']]
    if not all(p.exists() for p in paths): return
    parts=['# Baseline v1 vs v2 (Dev only)']
    for path in paths:
        r=json.loads(path.read_text()); best=r['candidates'][r['best']]['metrics']
        parts += [f"## {r['task']}",markdown([flattened('v1',r['v1']),flattened(r['best'],best)],COLUMNS),
                  f"선택: {r['best']}, 설정 {r['candidates'][r['best']]['config']}. 추천: {r['recommended']}.\n\n원정밀도 개선 {r['gain_exact']:+.6f} = {r['gain_exact']*100:+.4f}%p. 요청한 반올림 기준 개선 {r['gain_from_requested_rounded']:+.6f} = {r['gain_from_requested_rounded']*100:+.4f}%p.",
                  f"향후 Transformer 비교 기준: Dev Macro F1 > {max(r['v1']['macro_f1'],best['macro_f1']):.6f}.",
                  f"[모든 설정·후보·오류 변화 보고서]({r['task']}_v2_report.md)"]
    parts += ['## 검증','두 과제 Train/Dev/Test ID overlap=0, target 결측=0. Test는 구조 검증만 수행. 선택 모델 재학습 예측 일치. v1 및 데이터 해시 불변. 원문 오류 표본과 모델은 Git 제외.\n\nAspect는 gold Aspect 감성분류이며 Aspect Detection은 미구현. 작은 Dev 개선은 통계적 유의성이나 최종 일반화 개선을 보장하지 않는다. 다음 단계는 neutral 과다 예측, 부정어 범위, 대상 Aspect와 주변 감정 분리의 개선이다.']
    (REPORTS/'baseline_v1_vs_v2.md').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')
