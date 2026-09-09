"""Reproducible TF-IDF baselines. Test is inspected ONLY for integrity.

Run this file for overall sentiment; run baseline_aspect_sentiment.py for
gold-aspect sentiment. No fitting, transformation or prediction uses Test.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import tempfile
import warnings
from collections import Counter

os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='baseline-mpl-'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/baseline'
LABELS = ['positive', 'neutral', 'negative']
LIMITATION = '현재 Aspect Baseline은 gold Aspect가 제공되는 조건의 Aspect Sentiment Classification 모델이며, 리뷰 원문에서 Aspect 자체를 추출하는 모델은 아직 아니다.'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate():
    """Return ONLY Train/Dev frames; Test never leaves integrity validation."""
    frames, audit = {}, {}
    for task, target in [('overall','sentiment'), ('aspect','aspect_sentiment')]:
        ids = {}
        for split in ['train','dev','test']:
            path = ROOT / f'data/model/{task}_sentiment_{split}.csv'
            d = pd.read_csv(path, dtype={'review_id':'string'})
            assert not d.review_id.isna().any()
            assert not d[target].isna().any()
            assert set(d[target]) == set(LABELS)
            assert set(d.model_split) == {split}
            assert set(d['split']) == ({'validation'} if split == 'test' else {'train'})
            fields = ['review_text'] if task == 'overall' else ['aspect','aspect_text']
            for field in fields:
                assert d[field].notna().all() and d[field].str.strip().ne('').all()
            if task == 'overall':
                assert d.review_id.is_unique
            ids[split] = set(d.review_id)
            audit[path.name] = {'rows':len(d), 'columns':list(d), 'dtypes':d.dtypes.astype(str).to_dict(),
                               'classes':d[target].value_counts().to_dict(), 'sha256':sha(path), 'target_missing':0}
            if split != 'test':
                frames[task,split] = d
        for a,b in [('train','dev'),('train','test'),('dev','test')]:
            assert not ids[a] & ids[b], f'{task}: {a}/{b} leakage'
    return frames, audit

def pipeline(kind):
    common = dict(min_df=2, max_df=1.0, sublinear_tf=True, dtype=np.float64)
    word = TfidfVectorizer(analyzer='word', ngram_range=(1,2), max_features=30000,
                          token_pattern=r'(?u)\b\w+\b', **common)
    char = TfidfVectorizer(analyzer='char', ngram_range=(2,5), max_features=50000, **common)
    features = {'A':word, 'B':char, 'C':FeatureUnion([('word',word),('char',char)])}[kind]
    return Pipeline([('tfidf',features), ('classifier',LogisticRegression(
        class_weight='balanced', C=1.0, solver='lbfgs', max_iter=2000, tol=1e-4, random_state=42))])

def metrics(y,p):
    return {'accuracy':accuracy_score(y,p), 'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),
            'weighted_f1':f1_score(y,p,labels=LABELS,average='weighted',zero_division=0),
            'classes':classification_report(y,p,labels=LABELS,output_dict=True,zero_division=0),
            'confusion_matrix':confusion_matrix(y,p,labels=LABELS).tolist()}

def table(rows, columns):
    def cell(x):
        if isinstance(x,float): return f'{x:.4f}'
        return str(x).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']+
                     ['| '+' | '.join(cell(row[c]) for c in columns)+' |' for row in rows])

def comparison(result):
    return table([dict(model=k, **v) for k,v in result['candidates'].items()],
                 ['model','accuracy','macro_f1','weighted_f1'])

def class_table(m):
    return table([dict(sentiment=s,**m['classes'][s]) for s in LABELS],
                 ['sentiment','precision','recall','f1-score','support'])

def error_samples(dev, text, target, pred):
    wrong = dev[target].to_numpy() != pred
    candidates = list(np.flatnonzero(wrong))
    selected = []
    for truth,guess in [('positive','negative'),('negative','positive'),('neutral','positive'),('neutral','negative')]:
        selected += [i for i in candidates if dev.iloc[i][target]==truth and pred[i]==guess][:3]
    selected += sorted(candidates,key=lambda i:len(text.iloc[i]))[:4]
    selected += [i for i in candidates if re.search('지만|는데|반면|그래도',text.iloc[i])][:4]
    if 'review_score' in dev:
        selected += [i for i in candidates if dev.iloc[i].review_score>=80 and dev.iloc[i][target]=='negative'][:2]
    selected = list(dict.fromkeys(selected + candidates))[:20]
    rows=[]
    for i in selected:
        t=text.iloc[i]
        reason = ('짧은 문장/문맥 부족' if len(t)<20 else
                  '복합 감정 가능성' if re.search('지만|는데|반면|그래도',t) else
                  '중립 표현 모호성' if dev.iloc[i][target]=='neutral' else
                  '부정어 처리 확인 필요' if re.search('안 |않|못|없',t) else
                  '대상 Aspect 문맥/라벨 검토 필요' if target=='aspect_sentiment' else '문맥/라벨 검토 필요')
        rows.append({'review_id':dev.iloc[i].review_id,'truth':dev.iloc[i][target],'prediction':pred[i],
                     'text':t[:160], 'hypothesis':reason})
    return rows

def run(task='overall'):
    if task not in {'overall', 'aspect'}:
        raise ValueError(task)
    OUT.mkdir(parents=True,exist_ok=True)
    frames,audit=validate()
    train,dev=frames[task,'train'],frames[task,'dev']
    target='sentiment' if task=='overall' else 'aspect_sentiment'
    def inputs(d):
        return d.review_text if task=='overall' else d.aspect+' [SEP] '+d.aspect_text
    x,xd=inputs(train),inputs(dev)
    scores={}; best=None; best_score=-1
    # Fixed candidates chosen before any Dev results. Fit vocabulary and IDF on Train only.
    with threadpool_limits(limits=2), warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        for kind in ['A','B','C']:
            model=pipeline(kind)
            model.fit(x,train[target])
            pred=model.predict(xd)
            scores[kind]=metrics(dev[target],pred)
            if task == 'aspect':
                scores[kind]['by_aspect'] = []
                for name, indices in dev.groupby('aspect').indices.items():
                    m = metrics(dev.iloc[indices][target], pred[indices])
                    scores[kind]['by_aspect'].append(dict(aspect=name, support=len(indices),
                        macro_f1=m['macro_f1'], accuracy=m['accuracy'],
                        positive=int((dev.iloc[indices][target]=='positive').sum()),
                        neutral=int((dev.iloc[indices][target]=='neutral').sum()),
                        negative=int((dev.iloc[indices][target]=='negative').sum())))
            print(task,kind,{k:round(scores[kind][k],6) for k in ['accuracy','macro_f1','weighted_f1']},flush=True)
            if scores[kind]['macro_f1']>best_score:
                best,best_kind,best_pred=model,kind,pred
                best_score=scores[kind]['macro_f1']
        repeated=pipeline(best_kind).fit(x,train[target])
        assert np.array_equal(best_pred,repeated.predict(xd)), 'Retraining predictions differ'
    model_dir=ROOT/f'models/baseline/{task}'
    model_dir.mkdir(parents=True,exist_ok=True)
    model_path=model_dir/f'best_{task}_baseline.joblib'
    joblib.dump(best,model_path,compress=3)
    with threadpool_limits(limits=2):
        assert np.array_equal(best_pred,joblib.load(model_path).predict(xd))
    result={'task':task,'selected':best_kind,'candidates':scores,'random_state':42,
            'test_predictions':False,'retraining_identical':True,'reload_identical':True,
            'sklearn_version':sklearn.__version__,'model_bytes':model_path.stat().st_size,'audit':audit}
    aspect_rows=[]
    if task=='aspect':
        for name,indices in dev.groupby('aspect').indices.items():
            m=metrics(dev.iloc[indices][target],best_pred[indices])
            aspect_rows.append({'aspect':name,'support':len(indices),'macro_f1':m['macro_f1'],'accuracy':m['accuracy']})
        aspect_rows.sort(key=lambda r:r['macro_f1'])
    result['aspect_metrics']=aspect_rows
    errors=error_samples(dev,xd,target,best_pred)
    # Full examples stay in ignored local model directory; public reports contain IDs and hypotheses only.
    (model_dir/'dev_error_samples.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2),encoding='utf-8')
    result['errors']=[{k:v for k,v in row.items() if k!='text'} for row in errors]
    result['error_hypotheses']=dict(Counter(row['hypothesis'] for row in errors))
    figdir=ROOT/'reports/figures/baseline';figdir.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay(np.array(scores[best_kind]['confusion_matrix']),display_labels=LABELS).plot(ax=ax,colorbar=False)
    ax.set_title(f'{task}: Dev confusion matrix (Model {best_kind})')
    fig.tight_layout();fig.savefig(figdir/f'{task}_confusion_matrix.png',dpi=150);plt.close(fig)
    cm=np.array(scores[best_kind]['confusion_matrix']); np.fill_diagonal(cm,0)
    a,b=np.unravel_index(cm.argmax(),cm.shape)
    result['largest_confusion']={'truth':LABELS[a],'prediction':LABELS[b],'count':int(cm[a,b])}
    details=[]
    for kind,m in scores.items():
        details.append(f'### Model {kind}\n\n'+class_table(m)+'\n\nConfusion matrix: rows=true, columns=predicted; order='+str(LABELS)+'\n\n'+str(m['confusion_matrix']))
        if task == 'aspect':
            details.append('\n\n'+table(m['by_aspect'],['aspect','support','positive','neutral','negative','macro_f1','accuracy']))
    manual_notes = (
        '표본 직접 검토: ID 4661은 소재 만족과 색상에 대한 실망이 공존한다. '
        'ID 24541은 시원함을 나타내는 단어 뒤에 부정이 붙어 있어 부정 범위 처리가 필요하다. '
        'ID 7896은 포장 불만이 주를 이루지만 gold는 positive여서 평가 대상 또는 라벨의 모호성을 검토해야 한다. '
        'ID 1504는 편안함과 품질 불만이 함께 나타난다. ID 50656은 크기와 두께만 짧게 기술하여 평가 문맥이 부족하다. '
        '이는 라벨 오류 확정이 아닌 수동 검토 의견이다.' if task == 'overall' else
        '표본 직접 검토: ID 1063은 따뜻함을 부정하는 활용형을 positive로 오분류한다. '
        'ID 879는 보풀 발생을 부정하는 내용을 negative로 판단해 부정 범위 검토가 필요하다. '
        'ID 1084는 간접적인 활용성 불만을 positive로 판단했다. '
        'ID 59993과 10132의 두께 구절은 매우 짧아 얇음이 장점인지 단점인지 판단할 문맥이 부족하다. '
        'ID 223은 디자인에 대한 부정적으로 읽히는 구절이 positive gold로 되어 있어 원문 문맥/라벨 검토 대상이다.')
    report=f'''# {task} TF-IDF Baseline (Dev only)

Train {len(train):,}, Dev {len(dev):,}. Test는 구조·분포·ID 검증만 수행했으며 예측/평가는 하지 않았다.

## 설정 및 비교

A: word (1,2), 30,000 features. B: character (2,5), 50,000 features.
C: 두 TF-IDF를 FeatureUnion으로 결합 (최대 80,000 features).
공통: min_df=2, max_df=1.0, sublinear_tf=True. Word token pattern은 한 글자 단어도 포함.
Logistic Regression: C=1.0, balanced, lbfgs, max_iter=2000, tol=1e-4, random_state=42.
Vocabulary/IDF와 classifier는 Train에만 fit. 모든 후보 수렴 경고 없이 완료.

{comparison(result)}

## 선택 및 클래스별 성능

Model {best_kind}: Dev Macro F1 최대({best_score:.4f})이므로 선택.
Accuracy는 다수 클래스의 영향을 크게 받으며 Macro F1은 세 클래스 F1을 동일 가중한다.
balanced 가중치는 Train 빈도로 결정되며 희소 클래스의 recall 개선과 precision 감소가 함께 발생할 수 있다.
Word는 단어와 어절 조합, Character는 활용형·띄어쓰기 변형을 포착하며 Combined는 두 표현을 결합한다.

{chr(10).join(details)}

## Aspect별 평가

{table(aspect_rows,['aspect','support','macro_f1','accuracy']) if aspect_rows else '해당 없음'}

Aspect Macro F1은 항상 세 클래스 고정, zero_division=0. 특정 클래스가 없는 작은 평가 집합도 포함하므로 표본 수와 함께 해석해야 한다.

## 오류 분석

가장 큰 혼동: {LABELS[a]} → {LABELS[b]}, {cm[a,b]}건.
최대 20개를 혼동 방향, 짧은 문장, 복합 표현 중심으로 선택했다. 다음 분류는 규칙 기반 검토 가설이며 확인된 원인이 아니고 전체 오류 빈도를 대표하지 않는다.

{table(result['errors'],['review_id','truth','prediction','hypothesis'])}

표본 가설 집계: {result['error_hypotheses']}
{manual_notes}
원문 발췌는 Git 제외 경로 models/baseline/{task}/dev_error_samples.json에서 최대 20개 확인 가능하다.

## 재현성 및 한계

선택 모델 재학습 후 Dev 예측 전체 일치; joblib 재로딩 예측 전체 일치.
Train/Dev/Test ID overlap 모두 0, target 결측 0. Test 사용은 검증으로 제한.
{LIMITATION}
TF-IDF는 어순과 장거리 문맥, 반어, 복합 감정 처리가 제한된다. 현재 review_id 검증은 유사 문장·상품 중복까지 제거한다는 뜻이 아니다.
다음 단계: Dev 오류 표본 수동 검토와 희소/중립 클래스 분석. Test는 향후 최종 평가까지 보존한다.
'''
    (OUT/f'{task}_baseline_report.md').write_text(report,encoding='utf-8')
    for name,info in audit.items():
        assert sha(ROOT/'data/model'/name)==info['sha256'],'Input modified'
    (OUT/f'{task}_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    summarize()
    print(task,'saved',model_path,'bytes',model_path.stat().st_size, 'reproducibility PASS',flush=True)

def summarize():
    paths=[OUT/f'{task}_metrics.json' for task in ['overall','aspect']]
    if not all(p.exists() for p in paths): return
    o,a=[json.loads(p.read_text()) for p in paths]
    sections=[('1. 실험 목적','TF-IDF + Logistic Regression의 첫 기준 성능. Dev Macro F1으로만 선택.'),
              ('2. 데이터 구성','Train만 학습, Dev만 평가. Test는 ID/구조 검증에만 사용. 입력 SHA-256 불변.'),
              ('3. Overall Sentiment 실험',comparison(o)),
              ('4. Overall 최종 선택 모델',f"Model {o['selected']} (Dev Macro F1 최대)"),
              ('5. Aspect Sentiment 실험',comparison(a)),
              ('6. Aspect 최종 선택 모델',f"Model {a['selected']} (Dev Macro F1 최대)"),
              ('7. 클래스별 성능','Overall\n\n'+class_table(o['candidates'][o['selected']])+'\n\nAspect\n\n'+class_table(a['candidates'][a['selected']])),
              ('8. Aspect별 성능',table(a['aspect_metrics'],['aspect','support','macro_f1','accuracy'])),
              ('9. 주요 오분류 사례',f"Overall 최대 혼동: {o['largest_confusion']}\n\nAspect 최대 혼동: {a['largest_confusion']}\n\n각 상세 보고서에 최대 20개 오류 ID와 가설을 기록. 원문 표본은 models/baseline 아래 로컬 JSON에만 저장."),
              ('10. Baseline의 한계',LIMITATION+'\n\nAccuracy만으로 판단하지 않는다. 희소 Aspect의 점수는 표본 수와 함께 해석한다. 오류 원인 분류는 자동 가설이며 수동 검토가 필요하다.'),
              ('11. 다음 단계','Dev 오류 분석 및 중립 클래스 개선. Test 평가와 모델 확장은 이번 단계에서 수행하지 않았다.')]
    (OUT/'baseline_summary.md').write_text('# TF-IDF Baseline 결과\n\n'+'\n\n'.join('## '+h+'\n\n'+v for h,v in sections)+'\n',encoding='utf-8')

if __name__=='__main__':
    run()
