"""Browser-session-only demonstration queue. No database or original project imports."""
import hashlib
import json
import re
from datetime import datetime,timezone
import uuid

CATEGORIES={'shipping':'배송','order_payment':'주문·결제','cancel_return_refund':'취소·교환·반품·환불','product':'상품 문의','other':'기타·잘 모르겠음'}
TAXONOMY='cs-inquiry-category-v1'
STATUSES={'queued_engine':'AI 처리 대기','processing':'AI 처리 중','queued_review':'상담사 검토 대기','queued_human':'상담사 답변 대기','human_answered':'답변 게시 완료'}
class DemoError(ValueError):pass

def now():return datetime.now(timezone.utc).isoformat()
def fingerprint(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def ranking(aspects,sentiment,limit=3):
    rows=sorted([{'aspect':x['aspect'],'count':x['counts'][sentiment]} for x in aspects if x['counts'][sentiment]>0],key=lambda x:(-x['count'],x['aspect']))
    if not rows:return []
    cutoff=rows[min(limit,len(rows))-1]['count'];ranks={};result=[]
    for i,r in enumerate(rows,1):
        ranks.setdefault(r['count'],i)
        if r['count']>=cutoff:result.append(r|{'rank':ranks[r['count']],'tied':sum(x['count']==r['count'] for x in rows)>1})
    return result

class DemoStore:
    def __init__(self,state):
        self.state=state;state.setdefault('_demo_queue',{});state.setdefault('_demo_tokens',{})
    def submit(self,question,category_id,submission_key,case=None):
        if category_id not in CATEGORIES or not isinstance(question,str) or not question.strip():raise DemoError('문의 내용과 유형을 확인해 주세요.')
        if len(question)>10000:raise DemoError('시연 입력 한도를 넘었습니다. 원문을 자동으로 자르지 않았습니다.')
        key=fingerprint({'question':question,'category':category_id,'case':case['case_id'] if case else None})
        previous=self.state['_demo_tokens'].get(submission_key)
        if previous:
            if previous['fingerprint']!=key:raise DemoError('이미 사용한 접수 키입니다. 새 문의 작성을 선택해 주세요.')
            return previous['inquiry_id']
        id='DEMO-'+uuid.uuid4().hex[:12].upper();route=case['engine_route'] if case else None
        self.state['_demo_queue'][id]={'inquiry_id':id,'question':question,'category_id':category_id,'category_label':CATEGORIES[category_id],'category_source':'user_selected','taxonomy_version':TAXONOMY,
            'status':'queued_review' if route=='answer' else 'queued_human','mode':'stored_replay' if case else 'manual_demo','source_case_id':case['case_id'] if case else None,
            'engine_route':route,'engine_status':case['engine_status'] if case else 'not_executed','engine_reason':case['engine_reason'] if case else 'manual_demo',
            'draft':case['saved_draft'] if case and route=='answer' else '', 'provided_policy_ids':case['provided_policy_ids'] if case else [],'validation_errors':case['validation_errors'] if case else [],
            'revision':1,'created_at':now(),'reply_text':None,'citations':[],'published_at':None,'history':[{'event':'demo_received','at':now(),'real_customer_delivery':False}]}
        self.state['_demo_tokens'][submission_key]={'fingerprint':key,'inquiry_id':id};return id
    def public(self,id):
        row=self.state['_demo_queue'].get(id)
        if not row:return None
        result={k:row[k] for k in ['inquiry_id','question','category_label','status','created_at']}
        posted=row['status']=='human_answered'
        result.update(reply_text=row['reply_text'] if posted else None,citations=row['citations'] if posted else [],published_at=row['published_at'] if posted else None)
        return result
    def list(self,category=None):return [r for r in reversed(list(self.state['_demo_queue'].values())) if category is None or r['category_id']==category]
    def detail(self,id):return self.state['_demo_queue'][id]
    def publish(self,id,reply,policy_ids,expected_revision,policies,review_acknowledged=False):
        row=self.detail(id)
        if row['status']=='human_answered' or row['revision']!=expected_revision:raise DemoError('이미 게시됐거나 수정 버전이 달라졌습니다. 다시 확인해 주세요.')
        if row['mode']=='gemini_demo' and not review_acknowledged:raise DemoError('Gemini 초안과 근거를 검토했다는 확인이 필요합니다.')
        if not isinstance(reply,str) or not reply.strip():raise DemoError('빈 답변은 게시할 수 없습니다.')
        lookup={p['chunk_id']:p for p in policies}
        if len(policy_ids)!=len(set(policy_ids)) or not set(policy_ids)<=set(lookup):raise DemoError('선택한 가상 정책 출처를 확인해 주세요.')
        row.update(status='human_answered',reply_text=reply.strip(),citations=[lookup[x].copy() for x in policy_ids],published_at=now(),revision=row['revision']+1)
        row['history'].append({'event':'explicit_demo_publication','at':now(),'actor':'DEMO_COUNSELOR','real_customer_delivery':False,'verified_human_approval':False,'review_acknowledged':bool(review_acknowledged)})

    def submit_gemini(self,question,category_id,request_id):
        if not isinstance(request_id,str) or re.fullmatch('[0-9a-f]{32}',request_id) is None:raise DemoError('접수 식별값이 올바르지 않습니다. 기존 접수 상태를 확인한 뒤 새 문의를 작성해 주세요.')
        id=self.submit(question=question,category_id=category_id,submission_key='gemini:'+request_id,case=None)
        row=self.detail(id)
        if row['mode']!='gemini_demo':
            row.update(mode='gemini_demo',status='processing',engine_status='pending',engine_reason=None,draft='',provided_policy_ids=[],gemini_request_id=request_id,gemini_result=None,model_provider='Gemini',model_name='gemini-3.5-flash-lite')
        return id
    def apply_gemini(self,id,result,policy_ids):
        row=self.detail(id)
        if row['mode']!='gemini_demo' or result['request_id']!=row['gemini_request_id']:raise DemoError('다른 Gemini 요청의 결과를 연결하지 않습니다.')
        if row.get('gemini_result')==result:return
        row['gemini_result']=result;row['provided_policy_ids']=list(policy_ids)
        if row['status']=='human_answered':return  # Preserve any late result privately, never overwrite publication.
        if result['status']=='pending':return
        row.update(status='queued_review' if result['status']=='answer' else 'queued_human',engine_route=result['status'] if result['status'] in ['answer','handoff'] else None,
            engine_status='gemini_output_checked' if result['status'] in ['answer','handoff'] else 'gemini_failed_or_unknown',engine_reason=result.get('reason') or result.get('error_code'),
            draft=result['draft'] or '',revision=row['revision']+1)
        row['history'].append({'event':'gemini_result_retained_for_review','at':now(),'automatic_publication':False})
