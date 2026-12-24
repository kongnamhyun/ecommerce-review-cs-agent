"""Portable Streamlit demo: public aggregates/synthetic examples; no school disk access."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib
import json
import os
import uuid
import streamlit as st
from demo_store import DemoStore,DemoError,CATEGORIES,STATUSES,ranking
from backend_client import BackendConfig,BackendError,GatewayClient
import product_reviews

HERE=Path(__file__).resolve().parent
st.set_page_config(page_title='Review & CS Studio · 시연',page_icon='◈',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
.stApp{background:#f5f7fb;color:#173154}.block-container{max-width:1230px;padding-top:4rem;padding-bottom:3rem}h1{font-size:2rem!important;letter-spacing:-.04em;color:#173154}h2{font-size:1.3rem!important}h3{font-size:1.1rem!important}
[data-testid=stText]{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.7}[data-testid=stVerticalBlockBorderWrapper]{background:#fff;border-radius:14px}button{border-radius:9px!important}details{background:#fff;border-radius:10px}
</style>''',unsafe_allow_html=True)  # Trusted fixed CSS. Never interpolate input/model text.

@st.cache_data(show_spinner=False)
def load_public_data(name,digest):
    allowed={'review_aggregates.json','synthetic_reviews.json','cs_saved_examples.json','demo_policies.json'}
    if name not in allowed:raise ValueError('Unlisted demo asset')
    return json.loads((HERE/'data'/name).read_text(encoding='utf-8'))
def data(name):return load_public_data(name,hashlib.sha256((HERE/'data'/name).read_bytes()).hexdigest())
def backend_config():
    fields=['CS_BACKEND_ENABLED','CS_BACKEND_BASE_URL','CS_BACKEND_APP_TOKEN','CS_BACKEND_TIMEOUT_SECONDS']
    if os.environ.get('CS_BACKEND_ENABLED','').lower()=='false':return BackendConfig(),None
    settings={}
    try:
        for k in fields:
            if k in st.secrets:settings[k]=st.secrets[k]
    except FileNotFoundError:pass
    settings.update({k:os.environ[k] for k in fields if k in os.environ})
    try:return BackendConfig.from_mapping(settings),None
    except BackendError as exc:return BackendConfig(),str(exc)

def display_time(value):
    try:return datetime.fromisoformat(value).astimezone(timezone(timedelta(hours=9))).strftime('%Y-%m-%d %H:%M:%S KST')
    except (ValueError,TypeError):return '시간 형식 확인 필요'

def show_public(item):
    st.caption('문의 ID · '+item['inquiry_id']);st.text(item['question']);st.caption('선택 유형 · '+item['category_label'])
    st.markdown('**'+STATUSES[item['status']]+'**')
    if item['status']!='human_answered':st.info('검토 후 명시적으로 게시된 답변만 이 문의에 표시됩니다.');return
    st.markdown('#### 게시된 답변');st.text(item['reply_text']);st.caption('게시 시각 · '+display_time(item['published_at']))
    if item['citations']:
        with st.expander('게시된 정책 출처'):
            for p in item['citations']:st.caption(p['chunk_id']+' · '+p['title']+' · '+p['version']);st.text(p['text'])

def seller_page():
    bundle = data('review_aggregates.json')
    groups = {f"sample:{g['group_id']}": g for g in bundle['groups']}
    products, malformed = product_reviews.read_products(HERE / 'data' / 'products')
    options = {f"product:{pid}": report['display_name'] for pid, report in products.items()}
    options.update({key: value['display_name'] for key, value in groups.items()})
    labels = list(options.values())
    options = {
        key: f"{label} ({key.split(':', 1)[1]})" if labels.count(label) > 1 else label
        for key, label in options.items()
    }
    selected = st.selectbox('상품', list(options), format_func=options.__getitem__, key='review_group')
    if malformed:
        st.warning('일부 상품의 저장 결과를 읽지 못했어요.')
    if selected.startswith('product:'):
        product_reviews.render(st, products[selected.split(':', 1)[1]])
        return
    st.title('판매자 리뷰 리포트')
    g = groups[selected]
    n = g['review_count']
    cols=st.columns(4)
    values=[('집계 대상',str(n)+'건')]+[(label,str(g['overall_counts'][s])+'건 · '+f"{g['overall_counts'][s]/n:.1%}") for s,label in [('positive','긍정'),('neutral','중립'),('negative','부정')]]
    for col,(label,value) in zip(cols,values):
        with col:
            with st.container(border=True):st.caption(label);st.subheader(value)
    st.caption('전체 감성은 기존 모델 분류 집계입니다. 별점·불량률·정답 확률을 뜻하지 않습니다. 상품명과 리뷰 ID는 포함하지 않았습니다.')
    left,right=st.columns(2)
    for col,sentiment,title in [(left,'positive','긍정 반응이 포착된 속성'),(right,'negative','확인할 부정 의견')]:
        with col:
            with st.container(border=True):
                st.subheader(title);rows=ranking(g['aspects'],sentiment)
                if rows:
                    for row in rows:st.write(('공동 ' if row['tied'] else '')+str(row['rank'])+'위 · '+row['aspect']+' · '+str(row['count'])+'건')
                else:st.info('이 모델 집계에서 탐지된 항목이 없습니다.')
                st.caption('동률은 공동 순위이며 마지막 포함 순위의 동률도 함께 표시합니다.')
    st.subheader('18개 속성의 감성별 고유 리뷰 수')
    st.caption('세로축은 리뷰 건수입니다. 한 리뷰가 여러 속성·감성에 포함될 수 있어 합계를 전체 리뷰 수로 해석하지 마세요.')
    chart={'속성':[x['aspect'] for x in g['aspects']],'긍정':[x['counts']['positive'] for x in g['aspects']],'중립':[x['counts']['neutral'] for x in g['aspects']],'부정':[x['counts']['negative'] for x in g['aspects']]}
    st.bar_chart(chart,x='속성',y=['긍정','중립','부정'],stack=False,color=['#3d8c73','#8a97aa','#c56c4c'])
    with st.expander('전체 속성 집계표'):
        st.dataframe([{'속성':x['aspect'],'언급 리뷰':x['mention_count'],'긍정':x['counts']['positive'],'중립':x['counts']['neutral'],'부정':x['counts']['negative'],'전체 대비 언급 비율':f"{x['mention_count']/n:.1%}"} for x in g['aspects']],hide_index=True,width='stretch')
    with st.expander('공개용 합성 리뷰 예시 · 위 집계의 근거가 아님'):
        st.info('아래 문장은 새로 작성한 가상 예시입니다. 원본 리뷰가 아니며 위 숫자 집계에 포함되지 않았습니다. 이 예시에 대한 새 모델 분석도 하지 않았습니다.')
        for e in data('synthetic_reviews.json')['examples']:st.caption(e['sample_id']+' · 예시 속성: '+', '.join(e['illustrative_aspects']));st.text(e['text'])
    st.caption('이 화면은 기존 저장 결과의 표시 시연입니다. 독립 성능 평가나 자동 리포트 품질 승인이 아닙니다.')

def remote_form(config,config_error):
    st.info('학교 서버 실시간 처리는 아직 연결되지 않았습니다.' if not config.enabled else '게이트웨이 설정이 있습니다. 접속 확인 후에만 새 요청을 보낼 수 있습니다.')
    if config_error:st.warning(config_error)
    st.caption('Cloud에서 학교 서버의 인증 HTTPS 게이트웨이·전용 문의 DB·단일 Qwen worker에 연결해야 합니다. 이 폴더에는 서버 API가 포함되어 있지 않습니다.')
    signature=hashlib.sha256((config.base_url+'|'+config.app_token).encode()).hexdigest()
    client=GatewayClient(config)
    if st.button('학교 서버 접속 확인',key='remote_health',disabled=not config.enabled):
        try:
            ready=client.health();st.session_state['_remote_ready']=signature if ready else None
            if ready:st.success('게이트웨이가 준비 상태를 응답했습니다. 모델 생성 요청은 보내지 않았습니다.')
            else:st.warning('학교 문의 처리 프로그램이 준비되지 않았습니다.')
        except BackendError as exc:st.session_state['_remote_ready']=None;st.error(str(exc))
    ready=config.enabled and st.session_state.get('_remote_ready')==signature
    question=st.text_area('학교 서버에 보낼 합성 문의',key='remote_question',height=130)
    cat=st.selectbox('실시간 문의 유형',list(CATEGORIES),index=4,format_func=lambda x:CATEGORIES[x],key='remote_category')
    attempted=st.session_state.get('_remote_attempt')
    if st.button('문의 접수',key='remote_submit',type='primary',disabled=not ready or bool(attempted)):
        if not question.strip() or len(question)>10000:st.error('합성 문의를 입력해 주세요. 10,000자 초과 입력은 자르지 않습니다.')
        else:
            key=uuid.uuid4().hex;st.session_state['_remote_attempt']={'client_request_id':key,'server':signature,'outcome':'unknown'}
            try:
                receipt=client.submit(question,cat,key);st.session_state['_remote_receipt']=receipt|{'server':signature};st.session_state['_remote_attempt']['outcome']='accepted'
                st.success('학교 서버가 접수 ID를 반환했습니다. 생성 결과를 확인할 때는 상태 조회만 사용합니다.')
            except BackendError as exc:st.error(str(exc))
    receipt=st.session_state.get('_remote_receipt')
    if receipt:
        st.caption('학교 서버 문의 ID · '+receipt['inquiry_id'])
        if st.button('학교 문의 상태 확인',key='remote_status',disabled=not config.enabled or receipt['server']!=signature):
            try:st.session_state['_remote_public']=client.status(receipt['inquiry_id'],receipt['access_token'])
            except BackendError as exc:st.error(str(exc))
        public=st.session_state.get('_remote_public')
        if public and public['inquiry_id']==receipt['inquiry_id'] and receipt['server']==signature:show_public(public)
    elif attempted:st.warning('접수 결과가 불명확합니다. 이미 처리됐을 수 있어 자동 재시도하지 않습니다. 학교 서버에서 이 접수 키를 확인해야 합니다.')
    st.caption('실제 학교 큐의 상담사 검토·게시에는 별도 인증된 학교 화면/API가 필요합니다. 아래 시연 메뉴 전환은 그 권한을 제공하지 않습니다.')

def saved_customer_page(store,mode):
    st.info('저장 결과를 재생하거나 상담사가 직접 답변하는 시연입니다. 새 모델 호출은 없습니다.')
    st.subheader('1. 문의 작성')
    key=st.session_state.setdefault('_local_submission_key',uuid.uuid4().hex)
    cases={c['case_id']:c for c in data('cs_saved_examples.json')['cases']};case=None
    if mode=='저장 결과 시연':
        chosen=st.selectbox('저장된 합성 사례',list(cases),format_func=lambda x:cases[x]['title'],key='saved_case');case=cases[chosen];question=case['question'];st.text(question)
    else:
        question=st.text_area('문의 내용',key='manual_question',height=150)
        st.caption('가상 문의만 작성하고 실제 주문번호·연락처·개인정보는 입력하지 마세요. 이 모드는 모델로 전송하지 않습니다.')
    category=st.selectbox('문의 유형',list(CATEGORIES),index=4,format_func=lambda x:CATEGORIES[x],key='local_category')
    if st.button('문의 접수',type='primary',key='local_submit',disabled=bool(st.session_state.get('_local_receipt'))):
        try:
            if case is None:
                from gemini_client import validate_question
                validate_question(question)
            id=store.submit(question,category,key,case)
        except (DemoError,ValueError) as exc:st.error(str(exc))
        else:st.session_state['_local_receipt']=id;st.session_state['_local_lookup']=id;st.rerun()
    id=st.session_state.get('_local_receipt');public=store.public(id) if id else None
    st.subheader('2. 접수 상태')
    if public:st.caption('문의 ID · '+id);st.info(STATUSES[public['status']])
    else:st.caption('문의를 접수하면 처리 상태가 표시됩니다.')
    st.subheader('3. 게시된 답변')
    if public and public['status']=='human_answered':
        st.text(public['reply_text'])
        with st.expander('답변의 가상 정책 근거'):
            for policy in public['citations']:st.caption(policy['chunk_id']+' · '+policy['title']);st.text(policy['text'])
    else:st.caption('아직 게시된 답변이 없습니다. 검토 중인 초안은 표시하지 않습니다.')
    if id and st.button('새 문의 작성',key='new_local'):
        st.session_state['_local_submission_key']=uuid.uuid4().hex
        for k in ['_local_receipt','_local_lookup','manual_question']:st.session_state.pop(k,None)
        st.rerun()


def remember_customer_mode():
    st.session_state['_customer_mode']=st.session_state['customer_mode']


def customer_page(store,config,config_error):
    st.caption('CUSTOMER DESK')
    st.title('고객 문의',anchor=False)
    st.write('가상 매장에 궁금한 내용을 남기고, 상담사가 게시한 답변을 확인하세요.')
    body=st.container()
    with st.expander('저장 시연·연결 옵션'):
        modes=['기본 문의 작성','저장 결과 시연','합성 문의 · 상담사 직접 시연','새 문의 · 학교 서버 연결']
        mode=st.selectbox('보조 시연 선택',modes,index=modes.index(st.session_state.get('_customer_mode','기본 문의 작성')),key='customer_mode',on_change=remember_customer_mode)
        st.caption('저장 시연과 새 문의 접수는 구분됩니다. 학교 연결은 별도 설정이 필요합니다.')
    with body:
        if mode=='기본 문의 작성':
            from gemini_ui import render
            render(store,data)
        elif mode=='새 문의 · 학교 서버 연결':remote_form(config,config_error)
        else:saved_customer_page(store,mode)


def counselor_page(store):
    st.caption('COUNSELOR WORKSPACE')
    st.title('상담사 검토')
    with st.expander('문의 목록·필터'):
        category=st.selectbox('문의 유형 필터',['all']+list(CATEGORIES),format_func=lambda x:'전체' if x=='all' else CATEGORIES[x],key='agent_filter')
        rows=store.list(None if category=='all' else category)
        lookup={r['inquiry_id']:r for r in rows}
        id=st.selectbox('검토할 문의',list(lookup),format_func=lambda x:x+' · '+lookup[x]['category_label'],key='agent_id') if rows else None
    if not id:st.info('고객 문의 메뉴에서 문의를 먼저 접수해 주세요.');return
    row=store.detail(id);policies=data('demo_policies.json')['policies'];pmap={p['chunk_id']:p for p in policies};result=row.get('gemini_result') or {}
    st.subheader('1. 문의 내용');st.text(row['question']);st.caption('문의 ID · '+id+' · '+row['category_label'])
    st.subheader('2. AI 초안·정책 근거')
    if row['draft']:st.text(row['draft']);st.caption('검토 전 초안입니다. 조건·예외와 표현을 가상 정책에 대조해 주세요.')
    else:st.info('확정할 수 있는 초안이 없어 상담사의 답변이 필요합니다.')
    if result.get('reason'):st.text('확인할 사항: '+result['reason'])
    for cite in result.get('citations',[]):st.caption(cite['chunk_id']+' · '+pmap[cite['chunk_id']]['title']);st.text(cite['quote'])
    if row['provided_policy_ids']:
        with st.expander('제공된 가상 정책 전문'):
            if row['mode']=='stored_replay':st.caption('저장 당시 제공된 정책 목록입니다. 실제 사용 조항과 같다고 단정하지 않습니다.')
            for pid in row['provided_policy_ids']:st.caption(pid+' · '+pmap[pid]['title']);st.text(pmap[pid]['text'])
    with st.expander('처리 정보'):
        st.caption('시연 역할 선택은 실제 로그인·권한 인증이 아닙니다. 실제 고객 발송이나 사람 정답 승인을 기록하지 않습니다.')
        st.caption('모델 처리: '+str(row['engine_route'])+' / '+str(row['engine_status']))
        if row['mode']=='stored_replay':st.caption('저장 Qwen 사례입니다. 배송비 조건·출고/배송 기간의 의미 오류가 발견되어 자동 게시하지 않습니다.')
        if row.get('engine_reason'):st.text(str(row['engine_reason']))
        if result.get('error_code'):st.caption('처리 확인 필요: '+result['error_code']+' · 자동 재호출 없음')
        if result.get('usage'):st.caption('API 보고 토큰 사용량: '+str(result['usage']))
        if row.get('validation_errors'):st.caption('검증 기록: '+str(row['validation_errors']))
    if row['status']=='human_answered':
        st.subheader('3. 검토 확인');st.caption('이미 게시한 문의입니다. 기존 답변은 덮어쓰지 않습니다.')
        st.subheader('4. 답변 게시');st.text(row['reply_text']);return
    prefix='agent_'+id+'_'+str(row['revision'])
    with st.form(prefix+'_form'):
        st.subheader('3. 검토 확인')
        reviewed=st.checkbox('문의 내용과 AI 초안·정책 근거를 검토했습니다',key=prefix+'_reviewed')
        st.subheader('4. 답변 게시')
        reply=st.text_area('답변 내용',value=row['draft'],height=160,key=prefix+'_reply')
        defaults=list(dict.fromkeys(c['chunk_id'] for c in result.get('citations',[])))
        sources=st.multiselect('답변에 연결할 가상 정책',list(pmap),default=defaults,format_func=lambda x:x+' · '+pmap[x]['title'],key=prefix+'_sources',placeholder='검토한 정책 선택')
        publish=st.form_submit_button('답변 게시',type='primary',key=prefix+'_publish')
    if publish:
        try:
            if not reviewed:raise DemoError('문의 내용과 초안·정책 근거의 검토 확인이 필요합니다.')
            store.publish(id,reply,sources,row['revision'],policies,review_acknowledged=reviewed)
        except DemoError as exc:st.error(str(exc))
        else:st.success('고객 화면에 답변을 게시했습니다.');st.rerun()

config,config_error=backend_config();store=DemoStore(st.session_state)
st.sidebar.title('Review & CS Studio')
st.sidebar.caption('PUBLIC DEMO · 공유용 자료만 포함')
menu=st.sidebar.radio('메뉴',['판매자 리뷰 리포트','고객 문의','상담사 검토'],key='main_menu')
st.sidebar.divider();st.sidebar.caption('가상 문의 시연 · 실제 고객 발송 없음')
with st.sidebar.expander('시연 안내'):
    st.caption('문의는 현재 브라우저 세션에만 보존됩니다. 역할 선택은 실제 상담사 인증이 아닙니다.')
    st.caption('학교 서버: '+('설정됨 · 접속 확인 필요' if config.enabled else '미연결'))
if menu=='판매자 리뷰 리포트':seller_page()
elif menu=='고객 문의':customer_page(store,config,config_error)
else:counselor_page(store)
