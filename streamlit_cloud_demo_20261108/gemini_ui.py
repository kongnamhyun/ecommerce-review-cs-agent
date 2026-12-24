"""Explicit access-code-gated Gemini mode. No backend/model call on rerun or import."""
import os
import sqlite3
import uuid
import streamlit as st
from demo_store import CATEGORIES,DemoError
from gemini_client import SETTING_KEYS,GeminiConfig,GeminiError,AccessDenied,BudgetLedger,GeminiDemoService,validate_question,valid_id


def read_config():
    flag=os.environ.get('GEMINI_DEMO_ENABLED')
    if flag is not None and flag.lower()!='true':return GeminiConfig(),None
    values={}
    try:
        enabled=flag if flag is not None else st.secrets.get('GEMINI_DEMO_ENABLED',False)
        if str(enabled).lower()!='true':return GeminiConfig(),None  # Do not read any key/code while off.
        for key in SETTING_KEYS:
            if key in st.secrets:values[key]=st.secrets[key]
    except FileNotFoundError:
        if flag is None:return GeminiConfig(),None
    values.update({k:os.environ[k] for k in SETTING_KEYS if k in os.environ})
    try:return GeminiConfig.from_mapping(values),None
    except GeminiError as exc:return GeminiConfig(),str(exc)


def _load_example(question):
    st.session_state['gemini_question']=question


def _request_key():
    attempt=st.session_state.get('_gemini_attempt')
    if attempt:return attempt.get('request_id')  # Never replace the identity of an existing attempt.
    request=st.session_state.get('_gemini_request')
    if not valid_id(request):
        request=uuid.uuid4().hex;st.session_state['_gemini_request']=request
    return request


def render(store,data):
    config,error=read_config()
    session=st.session_state.setdefault('_gemini_session',uuid.uuid4().hex)
    request=_request_key()
    if st.session_state.pop('_gemini_clear_code',False):st.session_state.pop('gemini_code',None)
    if st.session_state.pop('_gemini_reset_question',False):
        st.session_state['gemini_question']=''
    authorized=config.session_authorized(session,st.session_state.get('_gemini_access'))
    if not authorized:
        st.subheader('시연 접속')
        st.caption('접속 코드를 확인한 뒤 가상 문의를 작성할 수 있습니다.')
        if not config.enabled:st.info('현재 새 문의 접수 기능이 꺼져 있습니다. 저장 시연은 아래 보조 옵션에서 확인할 수 있습니다.')
        code=st.text_input('시연 접속 코드',type='password',key='gemini_code',disabled=not config.enabled)
        if st.button('시연 시작',key='gemini_start',type='primary',disabled=not config.enabled or st.session_state.get('_gemini_bad_codes',0)>=5):
            try:grant=config.start_session(code,session)
            except AccessDenied:
                st.session_state['_gemini_bad_codes']=st.session_state.get('_gemini_bad_codes',0)+1
                st.session_state['_gemini_notice']='접속 코드가 올바르지 않습니다.'
            else:st.session_state['_gemini_access']=grant
            st.session_state['_gemini_clear_code']=True;st.rerun()
        if st.session_state.get('_gemini_notice'):st.warning(st.session_state.pop('_gemini_notice'))
        if st.session_state.get('_gemini_bad_codes',0)>=5:st.warning('이 세션의 접속 확인 시도 한도에 도달했습니다.')
        with st.expander('시연 안내'):
            st.caption('가상 정책에 대한 문의 시연입니다. 실제 고객 발송은 하지 않습니다.')
            if error:st.warning(error)
        return
    st.caption('시연 접속이 확인되었습니다. 가상의 상황으로 문의해 주세요.')
    policies=data('demo_policies.json')['policies'];service=None
    try:service=GeminiDemoService(config,BudgetLedger())
    except (sqlite3.Error,OSError,GeminiError):st.error('문의 접수 준비에 문제가 있습니다. 잠시 후 상태를 확인해 주세요.')
    attempt=st.session_state.get('_gemini_attempt')
    st.subheader('1. 문의 작성')
    if not attempt:
        question=st.text_area('문의 내용',key='gemini_question',height=155,placeholder='예: 시연 매장에서 출고 전 취소를 요청하려면 어떻게 하나요?')
        st.caption('입력한 가상 문의는 Gemini로 전송됩니다. 실제 주문번호·연락처·이름·주소 등 개인정보는 입력하지 마세요.')
        with st.expander('예시 불러오기'):
            cases={c['case_id']:c for c in data('cs_saved_examples.json')['cases']}
            chosen=st.selectbox('불러올 예시',list(cases),index=None,format_func=lambda x:cases[x]['title'],placeholder='예시를 선택하세요',key='gemini_example')
            st.button('선택한 예시 불러오기',key='gemini_load_example',disabled=chosen is None,on_click=_load_example,args=(cases[chosen]['question'] if chosen else '',))
            st.caption('불러온 문장을 문의 내용에서 수정할 수 있습니다.')
        cat=st.selectbox('문의 유형',list(CATEGORIES),index=4,format_func=lambda x:CATEGORIES[x],key='gemini_category')
        if st.button('문의 접수',key='gemini_submit',type='primary',disabled=service is None):
            try:
                if not config.session_authorized(session,st.session_state.get('_gemini_access')):raise AccessDenied('시연 접속 코드를 다시 확인해 주세요.')
                validate_question(question)
                id=store.submit_gemini(question=question,category_id=cat,request_id=request)
            except (GeminiError,DemoError) as exc:st.error(str(exc))
            else:
                st.session_state['_gemini_attempt']={'inquiry_id':id,'request_id':request}
                with st.spinner('문의 접수 중입니다…'):
                    try:
                        result=service.generate(question,config.instructor_code,session,request)
                        store.apply_gemini(id,result,[p['chunk_id'] for p in policies])
                    except (GeminiError,sqlite3.Error,OSError):
                        store.apply_gemini(id,{'request_id':request,'status':'unknown','draft':None,'citations':[],'error_code':'quota_or_storage_or_request_not_confirmed'},[])
                st.rerun()
    else:st.text(store.public(attempt['inquiry_id'])['question'])
    attempt=st.session_state.get('_gemini_attempt')
    st.subheader('2. 접수 상태')
    if not attempt:st.caption('문의를 접수하면 처리 상태가 표시됩니다.')
    else:
        id=attempt['inquiry_id']
        if st.button('접수 상태 확인',key='gemini_recover',disabled=service is None or not valid_id(attempt.get('request_id'))):
            try:
                result=service.recover(session,attempt['request_id'])
                if result:store.apply_gemini(id,result,[p['chunk_id'] for p in policies])
            except (GeminiError,sqlite3.Error,OSError):st.warning('접수 상태를 확인하지 못했습니다. 새 문의로 다시 접수하지 말고 잠시 후 확인해 주세요.')
        public=store.public(id);st.caption('문의 ID · '+id)
        st.info({'processing':'처리 중','queued_review':'상담사 검토 대기','queued_human':'상담사 답변 대기','human_answered':'답변 게시 완료'}[public['status']])
    st.subheader('3. 게시된 답변')
    if attempt and public['status']=='human_answered':
        st.text(public['reply_text'])
        if public['citations']:
            with st.expander('답변의 가상 정책 근거'):
                for policy in public['citations']:st.caption(policy['chunk_id']+' · '+policy['title']);st.text(policy['text'])
    else:st.caption('아직 게시된 답변이 없습니다. 검토 중인 초안은 표시하지 않습니다.')
    if attempt and st.button('새 문의 작성',key='gemini_new'):
        st.session_state['_gemini_request']=uuid.uuid4().hex;st.session_state.pop('_gemini_attempt',None);st.session_state['_gemini_reset_question']=True;st.rerun()
    with st.expander('시연 안내·처리 정보'):
        st.caption('가상 문의 내용과 가상 정책만 Gemini에 전달합니다. 코드·기존 Qwen 답변·리뷰는 전송하지 않습니다. 인용 일치는 의미 정확성 승인이 아닙니다.')
        if service:
            counts=service.ledger.counts(session)
            st.caption(f"일일 사용 {counts['daily_used']} / {config.daily_limit}회 · 세션 {counts['session_used']} / {config.session_limit}회. 실패도 차감하며 자동 재시도하지 않습니다.")
        st.caption('새 Cloud 컨테이너에서는 호출 장부가 초기화될 수 있습니다. 절대 비용 한도는 별도 영속 장부·제공자 제한이 필요합니다. 세션 종료 후 문의 보존은 보장하지 않습니다.')
        if st.button('접속 종료',key='gemini_logout'):
            st.session_state.pop('_gemini_access',None);st.session_state['_gemini_clear_code']=True;st.rerun()
