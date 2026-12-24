"""Optional HTTPS gateway contract client; school gateway is not implemented here."""
from dataclasses import dataclass,field
import ipaddress
import json
import re
from urllib.parse import urlsplit
from urllib.request import Request,build_opener,HTTPRedirectHandler,ProxyHandler
from urllib.error import URLError,HTTPError
from demo_store import CATEGORIES,TAXONOMY

class BackendError(ValueError):pass

@dataclass(frozen=True)
class BackendConfig:
    enabled:bool=False
    base_url:str=''
    app_token:str=field(default='',repr=False)
    timeout:int=10
    @classmethod
    def from_mapping(cls,m):
        enabled=str(m.get('CS_BACKEND_ENABLED','false')).lower()=='true'
        if not enabled:return cls()
        url=str(m.get('CS_BACKEND_BASE_URL','')).rstrip('/');token=str(m.get('CS_BACKEND_APP_TOKEN',''))
        p=urlsplit(url)
        if p.scheme!='https' or not p.hostname or p.username or p.password or p.query or p.fragment:raise BackendError('인증된 HTTPS 게이트웨이 설정을 확인해 주세요.')
        if p.hostname.lower()=='localhost' or p.hostname.lower().endswith(('.local','.localhost')):raise BackendError('Cloud에서 접근할 수 있는 HTTPS 게이트웨이가 필요합니다.')
        try:address=ipaddress.ip_address(p.hostname)
        except ValueError:address=None
        if address is not None and not address.is_global:raise BackendError('Cloud에서 접근할 수 있는 승인된 HTTPS 주소가 필요합니다.')
        if not token or '\n' in token or '\r' in token:raise BackendError('런타임 인증 설정이 필요합니다. 비밀값을 파일에 넣지 마세요.')
        try:timeout=int(m.get('CS_BACKEND_TIMEOUT_SECONDS',10))
        except (ValueError,TypeError):raise BackendError('연결 제한 시간 설정을 확인해 주세요.') from None
        if timeout<1 or timeout>30:raise BackendError('연결 제한 시간은1~30초 범위입니다. 생성은 학교 worker가 비동기로 처리해야 합니다.')
        return cls(True,url,token,timeout)

class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):raise BackendError('게이트웨이 주소가 변경되었습니다. 인증 정보를 전달하지 않고 중지했습니다.')

class GatewayClient:
    def __init__(self,config):self.config=config
    def _request(self,method,path,token,payload=None):
        if not self.config.enabled:raise BackendError('학교 서버가 연결되지 않았습니다. 요청을 보내지 않았습니다.')
        data=None if payload is None else json.dumps(payload,ensure_ascii=False,separators=(',',':')).encode()
        request=Request(self.config.base_url+path,data=data,method=method,headers={'Authorization':'Bearer '+token,'Content-Type':'application/json','Accept':'application/json'})
        if payload is not None:request.add_header('Idempotency-Key',payload['client_request_id'])
        try:
            with build_opener(NoRedirects(),ProxyHandler({})).open(request,timeout=self.config.timeout) as response:
                body=response.read(2_000_001)
            if len(body)>2_000_000:raise BackendError('서버 응답 크기가 계약을 넘었습니다. 원응답을 표시하지 않습니다.')
            result=json.loads(body)
            if not isinstance(result,dict):raise BackendError('서버 응답 계약을 확인할 수 없습니다.')
            return result
        except BackendError:raise
        except HTTPError as exc:raise BackendError('학교 서버가 요청을 허용하지 않았습니다. 접수 여부를 확인해 주세요. HTTP '+str(exc.code)) from None
        except (URLError,OSError,TimeoutError):raise BackendError('응답을 확인하지 못했습니다. 이미 접수됐을 수 있어 자동 재시도하지 않습니다.') from None
        except (ValueError,UnicodeError):raise BackendError('서버 응답 형식이 맞지 않습니다. 원응답을 표시하지 않습니다.') from None
    def health(self):
        r=self._request('GET','/v1/demo/health',self.config.app_token)
        if set(r)!={'contract_version','ready'} or r['contract_version']!='1' or type(r['ready']) is not bool:raise BackendError('예정된 CS 게이트웨이 계약과 다릅니다.')
        return r['ready']
    def submit(self,question,category_id,key):
        if not isinstance(question,str) or not question.strip() or len(question)>10000:raise BackendError('시연 질문을 확인해 주세요. 10,000자 초과 입력은 자동으로 자르지 않습니다.')
        if category_id not in CATEGORIES or not re.fullmatch('[0-9a-f]{32}',key):raise BackendError('문의 식별값과 유형을 확인해 주세요.')
        r=self._request('POST','/v1/demo/inquiries',self.config.app_token,{'question':question,'category_id':category_id,'category_label':CATEGORIES[category_id],'category_source':'user_selected','taxonomy_version':TAXONOMY,'client_request_id':key,'synthetic_demo':True})
        if set(r)!={'inquiry_id','status','access_token'} or not valid_id(r['inquiry_id']) or r['status'] not in ['queued_engine','processing','queued_review','queued_human','human_answered'] or not isinstance(r['access_token'],str) or not r['access_token']:raise BackendError('접수 응답 계약이 맞지 않습니다. 접수됐을 수 있어 반복 제출하지 않습니다.')
        return r
    def status(self,id,access_token):
        if not valid_id(id):raise BackendError('문의 ID가 잘못되었습니다.')
        r=self._request('GET','/v1/demo/inquiries/'+id,access_token)
        fields={'inquiry_id','status','question','category_label','reply_text','citations','published_at'}
        if set(r)!=fields or r['inquiry_id']!=id or r['status'] not in ['queued_engine','processing','queued_review','queued_human','human_answered']:raise BackendError('고객 공개 응답 계약과 다릅니다. 내부 초안은 표시하지 않습니다.')
        if not isinstance(r['question'],str) or not isinstance(r['category_label'],str) or not isinstance(r['citations'],list):raise BackendError('고객 응답 형식이 맞지 않습니다.')
        if r['status']!='human_answered' and (r['reply_text'] is not None or r['citations'] or r['published_at'] is not None):raise BackendError('게시 전 비공개 값이 포함되어 응답을 채택하지 않았습니다.')
        if r['status']=='human_answered':
            if not isinstance(r['reply_text'],str) or not r['reply_text'].strip() or not isinstance(r['published_at'],str):raise BackendError('게시 답변 형식이 맞지 않습니다.')
        for citation in r['citations']:
            if not isinstance(citation,dict) or set(citation)!={'chunk_id','title','version','text','conditions'} or not all(isinstance(citation[k],str) for k in ['chunk_id','title','version','text']) or not isinstance(citation['conditions'],list) or not all(isinstance(x,str) for x in citation['conditions']):raise BackendError('공개 출처 형식이 맞지 않습니다.')
        return r

def valid_id(value):return isinstance(value,str) and re.fullmatch('[A-Za-z0-9_-]{1,80}',value) is not None
