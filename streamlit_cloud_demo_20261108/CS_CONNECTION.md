# 학교 CS 연결 — 구현된 경계와 남은 작업

## 현재 구조

```text
현재 앱: 공유용 JSON → 세션 시연 큐 → 상담사 시연 게시 → 같은 세션 고객 확인
목표: Cloud Python → 인증 HTTPS gateway → 학교의 새 전용 문의 DB/단일 worker → localhost Qwen
                                      ↑ 학교의 인증된 상담사 검토·게시
```

기존 학교 프로그램은 Streamlit/SQLite·CLI worker·전용 localhost Ollama 구조다. 그 DB·가중치·Ollama 실행기·학교 절대 경로는 이 폴더에 없다. Cloud의 localhost는 Cloud 자신이며 학교 서버가 아니다. SSH 연결 상태나 VS Code 포트 전달이 Cloud→학교 연결을 자동 제공하지 않는다. Cloud가 학교 파일/기존 문의 DB를 직접 마운트하거나 Ollama raw 포트를 직접 호출하는 구조도 아니다.

## 이번에 준비한 것

- 세션 시연용 세 메뉴와 공개 데이터, 기본 비활성 고객 API 클라이언트.
- HTTPS/런타임 인증 설정, 명시적 health/POST/GET, 접수 키/불명확 결과의 무재시도 처리.
- 서버 응답의 고객 공개 필드만 허용. 게시 전 답변/출처 또는 내부 draft 필드가 오면 채택 거부.
- 접수 반환의 문의별 access_token은 서버 세션에만 저장하고 화면/파일/URL에 쓰지 않는다. 조회는 그 토큰으로만 요청한다.

## 학교 쪽에서 해야 할 것 — 미구현

1. 학교 관리자의 허용 범위에서 Cloud가 도달할 인증 HTTPS gateway와 DNS/TLS/접속 경로를 마련한다. 새 방화벽/공개 터널/배포를 이번에 실행하지 않았다.
2. gateway가 기존 CS 처리 로직을 **새 전용 시연 DB**에 연결하고 문의 저장→단일 worker→원래 결과 저장→상담사 검토를 관리한다. 기존 사용자 DB를 인터넷 시연 큐로 바꾸지 않는다.
3. gateway에서 앱 토큰의 권한·요청 제한·생성 예산·최대 길이·idempotency·timeout/중단 복구·문의별 소유권을 검증한다. 유형은 메타데이터로만 저장하고 현재 엔진의 본문 검색/프롬프트/판정을 바꾸지 않는다.
4. 실제 상담사의 인증/역할/게시 권한을 구현하거나 기존 학교의 비공개 상담사 화면을 권한 있는 담당자만 사용하게 연결한다. Cloud의 누구나 누를 수 있는 메뉴를 권한으로 취급하지 않는다.
5. 서버는 원래 engine answer도 검토 대기로 보존한다. 고객 GET은 명시적 상담사 게시가 끝난 답변/출처만 반환한다. 초안·오류·raw·검색 로그·다른 문의 목록은 주지 않는다.
6. 실제 endpoint/권한/스키마가 결정되면 아래 제안 계약과 클라이언트를 대조하고, 새 합성 문의로 end-to-end·접근권한·중복/중단·게시 확인을 별도로 수행한다. 이번 준비본의 모의 응답 검사는 실제 학교 API 연결 검증이 아니다.

## 제안 API 계약 — 현재 서버에 존재하지 않음

모든 경로는 `CS_BACKEND_BASE_URL` 아래의 예시다. 요청은 Cloud Python에서 보내므로 브라우저 CORS 설정만으로 이 연결을 해결하는 구조가 아니다.

### GET /v1/demo/health

앱용 Bearer 인증. 생성 요청 없이 준비 상태만 반환한다.

```json
{"contract_version":"1","ready":true}
```

### POST /v1/demo/inquiries

앱용 Bearer 인증, `Idempotency-Key`에32자리 접수 키. 내용:

```json
{
  "question":"새 합성 질문 본문 전체",
  "category_id":"other",
  "category_label":"기타·잘 모르겠음",
  "category_source":"user_selected",
  "taxonomy_version":"cs-inquiry-category-v1",
  "client_request_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "synthetic_demo":true
}
```

서버는 사용자 값만 믿고 권한/생성 예산을 넓히지 않는다. 본문을 조용히 자르지 않고 엔진의 토큰 예산을 확인한다. 같은 접수 키/같은 요청에는 같은 문의를 반환하며 내용 충돌은 거부한다. timeout 후 자동 POST 재시도는 하지 않는다. 서버가 접수 키로 불명확한 요청을 확인하는 운영 절차/조회 endpoint는 추가로 정해야 한다.

응답은 `inquiry_id`, `status`, `access_token` 세 필드다. access_token은 서버가 생성한 문의별 조회 권한이며 실제 값을 문서/예시 파일에 넣지 않았다.

### GET /v1/demo/inquiries/{inquiry_id}

해당 문의의 access_token Bearer 인증. 공개 응답은 다음7필드만 허용한다.

```json
{
  "inquiry_id":"demo_example",
  "status":"queued_review",
  "question":"합성 질문 본문",
  "category_label":"기타·잘 모르겠음",
  "reply_text":null,
  "citations":[],
  "published_at":null
}
```

상태는 queued_engine/processing/queued_review/queued_human/human_answered이다. 앞의4개 상태에서는 reply_text/published_at=null, citations=[]이어야 한다. auto_answered를 바로 고객 공개하는 원본 engine projection을 이 endpoint에 연결하지 않는다.

human_answered일 때만 비어 있지 않은 게시 reply_text·published_at과 게시 출처를 반환한다. 출처 각 항목은 `chunk_id,title,version,text,conditions`만 둔다. 원래 engine raw/초안/내부 사유나 여분 필드가 들어오면 클라이언트가 계약 오류로 처리한다. 실제 학교 인증/토큰 발급·저장·게시 권한을 이 명세만으로 구현했다고 주장하지 않는다.
