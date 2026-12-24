# Train/Dev 원본 라벨 및 구간 연결 감사
검토일: 2026-09-19. 재현 코드: audit_labels.py. 집계: label_match_summary.csv, aspect_class_support.csv, label_audit_summary.json.

## 범위와 필터
기존 aspect_sentiment_train/dev.csv의 review_id와 overall_sentiment_train/dev.csv의 ID 열만으로 허용 집합을 먼저 고정했다. Train 13,950개, Dev 1,550개, 교집합 0이다. 총 15,500개로 기존 AI Hub Training 리뷰 수와 일치한다. 기존 split을 다시 생성하지 않았다.

통합 processed CSV는 byte 단위 CSV record 경계를 확인한 다음 첫 review_id가 허용 집합에 있는 record만 decode/parse했다. 제외된 Test 리뷰의 텍스트 필드는 분석 객체에 적재하지 않았다. Training 라벨 ZIP만 열고 허용 ID를 필터했다. Validation ZIP, Test CSV 및 Test 오류 사례는 분석하지 않았다. 보존용 SHA-256은 불투명 byte 해시이며 Test 원문 분석과 구분된다. Train/Test·Dev/Test 교집합 0은 기존 verification.json을 재사용했다.

## 실제 구조와 대응
- review_dataset: review_id, review_text, product_name, domain, category, review_score, review_date, sentiment, split.
- review_aspects: review_id, aspect, aspect_text, aspect_sentiment, split.
- model Aspect: review_id, aspect, aspect_text, aspect_sentiment, split, model_split.
- 원본 최상위: 리뷰 객체 배열. Index → 문자열 review_id; RawText → review_text.
- 리뷰 Aspects 배열의 Aspect → aspect, SentimentText → aspect_text, SentimentPolarity → aspect_sentiment. SentimentWord는 원본에 있으나 현재 CSV에서는 사용하지 않는다.
- 원본 리뷰에는 Domain, MainCategory, ProductName, ReviewScore, Syllable, Word, RDate, GeneralPolarity도 존재한다.
- 원본 Aspect key는 Aspect, SentimentText, SentimentWord, SentimentPolarity이며 start/end 위치 필드는 없다.
- 원본 감성 1/0/-1 → positive/neutral/negative. 모델 ID는 negative=0, neutral=1, positive=2로 별개다. 숫자 의미를 혼동하지 않는다.
- RawText와 CSV review_text는 선택된 15,500개에서 완전 일치한다. 원본 aspect tuple과 processed 및 model tuple의 다중집합도 완전 일치한다.
- 기존 전처리는 RawText/SentimentText를 그대로 저장한다. ID strip, 날짜 형식 변환과 감성 표준화를 한다. 원천 XLSX 대조용 공백 축약은 저장 텍스트를 바꾸지 않는다.

18개 속성: 가격, 기능, 길이, 냄새, 두께, 디자인, 마감, 무게, 사이즈, 색상, 소재, 신축성, 제품구성, 착용감, 촉감, 품질, 핏, 활용성.

## 표현 매칭 결과
Python 문자열의 Unicode code point 기준, 0-based [start,end)로 정의했다. 겹쳐 등장하는 동일 문자열도 occurrence로 센다. 둘 이상 일치하면 첫 위치를 고르지 않는다.

|항목|Train|Dev|
|---|---:|---:|
|Aspect 행|50,407|5,494|
|정확히 한 번 일치|49,799|5,441|
|정확히 둘 이상 일치|73|3|
|정확 불일치|535|50|
|결측·빈 표현|0|0|
|공백 축약 후 한 번 일치|50,205|5,485|
|공백 축약 후 둘 이상 일치|74|3|
|공백 축약 후 불일치|128|6|
|공백 정규화로 복구된 불일치 행|407|44|

공백 정규화는 re.sub(r'\s+', ' ', text).strip()를 원문·표현 양쪽에 적용한 별도 진단이다. 정규화된 좌표는 원문 좌표가 아니다. Dev에서 불일치 2개와 다중 일치 2개, 총 4개 소수 사례만 내부 확인했다. 공백 반복 차이와 동일 표현 반복을 확인했지만 남은 모든 불일치의 원인을 이 표본으로 일반화하지 않는다. 원문 사례 파일 및 공개 보고서의 원문은 생성하지 않았다.

## 반복·중첩·감성 충돌
|항목|Train|Dev|
|---|---:|---:|
|Aspect 행이 여러 개인 리뷰|13,950|1,550|
|서로 다른 Aspect가 여러 개인 리뷰|13,404|1,485|
|같은 Aspect가 반복된 (review,aspect) 그룹|5,790|588|
|그 반복을 포함한 리뷰|4,909|499|
|같은 Aspect에 둘 이상 감성인 그룹|1,511|165|
|그 감성 혼재를 포함한 리뷰|1,412|153|
|같은 Aspect에 positive와 negative가 함께 있는 그룹|921|103|
|그 긍정·부정 혼재를 포함한 리뷰|879|97|
|겹치는 구간의 행 쌍|1,951|222|
|겹침에 참여한 Aspect 행|3,015|364|
|겹침이 있는 리뷰|1,339|165|
|동일 구간에 여러 Aspect인 행 쌍|0|0|
|Aspect 라벨 없는 리뷰|0|0|

중첩 집계는 정확히 한 번 일치하는 행 사이의 교집합 길이가 양수인 경우만 센다. 동일 구간은 포함하도록 정의했으나 실제 0이며, 위 중첩은 모두 부분 겹침 또는 포함 관계다. 다중 일치/불일치 행은 위치 확정이 불가능해 이 통계에서 제외했으므로 전체 중첩 규모의 하한이다. 위치와 무관하게 (review_id, aspect_text)가 동일하면서 서로 다른 Aspect가 붙은 그룹도 Train/Dev 모두 0이었다. 완전 중복 model 행도 0이다.

neutral은 주어진 감정표현에 붙인 감성값이다. 미언급은 annotation의 존재 여부에 관한 별도 상태다. O 태그와 neutral도 다르다. 라벨이 없다고 모든 속성이 확실히 미언급이라는 음성 정답으로 만들면 안 된다. 본 범위에는 Aspects가 빈 리뷰가 없으므로 빈 배열의 공식 의미를 데이터에서 추론할 수 없다. 같은 속성의 positive와 negative를 합쳐 neutral로 바꾸지 않는다.

## 구간 학습 데이터 구축 가능성
정확 단일 매칭 행은 원문 offset 후보를 자동 산출할 수 있지만, 문자열 일치 자체가 모든 주석 의도의 검증을 뜻하지는 않는다. 중첩 1,951/222쌍 때문에 단일 토큰당 한 라벨을 주는 평면 BIO는 정보를 손실할 수 있다. span 기반 다중 라벨 또는 속성별 태깅 등 별도 표현을 검토해야 한다.

공백 복구에는 정규화 문자열의 각 문자에 원문 [start,end) 역매핑을 보존한다. 공백 run을 한 칸으로 바꿀 때 원문 run 전체 범위를 기록하고, 매칭 후 역변환·원문 substring 확인을 수행한다. 원문 해시, 변환 버전, raw/normalized 구간, exact/normalized/ambiguous/unmatched 상태를 별도 보존한다. tokenizer offset_mapping을 연결할 때 Unicode 문자 위치와 byte/token 위치를 구분한다.

다중 위치는 모든 후보를 보존하고 adjudication 대상으로 둔다. 불일치에 fuzzy matching을 쓰더라도 후보 제안에만 사용한다. 평가 대상과 위치 확정 가능 비율을 함께 보고하며 unresolved 행을 조용히 삭제하지 않는다. 이번에는 BIO 파일이나 추출 학습 데이터를 만들지 않았다.

## 공식 설명과의 차이
공식 AI Hub 페이지는 KLUE-BERT 공유 encoder, 속성·감성별 별도 예측층과 CRF, 두 손실을 결합하는 token/span 태깅 및 BIO 전처리를 설명한다. 대분류 속성으로 평가한다는 설명도 있어 본 여성의류 18개 범주와 동일 평가인지 확인이 필요하다. 이번에는 웹 설명만 확인했으며 공식 다운로드 구현 및 겹침 처리 코드는 확인하지 않았다. [AI Hub 공식 설명](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71603)

|방식|입력|출력·평가 단위|
|---|---|---|
|현재 encoder|gold aspect + gold aspect_text|주어진 Aspect 행의 감성|
|공식 설명|원문|토큰/구간별 속성 및 감성|
|제안 LLM B|원문 + 고정 지시문|속성·근거·감성 목록|

입력 정보, 분류 범주, split과 평가 단위를 맞추기 전에는 F1 숫자로 직접 순위를 매기지 않는다.

상품 ID 열은 없고 product_name 결측은 1개, review_date 결측은 0이다(Train/Dev). 상품명만으로 동일 상품을 확정할 수 없고 날짜 신뢰성과 수집 표본도 별도 확인해야 한다.

