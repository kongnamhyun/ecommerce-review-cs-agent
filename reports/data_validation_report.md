# AI Hub 여성의류 리뷰 데이터 검증 보고서

## 1. 데이터 파일

- Training 원천/라벨 ZIP 각 1개와 Validation 원천/라벨 ZIP 각 1개를 직접 읽었다.
- 원본 ZIP은 압축 해제하거나 변경하지 않았으며 Python `zipfile`로 메모리에서 읽었다.

## 2. ZIP 내부 구조

- `Women's clothing data/Training/01.원천데이터/TS_쇼핑몰_01.패션_1-1.여성의류.zip`: 내부 파일 1개, 확장자 {'.xlsx': 1}, XLSX (ZIP container/binary); /TS_1-1.여성의류.xlsx; 시트=['Sheet1']; 컬럼=['INDEX', '도메인', '카테고리', '상품명', '상품평', '데이터구분']
- `Women's clothing data/Training/02.라벨링데이터/TL_쇼핑몰_01.패션_1-1.여성의류.zip`: 내부 파일 155개, 확장자 {'.json': 155}, UTF-8: 155 files; 155 files (예: /1-1.여성의류(136).json, /1-1.여성의류(10).json, /1-1.여성의류(116).json); 파일당 레코드 수 분포={100: 155}
- `Women's clothing data/Validation/01.원천데이터/VS_쇼핑몰_01.패션_1-1.여성의류.zip`: 내부 파일 1개, 확장자 {'.xlsx': 1}, XLSX (ZIP container/binary); /VS_1-1.여성의류.xlsx; 시트=['Sheet1']; 컬럼=['INDEX', '도메인', '카테고리', '상품명', '상품평', '데이터구분']
- `Women's clothing data/Validation/02.라벨링데이터/VL_쇼핑몰_01.패션_1-1.여성의류.zip`: 내부 파일 20개, 확장자 {'.json': 20}, UTF-8: 20 files; 20 files (예: /1-1.여성의류(163).json, /1-1.여성의류(161).json, /1-1.여성의류(173).json); 파일당 레코드 수 분포={100: 20}

- 라벨 JSON 최상위 구조: 리뷰 객체의 배열
- 리뷰 key: `Index`, `RawText`, `Source`, `Domain`, `MainCategory`, `ProductName`(일부 누락), `ReviewScore`, `Syllable`, `Word`, `RDate`, `GeneralPolarity`(일부 누락), `Aspects`
- Aspect key: `Aspect`, `SentimentText`, `SentimentWord`, `SentimentPolarity`

## 3. Training 데이터 수

- 원천 XLSX: 15,501행
- 라벨 JSON: 15,500리뷰
- Aspect: 55,901행

## 4. Validation 데이터 수

- 원천 XLSX: 2,000행
- 라벨 JSON: 2,000리뷰
- Aspect: 7,451행
- 최종 총 리뷰: 17,500건

## 5. 감성 라벨 분포

원본 `1`, `0`, `-1`은 실제 표본 문맥에 따라 각각 `positive`, `neutral`, `negative`로 표준화했다. 누락된 전체 감성은 Aspect로 추론하지 않았다.

| 값 | 개수 | 비율 |
|---|---:|---:|
| positive | 10,236 | 58.49% |
| negative | 3,506 | 20.03% |
| neutral | 3,461 | 19.78% |
| missing | 297 | 1.70% |

Aspect 감성 분포:

| 값 | 개수 | 비율 |
|---|---:|---:|
| positive | 41,981 | 66.27% |
| negative | 18,201 | 28.73% |
| neutral | 3,170 | 5.00% |

## 6. Aspect 목록 및 빈도

- 전체 Aspect: 63,352개
- Aspect 종류: 18개

| Aspect | 개수 |
|---|---:|
| 사이즈 | 9,023 |
| 기능 | 6,115 |
| 디자인 | 5,601 |
| 착용감 | 5,332 |
| 가격 | 5,121 |
| 소재 | 4,860 |
| 품질 | 4,185 |
| 색상 | 3,950 |
| 핏 | 3,810 |
| 길이 | 3,036 |
| 신축성 | 2,646 |
| 두께 | 2,284 |
| 활용성 | 2,197 |
| 무게 | 1,860 |
| 촉감 | 1,522 |
| 마감 | 951 |
| 제품구성 | 513 |
| 냄새 | 346 |

Aspect별 감성 빈도:

| Aspect | positive | neutral | negative |
|---|---:|---:|---:|
| 사이즈 | 3,591 | 972 | 4,460 |
| 기능 | 4,946 | 157 | 1,012 |
| 디자인 | 4,343 | 244 | 1,014 |
| 착용감 | 4,552 | 74 | 706 |
| 가격 | 4,736 | 100 | 285 |
| 소재 | 2,953 | 294 | 1,613 |
| 품질 | 1,228 | 142 | 2,815 |
| 색상 | 3,095 | 184 | 671 |
| 핏 | 2,789 | 109 | 912 |
| 길이 | 1,316 | 317 | 1,403 |
| 신축성 | 2,055 | 62 | 529 |
| 두께 | 1,162 | 257 | 865 |
| 활용성 | 1,804 | 112 | 281 |
| 무게 | 1,545 | 53 | 262 |
| 촉감 | 1,192 | 34 | 296 |
| 마감 | 198 | 36 | 717 |
| 제품구성 | 459 | 12 | 42 |
| 냄새 | 17 | 11 | 318 |

## 7. 결측치

- `review_id`: 0
- `review_text`: 0
- `product_name`: 1
- `domain`: 0
- `category`: 0
- `review_score`: 0
- `review_date`: 0
- `sentiment`: 297
- `split`: 0
- aspects.`review_id`: 0
- aspects.`aspect`: 0
- aspects.`aspect_text`: 0
- aspects.`aspect_sentiment`: 0
- aspects.`split`: 0

- 상품명 결측 review_id: ['30893']
- `review_date`는 원본 `YYYYMMDD`를 `YYYY-MM-DD`로 변환했으며 파싱 실패는 없다.

## 8. 중복

- 최종 중복 review_id: 0건
- Training 원천/라벨 중복 ID: 0/0건
- Validation 원천/라벨 중복 ID: 0/0건
- Train/Validation 간 review_id 중복: 0건
- 완전히 동일한 Aspect 행: 0건 (원본 라벨을 임의 삭제하지 않고 보존)

## 9. Source와 Label 간 데이터 수 차이

- train: source=15,501, label=15,500, source-only=1 ['6'], label-only=0 []
- validation: source=2,000, label=2,000, source-only=0 [], label-only=0 []

Training 원천의 ID `6`은 대응 라벨이 없어 최종 라벨 기반 CSV에는 포함하지 않았다. 데이터를 억지로 병합하거나 삭제하지 않았다.

## 10. 발견된 문제

- 전체 감성(`GeneralPolarity`) 누락: Training 271건, Validation 26건.
- 상품명 누락: Training 1건 (review_id `30893`), Validation 0건.
- 원천/라벨 리뷰 원문 exact mismatch: Training 8,261건, Validation 1,066건. 공백·줄바꿈 정규화 후 실제 내용 mismatch는 각각 0건, 0건으로, 차이는 줄바꿈/공백 표현이다.
- 원본 리뷰 점수는 0~100 범위의 10점 단위 값이며 일반적인 1~5점 척도로 재해석하지 않았다.

## 11. 전처리 방법

1. ZIP 안 XLSX/UTF-8 JSON을 압축 해제 없이 읽고 필수 컬럼/key를 검증했다.
2. 라벨 JSON을 리뷰 단위로 합치고 `Index`를 문자열 `review_id`로 보존했다.
3. 날짜를 ISO 형식으로 바꾸고 점수를 nullable integer로 변환했다.
4. 전체/Aspect 감성을 `positive`, `neutral`, `negative`로 매핑했다.
5. 리뷰별 `Aspects` 배열을 Aspect 한 개당 한 행으로 펼쳤다.
6. split을 `train`/`validation`으로 명시하고 ID·결측·중복·source-label 차이를 검사했다.

## 12. 최종 생성 파일

- `data/processed/review_dataset.csv`: 17,500행, 9열
- `data/processed/review_aspects.csv`: 63,352행, 5열
