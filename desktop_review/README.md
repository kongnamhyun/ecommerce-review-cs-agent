# Windows 후기 분석 도구

> **모델 가중치가 없어서 저장소만으로는 앱이 실행되지 않습니다.** 가중치와 함께 `models/llm_insight_prototype/` 아래의 고정 분석 설정·어댑터 코드도 공개 대상에서 제외했습니다. 아래 설명은 이 파일을 모두 갖춘 개발 PC 기준입니다.

## 소스 구성

| 위치 | 역할 |
| --- | --- |
| `desktop_review/app.py` | 화면, 파일 선택, 분석 실행 |
| `scripts/har_import.py` | 무신사 HAR → CSV 변환 |
| `scripts/run_product_report.py` | 분석과 집계 |
| `scripts/export_delivery_report.py` | HTML·JSON 리포트 생성 |
| `installer/` | 검증된 EXE에 최종 소스를 넣어 Setup.exe를 만드는 스크립트 |

`installer/build_setup.py`와 `update_har_import.py`는 같은 폴더의 `payload/`에서 최종 소스를 읽습니다. 빌드하려면 `app.py`와 위의 `scripts/` 파일 3개를 `installer/payload/`에 복사해야 합니다. 기존 EXE 폴더도 필요하며 저장소에는 없습니다. 사용 방법은 [앱 사용 안내](../installer/앱-사용안내.txt)에 있습니다.

## 실행 방식

- **KoELECTRA 오프라인 분석**은 이 PC의 CPU에서 전체 감성, 18개 속성의 근거 구간, 해당 근거의 감성을 계산합니다. 입력은 무신사 HAR 또는 후기 CSV입니다. HAR는 앱이 CSV로 자동 변환합니다. 인터넷을 끄고 API 키 없이 사용할 수 있습니다.
- **Gemini 분석**은 KoELECTRA 전체 감성을 Windows CPU에서 계산합니다. 같은 PC가 비식별화한 후기 본문을 기존 `gemini-3.5-flash-lite` API로 직접 보내 속성·감성·근거를 추출합니다. 학교 서버 연결은 실행에 필요하지 않습니다.
- **저장 결과 재현**은 CSV의 SHA-256과 이미 검증한 매니페스트를 대조합니다. 분석 패키지·체크포인트·API 키 없이 HTML과 JSON을 생성할 수 있습니다. 매니페스트는 저장소에 포함하지 않습니다.

## 1. Windows에서 준비

Windows x64용 Python 3.12와 Tkinter가 필요합니다. 두 분석 방식에는 PyTorch 2.6.0 CPU 패키지와 기존 분석과 동일한 버전의 Transformers, Tokenizers, NumPy, Safetensors를 설치합니다. `tzdata`는 API 일일 한도 처리에서 사용하는 시간대를 제공합니다. [Windows Python](https://docs.python.org/3.12/using/windows.html) · [PyTorch CPU 설치](https://docs.pytorch.org/get-started/previous-versions/)

`desktop_review`와 `scripts`가 보이는 최상위 폴더에서 PowerShell을 엽니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.6.0+cpu" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r .\desktop_review\requirements-windows.txt
.\.venv\Scripts\python.exe -m tkinter
```

Tk 테스트 창이 열리면 닫습니다. 학습한 체크포인트 폴더에서 파일 6개를 복사합니다. `model.safetensors`는 약 431 MiB입니다.

- 원본 폴더 `<project_root>/models/transformer/koelectra/overall/batch_32/best/`
- Windows 대상 폴더 `models\transformer\koelectra\overall\batch_32\best\`
- 필요한 파일 `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt`

```powershell
New-Item -ItemType Directory -Force .\models\transformer\koelectra\overall\batch_32\best | Out-Null
```

대상 폴더에 6개 파일을 넣으면 기본 설정으로 검색합니다. 이미 다른 위치에 복사했다면 `desktop_review\local_config.json`의 `koelectra_checkpoint`에 해당 경로를 적어 주세요. 상대 경로는 설정 파일이 있는 폴더를 기준으로 합니다. 절대 경로는 `D:/Models/KoELECTRA/best`처럼 적을 수 있습니다. 앱이 시작한 분석기는 파일 해시를 기존 체크포인트와 대조합니다.

## 2. 오프라인 분석 모델 준비

앞 절의 전체 감성 파일 6개에 더해 아래 경로의 파일을 복사합니다. 프로젝트 루트 기준이며 Windows에서도 같은 상대 경로를 만듭니다.

| 폴더 | 복사할 파일 |
| --- | --- |
| `models/aspect_extraction_v2/` | `best.pt` |
| `models/transformer/koelectra/aspect/batch_32/best/` | `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt` |
| `models/transformer/hf_cache/hub/models--monologg--koelectra-base-v3-discriminator/snapshots/68b30cd259f34a4b5aa8786392612ba2a2617fcc/` | `config.json`, `pytorch_model.bin`, `tokenizer_config.json`, `vocab.txt` |

마지막 행의 Hugging Face 스냅샷은 서버에서 심볼릭 링크일 수 있습니다. Windows에는 링크가 가리키는 **실제 파일 내용**을 저장하세요. 실행 전에 Dev68 당시 해시와 파일을 대조합니다. CPU 어댑터 소스와 고정 설정은 저장소에 포함하지 않습니다.

```powershell
New-Item -ItemType Directory -Force .\models\aspect_extraction_v2 | Out-Null
New-Item -ItemType Directory -Force .\models\transformer\koelectra\aspect\batch_32\best | Out-Null
New-Item -ItemType Directory -Force .\models\transformer\hf_cache\hub\models--monologg--koelectra-base-v3-discriminator\snapshots\68b30cd259f34a4b5aa8786392612ba2a2617fcc | Out-Null
```

준비가 끝나면 인터넷을 끄고 PowerShell에서 아래 순서대로 실행합니다. 후기 파일은 별도로 준비합니다.

```powershell
Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -X utf8 -B .\desktop_review\app.py
```

앱에서 `musinsa_7323122_pages0_2.csv`를 선택해 **KoELECTRA 오프라인 분석 → 실행**을 누릅니다. 완료 후 브라우저에서 `0~2페이지 표본 30건`을 확인하고 **HTML 리포트 열기** 버튼도 눌러 봅니다. `delivery/report.html`과 `delivery/report.json`을 확인합니다. HAR도 같은 버튼으로 선택합니다. 일부 페이지만 담긴 HAR는 기본적으로 거부하며, **HAR에 포함된 일부 후기만 분석 허용**을 켜야 분석합니다. 명령줄로 같은 흐름을 실행하려면 앱 실행 대신 아래를 사용합니다.

```powershell
$reviewCsv = Read-Host "musinsa_7323122_pages0_2.csv의 전체 경로"
.\.venv\Scripts\python.exe -X utf8 -B .\desktop_review\app.py --offline --csv $reviewCsv --open
# HAR 입력
.\.venv\Scripts\python.exe -X utf8 -B .\desktop_review\app.py --har "후기파일.har" --open
```

## 3. Gemini 분석과 저장 결과 재현

Gemini 키는 아래 명령을 실행한 PowerShell 프로세스의 환경에만 설정합니다. 앱도 같은 창에서 실행합니다.

```powershell
if (-not $env:GEMINI_API_KEY) {
    $geminiKeyPrompt = Read-Host "Gemini API 키" -AsSecureString
    $env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $geminiKeyPrompt).Password
    Remove-Variable geminiKeyPrompt
}
.\.venv\Scripts\python.exe -X utf8 -B .\desktop_review\app.py
```

1. **후기 파일 선택**으로 별도로 받은 `musinsa_7323122_pages0_2.csv`를 고릅니다. 열은 `product_id,page,review_id,review_text` 순서여야 합니다.
2. **Gemini 분석 → 실행**을 누릅니다. 30건이 각각 전체 감성 및 속성 추출에 성공해야 보고서가 만들어집니다.
3. 앱이 기본 브라우저에 HTML을 엽니다. 다시 열려면 **HTML 리포트 열기**를 누릅니다.
4. 앱에 표시된 경로에서 `delivery/report.html`, `delivery/report.json`을 확인합니다. 기본 실행 위치는 `%LOCALAPPDATA%\EcommerceReviewTool\reports\report-…\`입니다. 비공개 중간 결과와 완료 상태는 같은 실행 폴더의 `analysis\`에 있습니다.

아래는 같은 기능을 사용하는 명령줄 실행입니다. 위 GUI 검증을 이미 완료했다면 두 번째 호출이 생기므로 생략합니다.

```powershell
$reviewCsv = Read-Host "musinsa_7323122_pages0_2.csv의 전체 경로"
.\.venv\Scripts\python.exe -X utf8 -B .\desktop_review\app.py --live --csv $reviewCsv --open
```

저장 결과 재현은 UI에서 **저장 결과 재현**을 선택해서 실행합니다. 7323122 CSV는 원래 인코딩과 줄바꿈을 유지해야 해시가 일치합니다.

## 포함 파일과 검증 범위

저장소에는 앱 실행 소스와 설치 파일 빌드 스크립트를 포함합니다. 모델 가중치, 고정 분석 설정, API 키, 후기 파일, 개별 후기 예측은 포함하지 않습니다. 전달할 때는 실행 폴더의 `delivery\` 파일 두 개만 사용합니다.

Linux의 기존 `scripts/run_product_report.py --live` 명령은 기존 Python과 보호된 체크포인트 경로를 계속 사용합니다. Windows 앱은 `--local-config`로 로컬 경로를 지정합니다. 전체 감성은 0=negative/1=neutral/2=positive, CPU float32, 최대 128토큰을 사용합니다. 추출 호출 어댑터는 기존 Gemini 요청, 검증과 집계 계약을 유지합니다.

다른 PC 설치 검증(발표 기록)에서는 7323122의 후기 312건을 모두 처리했습니다. 원본 결과 파일은 저장소에 없습니다. Dev 성능 비교는 [5개 시스템 비교 보고서](../reports/dev68_comparison/REPORT.md)에 있습니다.

## 카드 표시 기록

6710476의 착용감은 기존 연결 30건 중 블랙 상품에 직접 해당하는 29건입니다. 건조기 사용 뒤 목 주름은 1건입니다. 목 늘어남 주의 사례 1건은 실제 발생이 확인되지 않아 목 주름 건수에 포함하지 않습니다. 이 기록과 기존 리포트를 보존했습니다.
