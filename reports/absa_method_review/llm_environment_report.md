# 학교 서버 LLM 환경 조사
조회일: 2026-09-19 22:57 KST 전후. 모든 조회는 read-only이며 모델 생성 요청은 없었다.

## 실행 환경
프로젝트: <project_root>
Python: 프로젝트 .venv/bin/python, 3.13.12.
torch 2.6.0+cu118, transformers 4.55.4, huggingface-hub 0.36.2, safetensors 0.8.0.
프로젝트 venv에는 vllm, ollama Python SDK, llama-cpp-python, accelerate, bitsandbytes, sglang이 설치되지 않았다.
Ollama CLI는 <home>/ollama_local/bin/ollama에서 발견했다. vllm/llama-server 명령은 현재 PATH에서 발견하지 못했다. 다른 환경까지 없다고 단정하지 않는다.

샌드박스 내 nvidia-smi 실패 및 torch CUDA=False는 권한 제한이었다. 읽기 전용 권한 확장 조회에서는 CUDA=True, runtime 11.8, driver 535.183.01, driver CUDA 표시 12.2를 확인했다. 모델을 GPU에 올리지 않았다.
디스크 available 약 91.67 GB(85.38 GiB); 현재 값은 시간에 따라 변한다.

|GPU|모델|메모리 사용/전체 MiB|utilization|
|---|---|---:|---:|
|0|A100-PCIE-40GB|4297/40960|0%|
|1|A100-PCIE-40GB|19807/40960|0%|
|2|A100-PCIE-40GB|7830/40960|0%|
|3|A100-PCIE-40GB|3965/40960|0%|

향후 실행 직전 재조회해야 한다. 기존 다른 사용자 프로세스는 조회 표시에 나타났을 뿐 디렉터리 탐색·종료는 하지 않았다.

## 로컬 서비스
127.0.0.1:11434의 GET /api/version, /api/tags, /api/ps 및 POST /api/show(model=qwen2.5:7b) 메타데이터 요청이 정상 응답했다. 인증 우회는 없었다. Ollama 버전 0.33.3, /api/ps의 models=[]였다. API 목록 접근이 된다는 사실은 공유 서버의 GPU 배치·성능 격리까지 보장하지 않는다.

현재 사용자 소유 프로세스 이름 조회에서 ollama/vllm/sglang/llama는 발견되지 않았다. 서비스는 도달 가능하지만 소유자와 시작 설정은 이 조사로 확인되지 않았다. 8001/8002/8005/8010 등의 listening socket도 있었으나 엔진/사용 권한이 확인되지 않아 임의 요청하지 않았다. 실행 중 vLLM 여부는 확정 불가다. 서버를 시작하거나 중지하지 않았다.

|endpoint 모델|크기 bytes|형식·양자화|
|---|---:|---|
|qwen3:8b|5,225,388,164|GGUF Q4_K_M|
|qwen2.5:7b|4,683,087,332|GGUF Q4_K_M|
|qwen2.5:14b|8,988,124,069|GGUF Q4_K_M|
|qwen2.5:32b|19,851,349,669|GGUF Q4_K_M|
|gpt-oss:20b|13,793,441,244|GGUF MXFP4|

현재 사용자 ~/.ollama/models에서도 qwen2.5 7b/14b/32b/latest 및 llama3.1 8b/latest manifest와 모든 참조 blob 존재를 확인했다. alias는 별도 모델로 세지 않는다. endpoint 목록과 사용자 캐시는 다르며 같은 저장 루트라고 가정하지 않는다.

## Hugging Face 캐시
프로젝트 캐시:
- monologg/koelectra-base-v3-discriminator: 68b30cd259f34a4b5aa8786392612ba2a2617fcc
- klue/bert-base: 77c8b3d707df785034b4e50f2da5d37be5f0f546

현재 사용자 표준 ~/.cache/huggingface/hub:
- Qwen/Qwen2.5-3B-Instruct: aa8e72537993ba99e69dfaafa59ed015b17504d1. 두 safetensors shard 합 6,171,926,992 bytes, index 요구 shard 및 tokenizer.json 존재.
- TinyLlama/TinyLlama-1.1B-Chat-v1.0: fe8a4ea1ffedaf415f4da2f062534de366a451e6. 2,200,119,864-byte safetensors 및 tokenizer 존재.
- bert-base-uncased: 86b5e0934494bd15c9632b12f734a8a67f723594
- Dongjin-kr/ko-reranker: 8c2ab1a833734491fd3158164dd2b7d8b28e071c
- klue/bert-base: 77c8b3d707df785034b4e50f2da5d37be5f0f546
- jhgan/ko-sroberta-multitask snapshots: 8fca7c9c98c26599be0e14b9916b11a756a26f19, ab957ae6a91e99c4cad36d52063a2a9cf1bf4419, 1050bd4e2ca90c0b9b62f0c1fbd83edc85ba8483.
- erbayat/yolov11n-visdrone: refs/main=414b2a3a59e7e7098e260fa8d3acd150af870ddc (비언어 모델; revision 표식 확인 수준).
refs 값, config 존재와 가중치 완전성은 서로 다른 증거다. 모든 캐시의 실행 성공을 주장하지 않는다.

## 우선 후보 하나
Qwen2.5-7B-Instruct의 현재 Ollama qwen2.5:7b Q4_K_M 변형을 제안한다.
현재 digest: 845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e.
7,615,616,512 parameters, qwen2, context metadata 32768. 이 digest를 실행 전에 재확인하고 tag 변화 시 중단한다. Ollama digest는 HF commit revision과 다르며 양자화 원본의 정확한 HF revision 대응은 이번에 확인하지 못했다.

제안 이유는 이미 설치된 엔진·모델, 단일 GPU에 적합한 규모, instruction 모델이라는 점이다. 공식 모델 카드는 한국어를 포함한 다국어 및 JSON 구조화 출력 능력을 설명하지만 이 데이터에서의 정확도 우월성은 미검증이다. [Qwen 공식 모델 카드](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)

Ollama가 현재 GGUF Q4_K_M 메타데이터를 인식하므로 엔진 호환 근거는 있다. 실제 생성 성공은 아직 확인하지 않았다. Python 표준 urllib로 로컬 API를 이용하면 SDK·패키지 설치나 새 모델 다운로드가 필요하지 않다. HF용 7B 가중치가 있다고 가정하지 않는다.

batch/concurrency=1, context 4096에서 VRAM은 대략 6–10 GiB를 초기 계획 범위로 제안한다(실측 아님). 4.68 GB 파일 크기와 KV cache/연산 버퍼 오버헤드를 고려한 거친 추정이며 입력 길이·양자화·엔진 설정에 따라 달라진다. A100 40GB 한 장에 수용 가능할 것으로 예상하나 공유 endpoint의 실제 GPU 배치는 미확인이다. 클라이언트 CUDA_VISIBLE_DEVICES는 이미 실행 중인 daemon 배치를 바꾸지 않는다. 추후 실행 전 운영 설정과 공유 GPU 사용 가능 시간 확인이 필요하다.

## 라이선스와 이용 조건
로컬 /api/show의 license는 Apache 2.0이며 공식 7B 모델 카드와 일치한다. 상업 이용을 포함한 이용·배포가 허용되는 라이선스지만 배포 시 LICENSE, 관련 고지·NOTICE 보존 및 변경 고지 등 적용 조건을 준수해야 한다. 상표 권한은 별개다. 모델 라이선스가 AI Hub 데이터·리뷰 개인정보의 서비스 이용 권한까지 부여하지는 않는다. [Apache 2.0 원문](https://www.apache.org/licenses/LICENSE-2.0)
추가 라이선스 우회나 유료 외부 API는 필요하지 않다. 학교 서버의 서비스 운영·자원 사용 정책은 별도로 확인해야 한다.

