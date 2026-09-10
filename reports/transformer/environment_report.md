# Transformer 환경

- Python: 프로젝트 `.venv/bin/python`, 3.13.12; pip 25.3.
- 실제 설치: torch 2.6.0+cu118, transformers 4.55.4, tokenizers 0.21.4, huggingface-hub 0.36.2, safetensors 0.8.0. 기존 pandas/scikit-learn 등은 업그레이드하지 않았다.
- `pip check`: No broken requirements found.
- `CUDA_VISIBLE_DEVICES=3` 상태에서 device_count=1, CUDA available=True, BF16 supported=True를 확인하고 BF16 CUDA 행렬곱의 유한값 검사를 통과했다.
- NVIDIA driver 535.183.01, nvidia-smi 표시 CUDA 12.2. 이는 드라이버 지원 표기이며 PyTorch wheel의 CUDA runtime 11.8과 별개다.
- 설치·다운로드 전 여유 디스크 약 32GB. 모델 캐시·결과 생성 중에도 여유 공간을 확인했다. 시스템 패키지·driver·Conda base는 변경하지 않았다.
- 샌드박스 내부 nvidia-smi 접근은 제한됐지만 승인된 서버 실행에서는 정상 인식했다. 실제 학습도 동일한 서버 환경에서 수행했다.
- 기존 `.venv` 활성화 스크립트에는 이전 프로젝트 경로가 남아 있어 활성화 대신 프로젝트 Python 절대/상대 경로를 직접 사용했다.
- `gpu_start.nvidia_smi`의 값은 각 실험 시작 당시 전체 GPU 사용량(MiB)이다. `peak_allocated_bytes`는 해당 학습 프로세스의 PyTorch allocator 측정값이며 전체 장치 사용량과 구분한다.

```json
{
  "python": "/home/a202192019/ecommerce-review-cs-agent/.venv/bin/python",
  "gpu": {
    "physical_gpu": "3",
    "nvidia_smi": "0, GPU-91fcd142-3194-3d12-cd38-8bf19a53471e, NVIDIA A100-PCIE-40GB, 11750, 40960, 39\n1, GPU-6b30428b-75bf-71a8-3f01-f75579a72080, NVIDIA A100-PCIE-40GB, 21497, 40960, 44\n2, GPU-614d16c5-d6aa-b774-ee5e-a3a20ea3aa20, NVIDIA A100-PCIE-40GB, 9519, 40960, 65\n3, GPU-e56265ed-69de-738b-d683-52fbf895e538, NVIDIA A100-PCIE-40GB, 5681, 40960, 44\n",
    "name": "NVIDIA A100-PCIE-40GB",
    "total_bytes": 42298834944,
    "torch": "2.6.0+cu118",
    "cuda": "11.8",
    "cuda_available": true,
    "bf16": true
  },
  "models": {
    "klue_bert": {
      "id": "klue/bert-base",
      "revision": "77c8b3d707df785034b4e50f2da5d37be5f0f546",
      "model_class": "BertForSequenceClassification",
      "lengths": {
        "overall": {
          "p95": 89.0,
          "p99": 123.0,
          "max": 267,
          "over128": 0.007514956953159201,
          "over256": 7.296074711805048e-05
        },
        "aspect": {
          "p95": 19.0,
          "p99": 24.0,
          "max": 37,
          "over128": 0.0,
          "over256": 0.0
        }
      }
    },
    "koelectra": {
      "id": "monologg/koelectra-base-v3-discriminator",
      "revision": "68b30cd259f34a4b5aa8786392612ba2a2617fcc",
      "model_class": "ElectraForSequenceClassification",
      "lengths": {
        "overall": {
          "p95": 90.0,
          "p99": 126.0,
          "max": 270,
          "over128": 0.008317525171457755,
          "over256": 7.296074711805048e-05
        },
        "aspect": {
          "p95": 20.0,
          "p99": 24.0,
          "max": 37,
          "over128": 0.0,
          "over256": 0.0
        }
      }
    }
  },
  "max_length": {
    "overall": 128,
    "aspect": 128
  }
}
```

기존 Python 3.13 .venv, torch CUDA 11.8 wheel 사용. 시스템 CUDA/driver 변경 없음. native PyTorch loop이므로 accelerate/datasets 설치 불필요. Train p99로 두 tokenizer 공통 max_length를 정하고 dynamic padding 사용.

[PyTorch 공식 설치 안내](https://docs.pytorch.org/get-started/previous-versions/) · [KLUE-BERT](https://huggingface.co/klue/bert-base) · [KoELECTRA](https://huggingface.co/monologg/koelectra-base-v3-discriminator)
