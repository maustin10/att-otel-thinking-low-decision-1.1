# AT&T OTel `thinking-low` Decision 1.1 Serving Repository

Loopback `/v1/systemone` serving runtime for AT&T OTel `thinking-low` Decision 1.1 on vLLM with Multi LoRA (`otel-v06` and `otel-think-v2`) over `google/gemma-4-26B-A4B-it`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt
pytest -q tests/test_serve.py
```

## Download Adapters from Hugging Face

```bash
hf download <org>/att-otel-thinking-low-decision-1.1 --local-dir ./weights
```

## Start vLLM Multi LoRA Server

```bash
vllm serve google/gemma-4-26B-A4B-it \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --enable-prefix-caching \
  --logprobs-mode processed_logprobs \
  --enable-lora \
  --max-lora-rank 8 \
  --max-loras 2 \
  --lora-modules \
    otel-v06=./weights/otel-v06 \
    otel-think-v2=./weights/otel-think-v2 \
  --port 8000
```

For smart 4bit W4A16 on A100 GPUs, quantize routed MoE experts once with `scripts/quantize_a100_smart4bit.py` and serve with `--tensor-parallel-size 4 --enable-expert-parallel --logprobs-mode processed_logprobs`.

## Start Loopback `/v1/systemone` Server

```bash
python serve.py \
  --vllm-url http://127.0.0.1:8000 \
  --tokenizer google/gemma-4-26B-A4B-it \
  --config ./weights/frozen_sprint4c_v2_acc.json \
  --host 127.0.0.1 \
  --port 8080
```

## Publish Weights Bundle to Hugging Face (Private by Default)

```bash
export HF_TOKEN=<your_hf_write_token>
python scripts/publish_hf.py --repo-id <org>/att-otel-thinking-low-decision-1.1
```

Pass `--public` only after AT&T approves public weights release.
