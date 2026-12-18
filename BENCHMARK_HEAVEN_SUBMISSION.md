# Benchmark Heaven Path 2 Submission Draft

Submit at https://benchmarkheaven.com/submit or open an issue on `fstandhartinger/jevbench` once weights and repository URLs are public.

## Model Name
`AT&T OTel thinking-low decision 1.1`

## Track
Open-Weights Self-Hosted (`TypeSafeAdapter` / `/v1/systemone` loopback HTTP server)

## Links (replace placeholders after publishing)
- Hugging Face weights repo (~46 MB PEFT LoRAs + frozen gate config): `https://huggingface.co/<org>/att-otel-thinking-low-decision-1.1`
- GitHub serving repository: `https://github.com/maustin10/att-otel-thinking-low-decision-1.1`
- Base model: `google/gemma-4-26B-A4B-it` (Apache 2.0)

## Reproducible Launch Commands
1. Download the two PEFT adapters (`otel-v06`, `otel-think-v2`) and `frozen_sprint4c_v2_acc.json`:
   ```bash
   hf download <org>/att-otel-thinking-low-decision-1.1 --local-dir ./weights
   ```
2. Launch vLLM Multi-LoRA with processed logprobs and prefix caching:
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
3. Launch the loopback `/v1/systemone` server:
   ```bash
   python serve.py \
     --vllm-url http://127.0.0.1:8000 \
     --tokenizer google/gemma-4-26B-A4B-it \
     --config ./weights/frozen_sprint4c_v2_acc.json \
     --host 127.0.0.1 \
     --port 8080
   ```
4. Evaluate via JevBench CLI:
   ```bash
   TYPESAFE_API_KEY=local python -m jevbench.cli run \
     --tasks benchmarks/jevbench/datasets/public/easy.jsonl,benchmarks/jevbench/datasets/public/original.jsonl,benchmarks/jevbench/datasets/public/hard.jsonl \
     --adapter typesafe \
     --endpoint http://127.0.0.1:8080 \
     --model "AT&T OTel thinking-low decision 1.1" \
     --results results_att_otel_thinking_low_1_1.jsonl
   ```

## Self-Reported JevBench Public Verification (n = 231, 4x A100 80GB Smart 4-bit W4A16)
- Overall: `211/231 (91.34%)`
- Easy: `48/48 (100.00%)`
- Original: `71/72 (98.61%)`
- Hard: `92/111 (82.88%)`
- Brier: `0.1665`, ECE: `0.0804`
- Escalation rate: `38.53%` (`89/231`, mean `165.0` thought tokens on escalated items)
- Loopback latency (unadjusted): `p50 44.6 ms`, `mean 754.8 ms`, `p80 1,338.7 ms`, `p95 3,044.9 ms`
