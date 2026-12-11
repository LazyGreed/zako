# Benchmarks & Reproduction

## 1. Build & Regression Tests

```bash
make -C engines/zako -j$(nproc)
make -C engines/zako test
```

`make -C engines/zako test` runs:
- `tests/test_contracts.cpp` — enforces `rtx3050-6gb` and `rtx5070ti-16gb` hardware caps, `SpeculativeStateGuard`, and `ConfidenceVerifyPolicy`.
- `tests/test_cold_moe.cpp` — verifies bit-exact AVX-VNNI cold-MoE parity (`MT = 1..4`) and 20× concurrency stress.

## 2. RTX 3050 6 GB (`sm_86`) Verification Commands

Short-context throughput and `0-DIFF` parity (`c95756d` / `da535e3`):

```bash
./engines/zako/zako-core \
  --model models/Cyber-Q4_K_M/cyber_q4km.q4iq \
  --ple-gguf models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  --lamq-meta models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin \
  --lamq-experts models/LookAtMyQuant-5.3-13.5GB/lamq_experts.bin \
  --dflash models/Cyber-Q4_K_M/dflash2_q4.q4iq \
  --router-mode turbo --mode hybrid-both --kv int4 --max-seq 131072 --max-new 256
```

Long-context (`8K`, `32K`, `130.6K`) prefill, decode, and `0-DIFF` parity (`da535e3`):

```bash
BW_PROFILE_ROOFLINE=1 ./engines/zako/zako-core \
  --model models/Cyber-Q4_K_M/cyber_q4km.q4iq \
  --ple-gguf models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  --lamq-meta models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin \
  --lamq-experts models/LookAtMyQuant-5.3-13.5GB/lamq_experts.bin \
  --dflash models/Cyber-Q4_K_M/dflash2_q4.q4iq \
  --router-mode turbo --mode hybrid-both --kv int4 --max-seq 131072 \
  --max-new 64 --ids-file /path/to/prompt_32768.ids
```

## 3. Quality Gates

```bash
# HumanEval+ (164 problems)
python3 scripts/eval_humaneval_plus.py --base-url http://127.0.0.1:8080/v1 --output /tmp/he_zako.jsonl

# LiveCodeBench v6
python3 scripts/eval_lcb_v6.py --base-url http://127.0.0.1:8080/v1
```
