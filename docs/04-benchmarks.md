# Benchmarks & Reproduction

## 1. Build & Regression Tests

```bash
export PATH="/usr/lib/wsl/lib:/usr/local/cuda/bin:$PATH"   # WSL2 only
make -C engines/zako -j$(nproc)
make -C engines/zako test
make -C engines/zako test-gpu   # Blackwell sm_120a GPU regression suite
```

- `make -C engines/zako test` runs `tests/test_contracts.cpp` (hardware caps, `SpeculativeStateGuard`, `ConfidenceVerifyPolicy`) and `tests/test_cold_moe.cpp` (AVX-VNNI cold-MoE parity + 20× concurrency stress).
- `make -C engines/zako test-gpu` runs `tests/test_lamq14_gpu.sh` (context boundary/overflow rejection, `--self-test-rollback` bit-exact GDN/PLE/KV/QSA state integrity, distribution-preserving sampled DFlash2 seed sensitivity, and repeated `--serve-stdin` requests under `< 10 GiB` RSS).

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

Long-context (`8K`, `32K`, `130.6K`, `163.8K`) prefill, decode, and `0-DIFF` parity (`da535e3` / `826f059`):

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

## 3. RTX 5070 Ti 16 GB (`sm_120a`) Verification & Practical Benchmarks

```bash
# 40-run practical non-repetitive suite (4 modes x 2 regimes x 5 workloads)
/opt/miniforge/envs/ocr/bin/python3.12 benchmarks/bench_lamq14_practical.py benchmarks/results_lamq14_p1.json

# Unified OpenAI-compatible HTTP/SSE server (supports nospec|dflash2|lookup|hybrid, tools, reasoning)
/opt/miniforge/envs/ocr/bin/python3.12 engines/zako/tools/serve_zako.py \
  --track lamq14 --mode hybrid --max-seq 16384 --vram-target-mib 11000 --port 8080

# Bit-exact GDN/PLE/KV/QSA speculative rollback self-test
./engines/zako/zako-lamq14 \
  --model-dir models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --max-seq 4096 --vram-target-mib 11000 --self-test-rollback
```

See [docs/LAMQ14_P0_P1_P2_REPORT.md](LAMQ14_P0_P1_P2_REPORT.md) for full raw results (`results_lamq14_baseline.json`, `results_lamq14_p1.json`, `results_lamq14_prefix_cache.json`), model SHA256 hashes, hardware specs, and measured vs. theoretical ceilings.

## 4. Quality Gates

```bash
# HumanEval+ (164 problems)
python3 scripts/eval_humaneval_plus.py --base-url http://127.0.0.1:8080/v1 --output /tmp/he_zako.jsonl

# LiveCodeBench v6
python3 scripts/eval_lcb_v6.py --base-url http://127.0.0.1:8080/v1
```

## 4. RTX 5070 Ti 16 GB (`sm_120a`) Verification & Practical Benchmarks

```bash
# GPU regression suite (context overflow, bit-exact GDN/PLE/KV/QSA rollback, sampled spec decode, <10 GiB RSS)
make -C engines/zako test-gpu

# 40-run practical non-repetitive benchmark (4 modes x 2 regimes x 5 workloads)
/opt/miniforge/envs/ocr/bin/python3.12 benchmarks/bench_lamq14_practical.py benchmarks/results_lamq14_p1.json
```

See [docs/LAMQ14_P0_P1_P2_REPORT.md](LAMQ14_P0_P1_P2_REPORT.md) for full raw results, model SHA256 hashes, hardware specs, and measured vs. theoretical ceilings.

## 4. P0/P1/P2 Reproducible Verification & Model Hashes (`sm_86`)

**Verified Model SHA-256 Hashes:**
- `models/Cyber-Q4_K_M/cyber_q4km.q4iq`: `f84a361e0ca1dff298a06d92f00a2bf9c788f080e8cd80945ecb3afc58293c6b`
- `models/Cyber-Q4_K_M/dflash2_q4.q4iq`: `cdb3a9fd8812c36ec9f62c382033076ae07368313aac2a0014b280fbd0f28760`
- `models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin`: `2ca9bf6e2ad380e663ec42650bcd893a5cd48f394b7e260e36256ba465f838c4`

**Reproducible Test & Benchmark Commands:**
```bash
# 1. C++ contract & cold-MoE unit tests + unified HTTP server unit tests
make -C engines/zako test
python3 -m unittest -v tests/test_serve_worker.py

# 2. GPU regression suite (unsupported HW, context overflow, GDN/PLE/KV rollback,
#    full-vocab sampled speculative, bounded prefix cache 0-DIFF, VRAM <= 5050 / RSS <= 10000 MiB)
python3 -u tests/test_gpu_regression.py

# 3. Full P2 empirical matrix (4 modes x greedy/sampled x 5 non-repetitive workloads)
python3 -u scripts/bench_p2_matrix.py --max-seq 16384 --max-new 96 --out docs/p2_sm86_results.json
```
Raw 40-row JSON results (including TTFT, prefill/decode/e2e TPS, p50/p95 ms/tok, `avg_accept`, `io_read_mb`, peak RSS/VRAM, and task checks) are stored in `docs/p2_sm86_results.json`.
