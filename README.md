<div align="center">

# zako

**Native C++17 / CUDA inference engine for Qwen4-35B-A3B at 256K context & 32K output**
*Consumer 6–16 GB GPUs (`sm_86`, `sm_120a`) and NVIDIA DGX Spark GB10 (`sm_121a`, `aarch64`)*

[![Release](https://img.shields.io/badge/release-v0.1.0-16A34A?style=flat-square)](#benchmarks)
[![CUDA](https://img.shields.io/badge/CUDA-sm__86%20%7C%20sm__120a%20%7C%20sm__121a-76B900?style=flat-square)](#hardware-profiles)
[![Context](https://img.shields.io/badge/context-256K%20%2F%2032K-2563EB?style=flat-square)](#benchmarks)
[![API](https://img.shields.io/badge/API-OpenAI%20HTTP%2FSSE-0F766E?style=flat-square)](#serving)
[![License](https://img.shields.io/badge/license-GPLv3%20%2B%20CUDA%20Exception-3B82F6?style=flat-square)](#license)

[Hardware Profiles](#hardware-profiles) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Serving](#serving) · [Docs](#documentation) · [License](#license)

</div>

`zako` runs Qwen4-35B-A3B directly in C++17 and CUDA—no PyTorch, no `llama.cpp`. Every run enforces hard per-GPU VRAM, host RAM, and CPU thread contracts in [`engine_contracts.hpp`](engines/zako/csrc/core/engine_contracts.hpp) with `0-DIFF` greedy parity and distribution-exact `T>0` rejection-sampled speculative decoding (`min(1, p/q)` + Leviathan residual) in both `zako-core` and `zako-lamq14`.

## Hardware Profiles

| Profile | RTX 3050 Laptop 6 GB | RTX 5070 Ti 16 GB | DGX Spark (NVIDIA GB10) |
| :--- | :--- | :--- | :--- |
| **Target / Host** | `sm_86` · `x86_64` (AVX-VNNI) | `sm_120a` · `x86_64` (AVX-VNNI) | `sm_121a` · `aarch64` (Grace) |
| **Engine Binary** | `zako-core` | `zako-lamq14` / `zako-core` | `zako-core` (`ZAKO_PROFILE=gb10`) |
| **Memory Cap** | `<= 5.69 GiB` (`4.60 GiB` ledger / `4.90 GiB` `nvidia-smi`) + `<= 10 GiB` RAM | `<= 11,412 MiB` (`11,082.4 MiB` verified @ `--vram-target-mib 11000`) + `<= 10,000 MiB` RAM (`7,896.1 MiB` peak) | `<= 30,720 MiB` (`29,137.0 MiB` `nospec`/`lookup` · `29,873.1 MiB` `hybrid`) unified |
| **CPU Threads** | `<= 8` | `<= 12` (`12` verified) | `<= 8` (`8` verified) |
| **Default Model** | `Cyber-Q4_K_M` + `DFlash2` (`dflash2_q4.q4iq`, `402 MiB` file / `159 MiB` VRAM) | `LAMQ-14.7GB` (Wave 18) + `DFlash2` (`dflash2_m4_coding_v4.q4iq`) | `Swift-Qwen4-35B-A3B-Q5_K_M` + `DFlash2` (`dflash2_q4.q4iq`, `403 MiB`) |
| **256K KV / PLE** | `int8` / `int4` UVA KV · `IQ4_NL` NVMe PLE | `q8_0` 2-tier KV · `IQ4_NL` NVMe PLE | `10,240/10,240` (100%) VRAM experts · `int8` unified KV · `Q5_1` `io_uring` `O_DIRECT` PLE |
| **Status** | `v0.1.0` Certified (`8864719`, 6/6 gates · `128/128 0-DIFF`) | `v0.1.0` Certified (`8864719`, 6/6 gates · `4/4 test-gpu` · `0-DIFF`) | `v0.1.0` Verified (`8864719`, `128/128 0-DIFF` · 64K/128K NIAH PASS) |

## Benchmarks

Verified `v0.1.0` (`8864719`) highlights across all three hardware profiles (`0-DIFF` greedy parity, distribution-exact `T>0` rejection sampling, hard memory/thread contracts):

| Profile | Verified `8864719` (`v0.1.0`) Highlights |
| :--- | :--- |
| **DGX Spark GB10 (`sm_121a`)** | `Swift-Qwen4-35B-A3B-Q5_K_M` + `DFlash2` (`403 MiB`) · `10,240/10,240` (100%) VRAM experts · `29,137.0` / `29,873.1 MiB <= 30,720 MiB` · **2K prefill (`B=2044`)**: `nospec` **4,149.8 tok/s** cold PLE (`+17.6%`) / **4,248.4 tok/s** warm PLE (`+7.8%`), `lookup` **3,935.3 tok/s** (`+20.2%`), `hybrid` **3,697.3 tok/s** (`+21.4%`, `79.8` dec) · **Decode**: `nospec` `53.6`, `hybrid` `T=0` **98.1–160.4 tok/s** (`128/128 0-DIFF`), `hybrid` `T>0` (`1.0/0.95/20`) **75.5–103.9 tok/s**, `think_temp=1.0 -> 0.7` **105.9 tok/s** (`acc 3.948`) · **NIAH**: 64K PASS (`3,573.1` pf / `91.0` dec), 128K PASS (`3,513.7` pf / `76.3` dec) |
| **RTX 5070 Ti 16 GB (`sm_120a`, Wave 18)** | `zako-lamq14` (`--vram-target-mib 11000`, `11,082.4 / 11,412 MiB` VRAM, `+0.0 MiB` delta, `7,896.1 / 10,000 MiB` RSS, `STACK:0 LOCAL:0`) · **Prefill**: 16K no-DFlash2 **3,056.8–3,084.5 tok/s** diverse / **3,544.0 tok/s** homo; `+DFlash2` 1K **1,503.2** (`+103.0%`), 4K **2,316.5** (`+67.8%`), 16K **2,536.5** (`+17.2%`; **3,303.6** @ `ZAKO_PF_CHUNK=4096`); 64K `+DFlash2` **1,884.3** cold (`34.2s`, `98.35` dec) / **409,453.9** prefix-cached (`0.157s`, `107.09` dec) · **Decode**: `NOSPEC` `83.6`, `HYBRID` `T=0` **153.5–337.1 tok/s** (`0-DIFF`), `T>0` (`1.0/0.95/20`) **81.9–234.5 tok/s**, `think_temp=1.0 -> 0.7` **79.4–83.3 tok/s** · `4/4 test-gpu` PASS |
| **RTX 3050 6 GB (`sm_86`)** | `Cyber-Q4_K_M` + `DFlash2` (`dflash2_q4.q4iq`, `402 MiB` file, `159 MiB` VRAM + 0-VRAM UVA codebooks, `--kv int8`) · `4.60 GiB` ledger / `4.90 GiB` `nvidia-smi` (`<= 5.69 GiB`) · **Decode**: `dflash` **40.5 tok/s** (`1.70×` vs `23.8` `nospec`), `hybrid` **40.0 tok/s** (`3.256×` acc, `128/128 0-DIFF`), `T>0` `hybrid` (`1.0/0.95/20`) **37.0 tok/s** (coherent), `lookup` `24.6–29.6 tok/s` · **NIAH**: 24K PASS (`228` pf / `29.9` dec, `4.89 GiB`) · `4/4` CPU tests PASS |

Headline `HYBRID` (DFlash2 + suffix n-gram) suite throughput (`0-DIFF` greedy verified at `256K` context / `32K` output):

| Benchmark | RTX 5070 Ti 16 GB (`sm_120a`) | RTX 3050 6 GB (`sm_86`) |
| :--- | :---: | :---: |
| **20-problem Python (`pass@1`)** | **155.88** mean · **194.49** peak (`19/20`, `5.49×` acc) | **57.08 tok/s** (`18/20`) |
| **12-task held-out coding** | **137.67** mean · **189.99** peak (`11/12`, `4.79×` acc) | **52.85 tok/s** (`+10.5%` vs cert baseline) |
| **256K 9-workload greedy** (prac-8 / all-9) | **116.47** / **132.74 tok/s** | **49.24** / **53.83 tok/s** |
| **Peak VRAM / Host RAM / Threads** | `11,082.4 MiB` / `7,896.1 MiB` / `12` | `4.60 GiB` ledger (`5,024 MiB` 256K cert) / `9,713 MiB` / `8` |

<details>
<summary><strong>Certified v0.1.0 Release Gates (6/6 PASS on <code>sm_120a</code> &amp; <code>sm_86</code>)</strong></summary>

Machine-verified at `max_seq = 262,144` and `max_new = 32,768`:
- **`sm_120a`:** [`docs/release_cert_256k_sm120.json`](docs/release_cert_256k_sm120.json) · [`docs/eval_v010_sm120.json`](docs/eval_v010_sm120.json) (`zako-lamq14` + `dflash2_m4_coding_v4.q4iq`)
- **`sm_86`:** [`docs/release_cert_256k_sm86.json`](docs/release_cert_256k_sm86.json) · [`docs/eval_v010_sm86.json`](docs/eval_v010_sm86.json) (`zako-core` + `dflash2_q4.q4iq`)

| Gate / Metric | RTX 5070 Ti 16 GB (`sm_120a`) | RTX 3050 6 GB (`sm_86`) |
| :--- | :---: | :---: |
| Fail-closed 6-gate cert | **PASS** (`passed: true`) | **PASS** (`passed: true`) |
| Held-out 12-task (`HYBRID` vs `NOSPEC`) | **11/12 (`91.7%`)** · **136.39** vs `80.71` tok/s | **9/12 (`75.0%`)** · **47.81** vs `24.93` tok/s |
| 20-problem Python (`pass@1`, `HYBRID`) | **19/20 (`95.0%`)** · **144.51 tok/s** | **18/20 (`90.0%`)** · **57.08 tok/s** |
| Full 32,768-tok decode (`gen_32k`) | **118.67 tok/s** (`276.1s`, `0` invalid) | **29.78 tok/s** (`1,100.2s`, `0` invalid) |
| 250K needle retrieval (`prompt_len=250K`) | **PASS** (`full_256k` cert green) | **PASS** (`582.95` prefill, `30.21` decode) |
| HTTP soak + mid-stream cancel | **PASS** (`36` reqs, `9/9` cancels, `+0.28 MiB` RSS) | **PASS** (`28` reqs, `12/12` cancels, `+0.31 MiB` RSS) |
| 256K 8-workload greedy (`HYBRID` vs `NOSPEC`) | **108.96** vs `79.20` tok/s (`1.38×`) | **39.17** vs `24.46` tok/s (`1.60×`) |
| 256K coding-harness suite | **6 / 6 pass** | **6 / 6 pass** |
| Greedy parity (`DFlash2` & `HYBRID` vs `NOSPEC`) | **0 / 32 diffs** | **0 / 32 diffs** (`128/128` at `8864719`) |
| Sampled dist-eq (`48` draws, `T=0.9`, `α=0.01`) | **PASS** (`TVD=0.0506`, `p=1.00`) | **PASS** (`TVD=0.0625`, `p=1.00`) |
| Peak VRAM / Host RAM / Orphans | `11,322` / `8,855 MiB` / `0` | `5,024` / `9,713 MiB` / `0` |

Full 9-workload matrices, SHA-256 hashes, and reproduction commands: [`docs/04-benchmarks.md`](docs/04-benchmarks.md).

</details>

## Architecture

Qwen4-35B-A3B pairs 40 layers (30 Gated DeltaNet + 10 Sparse Full Attention QSA-Top2048), 10,240 routed MoE experts (`256`/layer, top-8 active), and a Per-Layer Embedding (PLE) table (`10.73 GiB` `IQ4_NL` or `14.31 GiB` `Q5_1`, auto-detected). `zako` maps weights and KV across three tiers on discrete GPUs and collapses Tier 1+2 into coherent unified memory on GB10:

| Tier | Medium | Contents | Access Path |
| :--- | :--- | :--- | :--- |
| **Tier 1** | **GPU VRAM / Unified** | Dense weights, DFlash2 drafter (`159 MiB` VRAM on `sm_86`, `403 MiB` unified on `sm_121a`), hot MoE experts (`58.3–70.2%` on `sm_120a`; `10,240/10,240` 100% resident `swift_q5km.q4iq` + `2.66 GiB` `int8` KV on `gb10-30gb`), hot KV + QSA indexer | GDDR6 / GDDR7 (`<= 5.69 GiB` / `<= 11,412 MiB`) or GB10 unified (`<= 30,720 MiB`) |
| **Tier 2** | **Pinned UVA RAM** | Discrete GPUs only: warm MoE experts, 0-VRAM DFlash2 UVA codebooks (`sm_86`), 256K overflow KV (`int4` / `int8` / `q8_0`), `<= 512 MiB` prefix cache *(bypassed on `gb10-30gb`)* | Zero-copy PCIe UVA (`<= 10,000 MiB` RSS) |
| **Tier 3** | **Direct NVMe SSD** | `embed_tokens` (`Q5_K`/`Q8_0`/`BF16`), PLE table (`IQ4_NL` or `Q5_1`, `~0 GiB` RAM), cold MoE experts (`sm_86`) | Zero-dep Linux `io_uring` QD=32 `O_DIRECT` (`37.3×` faster NVMe reads, `pread` fallback) |

```text
zako (CLI dispatcher) ──┬──> zako-core   [sm_86, sm_120a, sm_121a]  .q4iq + io_uring O_DIRECT PLE (IQ4_NL / Q5_1)
                        └──> zako-lamq14 [sm_120a]                  LAMQ-14.7GB safetensors-mmap + 2-tier Q8 KV
```

- **Query-Sparse Attention (QSA) & Prefill Fusion:** Single-pass BF16/INT8 Tensor Core group scorer + SMEM radix select over 256K context with zero split-K scratch; on GB10 `sm_121a`, RoPE LUT (`4.5×`), fused `hc_up` BF16-TC + 4-stream mix (`1.85×`, `-5.12 GB`), and vectorized GDN prefill push 2K prefill past `4,150–4,248 tok/s`.
- **Blackwell Grouped-GEMM MoE & Zero-Tax DFlash2 Prefill (`sm_120a`):** Wave 17–18 custom grouped BF16-TC MoE prefill (`3,056.8–3,084.5 tok/s` diverse / `3,544.0 tok/s` homo at 16K) plus streaming TC DFlash2 tap accumulation with `0-MiB` `d_logits` aliasing (`+103%` 1K / `+67.8%` 4K / `+17.2%` 16K `+DFlash2` prefill) and zero-VRAM union-KV staging (`+53–99%` 32K–128K prefill).
- **Hybrid Speculative Decode (`T=0` & `T>0`):** `AdaptiveSpecCostModel` picks DFlash2 (`T=4/6/8`) or suffix n-gram (`B<=256`) per step with `0-DIFF` greedy parity (`128/128`) and distribution-exact `T>0` rejection sampling (`min(1, p/q)` + Leviathan residual) in both `zako-core` and `zako-lamq14`.
- **`.q4iq` Container:** 64-byte-aligned zero-loss format for `zako-core` and DFlash2 drafters — see [`docs/05-models-and-formats.md`](docs/05-models-and-formats.md).

## Quickstart

### 1. Build Engine & Python Env (`uv`)

```bash
# Auto-detect host GPU (sm_86 / sm_121a -> zako + zako-core; sm_120a -> adds zako-lamq14)
make -C engines/zako -j$(nproc)

# Explicit target overrides (x86_64 and ARM64 aarch64)
make -C engines/zako ARCH=sm_86 -j$(nproc)
make -C engines/zako ARCH=sm_120a -j$(nproc)
make -C engines/zako ARCH=sm_121a -j$(nproc)    # DGX Spark (NVIDIA GB10, aarch64)

# Python tooling environment via uv (Python >= 3.14)
uv venv .venv --python 3.14
uv pip install --python .venv/bin/python numpy tokenizers jinja2 pytest
```

### 2. CLI Inference

> **CLI Note:** Always pass `--dflash <path-to-drafter.q4iq>` whenever running `--mode hybrid` or `--mode dflash`.

```bash
# RTX 5070 Ti (sm_120a) — LAMQ-14.7GB + M4 v4 drafter
OMP_NUM_THREADS=12 ./engines/zako/zako-lamq14 \
  --model-dir models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB \
  --dflash models/DFlash2/dflash2_m4_coding_v4.q4iq \
  --vram-target-mib 11000 --max-seq 262144 --max-new 512 --mode hybrid

# RTX 3050 6 GB (sm_86) — Cyber-Q4_K_M + DFlash2 (6 GB VRAM-safe, --kv int8)
./engines/zako/zako-core \
  --model models/Cyber-Q4_K_M/cyber_q4km.q4iq \
  --ple-gguf models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --kv int8 --max-seq 262144 --max-new 256 --mode hybrid

# DGX Spark GB10 (sm_121a, aarch64) — Swift-Qwen4-35B-A3B Q5_K_M + DFlash2 (403 MiB)
ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 ./engines/zako/zako-core \
  --model models/Swift-Qwen4-35B-A3B-Q5_K_M/swift_q5km.q4iq \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --kv int8 --max-seq 262144 --max-new 32768 --mode hybrid
```

### 3. Tests & Release Gates

```bash
# CPU-only C++ contracts/NEON/AVX-VNNI (4/4) + Python unit tests (100 passed)
make -C engines/zako test
.venv/bin/python -m pytest -q tests/test_model_registry.py tests/test_serve_zako.py \
  tests/test_build_manifest.py tests/test_release_gate.py tests/test_spec_distribution.py

# Live GPU release gates (run on idle target GPU)
make -C engines/zako test-gpu                                         # sm_120a (4/4)
.venv/bin/python -u tests/test_gpu_regression.py                      # sm_86 (6/6)
.venv/bin/python -u tests/test_256k_harness.py --live-gpu \
  --profile rtx5070ti --max-seq 262144 --kv q8_0 --mode hybrid        # 6/6 harness
```

## Serving

[`serve_zako.py`](engines/zako/tools/serve_zako.py) provides a production OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/v1/engine/load`, `/v1/engine/unload`) with tool calls, `reasoning_content`, reasoning effort (`xhigh`/`high`/`low`/`off`, defaulting to `xhigh` for Swift), multi-session LRU prefix caching, cooperative mid-stream `CANCEL`, `429` backpressure, idle unload, and a ready-to-use systemd user unit template in [`deploy/zako-serve.service`](deploy/zako-serve.service). Full guide: [`docs/06-serving-and-clients.md`](docs/06-serving-and-clients.md).

- **Qwen4 Sampling Defaults (`--sampling-preset qwen4`):**
  - **Thinking ON:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0` (`1.0/0.95/20/0.0`).
  - **Thinking OFF (`enable_thinking=false` / `reasoning_effort=off`):** `temperature=0.0` (exact `0-DIFF` greedy).
  - **Phase-Split (`think_temperature`):** Optional `think_temperature` (e.g., `think_temperature=1.0` inside `<think>...</think>`, switching to `temperature=0.7` for the final answer after `</think>`, token `248069`).
- **Prefix-Cache Telemetry & `cached_tokens`:** Reports OpenAI-compatible `usage.prompt_tokens_details.cached_tokens` on both sync responses and SSE streams (`stream_options.include_usage`), backed by a multi-session `PrefixCacheTracker` LRU (`ZAKO_PREFIX_CACHE_SESSIONS=8`) exposed under `/health` `prefix_cache`.
- **Cooperative `CANCEL`:** When an SSE client disconnects mid-stream, `serve_zako.py` sends a cooperative `CANCEL` command to the live engine over stdin—aborting the active generation cleanly with preserved KV and `engine_restarts=0`.

```bash
# Auto-detect GPU & models/ with 5-minute scale-to-zero idle unload
.venv/bin/python engines/zako/tools/serve_zako.py \
  --track auto --host 127.0.0.1 --port 8080 --lazy-load --idle-timeout 300

# DGX Spark (GB10) — Swift-Qwen4-35B-A3B Q5_K_M + DFlash2 (reasoning=xhigh default)
.venv/bin/python engines/zako/tools/serve_zako.py \
  --track gb10 --model Swift-Qwen4-35B-A3B-Q5_K_M \
  --dflash models/DFlash2/dflash2_q4.q4iq --port 8080
```

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Swift-Qwen4-35B-A3B-Q5_K_M",
    "reasoning_effort": "xhigh",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++17."}],
    "max_tokens": 512,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

## Limits & Scope

- **No third-party side-by-side baseline:** No external local LLM engine was benchmarked on the same `sm_120a` / `sm_86` / `sm_121a` hosts.
- **Speculative decode ceilings:** Synthetic periodic lookup peaks (`81.4–262.9 tok/s`) apply only when output repeats prompt or prior spans.

## Documentation

| Document | Scope |
| :--- | :--- |
| [`docs/01-architecture.md`](docs/01-architecture.md) | Bounded contexts, hardware contracts, 3-tier & GB10 unified memory, `io_uring` PLE, QSA, hybrid `T=0`/`T>0` spec decode |
| [`docs/02-ampere-sm86-research.md`](docs/02-ampere-sm86-research.md) | RTX 3050 6 GB (`sm_86`) roofline, kernel waves, `930b98a` `128/128 0-DIFF`, DFlash2 in 6 GB (`40.5 tok/s`), 24K NIAH |
| [`docs/03-blackwell-sm120-research.md`](docs/03-blackwell-sm120-research.md) | RTX 5070 Ti 16 GB (`sm_120a`) Waves 5–18, Grouped-GEMM MoE prefill, Wave 18 DFlash2 prefill tax removal, union-KV staging |
| [`docs/04-benchmarks.md`](docs/04-benchmarks.md) | `8864719` cross-GPU summary, 9-workload matrices, 256K harness results, SHA-256 hashes, reproduction commands |
| [`docs/05-models-and-formats.md`](docs/05-models-and-formats.md) | `.q4iq` format, `pack_q4km.py` / `pack_lamq_experts.py`, model registry, drafter pairing, weight licenses |
| [`docs/06-serving-and-clients.md`](docs/06-serving-and-clients.md) | `serve_zako.py` CLI/API, `cached_tokens`, `PrefixCacheTracker`, `deploy/zako-serve.service`, scale-to-zero, client setup |
| [`docs/07-gb10-sm121a-dgx.md`](docs/07-gb10-sm121a-dgx.md) | DGX Spark GB10 (`sm_121a`) Rounds 1–7, `4,149.8–4,248.4 tok/s` 2K prefill, `io_uring` PLE, `T>0` spec decode, 64K/128K NIAH |
| [`docs/LAMQ14_P0_P1_P2_REPORT.md`](docs/LAMQ14_P0_P1_P2_REPORT.md) | Historical P0/P1/P2 baseline vs Wave 10 delta and prefix-cache telemetry |
| [`docs/release_cert_256k_sm120.json`](docs/release_cert_256k_sm120.json) · [`eval_v010_sm120.json`](docs/eval_v010_sm120.json) | Machine-verified `v0.1.0` `sm_120a` release cert and live evals |
| [`docs/release_cert_256k_sm86.json`](docs/release_cert_256k_sm86.json) · [`eval_v010_sm86.json`](docs/eval_v010_sm86.json) | Machine-verified `v0.1.0` `sm_86` release cert and live evals |
| [`techniques/README.md`](techniques/README.md) | Index of individual kernel and systems technique notes |

## License

- **Engine code:** GNU General Public License v3.0 ([`LICENSE`](LICENSE)) with an explicit GPLv3 Section 7 CUDA/cuBLAS linking exception ([`LICENSE-CUDA-EXCEPTION`](LICENSE-CUDA-EXCEPTION)).
- **Third-party notices:** Preserved upstream copyright and MIT license notices for reused GGML quantization tables/block layouts are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Model weights:** Weights, tokenizers, and drafters retain their respective upstream licenses (e.g., Apache-2.0 for Qwen4-35B-A3B and `ukisai/Swift-Qwen4-35B-A3B`) and are not covered by `zako`'s GPL-3.0 code license.
