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

`zako` runs Qwen4-35B-A3B directly in C++17 and CUDA—no PyTorch, no `llama.cpp`. Every run enforces hard per-GPU VRAM, host RAM, and CPU thread contracts in [`engine_contracts.hpp`](engines/zako/csrc/core/engine_contracts.hpp) with `0-DIFF` greedy parity and distribution-equivalent speculative sampling.

## Hardware Profiles

| Profile | RTX 3050 Laptop 6 GB | RTX 5070 Ti 16 GB | DGX Spark (NVIDIA GB10) |
| :--- | :--- | :--- | :--- |
| **Target / Host** | `sm_86` · `x86_64` (AVX-VNNI) | `sm_120a` · `x86_64` (AVX-VNNI) | `sm_121a` · `aarch64` (Grace) |
| **Engine Binary** | `zako-core` | `zako-lamq14` / `zako-core` | `zako-core` (`ZAKO_PROFILE=gb10`) |
| **Memory Cap** | `<= 5,050 MiB` (`4.75/5.69 GiB`) + `<= 10 GiB` RAM | `<= 11,412 MiB` (`11 GiB` cap) + `<= 10 GiB` RAM | `<= 30,720 MiB` (`29,873 MiB` verified unified) |
| **CPU Threads** | `<= 8` | `<= 12` | `<= 8` (`8` verified) |
| **Default Model** | `Cyber-Q4_K_M` / `LAMQ-5.3` | `LAMQ-14.7GB` (Wave 16G) | `Swift-Qwen4-35B-A3B-Q5_K_M` + `DFlash2` (`403 MiB`) |
| **256K KV / PLE** | `int4` UVA KV · `IQ4_NL` NVMe PLE | `q8_0` 2-tier KV · `IQ4_NL` NVMe PLE | `10,240/10,240` VRAM experts · `int8` unified KV · `Q5_1` NVMe PLE |
| **Status** | `v0.1.0` Certified (6/6 gates · `e8284f1`) | `v0.1.0` Certified (6/6 gates · `e8284f1`) | `v0.1.0` Verified (`e8284f1`, `128/128 0-DIFF`) |

## Benchmarks

Verified `v0.1.0` (`e8284f1`) highlights across all three hardware profiles (`0-DIFF` greedy parity, hard memory/thread contracts):

| Profile | Verified `e8284f1` Highlights |
| :--- | :--- |
| **RTX 3050 6 GB (`sm_86`)** | `Cyber-Q4_K_M` · `4.75/5.69 GiB` VRAM · **114–130 tok/s** prefill · `0-DIFF` `lookup` · cooperative `CANCEL` |
| **RTX 5070 Ti 16 GB (`sm_120a`, Wave 16G)** | **1,710 tok/s** 16K `+DFlash2` · **2,917 tok/s** 16K no-DFlash2 · **84.9 tok/s** `NOSPEC` · **153.5 tok/s** `HYBRID` (`11 GiB` cap) / **168.4 tok/s** uncapped · `0` spills · `0-DIFF` |
| **DGX Spark GB10 (`sm_121a`)** | `Swift-Qwen4-35B-A3B-Q5_K_M` + `DFlash2` (`403 MiB`) · `10,240/10,240` VRAM experts · `29,873 MiB <= 30,720 MiB` · **122.3 tok/s** `hybrid` (`2.28×`, `128/128 0-DIFF`) · **3,584 tok/s** 2K prefill · **53.6 tok/s** `nospec` · `8` threads |

Headline `HYBRID` (DFlash2 + suffix n-gram) suite throughput on `main` (Wave 14–15A, `0-DIFF` greedy verified at `256K` context / `32K` output):

| Benchmark | RTX 5070 Ti 16 GB (`sm_120a`) | RTX 3050 6 GB (`sm_86`) |
| :--- | :---: | :---: |
| **20-problem Python (`pass@1`)** | **155.88** mean · **194.49** peak (`19/20`, `5.49×` acc) | **57.08 tok/s** (`18/20`) |
| **12-task held-out coding** | **137.67** mean · **189.99** peak (`11/12`, `4.79×` acc) | **52.85 tok/s** (`+10.5%` vs `v0.1.0`) |
| **256K 9-workload greedy** (prac-8 / all-9) | **116.47** / **132.74 tok/s** | **49.24** / **53.83 tok/s** |
| **Peak VRAM / Host RAM / Threads** | `11,306 MiB` / `7,907 MiB` / `12` | `5,014 MiB` / `9,713 MiB` / `8` |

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
| Greedy parity (`DFlash2` & `HYBRID` vs `NOSPEC`) | **0 / 32 diffs** | **0 / 32 diffs** |
| Sampled dist-eq (`48` draws, `T=0.9`, `α=0.01`) | **PASS** (`TVD=0.0506`, `p=1.00`) | **PASS** (`TVD=0.0625`, `p=1.00`) |
| Peak VRAM / Host RAM / Orphans | `11,322` / `8,855 MiB` / `0` | `5,024` / `9,713 MiB` / `0` |

Full 9-workload matrices, SHA-256 hashes, and reproduction commands: [`docs/04-benchmarks.md`](docs/04-benchmarks.md).

</details>

## Architecture

Qwen4-35B-A3B pairs 40 layers (30 Gated DeltaNet + 10 Sparse Full Attention QSA-Top2048), 10,240 routed MoE experts (`256`/layer, top-8 active), and a Per-Layer Embedding (PLE) table (`10.73 GiB` `IQ4_NL` or `14.31 GiB` `Q5_1`, auto-detected). `zako` maps weights and KV across three tiers on discrete GPUs and collapses Tier 1+2 into coherent unified memory on GB10:

| Tier | Medium | Contents | Access Path |
| :--- | :--- | :--- | :--- |
| **Tier 1** | **GPU VRAM / Unified** | Dense weights, DFlash2 drafter, hot MoE experts (`70.2%` on `sm_120a`; 100% resident `~24.2 GiB` `swift_q5km.q4iq` + `2.66 GiB` `int8` KV on `gb10-30gb`), hot KV + QSA indexer | GDDR6 / GDDR7 (`<= 5,050` / `<= 11,412 MiB`) or GB10 unified (`<= 30,720 MiB`) |
| **Tier 2** | **Pinned UVA RAM** | Discrete GPUs only: warm MoE experts, 256K overflow KV (`int4` / `q8_0`), `<= 512 MiB` prefix cache *(bypassed on `gb10-30gb`)* | Zero-copy PCIe UVA (`<= 10,000 MiB` RSS) |
| **Tier 3** | **Direct NVMe SSD** | `embed_tokens` (`Q5_K`/`Q8_0`/`BF16`), PLE table (`IQ4_NL` or `Q5_1`, `~0 GiB` RAM), cold MoE experts (`sm_86`) | `O_DIRECT` / `pread` bypassing page cache |

```text
zako (CLI dispatcher) ──┬──> zako-core   [sm_86, sm_120a, sm_121a]  .q4iq + O_DIRECT PLE (IQ4_NL / Q5_1)
                        └──> zako-lamq14 [sm_120a]                  LAMQ-14.7GB safetensors-mmap + 2-tier Q8 KV
```

- **Query-Sparse Attention (QSA):** Single-pass BF16/INT8 Tensor Core group scorer + SMEM radix select over 256K context with zero split-K scratch.
- **Zero-VRAM Union-KV Staging:** Reuses dequant scratch during `>64K` prefill (`+53–99%` 32K–128K prefill on `sm_120a`).
- **Hybrid Speculative Decode:** `AdaptiveSpecCostModel` picks DFlash2 (`T=4/6/8`) or suffix n-gram (`B<=256`) per step with distribution-exact rejection sampling.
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

```bash
# RTX 5070 Ti (sm_120a) — LAMQ-14.7GB + M4 v4 drafter
./engines/zako/zako-lamq14 \
  --model-dir models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB \
  --dflash models/DFlash2/dflash2_m4_coding_v4.q4iq \
  --max-seq 262144 --max-new 512 --mode hybrid

# RTX 3050 6 GB (sm_86) — LAMQ-5.3 + DFlash2 (UVA INT4 KV)
./engines/zako/zako-core \
  --model models/Cyber-Q4_K_M/cyber_q4km.q4iq \
  --ple-gguf models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  --lamq-meta models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin \
  --lamq-experts models/LookAtMyQuant-5.3-13.5GB/lamq_experts.bin \
  --dflash models/Cyber-Q4_K_M/dflash2_q4.q4iq \
  --kv int4 --max-seq 262144 --max-new 256 --mode hybrid

# DGX Spark GB10 (sm_121a, aarch64) — Swift-Qwen4-35B-A3B Q5_K_M + Q5_1 O_DIRECT PLE
ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 ./engines/zako/zako-core \
  --model models/Swift-Qwen4-35B-A3B-Q5_K_M/swift_q5km.q4iq \
  --ple-gguf models/Swift-Qwen4-35B-A3B-Q5_K_M/Swift-Qwen4-35B-A3B-Q5_K_M-00002-of-00002.gguf \
  --kv int8 --max-seq 262144 --max-new 32768 --mode hybrid
```

### 3. Tests & Release Gates

```bash
# CPU-only C++ contracts/NEON/AVX-VNNI + Python unit tests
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

[`serve_zako.py`](engines/zako/tools/serve_zako.py) provides an OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/v1/engine/load`, `/v1/engine/unload`) with tool calls, `reasoning_content`, reasoning effort (`xhigh`/`high`/`low`/`off`, defaulting to `xhigh` for Swift), prefix caching, cooperative mid-stream `CANCEL`, `429` backpressure, and idle unload. Full guide: [`docs/06-serving-and-clients.md`](docs/06-serving-and-clients.md).

- **Qwen4 Sampling Defaults (`--sampling-preset qwen4`):**
  - **Thinking ON:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0` (`1.0/0.95/20/0.0`).
  - **Thinking OFF (`enable_thinking=false` / `reasoning_effort=off`):** `temperature=0.0` (exact `0-DIFF` greedy).
  - **Phase-Split (`think_temperature`):** Optional `think_temperature` (e.g., `think_temperature=1.0` inside `<think>...</think>`, switching to `temperature=0.7` for the final answer after `</think>`).
- **Cooperative `CANCEL`:** When an SSE client disconnects mid-stream, `serve_zako.py` sends a cooperative `CANCEL` command to the live engine over stdin—aborting the active generation cleanly without restarting the worker or wiping the warm KV prefix cache.

```bash
# Auto-detect GPU & models/ with 5-minute scale-to-zero idle unload
.venv/bin/python engines/zako/tools/serve_zako.py \
  --track auto --host 127.0.0.1 --port 8080 --lazy-load --idle-timeout 300

# DGX Spark (GB10) — Swift-Qwen4-35B-A3B Q5_K_M (reasoning=xhigh default)
.venv/bin/python engines/zako/tools/serve_zako.py \
  --track gb10 --model Swift-Qwen4-35B-A3B-Q5_K_M --port 8080
```

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Swift-Qwen4-35B-A3B-Q5_K_M",
    "reasoning_effort": "xhigh",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++17."}],
    "max_tokens": 512,
    "stream": true
  }'
```

## Limits & Scope

- **No third-party side-by-side baseline:** No external local LLM engine was benchmarked on the same `sm_120a` host.
- **Speculative decode ceilings:** Synthetic periodic lookup peaks (`81.4–262.9 tok/s`) apply only when output repeats prompt or prior spans.

## Documentation

| Document | Scope |
| :--- | :--- |
| [`docs/01-architecture.md`](docs/01-architecture.md) | Bounded contexts, hardware contracts, 3-tier & GB10 unified memory, QSA, hybrid spec decode |
| [`docs/02-ampere-sm86-research.md`](docs/02-ampere-sm86-research.md) | RTX 3050 6 GB (`sm_86`) roofline, kernel waves, 131K–256K fixes, negative findings |
| [`docs/03-blackwell-sm120-research.md`](docs/03-blackwell-sm120-research.md) | RTX 5070 Ti 16 GB (`sm_120a`) Waves 5–10, union-KV staging, M4 drafter, rejected ideas |
| [`docs/04-benchmarks.md`](docs/04-benchmarks.md) | Full 9-workload matrices, 256K harness results, SHA-256 hashes, reproduction commands |
| [`docs/05-models-and-formats.md`](docs/05-models-and-formats.md) | `.q4iq` format, `pack_q4km.py` / `pack_lamq_experts.py`, model registry, weight licenses |
| [`docs/06-serving-and-clients.md`](docs/06-serving-and-clients.md) | `serve_zako.py` CLI/API, scale-to-zero, reasoning effort, client setup |
| [`docs/07-gb10-sm121a-dgx.md`](docs/07-gb10-sm121a-dgx.md) | DGX Spark GB10 (`sm_121a`) unified memory, `Q5_K_M` + `DFlash2` verification |
| [`docs/LAMQ14_P0_P1_P2_REPORT.md`](docs/LAMQ14_P0_P1_P2_REPORT.md) | Historical P0/P1/P2 baseline vs Wave 10 delta and prefix-cache telemetry |
| [`docs/release_cert_256k_sm120.json`](docs/release_cert_256k_sm120.json) · [`eval_v010_sm120.json`](docs/eval_v010_sm120.json) | Machine-verified `v0.1.0` `sm_120a` release cert and live evals |
| [`docs/release_cert_256k_sm86.json`](docs/release_cert_256k_sm86.json) · [`eval_v010_sm86.json`](docs/eval_v010_sm86.json) | Machine-verified `v0.1.0` `sm_86` release cert and live evals |
| [`techniques/README.md`](techniques/README.md) | Index of individual kernel and systems technique notes |

## License

- **Engine code:** GNU General Public License v3.0 ([`LICENSE`](LICENSE)) with an explicit GPLv3 Section 7 CUDA/cuBLAS linking exception ([`LICENSE-CUDA-EXCEPTION`](LICENSE-CUDA-EXCEPTION)).
- **Third-party notices:** Preserved upstream copyright and MIT license notices for reused GGML quantization tables/block layouts are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Model weights:** Weights, tokenizers, and drafters retain their respective upstream licenses (e.g., Apache-2.0 for Qwen4-35B-A3B and `ukisai/Swift-Qwen4-35B-A3B`) and are not covered by `zako`'s GPL-3.0 code license.
