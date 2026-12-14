<div align="center">

# zako

**Native C++17 / CUDA inference engine for Qwen4-35B-A3B & Gemma-4-26B-A4B-IT at 256K context.**

[![Release](https://img.shields.io/badge/release-v0.1.0-111827?style=flat-square)](#performance)
[![CUDA](https://img.shields.io/badge/CUDA-sm__86%20%7C%20sm__120a%20%7C%20sm__121a-76B900?style=flat-square)](#performance)
[![API](https://img.shields.io/badge/API-OpenAI%20HTTP%2FSSE-2563EB?style=flat-square)](#serving)
[![License](https://img.shields.io/badge/license-GPLv3%20%2B%20CUDA-4B5563?style=flat-square)](#license)

[Research](#research) · [Performance](#performance) · [Quickstart](#quickstart) · [Architecture](#architecture) · [Serving](#serving) · [Docs](#documentation) · [License](#license)

</div>

`zako` runs Qwen4-35B-A3B (`zako-core` / `zako-lamq14`) and Gemma-4-26B-A4B-IT NVFP4 (`zako-gemma4`) directly in C++17 and CUDA—no PyTorch, no `llama.cpp`, with a multi-model OpenAI router (`TRACK=dgx-dual`) for pinned + lazy-loaded serving. Every profile enforces hard VRAM, host RAM, and CPU thread limits in [`engine_contracts.hpp`](engines/zako/csrc/core/engine_contracts.hpp) with exact `0-DIFF` greedy parity and distribution-exact `T > 0` speculative decoding.

---

## Research

**[Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint)** — the interactive Living Notebook article explains memory placement, hardware specialization, speculative verification, prefix reuse, and the limits of the current evidence. See the [research note and experiment agenda](docs/09-inference-under-constraint.md).

## Performance

| Hardware | Target | Model | Prefill | Decode (`T=0`) | Decode (`T>0`) | Peak Memory | Parity |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **RTX 3050 6 GB** | `sm_86` | `Cyber-Q4_K_M` + DFlash2 | `228 tok/s` *(24K)* | **`40.5 tok/s`** DFLASH; `40.0` HYBRID | **`46.0 tok/s`** | `4.60 GiB` ledger / `5,050 MiB` cap | `128/128 0-DIFF` |
| **RTX 5070 Ti 16 GB** | `sm_120a` | `LAMQ-14.7GB` + DFlash2 | **`3,085 tok/s`** *(16K, NOSPEC)* | **`153–337 tok/s`** | **`82–235 tok/s`** | `11,082 / 11,412 MiB` | `0-DIFF` · `0` spills |
| **DGX Spark GB10** | `sm_121a` | `Swift-Q4_K_XL` + DFlash2 | **`3,597 tok/s`** *(256K cold, HYBRID)* | **`125–129 tok/s`** *(32K)* | **`76 tok/s`** *(256K)* | `27,837 / 30,720 MiB unified` | `128/128 0-DIFF` · NIAH PASS |
| **DGX Spark GB10** | `sm_121a` | `Gemma-4-26B-A4B-IT` NVFP4 + Assistant | **`1,602 tok/s`** *(6.5K)*; `108` *(256K)* | **`49–67 tok/s`** *(0–6.5K)*; `44.8` *(1K cont.)* | **`63.8 tok/s`** *(bilingual)* | `18.25 GiB` *(256K FP8 KV)* | `64/64 0-DIFF` · 256K needle `FAIL` |

- **Long context:** profiles configure 256K (`262,144`) total context and up to 32K (`32,768`) output, subject to the total sequence budget; NIAH retrieval passes at **24K** (`sm_86`), **64K** (`sm_120a`, `409.5K tok/s` prefix-cached), and **64K / 128K** (`sm_121a`, `3,514 tok/s` prefill).
- **Practical greedy decode (eight workloads; NOSPEC → HYBRID):** RTX 3050 24.46 → 39.17 tok/s (1.60×); RTX 5070 Ti 79.20 → 108.96 tok/s (1.38×). Selected peaks use different workloads, quantizations and cache conditions; no independent matched-engine baseline is established.
- **Full breakdown:** See [`docs/04-benchmarks.md`](docs/04-benchmarks.md) and machine-verified release certs ([`sm_120a`](docs/release_cert_256k_sm120.json), [`sm_86`](docs/release_cert_256k_sm86.json)).

---

## Quickstart

### 1. Build

```bash
# RTX 3050 6 GB (Ampere sm_86)
make -C engines/zako core ARCH=sm_86 -j$(nproc)

# RTX 5070 Ti 16 GB (Blackwell sm_120a)
make -C engines/zako lamq14 ARCH=sm_120a -j12

# NVIDIA DGX Spark GB10 (Blackwell sm_121a, aarch64)
make -C engines/zako core ARCH=sm_121a -j8
make -C engines/zako zako-gemma4 ARCH=sm_121a -j8
```

### 2. Serve

```bash
# Auto-detect GPU & models/ (with 5-minute scale-to-zero idle unload)
uv run python engines/zako/tools/serve_zako.py \
  --track auto --host 127.0.0.1 --port 8080 --lazy-load --idle-timeout 300

# DGX Spark GB10 dual-model router (Gemma 4 pinned + Qwen4 lazy 300s idle)
TRACK=dgx-dual ./scripts/launch.sh
```

### 3. Query

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Swift-Qwen4-35B-A3B-Q4_K_XL",
    "reasoning_effort": "xhigh",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++17."}],
    "max_tokens": 512,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

<details>
<summary><strong>Direct C++ CLI (benchmarking &amp; offline runs)</strong></summary>

```bash
# DGX Spark GB10 — Swift-Qwen4-35B-A3B Q4_K_XL + DFlash2 (hybrid, default)
ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 ./engines/zako/zako-core \
  --model models/Swift-Qwen4-35B-A3B-Q4_K_XL/swift_q4kxl.q4iq \
  --ple-gguf models/Swift-Qwen4-35B-A3B-Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --kv int8 --max-seq 262144 --max-new 256 --mode hybrid

# RTX 5070 Ti 16 GB — LAMQ-14.7GB + DFlash2 (hybrid)
OMP_NUM_THREADS=12 ./engines/zako/zako-lamq14 \
  --model models/Qwen4-35B-A3B-LAMQ14/lamq14.q4iq \
  --dflash models/DFlash2/dflash2_m4_coding_v4.q4iq \
  --vram-target-mib 11000 --max-seq 262144 --max-new 256 --mode hybrid

# RTX 3050 6 GB — Cyber-Q4_K_M + DFlash2 (hybrid)
./engines/zako/zako-core \
  --model models/Cyber-Q4_K_M/cyber_q4km.q4iq \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --kv int8 --max-seq 262144 --max-new 256 --mode hybrid
```

> Pass `--dflash <path>` whenever using `--mode hybrid` or `--mode dflash` (use `--mode lookup` or `--mode nospec` without a drafter).

</details>

<details>
<summary><strong>Tests &amp; Verification</strong></summary>

```bash
make -C engines/zako test                                             # C++ CPU contracts & ledger (4/4)
make -C engines/zako test-gpu                                         # sm_120a GPU parity & rollback (4/4)
uv run pytest tests/ --ignore=tests/test_gpu_regression.py            # Server & registry unit suite (100 passed)
```

</details>

<details>
<summary><strong>systemd User Service</strong></summary>

A parameterized systemd user unit is included at [`deploy/zako-serve.service`](deploy/zako-serve.service) (`ZAKO_PROFILE`, `OMP_NUM_THREADS`, `uv run`, `Restart=on-failure`). See [`docs/06-serving-and-clients.md`](docs/06-serving-and-clients.md) for installation steps.

</details>

---

## Architecture

```text
Prompt ──► Prefix Cache (LRU) ──► PLE (O_DIRECT / io_uring) + Dense s8tc / LAMQ
                                          │
                 ┌────────────────────────┴────────────────────────┐
                 ▼                                                 ▼
      MoE Experts (VRAM / UVA / NVMe)                   QSA-Top2048 INT8/Q8 KV
      sm_120a Grouped-GEMM · sm_121a 100% VRAM          GDN + Hyper-Connections
                 └────────────────────────┬────────────────────────┘
                                          ▼
                   Hybrid Speculative Decode (DFlash2 + Prompt Lookup)
                   T=0 Exact 0-DIFF  ·  T>0 Leviathan Rejection Sampling
```

- **Hard memory contracts:** `HardwareProfile` and `AllocationLedger` enforce per-GPU VRAM, host RAM, and thread caps at startup and runtime.
- **3-tier & unified memory:** Experts tier dynamically across VRAM, zero-copy UVA pinned RAM, and NVMe; GB10 keeps all `10,240/10,240` experts resident in VRAM under `30 GiB`.
- **Zero-page-cache PLE:** `O_DIRECT` + Linux `io_uring` (`QD=32` on GB10) streams 14+ GiB PLE tables with `37.3×` faster cold reads and zero OS page-cache bloat.
- **Exact speculative decode:** Combines DFlash2 drafting and prompt lookup with `0-DIFF` greedy parity (`T=0`) and distribution-exact Leviathan rejection sampling (`T>0`).
- **Spill-free Blackwell kernels:** Custom `sm_120a` grouped-GEMM MoE prefill (`STACK:0 LOCAL:0`) and streaming BF16-TC DFlash2 prefill capture (`0.0 MiB` extra VRAM).

---

## Serving

[`serve_zako.py`](engines/zako/tools/serve_zako.py) exposes an OpenAI-compatible HTTP/SSE API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/v1/engine/load`, `/v1/engine/unload`).

| Sampling Mode (`--sampling-preset qwen4`) | `temperature` | `top_p` | `top_k` | `min_p` | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Thinking ON** *(default)* | `1.0` | `0.95` | `20` | `0.0` | `reasoning_effort`: `xhigh` / `high` / `low` |
| **Thinking OFF** | `0.7` | `0.80` | `20` | `0.0` | `presence_penalty=1.5` (explicit `temp=0` -> `0-DIFF` greedy) |
| **Phase-Split** (`think_temperature`) | `1.0 → 0.7` | `0.95` | `20` | `0.0` | Switches temperature on `</think>` (`248069`) |

- **Prefix-cache telemetry:** Populates `usage.prompt_tokens_details.cached_tokens` on sync and SSE (`include_usage`) responses via a multi-session `PrefixCacheTracker` LRU exposed in `/health`.
- **Cooperative `CANCEL`:** Mid-stream client disconnects abort active generation over stdin while preserving KV state (`engine_restarts=0`).
- **Scale-to-zero:** `--lazy-load --idle-timeout 300` unloads the engine cleanly when idle and reloads on the next request.

---

## Documentation

| Document | Contents |
| :--- | :--- |
| [Research note](docs/09-inference-under-constraint.md) | Mechanisms, measured evidence, assumptions, limitations, experiment agenda |
| [`docs/01-architecture.md`](docs/01-architecture.md) | System design, hardware contracts, memory tiers, `io_uring` PLE, QSA, spec decode |
| [`docs/08-techniques.md`](docs/08-techniques.md) | Complete optimization techniques catalog (quant, kernels, Top-32 verify, SSE) |
| [`docs/02-ampere-sm86-research.md`](docs/02-ampere-sm86-research.md) | RTX 3050 6 GB (`sm_86`) roofline, `128/128 0-DIFF`, DFlash2 in 6 GB, 24K NIAH |
| [`docs/03-blackwell-sm120-research.md`](docs/03-blackwell-sm120-research.md) | RTX 5070 Ti 16 GB (`sm_120a`) Waves 5–18, Grouped-GEMM MoE, DFlash2 prefill |
| [`docs/04-benchmarks.md`](docs/04-benchmarks.md) | Cross-GPU benchmark tables, 256K harness, SHA-256 hashes, repro commands |
| [`docs/05-models-and-formats.md`](docs/05-models-and-formats.md) | `.q4iq` format, packing scripts, model registry, drafter pairing |
| [`docs/06-serving-and-clients.md`](docs/06-serving-and-clients.md) | `serve_zako.py` reference, `cached_tokens`, `systemd`, OpenAI client setup |
| [`docs/07-gb10-sm121a-dgx.md`](docs/07-gb10-sm121a-dgx.md) | DGX Spark GB10 (`sm_121a`) Rounds 1–7, `4.25K tok/s` prefill, 64K/128K NIAH |
| [`docs/LAMQ14_P0_P1_P2_REPORT.md`](docs/LAMQ14_P0_P1_P2_REPORT.md) | Historical P0/P1/P2 baseline and prefix-cache report |
| [`techniques/README.md`](techniques/README.md) | Index of standalone kernel and systems technique notes |

---

## License

- **Engine code:** GNU General Public License v3.0 ([`LICENSE`](LICENSE)) with a Section 7 CUDA/cuBLAS linking exception ([`LICENSE-CUDA-EXCEPTION`](LICENSE-CUDA-EXCEPTION)).
- **Third-party notices:** Upstream GGML quantization tables and MIT notices in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Model weights:** Retain their respective upstream licenses (e.g. Apache-2.0 for Qwen4-35B-A3B).
