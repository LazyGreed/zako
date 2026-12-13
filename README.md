<div align="center">

# `zako`

**Native C++17/CUDA inference engine for Qwen4-35B-A3B at 256K context / 32K output on 6–16 GB consumer GPUs and DGX Spark (GB10).**

[![Release](https://img.shields.io/badge/release-v0.1.0-16A34A?style=flat-square)](#v010-release-status)
[![CUDA](https://img.shields.io/badge/CUDA-sm__86%20%7C%20sm__120a%20%7C%20sm__121%20(GB10)-76B900?style=flat-square)](#quickstart)
[![Context](https://img.shields.io/badge/context-256K%20%2F%2032K-2563EB?style=flat-square)](#benchmarks)
[![API](https://img.shields.io/badge/API-OpenAI%20HTTP%2FSSE-0F766E?style=flat-square)](#serving)
[![License](https://img.shields.io/badge/license-GPLv3-blue?style=flat-square)](#license)

[Benchmarks](#benchmarks) · [v0.1.0 Status](#v010-release-status) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Serving](#serving) · [Limits](#limits) · [Docs](#documentation)

</div>

`zako` runs Qwen4-35B-A3B directly in C++17 and CUDA without PyTorch or `llama.cpp`. Every run enforces hard per-GPU VRAM, host RAM, and CPU thread caps in [`engine_contracts.hpp`](engines/zako/csrc/core/engine_contracts.hpp) while preserving `0-DIFF` greedy parity and distribution-equivalent speculative sampling.

## Benchmarks

> **Release:** `v0.1.0` certified (`passed: true`, `failures: []` on both `sm_120a` and `sm_86`), plus **Wave 14–15A** throughput upgrades on `main`.

### Latest `main` Throughput (Wave 14–15A, `0-DIFF` Verified)

| Suite (`HYBRID` + target-matched DFlash2) | RTX 5070 Ti 16 GB (`sm_120a`, `zako-lamq14`) | RTX 3050 Laptop 6 GB (`sm_86`, `zako-core`) |
| :--- | :---: | :---: |
| **20-problem Python quality** (`pass@1`) | **155.88** mean / **194.49** peak (**205.6** solo `HQ01`, `19/20`, `5.49×` acc) | **57.08 tok/s** (`18/20` at `v0.1.0`) |
| **12-task held-out coding** | **137.67** mean / **189.99** peak (`11/12`, `4.79×` acc) | **52.85 tok/s** (`+10.5%` vs `v0.1.0`) |
| **256K 9-workload greedy** (prac-8 / all-9) | **116.47** prac / **132.74** all-9 (`262.90` ceiling) | **49.24** prac / **53.83** all-9 (`+16.0%` prac) |
| **Peak VRAM / RAM / Threads** | `11,306 MiB` / `7,907 MiB` / `12` | `5,014 MiB` / `9,713 MiB` / `8` |

### Certified `v0.1.0` Release Gates

All numbers below are machine-verified at `max_seq = 262,144` and `max_new = 32,768` under enforced per-GPU VRAM, host RAM, and CPU thread caps:
- **RTX 5070 Ti 16 GB (`sm_120a`):** [`docs/release_cert_256k_sm120.json`](docs/release_cert_256k_sm120.json) · [`docs/eval_v010_sm120.json`](docs/eval_v010_sm120.json) (`zako-lamq14` + `dflash2_m4_coding_v4.q4iq`)
- **RTX 3050 Laptop 6 GB (`sm_86`):** [`docs/release_cert_256k_sm86.json`](docs/release_cert_256k_sm86.json) · [`docs/eval_v010_sm86.json`](docs/eval_v010_sm86.json) (`zako-core` + `dflash2_q4.q4iq`)

| Metric (256K Context / 32K Output) | RTX 5070 Ti 16 GB (`sm_120a`) | RTX 3050 Laptop 6 GB (`sm_86`) |
| :--- | :---: | :---: |
| Fail-closed `v0.1.0` release cert (6/6 gates) | **PASS** (`passed: true`) | **PASS** (`passed: true`) |
| Backend / Model / KV | `zako-lamq14` · `LAMQ-14.7GB` · `q8_0` | `zako-core` · `Cyber-Q4_K_M` / `LAMQ-5.3` · `int4` |
| Drafter (`HYBRID`) | `dflash2_m4_coding_v4.q4iq` | `dflash2_q4.q4iq` |
| **Held-out 12-task coding** (`HYBRID` vs `NOSPEC`) | **11/12 (`91.7%`)** · **136.39** vs `80.71` tok/s (`4.67×` acc) | **9/12 (`75.0%`)** · **47.81** vs `24.93` tok/s (`5.00×` acc) |
| **20-problem Python quality** (`pass@1`, `HYBRID`) | **19/20 (`95.0%`, `0.0` delta)** · **144.51 tok/s** | **18/20 (`90.0%`)** · **57.08 tok/s** |
| **Full 32,768-tok continuous decode** (`gen_32k`) | **118.67 tok/s** (`276.1s`, `0` invalid, `5.58×` acc) | **29.78 tok/s** (`1,100.2s`, `0` invalid, `2.39×` acc) |
| **250K needle retrieval** (`prompt_len=250,000`) | **PASS** (`full_256k` cert gate green) | **PASS** (`582.95` prefill, `30.21` decode, exact match) |
| **HTTP soak + cancel** (`/v1/chat/completions`) | **PASS** (`36` reqs, `9/9` cancels, `+0.28 MiB` RSS drift) | **PASS** (`28` reqs, `12/12` cancels, `+0.31 MiB` RSS drift) |
| **Unified `--track auto` smoke** | **PASS** (`lamq14`, `0` orphans) | **PASS** (`core`, `0` orphans) |
| 256K 8-workload greedy mean (`HYBRID` vs `NOSPEC`) | **108.96 tok/s** vs `79.20` (`1.38×`) | **39.17 tok/s** vs `24.46` (`1.60×`) |
| 256K coding-harness suite | **6 / 6 pass** | **6 / 6 pass** |
| Greedy parity (`DFlash2` & `HYBRID` vs `NOSPEC`) | **0 / 32 diffs** (rollback `0` diffs) | **0 / 32 diffs** (rollback `0` diffs) |
| Sampled dist-eq (`48` draws, `T=0.9`, `α=0.01`) | **PASS** (`HYBRID` `TVD=0.0506`, `p=1.00`) | **PASS** (`HYBRID` `TVD=0.0625`, `p=1.00`) |
| Peak VRAM / Cap | `11,322 MiB` (`69.4%`) / `11,412 MiB` (`70%`) | `5,024 MiB` / `5,050 MiB` |
| Peak Host RAM / Cap | `8,855.1 MiB` / `10,000 MiB` | `9,712.5 MiB` / `10,000 MiB` |
| CPU thread cap / Orphan processes | `<= 12` threads / `0` | `<= 8` threads / `0` |

Full workload matrices, quartile breakdowns, SHA-256 hashes, and reproduction commands are in [`docs/04-benchmarks.md`](docs/04-benchmarks.md).

## v0.1.0 Release Status

- **Measured & Verified (Live GPU — `sm_120a`, `sm_86`):** Both `sm_120a` and `sm_86` pass all 6 fail-closed release gates (`full_256k`, `heldout`, `quality`, `soak`, `spec_distribution`, `manifest`), unified `--track auto` + `--model` registry covering all registered models (including `Swift-Qwen4-35B-A3B` with `xhigh` reasoning default), scale-to-zero idle-unload serving (`--lazy-load`, `--idle-timeout`), and full C++ + Python unit suites.
- **Implemented & Verified on DGX CPU (`NVIDIA GB10`, `sm_121`, `aarch64` Grace CPU):** ARM64 `aarch64` build support, `gb10-30gb` unified-memory contracts (`<= 30 GiB` / `30,720 MiB` combined VRAM+RAM cap, `<= 8` CPU threads, `256K` context / `32K` max output, `int8` KV `2.66 GiB`, zero discrete PCIe staging), `Q5_1` PLE NVMe streaming codec (auto-detected alongside `IQ4_NL`), `Swift-Qwen4-35B-A3B` `Q5_K_M` (`ukisai/Swift-Qwen4-35B-A3B-GGUF`) registry/serving (`--track auto` / `--track gb10` -> `zako-core` with `ZAKO_PROFILE=gb10`), and C++/Python contract and serving unit tests ([`hw_detect.hpp`](engines/zako/csrc/include/hw_detect.hpp)).
- **Pending / Post-`v0.1.0`:**
  - **Live physical GB10 (`sm_121`) GPU benchmark & certification:** Pending physical GB10 GPU availability (CPU build, contracts, `Q5_1` PLE codec, and serving/registry unit tests are verified on DGX CPU).
  - **Independent third-party LLM engine baseline on identical hardware:** No comparable local LLM engine was installed alongside `zako` on the `sm_120a` host for side-by-side throughput/quality comparison.

## Architecture

Qwen4-35B-A3B has 40 layers (30 Gated DeltaNet + 10 Sparse Full Attention QSA-Top2048), 10,240 routed MoE experts (`256`/layer, top-8 active), and a Per-Layer Embedding (PLE) table (`10.73 GiB` `IQ4_NL` or `14.31 GiB` `Q5_1` for `Swift-Qwen4-35B-A3B` `Q5_K_M`, auto-detected). `zako` maps weights and KV across three memory tiers on discrete GPUs—and collapses Tier 1+2 into coherent unified memory with zero discrete PCIe staging on DGX Spark (`gb10-30gb`):

| Tier | Medium | Contents (`sm_86` / `sm_120a` discrete; `gb10-30gb` unified) | Access Path |
| :--- | :--- | :--- | :--- |
| **Tier 1** | **GPU VRAM / Unified** | Dense weights, DFlash2 drafter, hot MoE experts (`70.2%` on `sm_120a`; 100% GPU-resident `~24.2 GiB` `swift_q5km.q4iq` + `2.66 GiB` `int8` KV on `gb10-30gb`), hot KV + QSA indexer | GDDR6 / GDDR7 (`<= 5,050` / `<= 11,412 MiB`) or GB10 unified (`<= 30,720 MiB` combined VRAM+RAM) |
| **Tier 2** | **Pinned UVA RAM** | Discrete GPUs only: warm routed MoE experts, 256K overflow KV (`int4` on `sm_86`, `q8_0` on `sm_120a`), bounded `<= 512 MiB` prefix cache (**bypassed on `gb10-30gb`**) | Zero-copy PCIe UVA (`<= 10,000 MiB` RSS); zero discrete PCIe staging on GB10 |
| **Tier 3** | **Direct NVMe SSD** | `embed_tokens`, PLE table (`10.73 GiB` `IQ4_NL` or `14.31 GiB` `Q5_1`, `~0 GiB` RAM), cold routed MoE experts (`zako-core` `sm_86`) | `O_DIRECT` / `pread` bypassing page cache |

```text
                    zako (engines/zako/csrc/zako_main.cpp)
                CLI dispatcher -> execv(zako-core | zako-lamq14)
                     |                                     |
                     v                                     v
     zako-core [sm_86, sm_120a, sm_121]        zako-lamq14 [sm_120a only]
     - Cyber Q4_K_M, LAMQ-5.3, Swift Q5_K_M    - LAMQ-14.7GB safetensors-mmap
     - 256K UVA INT4 KV / GB10 int8 KV (2.66G) - 256K Two-Tier VRAM+UVA Q8 KV
     - O_DIRECT NVMe PLE (IQ4_NL & Q5_1)       - Dual-stream batched MoE dequant
     - x86_64 AVX-VNNI & aarch64 Grace builds  - Shared engine_contracts.hpp
     - Shared AdaptiveSpecCostModel + serve_zako.py
```

Key runtime mechanisms:
- **QSA (Query-Sparse Attention):** BF16/INT8 Tensor Core group scorer + SMEM radix select evaluates top-512/top-2048 sparse keys across 256K context in one pass without split-K scratch.
- **Zero-VRAM Union-KV Staging:** Reuses existing dequant scratch during `>64K` prefill to stage UVA KV writes without extra VRAM allocation (`+53–99%` 32K–128K prefill on `sm_120a`; 256K UVA `int4` KV on `sm_86`).
- **Fused Suffix/N-Gram + DFlash2 Hybrid Speculative Decode:** `AdaptiveSpecCostModel` selects verify width (`T=4/6/8` DFlash2 or `B<=256` suffix n-gram) per step from unbiased acceptance MLE and measured PCIe/NVMe latency, with rejection sampling preserving exact target distributions.
- **Custom `.q4iq` Binary Format:** Pre-repacked, 64-byte-aligned zero-loss container for `zako-core` and DFlash2 drafters — see [`docs/05-models-and-formats.md`](docs/05-models-and-formats.md).

## Quickstart

### Build

```bash
# Auto-detect host GPU (sm_86/sm_121 -> zako + zako-core; sm_120a -> adds zako-lamq14)
make -C engines/zako -j$(nproc)

# Explicit target overrides (supports x86_64 and ARM64 aarch64 Grace CPU)
make -C engines/zako ARCH=sm_86 -j$(nproc)
make -C engines/zako ARCH=sm_120a -j$(nproc)
make -C engines/zako ARCH=sm_121 -j$(nproc)   # DGX Spark (NVIDIA GB10, aarch64)
```

### CLI Inference

```bash
# RTX 5070 Ti (sm_120a) — LAMQ-14.7GB + M4 v4 drafter at 256K context
./engines/zako/zako-lamq14 \
  --model-dir models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB \
  --dflash models/DFlash2/dflash2_m4_coding_v4.q4iq \
  --max-seq 262144 --max-new 512 --mode hybrid

# RTX 3050 6 GB (sm_86) — LAMQ-5.3 + DFlash2 at 256K context (UVA INT4 KV)
./engines/zako/zako-core \
  --model models/Cyber-Q4_K_M/cyber_q4km.q4iq \
  --ple-gguf models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  --lamq-meta models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin \
  --lamq-experts models/LookAtMyQuant-5.3-13.5GB/lamq_experts.bin \
  --dflash models/Cyber-Q4_K_M/dflash2_q4.q4iq \
  --kv int4 --max-seq 262144 --max-new 256 --mode hybrid

# DGX Spark (NVIDIA GB10, sm_121, aarch64) — Swift-Qwen4-35B-A3B Q5_K_M (~24.2 GiB GPU-resident) + Q5_1 PLE via O_DIRECT NVMe
ZAKO_PROFILE=gb10 ./engines/zako/zako-core \
  --model models/Swift-Qwen4-35B-A3B/swift_q5km.q4iq \
  --ple-gguf models/Swift-Qwen4-35B-A3B/Swift-Qwen4-35B-A3B-Q5_K_M.gguf \
  --kv int8 --max-seq 262144 --max-new 32768 --mode hybrid
```

### Verification & Release Gates

```bash
# C++ contract + AVX-VNNI cold-MoE parity tests, plus Python unit suite
make -C engines/zako test
python3 -m unittest discover -s tests -p "test_*.py"

# Live GPU release gates (run on target GPU)
make -C engines/zako test-gpu                                          # sm_120a (4/4)
python3 -u tests/test_gpu_regression.py                                # sm_86 (6/6)
python3 -u tests/test_spec_distribution.py --track lamq14 \
  --dflash models/DFlash2/dflash2_m4_coding_v4.q4iq --draws 48         # dist-eq check
python3 -u tests/test_256k_harness.py --live-gpu --profile rtx5070ti \
  --max-seq 262144 --kv q8_0 --mode hybrid                             # 6/6 harness
```

## Serving

`engines/zako/tools/serve_zako.py` exposes an OpenAI-compatible HTTP/SSE API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/v1/engine/load`, `/v1/engine/unload`) with tool calls, per-request reasoning effort (`xhigh`/`high`/`low`/`off`), bounded prefix caching, mid-stream cancellation, HTTP `429` backpressure, and scale-to-zero idle unloading. Full guide (including `pi` setup): [`docs/06-serving-and-clients.md`](docs/06-serving-and-clients.md).

```bash
# Auto-detect GPU & default models/ directory, with scale-to-zero idle unload (5 min)
python3 engines/zako/tools/serve_zako.py \
  --track auto --host 127.0.0.1 --port 8080 \
  --lazy-load --idle-timeout 300

# Select a registered model explicitly (Swift-Qwen4-35B-A3B auto-defaults to reasoning=xhigh)
# On DGX Spark (GB10), --track auto or --track gb10 launches zako-core with ZAKO_PROFILE=gb10
python3 engines/zako/tools/serve_zako.py --track auto --model Swift-Qwen4-35B-A3B --port 8080
python3 engines/zako/tools/serve_zako.py --track gb10 --model Swift-Qwen4-35B-A3B --port 8080

# Or via the unified launcher
TRACK=lamq14 ./scripts/launch.sh   # LAMQ-14.7GB (262K, sm_120a)
TRACK=lamq13 ./scripts/launch.sh   # LAMQ-5.3-13.5GB (sm_86 & sm_120a)
TRACK=cyber  ./scripts/launch.sh   # Cyber Q4_K_M (sm_86 & sm_120a)
```

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "reasoning_effort": "xhigh",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++17."}],
    "max_tokens": 512,
    "stream": true
  }'
```

## Limits

- **Hardwired hardware profiles:** `HardwareProfile::detect()` supports `rtx3050-6gb` (`<= 5,050 MiB` VRAM, `<= 10,000 MiB` RAM, `<= 8` threads), `rtx5070ti-16gb` (`<= 11,412 MiB` / `70%` NVML VRAM, `<= 10,000 MiB` RAM, `<= 12` threads), and `gb10-30gb` (`<= 30,720 MiB` / `30 GiB` combined unified VRAM+RAM cap, `<= 8` threads, `int8` KV `2.66 GiB`, zero discrete PCIe staging). GPUs below `sm_80` or unknown `ZAKO_PROFILE` values fail closed.
- **Target-matched drafter weights:** `dflash2_m4_coding_v4.q4iq` (and `v3`) are distilled from `zako-lamq14` (`LAMQ-14.7GB`). Pairing it with `Cyber Q4_K_M` or `LAMQ-5.3` on `sm_86` reduces acceptance rate; use `dflash2_q4.q4iq` on `zako-core`.
- **Single-model scope:** Kernels, GDN recurrence, QSA sparse indexing, and PLE tables are built specifically for Qwen4-35B-A3B (`40` layers, `256` experts, `248,320` vocab). Other architectures are not supported.
- **PCIe / NVMe floor on novel text:** Practical non-repetitive decode (`49.24 tok/s` on RTX 3050, `116.47 tok/s` on RTX 5070 Ti at 256K greedy; `137.7–155.9 tok/s` on `sm_120a` coding/quality suites) is bounded by PCIe UVA / NVMe expert fetch bandwidth; synthetic periodic lookup ceilings (`81.4–262.9 tok/s`) apply only when output repeats prompt or prior spans.

## Documentation

| Document | Scope |
| :--- | :--- |
| [`docs/01-architecture.md`](docs/01-architecture.md) | Bounded contexts, hardware contracts, 3-tier memory, QSA, union-KV staging, hybrid spec decode |
| [`docs/02-ampere-sm86-research.md`](docs/02-ampere-sm86-research.md) | RTX 3050 6 GB (`sm_86`) roofline, kernel waves, 131K–256K bugs & fixes, negative findings |
| [`docs/03-blackwell-sm120-research.md`](docs/03-blackwell-sm120-research.md) | RTX 5070 Ti 16 GB (`sm_120a`) Waves 5–10, union-KV prefill staging, M4 `v3` drafter, rejected ideas |
| [`docs/04-benchmarks.md`](docs/04-benchmarks.md) | Complete 9-workload matrices, 256K harness results, SHA-256 hashes, and reproduction commands |
| [`docs/05-models-and-formats.md`](docs/05-models-and-formats.md) | Custom `.q4iq` binary format, `pack_q4km.py`/`pack_lamq_experts.py`, model registry, drafter pairing |
| [`docs/06-serving-and-clients.md`](docs/06-serving-and-clients.md) | `serve_zako.py` CLI/API, `--lazy-load`/`--idle-timeout` scale-to-zero, reasoning effort, `pi` setup |
| [`docs/LAMQ14_P0_P1_P2_REPORT.md`](docs/LAMQ14_P0_P1_P2_REPORT.md) | Historical P0/P1/P2 baseline (`37f31b0`) vs Wave 10 (`b868f5b`) delta and prefix-cache telemetry |
| [`docs/release_cert_256k_sm120.json`](docs/release_cert_256k_sm120.json) | Machine-verified `v0.1.0` fail-closed 6-gate release cert (`sm_120a`) |
| [`docs/eval_v010_sm120.json`](docs/eval_v010_sm120.json) | Wave 13B live `sm_120a` evals (32K decode, 12-task held-out, 20-prob quality, HTTP soak) |
| [`docs/release_cert_256k_sm86.json`](docs/release_cert_256k_sm86.json) | Machine-verified `v0.1.0` fail-closed 6-gate release cert (`sm_86`) |
| [`docs/eval_v010_sm86.json`](docs/eval_v010_sm86.json) | Wave 13B live `sm_86` evals (250K needle, 32K decode, 12-task held-out, 20-prob quality, HTTP soak) |
| [`techniques/README.md`](techniques/README.md) | Index of individual kernel and systems technique notes |

## License

- **Engine code:** GNU General Public License v3.0 ([`LICENSE`](LICENSE)) with an explicit GPLv3 Section 7 CUDA/cuBLAS linking exception ([`LICENSE-CUDA-EXCEPTION`](LICENSE-CUDA-EXCEPTION)) permitting linking and distribution with the NVIDIA CUDA Runtime, CUDA Driver API, and cuBLAS libraries.
- **Third-party notices:** Preserved upstream copyright and MIT license notices for reused GGML quantization tables/block layouts, plus format/architecture attributions, are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Model weights & checkpoints:** Model weights, tokenizers, and drafter checkpoints retain their respective upstream licenses (e.g., Apache-2.0 for Qwen4-35B-A3B and `ukisai/Swift-Qwen4-35B-A3B`) and are not covered by `zako`'s GPL-3.0 code license.
