<div align="center">

# `zako`

**Native C++17/CUDA inference engine for Qwen4-35B-A3B at 256K context / 32K output on 6–16 GB consumer GPUs.**

[![Status](https://img.shields.io/badge/status-v0.1.0--dev%20(pre--release%20research)-D97706?style=flat-square)](#v010-gates)
[![CUDA](https://img.shields.io/badge/CUDA-sm__86%20%7C%20sm__120a%20%7C%20GB10%20profile-76B900?style=flat-square)](#quickstart)
[![Context](https://img.shields.io/badge/context-256K%20%2F%2032K-2563EB?style=flat-square)](#benchmarks)
[![API](https://img.shields.io/badge/API-OpenAI%20HTTP%2FSSE-0F766E?style=flat-square)](#serving)

[Benchmarks](#benchmarks) · [v0.1.0 Gates](#v010-gates) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Serving](#serving) · [Limits](#limits) · [Docs](#documentation)

</div>

`zako` runs Qwen4-35B-A3B directly in C++17 and CUDA without PyTorch or `llama.cpp`. Every run enforces hard per-GPU VRAM, host RAM, and CPU thread caps in [`engine_contracts.hpp`](engines/zako/csrc/core/engine_contracts.hpp) while preserving `0-DIFF` greedy parity and distribution-equivalent speculative sampling.

## Benchmarks

> **Status:** `v0.1.0-dev` (pre-release research). No production release is tagged until all open `v0.1.0` gates pass.

### Measured Results

All numbers below are machine-verified at `max_seq = 262,144` and `max_new = 32,768` configuration under strict desktop/laptop resource caps. Raw telemetry and per-case logs live in the pre-release verification snapshots:
- **RTX 5070 Ti 16 GB (`sm_120a`):** [`docs/release_cert_256k_sm120.json`](docs/release_cert_256k_sm120.json) (`b868f5b`, `zako-lamq14` + M4 `v3` drafter)
- **RTX 3050 Laptop 6 GB (`sm_86`):** [`docs/release_cert_256k_sm86.json`](docs/release_cert_256k_sm86.json) (`b12f7ac`, `zako-core`)

| Metric (256K Context / 32K Output) | RTX 5070 Ti 16 GB (`sm_120a`) | RTX 3050 Laptop 6 GB (`sm_86`) |
| :--- | :---: | :---: |
| Backend / Model / KV | `zako-lamq14` · `LAMQ-14.7GB` · `q8_0` | `zako-core` · `LAMQ-5.3` / `Q4_K_M` · `int4` |
| Drafter (`HYBRID`) | `dflash2_m4_coding_v3.q4iq` (M4 `v3`) | `dflash2_q4.q4iq` |
| **Practical 8-workload mean** (`HYBRID` vs `NOSPEC`) | **108.96 tok/s** vs `79.20` (**1.38×**) | **39.17 tok/s** vs `24.46` (**1.60×**) |
| **All-9 mean** (`HYBRID` vs `NOSPEC`) | **122.94 tok/s** vs `79.81` (**1.54×**) | **43.87 tok/s** vs `24.80` (**1.77×**) |
| Synthetic lookup ceiling (`HYBRID` vs `NOSPEC`) | **234.8 tok/s** vs `84.7` (**2.77×**) | **81.4 tok/s** vs `27.5` (**2.96×**) |
| Long-context prefill (61,203-tok harness) | **1,229.1 tok/s** (`49.8s` TTFT, needle pass) | **570.8 tok/s** (`107.2s` TTFT, needle pass) |
| Wave 9 32K–128K prefill gain (union-KV staging) | **+53% to +99%** over UVA fallback | Zero-VRAM union-KV UVA `int4` staging |
| Sustained decode (2,250-tok harness) | **127.06 tok/s** (`122.48` e2e) | **48.98 tok/s** (`47.95` e2e) |
| Prefix cache TTFT (1,062-tok repeat) | `2.706s -> 0.036s` (`0` diffs) | `2.187s -> 0.105s` (`0` diffs) |
| 256K coding-harness suite | **6 / 6 pass** | **6 / 6 pass** |
| Greedy parity (`DFlash2` & `HYBRID` vs `NOSPEC`) | **0 / 32 diffs** (rollback `0` diffs) | **0 / 32 diffs** (rollback `0` diffs) |
| Sampled dist-eq (`48` draws, `T=0.9`, `α=0.01`) | **PASS** (`HYBRID` `TVD=0.0506`, `p=1.00`) | **PASS** (`HYBRID` `TVD=0.0625`, `p=1.00`) |
| Peak VRAM / Cap | `11,320 MiB` (`69.44%`) / `11,412 MiB` (`70%`) | `5,024 MiB` / `5,050 MiB` |
| Peak Host RAM / Cap | `9,423.4 MiB` / `10,000 MiB` | `9,962.1 MiB` / `10,000 MiB` |
| CPU thread cap / Orphan processes | `<= 12` threads / `0` | `<= 8` threads / `0` |

Full 9-workload breakdown (`novel_code`, `code_edit`, `tool_call`, `reasoning`, `long_needle`, `bug_fix`, `multi_tool_json`, `sql_analytics`, `synthetic_lookup_ceiling`) and reproduction commands are in [`docs/04-benchmarks.md`](docs/04-benchmarks.md).

### Theoretical Ceilings

- **200 practical tok/s target:** Engineering target for both `sm_86` and `sm_120a` profiles without violating VRAM/RAM/thread caps or fidelity; **not yet reached** (current measured practical 8-workload means: `108.96 tok/s` on `sm_120a`, `39.17 tok/s` on `sm_86`).
- **PCIe / NVMe bandwidth ceiling:** Practical non-repetitive decode is bounded by PCIe Gen4/Gen5 UVA and NVMe expert fetch bandwidth (`~12.5 GB/s` on RTX 3050 laptop PCIe Gen4 x8; `~40%` UVA experts on RTX 5070 Ti under `<= 70%` VRAM). Synthetic periodic lookup ceilings (`81.4–234.8 tok/s` in the 9-workload matrix; up to `998.84 tok/s` on `DEF32768`) apply only to repetitive spans.

## v0.1.0 Gates

**Unverified / Open `v0.1.0` Gates** (required before tagging `v0.1.0`):
- **True 256K context + 32K generation validation:** End-to-end live-GPU validation at full 256K populated context and 32K generated output (current harness validates up to 61,203-tok prefill and 2,250-tok decode under `max_seq=262144`).
- **Dynamic expert residency & joint scheduling:** Online hot-set migration, acceptance-aware prefetching, and joint speculation + residency scheduling.
- **GB10 unified-memory backend:** Hardware profile & zero-copy unified-memory policy are defined in [`hw_detect.hpp`](engines/zako/csrc/include/hw_detect.hpp); native GB10 (`sm_121`) kernel/runtime execution is unverified on hardware.
- **Held-out coding & quality evals:** Full HumanEval+, LiveCodeBench v6, and independent baseline quality/throughput comparisons.

## Architecture

Qwen4-35B-A3B has 40 layers (30 Gated DeltaNet + 10 Sparse Full Attention QSA-Top2048), 10,240 routed MoE experts (`256`/layer, top-8 active), and a `10.73 GiB` Per-Layer Embedding (PLE) table. `zako` maps weights and KV across three memory tiers to stay inside strict VRAM and RSS caps:

| Tier | Medium | Contents (`zako-core` `sm_86` / `zako-lamq14` `sm_120a`) | Access Path |
| :--- | :--- | :--- | :--- |
| **Tier 1** | **GPU VRAM** | Dense weights, DFlash2 drafter, hot routed MoE experts (routing-sorted), hot KV + QSA indexer | GDDR6 / GDDR7 direct (`<= 5,050` / `<= 11,412 MiB`) |
| **Tier 2** | **Pinned UVA RAM** | Warm routed MoE experts, 256K overflow KV tier (`int4` on `sm_86`, `q8_0` on `sm_120a`), bounded `<= 512 MiB` prefix cache | Zero-copy PCIe UVA (`<= 10,000 MiB` total RSS) |
| **Tier 3** | **Direct NVMe SSD** | `embed_tokens`, `10.73 GiB` PLE table, cold routed MoE experts (`zako-core` `sm_86`) | `O_DIRECT` / `pread` bypassing page cache |

```text
                    zako (engines/zako/csrc/zako_main.cpp)
                CLI dispatcher -> execv(zako-core | zako-lamq14)
                     |                                     |
                     v                                     v
       zako-core [sm_86 & sm_120a]            zako-lamq14 [sm_120a only]
       - Cyber Q4_K_M & LAMQ-5.3-13.5GB       - LAMQ-14.7GB safetensors-mmap
       - 256K zero-copy UVA INT4 KV           - 256K Two-Tier VRAM+UVA Q8 KV
       - AVX-VNNI cold MoE + O_DIRECT NVMe    - Dual-stream batched MoE dequant
       - Shared engine_contracts.hpp + AdaptiveSpecCostModel + serve_zako.py
```

Key runtime mechanisms:
- **QSA (Query-Sparse Attention):** BF16/INT8 Tensor Core group scorer + SMEM radix select evaluates top-512/top-2048 sparse keys across 256K context in one pass without split-K scratch.
- **Zero-VRAM Union-KV Staging:** Reuses existing dequant scratch during `>64K` prefill to stage UVA KV writes without extra VRAM allocation (`+53–99%` 32K–128K prefill on `sm_120a`; 256K UVA `int4` KV on `sm_86`).
- **DFlash2 / N-Gram Hybrid Speculative Decode:** `AdaptiveSpecCostModel` selects verify width (`T=4/6/8` DFlash2 or `B<=256` suffix n-gram) per step from unbiased acceptance MLE and measured PCIe/NVMe latency, with rejection sampling preserving exact target distributions.
- **M4 `v3` Coding Drafter:** 5-layer quantized DFlash2 drafter (`dflash2_m4_coding_v3.q4iq`) trained on a 444-prompt coding/agentic corpus harvested directly from `zako-lamq14` (`scripts/m4_drafter/`).

## Quickstart

### Build

```bash
# Auto-detect host GPU (sm_86 -> zako + zako-core; sm_120a -> adds zako-lamq14)
make -C engines/zako -j$(nproc)

# Explicit target overrides
make -C engines/zako ARCH=sm_86 -j$(nproc)
make -C engines/zako ARCH=sm_120a -j$(nproc)
```

### CLI Inference

```bash
# RTX 5070 Ti (sm_120a) — LAMQ-14.7GB + M4 v3 drafter at 256K context
./engines/zako/zako-lamq14 \
  --model-dir models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB \
  --dflash models/DFlash2/dflash2_m4_coding_v3.q4iq \
  --max-seq 262144 --max-new 512 --mode hybrid

# RTX 3050 6 GB (sm_86) — LAMQ-5.3 + DFlash2 at 256K context (UVA INT4 KV)
./engines/zako/zako-core \
  --model models/Cyber-Q4_K_M/cyber_q4km.q4iq \
  --ple-gguf models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  --lamq-meta models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin \
  --lamq-experts models/LookAtMyQuant-5.3-13.5GB/lamq_experts.bin \
  --dflash models/Cyber-Q4_K_M/dflash2_q4.q4iq \
  --kv int4 --max-seq 262144 --max-new 256 --mode hybrid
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
  --dflash models/DFlash2/dflash2_m4_coding_v3.q4iq --draws 48         # dist-eq check
python3 -u tests/test_256k_harness.py --live-gpu --profile rtx5070ti \
  --max-seq 262144 --kv q8_0 --mode hybrid                             # 6/6 harness
```

## Serving

`engines/zako/tools/serve_zako.py` exposes an OpenAI-compatible HTTP/SSE API (`/v1/chat/completions`, `/v1/models`, `/health`) with tool calls, reasoning effort control, bounded prefix caching, mid-stream cancellation, HTTP 429 queue backpressure, and HTTP 400 overflow rejection.

```bash
# Direct server launch with custom M4 v3 drafter override
python3 engines/zako/tools/serve_zako.py \
  --track lamq14 --mode hybrid --max-seq 262144 \
  --dflash models/DFlash2/dflash2_m4_coding_v3.q4iq \
  --host 127.0.0.1 --port 8080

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
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++17."}],
    "max_tokens": 512,
    "stream": true
  }'
```

## Limits

- **Hardwired hardware profiles:** `HardwareProfile::detect()` supports `rtx3050-6gb` (`<= 5,050 MiB` VRAM, `<= 10,000 MiB` RAM, `<= 8` threads) and `rtx5070ti-16gb` (`<= 11,412 MiB` / `70%` NVML VRAM, `<= 10,000 MiB` RAM, `<= 12` threads). GPUs below `sm_80` or unknown `ZAKO_PROFILE` values fail closed.
- **Target-matched drafter weights:** `dflash2_m4_coding_v3.q4iq` is distilled from `zako-lamq14` (`LAMQ-14.7GB`). Pairing it with `Cyber Q4_K_M` or `LAMQ-5.3` on `sm_86` reduces acceptance rate; use `dflash2_q4.q4iq` on `zako-core`.
- **Single-model scope:** Kernels, GDN recurrence, QSA sparse indexing, and PLE tables are built specifically for Qwen4-35B-A3B (`40` layers, `256` experts, `248,320` vocab). Other architectures are not supported.
- **PCIe / NVMe floor on novel text:** Practical non-repetitive decode (`39.17 tok/s` on RTX 3050, `108.96 tok/s` on RTX 5070 Ti) is bounded by PCIe UVA / NVMe expert fetch bandwidth; synthetic periodic lookup ceilings (`81.4–234.8 tok/s`) apply only when output repeats prompt or prior spans.

## Documentation

| Document | Scope |
| :--- | :--- |
| [`docs/01-architecture.md`](docs/01-architecture.md) | Bounded contexts, hardware contracts, 3-tier memory, QSA, union-KV staging, hybrid spec decode |
| [`docs/02-ampere-sm86-research.md`](docs/02-ampere-sm86-research.md) | RTX 3050 6 GB (`sm_86`) roofline, kernel waves, 131K–256K bugs & fixes, negative findings |
| [`docs/03-blackwell-sm120-research.md`](docs/03-blackwell-sm120-research.md) | RTX 5070 Ti 16 GB (`sm_120a`) Waves 5–10, union-KV prefill staging, M4 `v3` drafter, rejected ideas |
| [`docs/04-benchmarks.md`](docs/04-benchmarks.md) | Complete 9-workload matrices, 256K harness results, SHA-256 hashes, and reproduction commands |
| [`docs/LAMQ14_P0_P1_P2_REPORT.md`](docs/LAMQ14_P0_P1_P2_REPORT.md) | Historical P0/P1/P2 baseline (`37f31b0`) vs Wave 10 (`b868f5b`) delta and prefix-cache telemetry |
| [`docs/release_cert_256k_sm120.json`](docs/release_cert_256k_sm120.json) | Machine-verified Wave 10 `v0.1.0-dev` (pre-release research) 256K/32K snapshot (`sm_120a`) |
| [`docs/release_cert_256k_sm86.json`](docs/release_cert_256k_sm86.json) | Machine-verified Wave 8 `v0.1.0-dev` (pre-release research) 256K/32K snapshot (`sm_86`) |
| [`techniques/README.md`](techniques/README.md) | Index of individual kernel and systems technique notes |

## License

MIT — see [`LICENSE`](LICENSE).
