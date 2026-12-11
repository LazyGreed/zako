# `zako`

**Native C++17/CUDA inference engine for Qwen4-35B-A3B on consumer Ampere (`sm_86`) and Blackwell (`sm_120a`) GPUs.**

`zako` runs Qwen4-35B-A3B without PyTorch or `llama.cpp`, enforcing hard per-GPU memory and thread budgets in code (`engines/zako/csrc/core/engine_contracts.hpp`). It supports `LookAtMyQuant-5.3-13.5GB` (`rtr3`/`rtr4`, 131K–163K context), `LookAtMyQuant-14.7GB` (131K–262K context), and `Cyber Q4_K_M` (131K context) with bit-exact greedy parity (`0-DIFF` between `NOSPEC` and `HYBRID`), distribution-preserving speculative sampling for nonzero temperature/top-p/top-k/penalties, and a unified OpenAI-compatible HTTP/SSE server (`engines/zako/tools/serve_zako.py`).

- [Architecture](docs/01-architecture.md)
- [Ampere `sm_86` Research Note (RTX 3050 6 GB)](docs/02-ampere-sm86-research.md)
- [Blackwell `sm_120a` Research Note (RTX 5070 Ti 16 GB)](docs/03-blackwell-sm120-research.md)
- [Benchmarks & Reproduction](docs/04-benchmarks.md)
- [Blackwell P0/P1/P2 Empirical Verification Report](docs/LAMQ14_P0_P1_P2_REPORT.md)
- [Techniques Index](techniques/README.md)

## Verified Throughput

All measurements enforce runtime hardware contracts (`rtx3050-6gb`: `<= 8` pinned CPU threads, `<= 10,000 MiB` host RSS, `<= 5,050 MiB` VRAM; `rtx5070ti-16gb`: `<= 12` CPU threads, `< 10 GiB` / `10,240 MiB` host RSS, `<= 70%` / `11,412 MiB` NVML VRAM).

### Practical Non-Repetitive Workloads (`zako-lamq14`, RTX 5070 Ti `sm_120a`)

40-run empirical suite (`benchmarks/bench_lamq14_practical.py`, `37f31b0`) across `novel_code`, `code_edit`, `reasoning`, `tool_call`, and `long_ctx_retrieval` (15.8K prompt), `Peak RSS = 5.40 GiB (< 10 GiB)`, `Peak NVML = 11,392 MiB (69.88% <= 70%)`:

| Regime | `NOSPEC` | `DFlash2` | `Lookup` | `HYBRID` | Peak Workload |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Greedy** (`temp=0.0`) | `68.18 tok/s` | `69.37 tok/s` | `75.06 tok/s` | **81.65 tok/s** (`+19.6%`) | `reasoning`: **108.66–118.18 tok/s** |
| **Sampled** (`temp=0.7, top_p=0.9, top_k=20, pres=0.3`) | `64.29 tok/s` (`+26.9%`) | `63.57 tok/s` (`+17.0%`) | **69.34 tok/s** (`+25.9%`) | `63.39 tok/s` (`+44.1%`) | `reasoning`: **81.98 tok/s** |

- **Bounded Prefix Cache (`<= 512 MiB` Host RAM, `0` VRAM):** `8.7K` multi-turn continuation TTFT `7,980.3 ms -> 296.3 ms` (**26.93×**, `0/32` diffs); exact repeat `8,212.1 ms -> 53.0 ms` (**155.03×**).

### Long-Context & Synthetic Periodic-Lookup Ceilings

| GPU | Backend / Model | Regime | Decode Throughput | Prefill | Peak VRAM | Peak RSS | Parity |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **RTX 3050 6 GB** (`sm_86`) | `zako-core` / LAMQ-5.3 (`turbo`, INT4 KV) | Short-ctx (`max_new=2048`) | **338.9 tok/s** wall (**363.9** `B=128` steady-state) | — | `4.91 GiB` | `9,980 MiB` | `256/256` 0-DIFF |
| **RTX 3050 6 GB** (`sm_86`) | `zako-core` / LAMQ-5.3 (`turbo`, INT4 KV) | **128K + 32K sustained** (`131,072` in + `32,752` out) | **322.8 tok/s** wall (`avg_accept=237.4`, `T=256`, `101.5s`) | **794.4 tok/s** (`165.0s`) | `4.91 GiB` | `9,956 MiB` | `64/64` 0-DIFF |
| **RTX 3050 6 GB** (`sm_86`) | `zako-core` / LAMQ-5.3 (`turbo`, INT4 KV) | `8K` / `32K` (`hybrid-both`) | **34.9–36.4 tok/s** `HYBRID` · **21.2–21.9** `NOSPEC` | **802.2 tok/s** (8K) · **802.1** (32K) | `4.90 GiB` | `9,988 MiB` | `64/64` 0-DIFF |
| **RTX 5070 Ti 16 GB** (`sm_120a`) | `zako-lamq14` / LAMQ-14.7GB (131K) | **131K + 32K `HYBRID`** (`DEF32768` / `DEF16384`) | **998.84 tok/s** (`DEF32768`) · **940.85** (`DEF16384`) | **2,511.65 tok/s** (130K, `51.76s`) | `11,382 MiB` (`69.8%`) | `6.25–7.13 GiB` | `512/512` 0-DIFF |
| **RTX 5070 Ti 16 GB** (`sm_120a`) | `zako-lamq14` / LAMQ-14.7GB (262K) | **256K + 32K `HYBRID`** (`DEF32768`) / `NOSPEC` (Wave 12) | **891.21 tok/s** (`DEF32768`) · **64.05** `NOSPEC` @ 256K | **2,398.11 tok/s** (256K VRAM KV) · **776.6** (Two-Tier KV) | `11,310–11,382 MiB` (`69.4–69.8%`) | `7.57–7.94 GiB` | `512/512` 0-DIFF |

## System Overview

```text
zako (CLI dispatcher, engines/zako/csrc/zako_main.cpp)
 ├── zako-core    [sm_86 & sm_120a]  Cyber Q4_K_M + LAMQ-5.3-13.5GB (rtr3/rtr4, DFlash2, Paged KV, Tier-4 O_DIRECT NVMe)
 └── zako-lamq14  [sm_120a only]     LAMQ-14.7GB standalone 131K–262K safetensors-mmap engine (Two-Tier KV, prefix cache)
```

Both GPUs share `engines/zako/csrc/core/` and the unified OpenAI-compatible HTTP/SSE server `engines/zako/tools/serve_zako.py`. `HardwareProfile::detect()` inspects total GPU VRAM at startup (overridable via `ZAKO_PROFILE=rtx3050|rtx5070ti`) and clamps thread count, host RAM, VRAM, and speculation latency priors before allocating memory.

## Build & Run

```bash
# Build for the host GPU (auto-detects sm_86 or sm_120a)
make -C engines/zako -j$(nproc)

# Run hardware-contract and AVX-VNNI cold-MoE parity tests
make -C engines/zako test

# Run Blackwell GPU regression suite (context overflow, bit-exact rollback, sampled spec decode, <10 GiB RSS)
make -C engines/zako test-gpu

# Start the unified OpenAI-compatible HTTP/SSE server
TRACK=lamq13 ./scripts/launch.sh   # LookAtMyQuant-5.3-13.5GB (131K)
TRACK=cyber  ./scripts/launch.sh   # Cyber Q4_K_M + DFlash2 (131K)
TRACK=lamq14 ./scripts/launch.sh   # LookAtMyQuant-14.7GB (262K, sm_120a)
```

Explicit architecture override:

```bash
make -C engines/zako ARCH=sm_86
make -C engines/zako ARCH=sm_120a
```

## License

MIT — see [LICENSE](LICENSE).
