# `zako`

**Native C++17/CUDA inference engine for Qwen4-35B-A3B on consumer Ampere (`sm_86`) and Blackwell (`sm_120a`) GPUs.**

`zako` runs Qwen4-35B-A3B without PyTorch or `llama.cpp`, enforcing hard per-GPU memory and thread budgets in code (`engines/zako/csrc/core/engine_contracts.hpp`). It supports `LookAtMyQuant-5.3-13.5GB` (`rtr3`/`rtr4`, 131K context), `LookAtMyQuant-14.7GB` (262K context), and `Cyber Q4_K_M` (131K context) with bit-exact greedy parity (`0-DIFF` between `NOSPEC` and `HYBRID` speculative decode).

- [Architecture](docs/01-architecture.md)
- [Ampere `sm_86` Research Note (RTX 3050 6 GB)](docs/02-ampere-sm86-research.md)
- [Blackwell `sm_120a` Research Note (RTX 5070 Ti 16 GB)](docs/03-blackwell-sm120-research.md)
- [Benchmarks & Reproduction](docs/04-benchmarks.md)
- [Techniques Index](techniques/README.md)

## Verified Throughput

All measurements below enforce the runtime hardware contracts (`rtx3050-6gb`: `<= 8` pinned CPU threads, `<= 10,000 MiB` host RSS, `<= 5,050 MiB` VRAM; `rtx5070ti-16gb`: `<= 12` CPU threads, `<= 15,360 MiB` host RSS, `<= 11,412 MiB` NVML VRAM).

| GPU | Backend / Model | Regime | Throughput | Prefill | Peak VRAM | Peak RSS | Parity |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **RTX 3050 6 GB** (`sm_86`) | `zako-core` / LAMQ-5.3 (`turbo`, INT4 KV) | Short-ctx (`max_new=2048`) | **338.9 tok/s** wall (**363.9** `B=128` steady-state) | — | `4.91 GiB` | `9,980 MiB` | `256/256` 0-DIFF |
| **RTX 3050 6 GB** (`sm_86`) | `zako-core` / LAMQ-5.3 (`turbo`, INT4 KV) | Short-ctx (`max_new=512`) | **288.7 tok/s** def · **275.9** coding | — | `4.91 GiB` | `9,995 MiB` | `256/256` 0-DIFF |
| **RTX 3050 6 GB** (`sm_86`) | `zako-core` / LAMQ-5.3 (`turbo`, INT4 KV) | **131K** (`ctx=130,560`, `max_new=512`) | **115.8 tok/s** wall (**227.0** `B=64`, **168.4** `B=128`) | **634.5 tok/s** (`205.8s`) | `4.90 GiB` | `9,944 MiB` | `64/64` 0-DIFF (8K/32K) |
| **RTX 3050 6 GB** (`sm_86`) | `zako-core` / LAMQ-5.3 (`turbo`, INT4 KV) | `NOSPEC` autoregressive | **27.0 tok/s** short · **22.3** at 8K · **21.0** at 32K | **657.7 tok/s** (8K) | `4.90 GiB` | `9,980 MiB` | Baseline |
| **RTX 5070 Ti 16 GB** (`sm_120a`) | `zako-lamq14` / LAMQ-14.7GB (262K) | `HYBRID` (`T=128`, `def 512`) | **575.4 tok/s** peak (**567.2–575.4**) | — | `10,042 MiB` (`61.6%`) | `5.90 GiB` | `512/512` 0-DIFF |
| **RTX 5070 Ti 16 GB** (`sm_120a`) | `zako-lamq14` / LAMQ-14.7GB (262K) | `NOSPEC` autoregressive | **97.73 tok/s** pure (**93.50** wall) | **905.7 tok/s** (256K) | `10,042 MiB` (`61.6%`) | `5.90 GiB` | `512/512` 0-DIFF |

## System Overview

```text
zako (CLI dispatcher, engines/zako/csrc/zako_main.cpp)
 ├── zako-core    [sm_86 & sm_120a]  Cyber Q4_K_M + LAMQ-5.3-13.5GB (rtr3/rtr4, DFlash2, Paged KV, Tier-4 O_DIRECT NVMe)
 └── zako-lamq14  [sm_120a only]     LAMQ-14.7GB standalone 262K safetensors-mmap engine
```

Both GPUs share `engines/zako/csrc/core/`. `HardwareProfile::detect()` inspects total GPU VRAM at startup (overridable via `ZAKO_PROFILE=rtx3050|rtx5070ti`) and clamps thread count, host RAM, VRAM, and speculation latency priors before allocating memory.

## Build & Run

```bash
# Build for the host GPU (auto-detects sm_86 or sm_120a)
make -C engines/zako -j$(nproc)

# Run hardware-contract and AVX-VNNI cold-MoE parity tests
make -C engines/zako test

# Start the OpenAI-compatible server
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
