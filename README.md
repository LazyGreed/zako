<div align="center">

# `zako`

### Unified Multi-Arch Native C++/CUDA Engine for Qwen4-35B-A3B (`sm_86` Ampere + `sm_120a` Blackwell)

**Zero PyTorch. Zero `llama.cpp`. One repository for `LookAtMyQuant-5.3-13.5GB` (`rtr3`/`rtr4`), `LookAtMyQuant-14.7GB` (`262K`), and `Cyber Q4_K_M` (`131K`) — with strict per-GPU hardware contracts enforced in code.**

<p>
  <img src="https://img.shields.io/badge/CUDA-sm__86_%7C_sm__120a-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA sm_86 and sm_120a"/>
  <img src="https://img.shields.io/badge/Runtime-Zero_PyTorch_C%2B%2B17-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="Zero PyTorch C++17"/>
  <img src="https://img.shields.io/badge/Models-LAMQ_13.5G_%7C_14.7G_%7C_Cyber_Q4KM-1F6F78?style=flat-square" alt="Supported Models"/>
  <img src="https://img.shields.io/badge/Parity-0--DIFF_Greedy-C84B31?style=flat-square" alt="0-DIFF Parity"/>
  <img src="https://img.shields.io/badge/License-MIT-4A5568?style=flat-square" alt="License"/>
</p>

<p>
  <a href="docs/01-architecture.md"><strong>Architecture (DDD)</strong></a> ·
  <a href="docs/02-rtx3050-ampere-journey.md">RTX 3050 (Ampere) Journey</a> ·
  <a href="docs/03-rtx5070ti-blackwell-journey.md">RTX 5070 Ti (Blackwell) Journey</a> ·
  <a href="docs/04-benchmarks-and-reproduce.md">Benchmarks & Reproduce</a> ·
  <a href="techniques/README.md">Techniques KB</a>
</p>

</div>

---

## Performance Across GPUs

`zako` auto-detects the host GPU (`sm_86` vs `sm_120a`) at build time and enforces the matching `HardwareProfile` contract (`rtx3050-6gb` vs `rtx5070ti-16gb`) at runtime.

| Target GPU | Model Track | Context | Decode Throughput | Peak VRAM | Host RAM | CPU Threads | Parity |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **RTX 3050 6GB** (`sm_86`) | **LAMQ 5.3-13.5GB** (`zako-core`) | `131K` | **41.06 tok/s** (`turbo`) · **34.24** (`sweetspot`) · **37.4** (`stock` INT8 KV DFlash2) | `4.84–4.85 GiB` (`< 5 GiB`) | `8.91–9.51 GiB` (`< 10 GiB`) | `≤ 8` pinned | `128/128` 0-DIFF |
| **RTX 3050 6GB** (`sm_86`) | **Cyber Q4_K_M** (`zako-core`) | `131K` | **12.64 tok/s** (`VERBATIM_EDIT`) · **8.99** (`TOOL_CALLING`) | `4.90 GiB` (`< 5 GiB`) | `9.54 GiB` (`< 10 GiB`) | `≤ 8` pinned | `64/64` 0-DIFF |
| **RTX 5070 Ti 16GB** (`sm_120a`) | **LAMQ 14.7GB** (`zako-lamq14`) | `262K` | **87.77 tok/s** pure (**91.02** peak) · **905.7 tok/s** 256K prefill | `10.70 GiB` (`67.2%`) | `4.34 GiB` (`≤ 15 GiB`) | `≤ 12` | `ALL_PASS` (256K NIAH) |
| **RTX 5070 Ti 16GB** (`sm_120a`) | **Cyber Q4_K_M** (`zako-core`) | `131K` | **252.3** peak verbatim · **130.6** DFlash2 · **228** agg (`B=8`) | `62.8–69.5%` | `12.10 GiB` (`≤ 15 GiB`) | `≤ 12` | `0-DIFF` |

---

## Architecture (Unified Multi-Arch DDD)

```text
zako (unified CLI dispatcher)
 ├── zako-core    [sm_86 & sm_120a] ── Cyber Q4_K_M + LookAtMyQuant-5.3-13.5GB (rtr3/rtr4, 4 routers, DFlash2, Paged KV, Tier-4 NVMe)
 └── zako-lamq14  [sm_120a only]    ── LookAtMyQuant-14.7GB standalone 262K safetensors mmap engine
```

- **Single Shared Core (`engines/zako/csrc/core/`):** Both GPUs build `zako-core` from the exact same `engine_iq.cu`, `kernels_iq_sm86.cuh`, `kernels_iq_w4.cuh`, `kernels_lamq_sm86.cuh`, and `cpu_cold_moe.hpp`—meaning `rtx5070ti` also gains native `LAMQ-5.3-13.5GB` (`rtr3`/`rtr4` + 4 switchable routers + DFlash2) for free.
- **Runtime Hardware Contracts (`engine_contracts.hpp`):** `HardwareProfile::detect()` inspects total GPU VRAM (overridable via `ZAKO_PROFILE=rtx3050|rtx5070ti`) and clamps CPU threads, RAM, VRAM, and `ConfidenceVerifyPolicy` latency priors automatically.
- **Conditional Blackwell Backend (`engines/zako/csrc/lamq14_sm120/`):** Automatically compiled by `Makefile` when `ARCH=sm_120*`, skipped cleanly on Ampere `sm_86`.

---

## Quickstart

```bash
# 1. Auto-detect GPU (sm_86 or sm_120a) and build unified binaries
make -C engines/zako -j$(nproc)

# 2. Run C++ contract & cold-MoE regression tests
make -C engines/zako test

# 3. Launch OpenAI-compatible server (auto-detects GPU hardware profile)
TRACK=lamq13 ./scripts/launch.sh   # LookAtMyQuant-5.3-13.5GB (stock router, INT8 KV, Qwen4 sampling)
TRACK=cyber  ./scripts/launch.sh   # Cyber Q4_K_M + DFlash2
TRACK=lamq14 ./scripts/launch.sh   # LookAtMyQuant-14.7GB 262K (RTX 5070 Ti sm_120a)
```

To force a specific architecture or hardware profile:

```bash
make -C engines/zako ARCH=sm_86      # Ampere (builds zako + zako-core)
make -C engines/zako ARCH=sm_120a    # Blackwell (builds zako + zako-core + zako-lamq14)
ZAKO_PROFILE=rtx3050 ./engines/zako/zako --model ...
```

---

## License

MIT — see [`LICENSE`](LICENSE).
