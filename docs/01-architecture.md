# Architecture

`zako` partitions inference into four bounded contexts so that Ampere (`sm_86`) and Blackwell (`sm_120a`) share hardware contracts, quantization math, and speculative verification without carrying dead backends.

```text
+-----------------------------------------------------------------------------+
|  zako (engines/zako/csrc/zako_main.cpp)                                     |
|  Inspects --backend / --model -> execv(zako-core | zako-lamq14)             |
+--------------------------------------+--------------------------------------+
                                       |
         +-----------------------------+-----------------------------+
         v                                                           v
+---------------------------------------+   +---------------------------------+
|  Core Engine (csrc/core/)             |   |  Blackwell 262K (lamq14_sm120/) |
|  - engine_iq.cu (sm_86 & sm_120a)     |   |  - zako_lamq.cu (sm_120a only)  |
|  - kernels_iq_sm86.cuh (QSA/GDN/TC)   |   |  - lamq_kernels_sm120.cuh       |
|  - kernels_lamq_sm86.cuh (TF32 MoE)   |   |  - lamq_dflash2_sm120.cuh       |
|  - cpu_cold_moe.hpp (AVX-VNNI LPT)    |   |  - safetensors_mmap.hpp         |
|  - engine_contracts.hpp (hard caps)   |   |  - ple_embed_cpu.hpp            |
+---------------------------------------+   +---------------------------------+
```

## 1. Hardware Contracts (`engine_contracts.hpp`)

`HardwareProfile::detect(vram_total_mb, getenv("ZAKO_PROFILE"))` resolves one of two profiles before any allocation:

| Contract | `rtx3050-6gb` (`sm_86`) | `rtx5070ti-16gb` (`sm_120a`) |
| :--- | :---: | :---: |
| Pinned CPU threads | `<= 8` | `<= 12` |
| Host RSS cap | `<= 10,000 MiB` | `<= 15,360 MiB` |
| VRAM cap | `<= 5,050 MiB` | `<= 11,412 MiB` (`70%` NVML) |
| Speculative parity | `0-DIFF` greedy | `0-DIFF` greedy |

`MemoryBudgetContract::enforce_caps()` clamps CLI and environment overrides fail-closed. `SpeculativeStateGuard` tracks `(pos, epoch)` across GDN recurrent states, PLE convolution buffers, and KV tails so speculative rollbacks cannot leave stale state.

## 2. Four-Tier Memory Hierarchy (`zako-core`)

Qwen4-35B-A3B contains 40 layers (30 Gated DeltaNet + 10 Sparse Full Attention QSA-Top2048), 10,240 routed MoE experts (`256` per layer, top-8 active), a `10.73 GiB` Per-Layer Embedding (PLE) table, and `248,320`-row BF16 embeddings. On a 6 GB laptop GPU, weights are split across four tiers:

1. **Tier 1 — VRAM (`<= 4.91 GiB`):** Packed INT8-TC dense weights (`2.09 GiB`), raw dense weights (`0.43 GiB`), DFlash2 drafter (`159 MiB`), 131K INT4 KV cache + QSA indexer keys, LAMQ scratch (`44 MiB`), and ~`794` hot routed experts (`0.90 GiB`).
2. **Tier 2 — Pinned UVA Host RAM (`7.56 GiB`):** ~`6,539` warm routed experts accessed directly by GPU kernels over PCIe Gen4 x8 (`~12.5 GB/s`).
3. **Tier 3 — On-Demand `pread` / `O_DIRECT` Tables (`288 MiB` hot cache):** `embed_tokens` (`0.95 GiB` on disk) and PLE (`10.73 GiB` on disk) bypass Linux page cache so host RSS stays below `10,000 MiB`.
4. **Tier 4 — `O_DIRECT` NVMe Cold Experts (`2,907` experts, `772 MiB` pinned ring cache):** Fetched in parallel on 8 CPU threads overlapped with shared-expert GPU compute whenever routed in decode or prefill.

## 3. Hybrid Speculative Verification (`DFlash2` + Periodic N-Gram)

`zako` combines two complementary drafters under one verification path:

- **DFlash2 (`B = 8`):** A 5-layer quantized block drafter conditioned on target hidden taps at layers `{20, 24, 28, 32, 36}` proposes 7 draft tokens per step for non-repetitive prose and code.
- **Periodic / Suffix N-Gram (`B in {16, 32, 64, 128}`):** Matches prompt and output suffixes and wraps periodic repeats directly into a `T = 128` verification batch, amortizing a single PCIe sweep of MoE weights across up to 128 accepted tokens per step.
