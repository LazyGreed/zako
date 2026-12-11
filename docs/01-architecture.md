# Architecture

`zako` partitions inference into four bounded contexts so that Ampere (`sm_86`) and Blackwell (`sm_120a`) share hardware contracts, quantization math, unified HTTP/SSE serving (`engines/zako/tools/serve_zako.py`), and speculative verification without carrying dead backends.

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

`HardwareProfile::detect(vram_total_mb, getenv("ZAKO_PROFILE"))` resolves one of two profiles before any allocation and explicitly rejects unsupported configurations and context overflows:

| Contract | `rtx3050-6gb` (`sm_86`) | `rtx5070ti-16gb` (`sm_120a`) |
| :--- | :---: | :---: |
| Pinned CPU threads | `<= 8` | `<= 12` |
| Host RSS cap | `<= 10,000 MiB` | `< 10 GiB` (`10,240 MiB`) |
| VRAM cap | `<= 5,050 MiB` | `<= 11,412 MiB` (`70%` NVML) |
| Speculative parity | `0-DIFF` greedy + distribution-preserving sampled | `0-DIFF` greedy + distribution-preserving sampled |

`MemoryBudgetContract::enforce_caps()` clamps CLI and environment overrides fail-closed. `SpeculativeStateGuard` and `--self-test-rollback` verify bit-exact state integrity across GDN recurrent/conv states, PLE convolution buffers, KV Q8/scales, and QSA compressed keys after speculative rejection.

## 2. Four-Tier Memory Hierarchy (`zako-core`) & Two-Tier KV (`zako-lamq14`)

Qwen4-35B-A3B contains 40 layers (30 Gated DeltaNet + 10 Sparse Full Attention QSA-Top2048), 10,240 routed MoE experts (`256` per layer, top-8 active), a `10.73 GiB` Per-Layer Embedding (PLE) table, and `248,320`-row BF16 embeddings.

- **RTX 3050 6 GB (`zako-core`):**
  1. **Tier 1 — VRAM (`<= 4.91 GiB`):** Packed INT8-TC dense weights (`2.09 GiB`), raw dense weights (`0.43 GiB`), DFlash2 drafter (`159 MiB`), 131K–163K INT4 KV cache + QSA indexer keys, LAMQ scratch, and hot routed experts.
  2. **Tier 2 — Pinned UVA Host RAM (`~7.56 GiB`):** Warm routed experts accessed directly by GPU kernels over PCIe Gen4 x8 (`~12.5 GB/s`).
  3. **Tier 3 — On-Demand `pread` / `O_DIRECT` Tables:** `embed_tokens` and PLE bypass Linux page cache so host RSS stays below `10,000 MiB`.
  4. **Tier 4 — `O_DIRECT` NVMe Cold Experts:** Fetched in parallel on 8 CPU threads overlapped with shared-expert GPU compute.
- **RTX 5070 Ti 16 GB (`zako-lamq14`):**
  - Routes hot MoE experts into VRAM (`<= 70%` NVML) using measured routing distributions (`profiles/lamq14_routing.bin`, `95.6%` MoE HIT) and spills remaining experts to pinned UVA host RAM (`< 10 GiB` RSS).
  - Wave 12 Two-Tier KV keeps hot KV in VRAM and extends overflow positions (`131K..262K`) in pinned UVA when required to preserve VRAM headroom.
  - **Bounded Cross-Request Prefix Cache (`<= 512 MiB` Host RAM, `0` VRAM):** Snapshots full GDN/PLE/KV/QSA/DFlash state at `prompt_len - 1` for exact repeats and multi-turn continuations (`--no-prefix-cache` to disable).

## 3. Hybrid Speculative Verification (`DFlash2` + Periodic N-Gram)

`zako` combines two complementary drafters under one verification path with **distribution-preserving speculative sampling** (no silent greedy fallback for nonzero temperature, top-p, top-k, or penalties):

- **DFlash2 (Adaptive `T = 4` / `T = 8` on `zako-lamq14`, `B = 8` on `zako-core`):** A 5-layer quantized block drafter conditioned on target hidden taps at layers `{20, 24, 28, 32, 36}`. `zako-lamq14` uses an EMA acceptance controller (`ema >= 3.35 -> T = 8`, else `T = 4` via `graph_df_draft_t4`) so low-acceptance non-repetitive code avoids `T = 8` verify overhead.
- **Periodic / Suffix N-Gram (`B in {16, 32, 64, 128, 256}`):** Matches prompt and output suffixes and wraps periodic repeats directly into a batched verification graph, amortizing a single PCIe sweep of MoE weights across large accepted spans.
