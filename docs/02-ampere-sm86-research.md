# Breaking the PCIe Wall on a 6 GB Laptop GPU (`sm_86`)

*Empirical systems notes on running Qwen4-35B-A3B (`LookAtMyQuant-5.3-13.5GB`) at 338.9 tok/s short-context and 634.5 tok/s 131K prefill inside 4.90 GiB VRAM and 9.94 GiB host RAM on an RTX 3050 6 GB Laptop GPU.*

## Abstract

Running a 35B-parameter Mixture-of-Experts model on an NVIDIA RTX 3050 6 GB Laptop GPU (`sm_86`, 20 SMs, `5.69 GiB` usable VRAM, `168 GB/s` GDDR6, `~12.5 GB/s` PCIe Gen4 x8) paired with an Intel Core i5-12450HX (`8` pinned threads) is a bandwidth problem masquerading as a compute problem. Only `794 / 10,240` experts (`7.8%`) fit in VRAM; the remaining `92.2%` stream over PCIe or `O_DIRECT` NVMe.

At `B = 1` autoregressive decode, PCIe bandwidth caps throughput at `27.0 tok/s`. By converting MoE verification into a single-pass, zero-stack TF32 Tensor Core sweep over `B = 128` speculative tokens (`c95756d`) and eliminating two latent long-context bugs plus four sparse-attention bottlenecks at 131,072 tokens (`da535e3`), we raised throughput from `27.0 tok/s` to **338.9 tok/s** wall (`363.9 tok/s` steady-state) at short context and **634.5 tok/s prefill / 115.8 tok/s decode** at `130,560` occupied tokens, with `0-DIFF` greedy parity.

---

## 1. The Bandwidth Roofline

Each routed LAMQ expert occupies `~1.35 MiB` (`rtr3`/`rtr4` rotated trellis weights). At `B = 1` (`top-8` active experts per layer across 40 layers), a single token reads `~320` experts (`~430 MiB`), of which `~90%` cross PCIe Gen4 x8 at `~12.5 GB/s` (`~31 ms/token`, matching our measured `27.0 tok/s` wall speed including dense layers and launch overhead).

When batch size increases from `B = 1` to `B = 128`, expert activation saturates toward `256` unique experts per layer (`~345 MiB/layer` total, or `~13.8 GB` for all 40 layers, minus VRAM-resident hits). The key observation is that **total PCIe bytes scale sublinearly with `B` and flatten once all 256 experts are touched**:

```text
Effective PCIe bytes / token  ≈  (cold_experts_touched * 1.35 MiB) / B_accepted
```

If we verify `B = 128` tokens in one pass instead of two `B = 64` passes (or 128 `B = 1` steps), the exact same PCIe weight transfer produces up to 128 tokens.

---

## 2. Wave-by-Wave Progression (`sm_86`)

| Wave | Commit | Mechanism | Short-Ctx Wall | `B=128` / Peak Step | 131K Prefill |
| :---: | :---: | :--- | :---: | :---: | :---: |
| Base | `ba5df59` | Register-shuffle FWHT, 3-stage LAMQ layer graphs, NVMe overlap | `41.1 tok/s` | — | — |
| 2 | `0e35a2a` | Early chunked LAMQ VRAM residency, cross-row DN prefetch | `108.3 tok/s` | — | — |
| 3 | `fdd3840` | Graphed `T = 16 / 32` LAMQ verify (`max_verify_T = 32`) | `124.7 tok/s` | — | — |
| 4 | `fb08187` | Graphed `T = 64` LAMQ verify, periodic n-gram wrap, `gu_y` alias | `168.7 tok/s` | — | — |
| 5 | `b64ff03` | Skip prefill staging on LAMQ verify, `k_tile = 16` grouped MoE | `191.7 tok/s` | `225.0 tok/s` (`B=64`) | — |
| 6 | `e58b8a7` | Coalesced TF32 Tensor Core LAMQ MoE (1-pass `B <= 64`), `vt = 8`, `pl_win = 64` | `243.0 tok/s` | `312.2 tok/s` (`B=64`) | — |
| 7+8 | `c95756d` | 1-pass `B = 128`, zero-stack TF32 `s_lut[4096]` + `#pragma unroll` epilogue (`-98 ms/step`), instant periodic ramp | **338.9 tok/s** (`def 2048`) | **363.9 tok/s** (`351.8 ms`) | `382.0 tok/s` (32K) |
| 9 | `da535e3` | Fix QSA `<16>` & Tier-4 NVMe prefill parity bugs, 64-tok 1-pass scorer, FP16-TC verify, 1-pass `LAMQ_CHUNK_B = 512` | **338.9 tok/s** | **392.2 tok/s** (8K) · **355.7** (32K) | **634.5 tok/s** (`130.6K`) |

---

## 3. Eliminating Local-Memory Spills in TF32 Trellis MoE (`c95756d`)

Expanding `k_moe_lamq_tf32_coal_sm86` from `MAX_NT = 8` (`B <= 64`) to `MAX_NT = 16` (`B <= 128`) initially caused `nvcc` to emit `288 B` (gate+up) and `160 B` (down) of local-memory stack frames per thread. On a 20-SM GPU, spilling accumulators to local memory added `+98 ms/step`.

Three structural changes eliminated all spills (`0 bytes stack`, `0 spill stores/loads` verified via `ptxas -v`):

1. **Pre-converted TF32 LUT in shared memory:** Converting `s_lut[4096]` from FP32 to TF32 (`uint32_t`) once during cooperative load removed per-element conversion registers from the inner MMA loop.
2. **Direct shared-memory operand reads (`s_w`):** Reading `W0`/`W1` directly from `s_w[4][16][34]` instead of staging decoded weights through intermediate register arrays cut live register pressure across `MAX_NT = 16`.
3. **Compile-time constant epilogue indexing:** Unrolling the `nt = 0..MAX_NT-1` writeback loop (`#pragma unroll`) kept `c0[nt]..c3[nt]` in registers instead of forcing dynamic-index stack allocation.

Result: `B = 128` step latency dropped from `~450 ms` to **`351.76 ms`** (`363.9 tok/s` steady-state), pushing `def (2048)` wall throughput to **`338.9 tok/s`** and `coding (2048)` to **`331.7 tok/s`**.

---

## 4. Two Latent Long-Context Bugs Caught at 131K (`da535e3`)

Moving from short-context (`ctx = 16`) to `ctx = 8,192` and `32,768` immediately broke `HYBRID` vs `NOSPEC` parity (`0/64` exact match) and exposed two independent defects that had been invisible below `2,048` tokens:

### Bug A: `k_qsa_idx_score_s8tc<16>` Silently Skipped Tokens `8..15`

In `engines/zako/csrc/core/kernels_iq_sm86.cuh`, the INT8 Tensor Core QSA indexer scorer computed:

```cpp
constexpr int M_TILES = (B_TOK <= 4) ? 1 : 2;  // Bug: only covers 8 tokens!
```

Each M-tile covers 4 tokens (`4 tokens × 4 indexer heads = 16 rows`). When `engine_iq.cu` invoked `k_qsa_idx_score_s8tc<16>` for `B > 8` (`use_sparse = true`), tokens `8..15` of every 16-token slice never wrote `d_qsa_scores`, feeding uninitialized GPU memory into `k_qsa_topk_512grp_iq`. Fixing `M_TILES = (B_TOK + 3) / 4` restored exactness for `<16>`.

### Bug B: 6 GB LAMQ Prefill Silently Dropped 28.4% of Experts

On 6 GB VRAM, `2,907 / 10,240` LAMQ experts (`28.4%`) reside in Tier-4 `O_DIRECT` NVMe (`exp_direct_fd >= 0`) and `do_stage_prefill` is disabled (no `d_exp_stage` slab). However, `do_lamq_gpu_nvme` was gated on `exact_path && B <= 128`:

```cpp
// Before (da535e3): exact_path == false during prefill -> NVMe experts never fetched!
bool do_lamq_gpu_nvme = (use_lamq && !in_graph_capture && exact_path && B <= 128 && ...);
```

During prefill, every Tier-4 NVMe expert had `blob == nullptr` on the first run (`k_moe_lamq_tf32_coal_sm86` returned early) and stale cache pointers on subsequent runs. Gating `do_lamq_gpu_nvme` on `!stage_this_layer && B <= LAMQ_CHUNK_B` and expanding `h_cold_topk_ids` to `LAMQ_CHUNK_B * 8` restored deterministic **`32/32` (1K), `64/64` (8K), and `64/64` (32K) `0-DIFF` parity**.

---

## 5. Optimizing 131,072-Token Prefill & Decode (`da535e3`)

Profiling `ctx = 8K -> 32K -> 131K` isolated two distinct costs: a **~112 ms flat penalty** on `B = 128` sparse verify (scalar FP32 `k_qsa_splitkv_gqa8_iq` launched with `n_splits = 16` = 4,096 blocks) and **linear GDDR6 bandwidth growth** in indexer scoring (`8` passes over `4.19 MiB` `d_idx_k_grp` per layer at 131K) and prefill MoE (`pf_chunk = 128` streaming all 256 experts over PCIe 1,020 times for a 130.6K prompt).

Four changes resolved both bottlenecks:

1. **64-Token 1-Pass Indexer Scorer (`k_qsa_idx_score_s8tc_b64`):** 8 warps (256 threads) cooperatively load a 32-group tile (`4,608 B`, stride `36` for 16-byte alignment and zero bank conflicts) into shared memory once, while each warp scores 8 tokens (`M_TILES = 2`). Reduces `d_idx_k_grp` GDDR6 passes by **4×** (`8 -> 2` for `B = 128`, `32 -> 8` for `B = 512`).
2. **Vectorized `float4` Top-512 Histogram (`k_qsa_topk_512grp_iq`):** Vectorizes the max, histogram, and above-threshold passes over `32,768` group scores (`128 KiB/token`) while keeping the deterministic `__ballot_sync` tie-break and bitonic sort bit-exact.
3. **FP16 Tensor Core Sparse Verify (`k_qsa_gqa8_f16tc_iq`, `n_splits = 1` for `B >= 64`):** Replaces 4,096 blocks of scalar split-KV with 128–256 blocks of FP16 Tensor Core GQA8, cutting `B = 128` step time by **`-148 ms`** (`474.5 -> 326.4 ms` at 8K; `507.3 -> 359.9 ms` at 32K) with `0-DIFF` parity.
4. **1-Pass `LAMQ_CHUNK_B = 512` + `pf_chunk = 512`:** `k_lamq_group_slots` buffers up to `4,096` token-expert slots (`s_ids[4096]`) and flushes `<= 128`-slot sub-groups (`<= 512` groups), reusing `k_moe_lamq_tf32_coal_sm86<..., 16>` unchanged. Accurate `lamq_extra` accounting (`44.3 MiB`) keeps VRAM pinned at **`4.90 GiB`** while amortizing PCIe MoE sweeps 4× across tokens:

| Context | Baseline Prefill (`c95756d`) | Wave 9 Prefill (`da535e3`) | Wave 9 Decode (`HYBRID`) | Parity |
| :---: | :---: | :---: | :---: | :---: |
| `8,192` | `388.2 tok/s` (`21.10s`) | **`657.7 tok/s`** (`12.46s`, `+69.4%`) | `172.1 tok/s` (`B=128`: `392.2`) | `64/64` 0-DIFF |
| `32,768` | `382.0 tok/s` (`85.78s`) | **`653.7 tok/s`** (`50.13s`, `+71.1%`) | `128.8 tok/s` (`B=128`: `355.7`) | `64/64` 0-DIFF |
| `130,560` | `~380 tok/s` (`~343s` est.) | **`634.5 tok/s`** (`205.78s`) | **`115.8 tok/s`** (`B=64`: `227.0`, `B=128`: `168.4`) | Matches 1K–32K |
