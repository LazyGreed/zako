# Breaking the PCIe Wall on a 6 GB Laptop GPU (`sm_86`)

*Empirical systems notes on running Qwen4-35B-A3B (`LookAtMyQuant-5.3-13.5GB`) at 338.9 tok/s short-context and 777.8 tok/s 131K prefill / 147.2 tok/s 131K decode inside 4.90 GiB VRAM and 9.99 GiB host RAM on an RTX 3050 6 GB Laptop GPU.*

## Abstract

Running a 35B-parameter Mixture-of-Experts model on an NVIDIA RTX 3050 6 GB Laptop GPU (`sm_86`, 20 SMs, `5.69 GiB` usable VRAM, `168 GB/s` GDDR6, `~12.5 GB/s` PCIe Gen4 x8) paired with an Intel Core i5-12450HX (`8` pinned threads) is a bandwidth problem masquerading as a compute problem. Only `794 / 10,240` experts (`7.8%`) fit in VRAM; the remaining `92.2%` stream over PCIe or `O_DIRECT` NVMe.

At `B = 1` autoregressive decode, PCIe bandwidth caps throughput at `27.0 tok/s`. By converting MoE verification into a single-pass, zero-stack TF32 Tensor Core sweep over `B = 128` speculative tokens (`c95756d`) and eliminating two latent long-context bugs plus four sparse-attention bottlenecks at 131,072 tokens (`da535e3`), we raised throughput from `27.0 tok/s` to **338.9 tok/s** wall (`363.9 tok/s` steady-state) at short context and **777.8 tok/s prefill / 147.2 tok/s decode** at `130,560` occupied tokens (`802.2 tok/s` at 8K/32K), with `0-DIFF` greedy parity.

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
| 9 | `da535e3` | Fix QSA `<16>` & Tier-4 NVMe prefill parity bugs, 64-tok 1-pass scorer, FP16-TC verify, 1-pass `LAMQ_CHUNK_B = 512` | **338.9 tok/s** | **392.2 tok/s** (8K) · **355.7** (32K) | `634.5 tok/s` (`130.6K`) |
| **10** | *(HEAD)* | **1-pass `LAMQ_CHUNK_B = 1024` + `pf_chunk = 1024`, in-place `d_lamq_dn_y = d_moe_part8` (`-64 MiB` VRAM), enable FP16-TC + Chunk-64 WY GDN prefill on 6 GB, FP16-TC QSA for `B >= 8` verify, DMA-only `topk_ids` D2H (fixes OOB mirror & saves `92 MiB/chunk`)** | **338.9 tok/s** | **147.2 tok/s** wall (`130.6K`) · **176.0** (`B=128`, `458.3 ms`) | **777.8 tok/s** (`130.6K`, `167.9s`) · **802.2** (8K/32K) |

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

---

## 6. Wave 10: Breaking 777 tok/s 131K Prefill & 147 tok/s 131K Decode

Per-stage profiling (`BW_PROFILE_LAYERS=2`) on `B = 512` prefill (`780 ms/chunk`) and `B = 8 / 32 / 64` verify exposed five remaining bottlenecks on 6 GB `sm_86`:

1. **`gpu_moe` took `442 ms` (`56.7%`) per 512-token chunk**, pinned at the `~13.6 GB/s` PCIe Gen4 x8 roofline. Doubling `LAMQ_CHUNK_B` and `pf_chunk` to **`1024`** (`s_ids[8192]` in `k_lamq_group_slots`, `<= 320 <= 512` sub-groups) halves the number of full-model PCIe expert sweeps across a 131K prompt.
2. **In-place `d_lamq_dn_y = d_moe_part8` aliasing (`-64 MiB` VRAM at `C = 1024`):** `k_moe_lamq_dn_out_rht` already loads all 2,048 floats into `__shared__ float sm[2048]` before running the FWHT, so aliasing `d_lamq_dn_y` and `d_lamq_gu_y` directly onto `d_moe_part8` eliminates `64 MiB` of duplicate scratch.
3. **Enabling FP16-TC (`d_pf_A_f16`) + Chunk-64 WY GDN prefill on 6 GB:** Previously gated on `>= 14 GiB` VRAM, leaving all 30 GDN layers in serial token-by-token recurrence (`206 ms/chunk`, `26.4%`) and dense prefill GEMMs in BF16-TC. Enabling both on 6 GB LAMQ fits inside the `64 MiB` saved by `d_lamq_dn_y` aliasing (`VRAM` stays pinned at **`4.90 GiB`**).
4. **FP16-TC QSA attention for `B >= 8` verify (`n_splits = 1/2/4`):** Profiling showed `B = 32` scalar split-KV (`14.10 ms`) was slower than `B = 64` FP16-TC (`10.61 ms`). Extending `k_qsa_gqa8_f16tc_iq` down to `B = 8` cut `B = 8 / 32 / 64` verify latency across `8K–131K`.
5. **DMA-only `topk_ids` D2H in `use_lamq`:** Caught via `compute-sanitizer --tool memcheck` — `k_mirror_cold_d2h` was writing `B > 16` rows into 16-token `h_cold_x_q8` / `h_cold_topk_w` buffers. Replacing it with `cudaMemcpyAsync(h_cold_topk_ids, d_topk_ids, ...)` on `exp_copy_stream` fixed the OOB write and eliminated `92 MiB/chunk` of unused D2H traffic.

| Context | Wave 9 Prefill (`da535e3`) | Wave 10 Prefill | Wave 9 Decode (`HYBRID`) | Wave 10 Decode (`HYBRID`) | Peak VRAM / RSS | Parity |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8,192` | `657.7 tok/s` (`12.46s`) | **`802.2 tok/s`** (`10.21s`, **`+22.0%`**) | `34.3 tok/s` (`B=64`: `320.4 ms`) | **`34.9–35.4 tok/s`** (`B=64`: `301.9 ms`) | `4.90 GiB` / `9,988 MiB` | `64/64` 0-DIFF |
| `32,768` | `653.7 tok/s` (`50.13s`) | **`802.1 tok/s`** (`40.85s`, **`+22.7%`**) | `33.6 tok/s` (`B=8`: `116.7 ms`) | **`36.4 tok/s`** (`B=8`: `110.4 ms`) | `4.90 GiB` / `9,988 MiB` | `64/64` 0-DIFF |
| `130,560` | `634.5 tok/s` (`205.78s`) | **`777.8 tok/s`** (`167.85s`, **`+22.6%`**) | `115.8 tok/s` (`B=128`: `490.6 ms`) | **`147.2 tok/s`** (`B=128`: **`458.3 ms`**, **`+27.1%`**) | `4.90 GiB` / `<= 10,000 MiB` | Matches 8K/32K |
---

## 7. Wave 11: Extreme `sm_86` Tuning for 128K Input + 32K Sustained (`163,840` Context)

Extending `zako-core` from `131,072` to **`163,840` context** (`131,072` input + `32,768` sustained output) on 6 GB VRAM initially triggered two cliffs: `idx_batch` dropped `64 -> 16` above `32,768` groups (`4×` more QSA indexer sweeps) and scratch buffers squeezed resident VRAM experts down to `294 / 10,240`. Seven targeted `sm_86` kernel and memory-architecture optimizations eliminated both cliffs and pushed sustained `128K + 32K` decode past **322 tok/s**:

1. **Unified Disjoint Phase Scratch Arena (`d_phase_arena`) + `d_pf_W_bf16` Tail Aliasing (`-48 MiB`):** Aliased the four non-overlapping layer phases (PLE, GDN + Chunk-64 WY, QSA + split-KV, and MoE `d_moe_part8` + LAMQ `xr_gu`/`xr_dn`) into one arena, keeping `d_ple_gvn` separate for verify commit. Tightened `d_q8_*` to `max(max_verify_T, 64)`, `d_df_q8_*` to `64`, and skipped `d_moe_inter_q8` on LAMQ.
2. **Eliminated `d_gdn_qkvz_save[30]` (`-180 MiB` VRAM at `T=256`) + Bit-Exact BF16 `d_gdn_preconv[30]` (`-60 MiB`):** Verify now writes directly into arena `d_gdn_qkvz` while saving bit-exact BF16 pre-conv `qkv` in `d_gdn_preconv[30]`. Commit replays post-conv `qkv` and updates `d_gdn_conv_state[30]` in a single pass via `k_gdn_conv1d_silu_replay_iq`. Together with arena aliasing, resident VRAM experts jumped **`294 -> 452 / 10,240` (`+53.7%`, `527.0 MiB`)** even at `max_seq = 163,840` + `T = 256` (cutting Tier-4 NVMe cold experts to `3,346 / 10,240`).
3. **`idx_batch = 64` up to 262K (`max_groups <= 65536`):** Keeps 64-token 1-pass `k_qsa_idx_score_s8tc_b64` active across the full `163,840` window (`4×` fewer `d_idx_k_grp` sweeps).
4. **1-Pass `LAMQ_CHUNK_B = 2048` + `pf_chunk = 2048`:** Shrunk `k_lamq_group_slots` shared memory from `int s_ids[8192]` (32 KB) to `uint8_t s_ids[16384]` (16 KB), halving PCIe MoE sweeps again during 128K prefill (`777.8 -> 794.4 tok/s` even at `163,840` KV).
5. **`T = 256` Speculative Verify Ladder (`PinnedStepIO[256]`):** Extends verbatim/periodic block verification from `T = 128` to `T = 256` on LAMQ, doubling sustained tokens-per-step across `131K -> 163.8K`.
6. **Hardware `__funnelshift_r` + Register-Cached LAMQ Dequant (`k_moe_lamq_tf32_coal_sm86`):** Replaces 64-bit pair-construct+shift with Ampere `shf.r.wrap.b32` and hoists `s_w` words into registers before the `ks = 0..3` MMA loop.
7. **Fused QSA Score Reduce + Online Softmax (`k_qsa_gqa8_f16tc_iq`):** Eliminates `sS[16][8]` shared memory and removes 1 `__syncthreads()` per 16-KV tile (`-128` barriers/token).

| Benchmark (`max_seq = 163,840`, RTX 3050 6 GB) | Prefill | Decode (`HYBRID`) | VRAM Experts | Peak VRAM | Peak RSS | Parity / Tests |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`131,072` in + `32,752` out sustained** (`T=256`, `pf_chunk=2048`) | **`794.4 tok/s`** (`165.0s`) | **`322.8 tok/s`** (`avg_accept=237.4`, `101.5s`) | `452 / 10,240` (`527 MiB`) | `4.91 / 5.69 GiB` | `9,955.8 MiB` | `make test` PASS |
| **`2,560` in + `64` out (`hybrid-both`)** | `688.7 tok/s` | `23.4 tok/s` (`NOSPEC` `18.9`) | `452 / 10,240` (`527 MiB`) | `4.91 / 5.69 GiB` | `9,972.5 MiB` | **`64/64` 0-DIFF** |

---

## 8. Wave 12: P0 Correctness, Bounded Prefix Cache, Adaptive Verify Width & P2 Empirical Matrix (`sm_86`)

Wave 12 hardens `zako-core` and the unified HTTP serving layer (`serve_zako.py` + `serve_lamq14.py` shim) for practical, non-repetitive workloads under strict RTX 3050 6 GB caps (`<= 5,050 MiB` engine VRAM, `<= 10,000 MiB` peak RSS, `<= 8` pinned CPU threads):

### P0 Correctness & Budget Enforcement
1. **Distribution-Preserving Full-Vocab Speculative Sampling (`248,320` vocab):** `compute_full_lm_logits()` reuses `d_phase_arena` (`0` extra VRAM) and `sample_from_full_logits()` applies exact Leviathan et al. (2023) rejection sampling for nonzero temperature, top-p, top-k, presence/frequency/repetition penalties — never silently substituting greedy decoding.
2. **Real GPU State Rollback Integrity (`--mode verify-rollback`):** Fixed an overshoot bug where `generate_spec` committed `n_acc` tokens before clamping to `max_new - out.size()` and `stop_ids`. Verified `HYBRID` vs `NOSPEC` on live GPU state: `tokens=0-DIFF (32/32)`, `pos=54/54`, `cont=8/8` post-rollback continuation, `ple_prev_diff=0`, `l0_max=(gdn:0, conv:0)`, `rel_l2=(gdn:0.038, conv:0.034, idx:0.019)`.
3. **Explicit Rejection & Unified Serving:** `HardwareProfile::validate_hardware()` rejects `< sm_80`, `< 5120 MiB` VRAM, and unknown `ZAKO_PROFILE` (`rc=2`); `validate_context_bounds()` enforces `CONTEXT_SAFETY_MARGIN=16` (`rc=2` / `ERR context_overflow`). `serve_zako.py` unifies both `zako-core` and `zako-lamq14` (`LamqDaemonWorker`) with SSE streaming, tool calls, reasoning, configurable `spec_mode`, and cancellation (`7/7` unit tests PASS).
4. **Hard RSS Ceiling Enforcement:** Increased `ram_pad` from `576 MiB` to `832 MiB` on LAMQ after `tests/test_gpu_regression.py` caught a `10,082.9 MiB` RSS spike during rollback verification snapshots. Peak RSS now stays `<= 9,979 MiB <= 10,000 MiB` across all P0/P1/P2 workloads and tests.

### P1 Practical Throughput (Profile-Driven)
1. **Bounded Cross-Request Prefix Cache (`<= 128 MiB` host RAM, `0` extra VRAM):** Snapshots full GDN/PLE/QSA-KV/DFlash2 GPU state for shared prefixes (`N >= 64`, hard-capped at `128 MiB`). Verified `8/8` bit-exact `0-DIFF` parity and **`2.38×` faster end-to-end latency** (`0.53s` vs `1.26s` cold) on a 256-token shared system prompt.
2. **Adaptive Verification Width (`T_GRID = {4, 6, 8}`) for LAMQ + Hybrid Lookup Gating (`best_ctx >= 6`):** Profiling showed fixed `vt=8` wasted `~24%` NVMe cold-expert I/O on low-acceptance novel code (`acc=3.28`), and 4-gram lookup hijacked DFlash2. Enabling `cold_adaptive` for LAMQ raised greedy `novel_code` (`20.4 -> 24.2 tok/s`, `+18.6%`), `code_edit` (`29.0 -> 33.4 tok/s`, `+15.2%`), `hybrid/reasoning` (`42.7 -> 45.0 tok/s`), and sampled `hybrid/novel_code` (`18.3 -> 24.8 tok/s`, `+35.5%`), cutting NVMe I/O by `15–25%`.

### P2 Empirical Non-Repetitive Matrix (`docs/p2_sm86_results.json`, `max_seq=16384`, `max_new=96`)

| Regime | Mode | `novel_code` (Rust SPSC) | `code_edit` (Py Async) | `tool_call` (JSON) | `reasoning` (Dijkstra) | `long_needle` (11,966 tok) | Peak RSS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy** | `nospec` | `19.2 tok/s` (`ok`) | `18.7 tok/s` (`ok`) | `20.1 tok/s` (`ok`) | `24.5 tok/s` (`ok`) | `22.6 tok/s` / `16.6s TTFT` (`ok`) | `9,736 MiB` |
| **Greedy** | `dflash2` | **`24.2 tok/s`** (`acc=2.71`) | **`33.4 tok/s`** (`acc=4.75`) | **`39.8 tok/s`** (`acc=6.25`) | `43.2 tok/s` (`acc=4.32`) | `21.9 tok/s` (`acc=2.80`) | `9,736 MiB` |
| **Greedy** | `lookup` | `17.7 tok/s` (`acc=1.02`) | `17.9 tok/s` (`acc=1.27`) | `15.0 tok/s` (`acc=1.47`) | `24.0 tok/s` (`acc=1.02`) | `14.1 tok/s` (`acc=2.80`) | `9,736 MiB` |
| **Greedy** | `hybrid` | `23.2 tok/s` (`acc=2.71`) | `30.4 tok/s` (`acc=4.75`) | `18.5 tok/s` (`acc=5.00`) | **`45.0 tok/s`** (`acc=4.52`) | `14.9 tok/s` (`acc=4.67`) | `9,736 MiB` |
| **Sampled** (`T=0.7`) | `nospec` | `18.3 tok/s` (`ok`) | `16.6 tok/s` (`ok`) | `19.2 tok/s` (`ok`) | `22.0 tok/s` (`ok`) | `20.2 tok/s` (`ok`) | `9,738 MiB` |
| **Sampled** (`T=0.7`) | `dflash2` | `21.1 tok/s` (`acc=2.57`) | **`25.5 tok/s`** (`acc=3.65`) | **`37.2 tok/s`** (`acc=6.25`) | `38.4 tok/s` (`acc=4.42`) | `20.5 tok/s` (`acc=2.80`) | `9,979 MiB` |
| **Sampled** (`T=0.7`) | `lookup` | `16.6 tok/s` (`acc=1.02`) | `17.6 tok/s` (`acc=1.25`) | `13.5 tok/s` (`acc=1.47`) | `20.9 tok/s` (`acc=1.00`) | `12.4 tok/s` (`acc=2.80`) | `9,979 MiB` |
| **Sampled** (`T=0.7`) | `hybrid` | **`24.8 tok/s`** (`acc=2.97`) | `23.5 tok/s` (`acc=3.65`) | `17.0 tok/s` (`acc=5.00`) | **`40.5 tok/s`** (`acc=4.54`) | `13.6 tok/s` (`acc=4.67`) | `9,979 MiB` |

### Measured Results vs. Theoretical Ceilings & Failed/Negative Findings
- **Honest Non-Repetitive vs. Verbatim Ceiling (`sm_86`):** On RTX 3050 6 GB (`12.5 GB/s` PCIe Gen4 x8, only `~11%` of experts in VRAM), practical non-repetitive decode is **`19–45 tok/s`** (`dflash2`/`hybrid`), bounded by PCIe + NVMe cold-expert traffic (`~1–3 GB` read per 96 tokens). The `322.8–338.9 tok/s` numbers are **verbatim/periodic `T=128..256` lookup ceilings**, NOT general non-repetitive coding speeds.
- **Negative Finding 1 (`hybrid` on short JSON `tool_call`):** Even with `best_ctx >= 6`, a 6-token match against the prompt's JSON schema fires a lookup verify that wastes `~700 MB` extra NVMe reads (`18.5 tok/s` vs `dflash2`'s `39.8 tok/s`). Use `--mode dflash2` for short structured tool calls.
- **Negative Finding 2 (Initial `ram_pad = 576 MiB`):** Allowed `10,082.9 MiB` RSS under `verify-rollback`; rejected and replaced with `832 MiB` (`<= 9,979 MiB` verified).
