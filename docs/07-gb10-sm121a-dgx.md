# NVIDIA GB10 (`sm_121a` / DGX `gpu-node-1`) — `zako-core` Optimization & Live Verification (`v0.1.0`)

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#hardware) explains why coherent unified memory changes the optimal execution path. This technical document retains its original measurement scope.

Verified on DGX Spark (`gpu-node-1`, `aarch64`, NVIDIA GB10 `sm_121a`, 48 SMs, 121.69 GiB unified memory) under strict `ZAKO_PROFILE=gb10` hard caps (`<= 30,720 MiB` unified cap, `OMP_NUM_THREADS=8`, `256K` context `262,144`, `32K` max output `32,768`).

## Current `v0.1.0` (`8864719`) Summary & CLI

- **Memory**: **`10,240 / 10,240` (100%) VRAM experts** (`nospec`/`lookup`), peak `alloc_ledger` **`29,137.0 MiB`** (`nospec`/`lookup`) / **`29,873.1 MiB`** (`hybrid` + `models/DFlash2/dflash2_q4.q4iq` `403 MiB`), strictly `<= 30,720 MiB` (`30 GiB`) unified cap; `256K` (`262,144`) context, `32K` (`32,768`) max output.
- **2K Prefill (`B=2044`)**: `nospec` **`4,149.8 tok/s`** cold PLE (`+17.6%`) / **`4,248.4 tok/s`** warm PLE (`+7.8%`), `lookup` **`3,935.3 tok/s`** (`+20.2%`), `hybrid` **`3,697.3 tok/s`** (`+21.4%`, `79.8` dec) via RoPE LUT (`4.5×`), fused `hc_up` BF16-TC + 4-stream mix (`1.85×`, `-5.12 GB`), vectorized GDN prefill, and zero-dep Linux `io_uring` QD=32 `O_DIRECT` PLE (`37.3×` faster NVMe reads).
- **Decode**: `nospec` `53.6 tok/s`, `hybrid` `T=0` **`98.1–160.4 tok/s`** (`128/128 0-DIFF`), `hybrid` `T>0` (`1.0/0.95/20`) **`75.5–103.9 tok/s`**, `think_temp=1.0 -> 0.7` **`105.9 tok/s`** (`acc 3.948`).
- **Long-Context & 256K/32K Live**: 64K NIAH **PASS** (`3,573.1` pf / `91.0` dec); 128K NIAH **PASS** (`3,513.7` pf / `76.3` dec); **256K cold prefill** (`256,000` tok, `HYBRID`) **`3,577.6 tok/s`** (`72.44s`, `79.2` dec @ 256K); **32K continuous decode** (`32,768` tok, `HYBRID`, `--ignore-eos`) **`153.8 tok/s`** (`213.12s`, `4.220×` acc, `29,873.1 / 30,720 MiB`).
- **CLI Example** *(always pass `--dflash models/DFlash2/dflash2_q4.q4iq` whenever using `--mode hybrid` or `--mode dflash`)*:

```bash
ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 ./engines/zako/zako-core \
  --model models/Swift-Qwen4-35B-A3B-Q5_K_M/swift_q5km.q4iq \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --kv int8 --max-seq 262144 --max-new 32768 --mode hybrid
```

---

## Round 1 Baseline: Hardware & Residency Profile

- **Model**: `models/Swift-Qwen4-35B-A3B-Q5_K_M/swift_q5km.q4iq` (25 GiB) + auto-discovered PLE GGUF `Swift-Qwen4-35B-A3B-Q5_K_M-00002-of-00002.gguf` (15 GiB, no `--ple-gguf` flag required).
- **Round 1 Expert Residency** *(upgraded to `10,240/10,240` = 100% VRAM in Round 3 below)*: `9870 / 10240` experts (`96.4%` VRAM = `21.16 GiB`, UVA RAM = `0.79 GiB`, `nvme_exp=0/10240`).
- **PLE & Embeddings**: PLE `Q5_1` table (`14.31 GiB`, 96 B/row) via on-demand `O_DIRECT` + `208.0 MiB` hot-row cache; `embed_tokens` (`0.95 GiB` BF16) via zero-copy UVA pinned RAM.
- **Peak `alloc_ledger` (identical before & after)**:
  - VRAM: **27,411.4 / 30,720.0 MiB** (peak `27,411.4 MiB`, 383 allocs)
  - Pinned RAM: **1,815.7 / 30,720.0 MiB** (peak `1,815.7 MiB`, 16 allocs)
  - Host RSS: **2.25 / 30.00 GiB** cap
  - Top allocations: `d_exp_vram 21667.7 MiB`, `d_dense_s8tc 2252.9 MiB`, `h_embed_uva 970.0 MiB`, `h_exp_uva 812.3 MiB`, `d_dense_slab 151.8 MiB`, `d_phase_arena 128.2 MiB`.

## Implemented `sm_121a` Core Optimizations (`engines/zako/csrc/core/`)

1. **Vectorized `__ldg` Q5_K & Q6_K Dot Products (`ggml_iq_common.cuh`)**:
   - Vectorized `dot256_sub8_q5_K` with 5x 128-bit `uint4 __ldg` loads (`hdr`, `qla`, `qlb`, `qha`, `qhb`).
   - Added `load_8_u32_b2_ldg()` (aligned 32-bit `__ldg` + `__funnelshift_r`) for 2-byte aligned `Q6_K` payloads in `dot256_sub8_q6_K`, replacing 32x uncached 16-bit loads, plus `__ldg` on `d`/`scales`.
2. **Direct-INT8 Tensor Core (`mma_m16n8k32_s8`) Prefill MoE for `Q5_K`/`Q6_K` (`kernels_iq_w4.cuh`)**:
   - Added `__ldg` read-only cache loads to `unpack_s8tc_tile<GGML_TYPE_Q5_K>` and `unpack_s8tc_tile<GGML_TYPE_Q6_K>`.
   - Enabled `Q5_K` and `Q6_K` on the Direct-INT8-TC prefill MoE path (`gtype_supports_moe_s8tc`, `DISPATCH_MOE_S8TC_TYPE`, `unpack32_s8_iq`, `iq_has_min_offset`, and `iq_is_dual_scale` for `Q6_K`).
3. **Split CUDA Graphs for `ple_on_demand` T=1 Decode (`engine_iq.cu`)**:
   - Added `graph_t1_ple_l0`, `graph_t1_ple_tail_dense`, and `graph_t1_ple_tail_sparse` via `layer_begin`/`layer_end` bounds on `forward_target_body()`, overlapping host PLE `Q5_1` lookup with the L0 GPU graph and executing L1..39 + LM-Head in a single graph launch (guarded by `ple_on_demand && !embed_on_demand && !use_lamq && !any_cpu_cold_layer`).
   - Fixed `profile_step_latency()` null-graph guards when `ple_on_demand=true` and added `T=1 PLE-split (graph)` benchmarking.

## `BW_PROFILE_LAYERS=2` Per-Phase Breakdown

| Phase | Baseline (`bc91ddb`) | Optimized (`sm_121a`) | Delta |
| --- | --- | --- | --- |
| **Decode (`B=1`, steady-state)** | ~21.4 ms eager (`attn=10.95`, `gpu_moe=5.98`, `lm=2.80`, `router=0.92`, `ple=0.37`, `comb=0.35`, `embed=0.02`) | **19.005 ms** (`T=1 PLE-split (graph)`) | **-11.2% step latency** |
| **Prefill (`B=29`)** | `65.94 ms` (`gpu_moe=43.88`, `attn=16.00`, `lm=2.98`, `router=1.47`, `ple=0.98`, `comb=0.60`) | `64.38 ms` (`gpu_moe=42.16`, `attn=16.24`, `lm=2.87`) | `gpu_moe` **-3.9%** |
| **Prefill (`B=219`)** | `176.96 ms` (`gpu_moe=103.38`, `attn=60.20`, `ple=4.27`, `comb=3.50`, `lm=2.87`, `router=2.68`) | `165.04 ms` (`gpu_moe=91.45`, `attn=59.73`, `ple=4.32`, `comb=3.67`, `lm=2.90`, `router=2.89`) | `gpu_moe` **-11.5%** |

## Live GB10 A/B Smoke Benchmarks

Command: `ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 ./engines/zako/zako-core --kv int8 --max-seq 262144 --max-new 64 --mode nospec` (no `--ple-gguf`).

| Prompt | Metric | Baseline (`bc91ddb`) | Optimized (`sm_121a`) | Delta |
| --- | --- | --- | --- | --- |
| **Prompt 0 (29 tok, English + Python)** | Decode `tok/s` | 45.7 | **51.3** (clean) / **51.9** (`--profile-step`) | **+12.3% to +13.6%** |
| **Prompt 0 (29 tok, English + Python)** | Prefill `tok/s` / TTFT | 344.3 / 0.084s | 306.0 / 0.095s (clean), 354.8 / 0.082s (profile) | 64/64 bit-exact parity |
| **Prompt 1 (219 tok, CUDA + code)** | Decode `tok/s` | 45.2 | **50.6** (clean & `--profile-step`) | **+11.9%** |
| **Prompt 1 (219 tok, CUDA + code)** | Prefill `tok/s` / TTFT | 704.5 / 0.311s | **758.4 / 0.289s** (clean), **762.2 / 0.287s** | **+7.7% to +8.2%** (-22 to -24 ms TTFT) |

- Output coherence verified on both prompts (`<think>` English reasoning + Python `binary_search`). Prompt 0 achieved 64/64 bit-exact token parity; Prompt 1 (`B=219 > 64`) diverged at token 7 due to INT8-TC vs scalar `__dp4a` reduction order while remaining fully coherent.

## C++ CPU Tests & Live `zako serve` Smoke Test

- **Build**: `make -C engines/zako core ARCH=sm_121a -j8` — clean build.
- **C++ CPU Tests (`make -C engines/zako test`)**: **4/4 PASS** (`test_contracts`, `test_hw_detect`, `test_cold_moe`, `test_gb10_and_ledger`).
- **Live `zako serve` Smoke (`127.0.0.1:18080`, `ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8`, `--track gb10 --model Swift-Qwen4-35B-A3B-Q5_K_M`)**:
  - `/health`: `status="ok"`, `ready=true`, `engine_loaded=true`, `backend="core (swift-qwen4-35b-a3b-q4iq, profile=gb10, sm_121, kv=int8, max_seq=262144, max_tokens=32768, gpu=GB10)"`, wrapper `rss_mib=146.91`.
  - `/v1/models`: served `swift-qwen4-35b-a3b-q4iq` with alias `Swift-Qwen4-35B-A3B-Q5_K_M` (`track="core"`, `weight_format="q4iq_core"`).
  - `/v1/chat/completions` (`max_tokens=128`, `temperature=0.0`, default reasoning): HTTP 200, confirmed `Mode : hybrid · reasoning=xhigh`, `prompt_tokens=44`, `completion_tokens=128`, **383.4 tok/s** prefill, **51.5 tok/s** decode, coherent Python `def binary_search(arr, target):` reasoning, engine peak `VRAM 27411.4 / 30720.0 MiB`, `Pinned RAM 1815.7 / 30720.0 MiB`, `Host RSS 2.25 GiB`.
  - Cleanly unloaded and terminated only the spawned server PID; verified no stray `serve_zako` or `zako-core` process remained.

---

## Round 2: `attn` / `lm_head` / `gpu_moe` Drill-Down & `sm_121a` Decode Optimization (vs `03b4ea8`)

### Landed Optimizations (`engines/zako/csrc/core/`)

1. **Compacted `s8tc_tile_q6_K` (`512 B -> 448 B`, `-12.5%` DRAM footprint & traffic) (`kernels_iq_w4.cuh`, `engine_iq.cu`)**:
   - Replaced 32-byte `sc[16]` + padding with packed 256-byte `qs` + 16x `float` pre-multiplied `d*sc` scales + `uint32` metadata (`448 B` aligned tile vs `512 B`).
   - Cuts `d_dense_s8tc` by **-90.0 MiB** (`2,252.9 -> 2,162.9 MiB`), lowers combined `alloc_ledger` VRAM+RAM from `29,227.1 -> 29,137.1 MiB` (`<= 30,720 MiB`), and frees headroom for **+41 more VRAM-resident experts** (`9,870 -> 9,911 / 10,240`, `96.8%` VRAM).
2. **Dedicated `B=1` Packed INT8-TC GEMV & Dual-Matrix `attn.k`+`attn.v` Fusion (`kernels_iq_w4.cuh`, `engine_iq.cu`)**:
   - Added `mma_packed_tile_step_b1` and specialized `B=1` kernels (`k_s8tc_packed_16r_sk4_b1`, `k_s8tc_packed_16r_sk8_b1`, `k_s8tc_packed_16r_sk4x8_part_b1`, `k_s8tc_packed_dual_16r_sk4_b1`, `k_lmhead_packed_argmax_b1`).
   - Routed `gdn.ba` (`N=64`) to `sk8` for better SM occupancy on 48-SM GB10, and fused `attn.k` + `attn.v` into a single `k_s8tc_packed_dual_16r_sk4_b1` launch (64 blocks on 48 SMs vs 2x32).
3. **Exact-Wave SM-Aligned `lm_parts` Auto-Selector (`engine_iq.cu`)**:
   - Dynamically selects the SM-aligned `lm_parts <= 512` maximizing vocab tile load-balance efficiency across `VOCAB_SIZE=248320` (`n_tiles=15520`): picks `432 = 9*48` on 48-SM GB10 (**99.8% warp efficiency** vs 89.8% at 480) while preserving `490 = 7*70` on 70-SM RTX 5070 Ti.
4. **Small-N BF16 `B=1` MMV Routing for `attn.idx_qk` (`engine_iq.cu`)**:
   - Routes `B == 1 && W.N <= 1024 && (W.K & 7) == 0` (covering `attn.idx_qk` `640x2048`) to `k_bf16_mmv_batched<1>` (160 blocks vs 40 TC blocks), cutting `qsa_idx` from `1.90 ms -> 1.62 ms` (`-14.7%`).

### Rejected & Reverted Experiments

- **`__dp4a` `B=1` GEMV (`dp4a_packed_tile_step_b1`)**: Competed with unpack ALU on INT32 pipe; slower than Blackwell Tensor Core `mma_m16n8k32_s8` (`mma_packed_tile_step_b1`).
- **Split-block `k_moe_gu_silu_f32_t1` + `k_moe_quant_inter_t1`**: Regressed `gpu_moe` by `+1.5–1.9 ms` due to DRAM roundtrip, 4x `X_q8` loads, and L2 expert thrashing.
- **`__shared__ block_q8_1 s_inter[16]` + `__syncthreads()` in `k_moe_down_t1`**: Regressed `k_moe_down_t1` by `+0.4 ms` (`36.4 -> 46.3 us`) from barrier overhead across 2,048 small blocks.

### Verified `T=1` Graph Step & `BW_PROFILE_LAYERS=2` Breakdown (vs `03b4ea8`)

| Metric / Phase | Baseline (`03b4ea8` / `8198630`) | Round 2 (`sm_121a`) | Delta |
| --- | --- | --- | --- |
| **`T=1 PLE-split (graph)`** | `19.005 ms` | **`18.067 ms`** | **`-0.938 ms` (-4.9%)** |
| **Steady-state `B=1` eager total (`BW_PROFILE_LAYERS=2`)** | `21.31–21.40 ms` | **`20.24–20.30 ms`** | **`-1.07 ms` (-5.0%)** |
| `attn` (`qsa_idx` / `qsa_attn`) | `10.95–11.05 ms` (`1.90` / `0.60`) | **`10.26–10.28 ms`** (`1.62` / `0.62`) | **`-0.79 ms` (-7.1%)** |
| `lm` (`lm_head` Q6_K) | `2.77–2.80 ms` | **`2.54–2.56 ms`** | **`-0.26 ms` (-9.3%)** |
| `gpu_moe` (steady-state all-VRAM hit) | `5.81–5.98 ms` | **`5.77–5.80 ms`** | **`-0.21 ms` (-3.5%)** |
| `router` / `ple` / `comb` / `embed` | `0.92` / `0.37` / `0.35` / `0.02 ms` | `0.91` / `0.37` / `0.34` / `0.02 ms` | flat |
| **Prefill `B=2048` (`BW_PROFILE_LAYERS=2`)** | — | `625.54 ms` (`attn=325.36`, `gpu_moe=240.12`, `comb=46.81`, `lm=2.61`) | verified `<= 30,720 MiB` |

### Verified Live GB10 A/B Benchmarks (Idle GPU, vs `03b4ea8` / `8198630`)

Command: `ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 ./engines/zako/zako-core --model models/Swift-Qwen4-35B-A3B-Q5_K_M/swift_q5km.q4iq --kv int8 --max-seq 262144 --max-new 64 --mode nospec` (no `--ple-gguf`).

| Prompt | Metric | Baseline (`03b4ea8` / `8198630`) | Round 2 (`sm_121a`) | Delta |
| --- | --- | --- | --- | --- |
| **Prompt 0 (29 tok, Python)** | Decode `tok/s` | `51.3` (clean) / `51.9` (prof) | **`54.4`** (clean) / **`53.9`** (prof) | **`+6.0%`** clean / **`+3.9%`** prof |
| **Prompt 0 (29 tok, Python)** | Prefill `tok/s` / TTFT | `306.0 / 0.095s` (`354.8 / 0.082s` prof) | **`352.7 / 0.082s`** (clean) / `347.3 / 0.083s` | 100% coherent (FP32 `d*sc` wording shift) |
| **Prompt 1 (212–219 tok, CUDA)** | Decode `tok/s` | `50.6` (`03b4ea8`) / `51.0` (`8198630`) | **`54.7`** (prof) | **`+8.1%`** vs `03b4ea8` / **`+7.3%`** vs `8198630` |
| **Prompt 1 (212 tok, CUDA)** | Prefill `tok/s` / TTFT | `681.9 / 0.311s` (`8198630` 212-tok) | **`725.7 / 0.292s`** | **`+6.4%`** (`-19 ms` TTFT), **64/64 bit-exact** |
| **Prompt 2 (2048 tok, long prefill)** | Decode `tok/s` | `49.3` (`8198630`) | **`52.1`** (prof) / `51.0` (clean) | **`+5.7%`** |
| **Prompt 2 (2048 tok, long prefill)** | Prefill `tok/s` / TTFT | `2,957.6 / 0.692s` (`8198630`) | **`2,961.9 / 0.691s`** | 100% coherent (33/64 exact prefix) |

### Peak Memory & Verification

- **Peak `alloc_ledger`**: VRAM **`27,411.4 / 30,720.0 MiB`** + Pinned RAM **`1,725.7 / 30,720.0 MiB`** = **`29,137.1 MiB`** combined (`-90.0 MiB` vs `29,227.1 MiB` in `03b4ea8`, strictly `<= 30,720 MiB`).
- **Host RSS**: **`2.16–2.17 / 30.00 GiB`** (`d_dense_s8tc 2,162.9 MiB`, `d_exp_vram 21,757.7 MiB`, `9,911 / 10,240` experts = `96.8%` VRAM).
- **Build & C++ CPU Tests**: `make -C engines/zako core ARCH=sm_121a -j8` clean; `make -C engines/zako test` **4/4 PASS** (`test_contracts`, `test_hw_detect`, `test_cold_moe`, `test_gb10_and_ledger`).

---

## Round 3: Native `sm_121a` BF16-TC Prefill, 100% Expert VRAM Residency & Zero-Stack `Q4_K`/`Q5_K` (vs `690f660`)

### Landed Optimizations (`engines/zako/csrc/core/`)

1. **Native Blackwell `sm_121a` BF16-TC Prefill (`gpu_sm_major >= 12 && B >= 512`) (`engine_iq.cu`)**:
   - Cached `gpu_sm_major = prop.major` at engine init and gated the Ampere FP16-TC conversion path (`k_bf16_to_half` + `cublasGemmEx(16F)` + `k_half_to_bf16_inplace`) on `gpu_sm_major < 12 || B < 512`.
   - Eliminates `46.5 ms` of FP16/BF16 conversion overhead at `B=2048` and unlocks native Blackwell TMA kernels (`nvjet_sm121_tst_mma_128x208x64_2_32x104x64_tmaAB_bz_TNNN`), cutting `B=2048` `attn` from `328.36 -> 273.88 ms` (`-54.48 ms`).
2. **100% Expert VRAM Residency on GB10 Unified Memory (`10,240 / 10,240` Experts) (`engine_iq.cu`)**:
   - On `hw_profile.unified_memory` (GB10), allows expert VRAM placement up to `max_vram_cap_mb - 1024 MiB` (`29,696 MiB`), moving the remaining `329` experts (`722.3 MiB`) from `h_exp_uva` into `d_exp_vram` (`22,480.0 MiB` total).
   - Uses **0 extra combined VRAM+RAM** (`29,137.0 MiB <= 30,720 MiB`), drops Host RSS from `2.16 -> 1.46 GiB`, and eliminates UVA pinned-RAM expert reads and async prefill staging (`uva_exp=0.0 MiB`).
3. **Zero-Stack Register-Only `get_scale_min_k4_u32` & Fused `B=1` `Q5_K` Gate+Up Dot (`ggml_iq_common.cuh`, `kernels_iq_w4.cuh`, `kernels_iq_sm86.cuh`)**:
   - Replaced all 4 `uint8_t scales_reg[12]; memcpy(...); get_scale_min_k4(...)` local-memory stack spills (`STACK:16` per thread) in `dot256_sub8_q4_K`, `dot256_sub8_q5_K`, and `pf_wl` S8TC unpack with pure register-only bit extraction (`get_scale_min_k4_u32`).
   - Added `dot256_sub8_q5_K_gu_b1` to share the `x_q8` block load across both gate and up rows in `k_moe_gu_silu_q8_t1<Q5_K>` (`STACK:16 -> STACK:0`, `REG:58`), cutting `B=2048` `gpu_moe` from `244.01 -> 229.83 ms` (`-14.18 ms`).
4. **75% Fewer Redundant Scale Loads in `mma_packed_tile_step_b1` (`kernels_iq_w4.cuh`)**:
   - Guarded `Q8_0` and `Q6_K` scale/metadata `__ldg` loads and FP32 conversions with `if (gth == 0)` (only lane `gth == 0` consumes scales), cutting `k_s8tc_packed_16r_sk4_b1<Q6_K>` (`gdn.qkvz`) from `3.44 -> 3.25 ms` (`203.5 GB/s`).
5. **48-SM Wave-Balanced `k_s8tc_packed_32r_b1` for `hc_up` (`W.K == 256`) & `__ldg` Router Loads (`kernels_iq_w4.cuh`, `engine_iq.cu`)**:
   - Routed `B=1` `W.K == 256` (`hc_up`) on `sm_121a` to 64-thread `k_s8tc_packed_32r_b1` (`256` blocks vs `128` on 48 SMs), and added `__ldg` read-only cache loads to `k_f32_mmv_1row_256` (cutting `B=1` `router` from `0.93 -> 0.82 ms`, `-11.8%`).

### Rejected & Reverted Experiments

- **16-warp (512-thread) `k_moe_gu_silu_q8_t1` + 4-row `dim3(8,64)` `k_moe_down_t1`**: Regressed `T=1` graph by `+0.13 ms` due to lower block occupancy and barrier overhead on 48 SMs.
- **8-way split-K `k_s8tc_packed_16r_sk8x4_part_b1` for `hc_down_inj`**: Neutral/slight regression vs `sk4x8_part_b1`.
- **`k_s8tc_packed_32r_b1` for `W.N >= 4096` (`gdn.qkvz` / `q_proj`) & SMEM `X_q8` in `k_lmhead_packed_argmax_b1`**: Neutral (`+1–10 us`); `X_q8` (2.3 KB) is already L1-resident and `lm_head` already saturates GB10 LPDDR5X at `211 GB/s`.

### Same-Session Live GB10 A/B Benchmarks (vs `690f660`)

Command: `ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 <bin> --model models/Swift-Qwen4-35B-A3B-Q5_K_M/swift_q5km.q4iq --kv int8 --max-seq 262144 --max-new 64 --mode nospec --profile-step` (no `--ple-gguf`).

| Prompt / Metric | Baseline (`690f660`) | Round 3 (`sm_121a`) | Delta |
| --- | --- | --- | --- |
| **`T=1 PLE-split (graph)`** | `18.282 ms` (run 1: `18.569 ms`) | **`18.190 ms`** (best: **`18.155 ms`**) | **`-0.092` to `-0.414 ms`** |
| **Prompt 0 (29 tok, Python) Decode / Prefill** | `53.4 tok/s` / `308.9 tok/s` (`0.094s`) | **`53.6 tok/s`** / **`320.5 tok/s`** (`0.090s`) | `+0.4%` dec / **`+3.8%` pf** (**64/64 bit-exact**) |
| **Prompt 1 (212 tok, CUDA) Decode / Prefill** | `53.2 tok/s` / `808.2 tok/s` (`0.262s`) | `53.0–53.8 tok/s` / **`882.0 tok/s`** (`0.240s`) | **`+9.1%` pf** (`-22 ms` TTFT, **64/64 bit-exact**) |
| **Prompt 2 (2048 tok, Tech) Decode / Prefill** | `51.9 tok/s` / `2,954.0 tok/s` (`0.693s`) | `51.0–51.9 tok/s` / **`3,286.8 tok/s`** (`0.623s`) | **`+11.3%` pf** (`-70 ms` TTFT, 100% coherent) |
| **`BW_PROFILE_LAYERS=2` `B=2048` Prefill** | `635.26 ms` (`attn=328.36`, `gpu_moe=244.01`, `router=5.85`) | **`565.23 ms`** (`attn=273.88`, `gpu_moe=229.83`, `router=5.14`) | **`-70.03 ms` (-11.0%)** |
| **`BW_PROFILE_LAYERS=2` `B=1` Eager Steady** | `20.71 ms` (`attn=10.54`, `router=0.93`, `gpu_moe=5.92`) | **`20.55 ms`** (`attn=10.47`, `router=0.82`, `gpu_moe=5.92`) | **`-0.16 ms`** (`router -11.8%`) |

### Peak Memory & Verification

- **Peak `alloc_ledger`**: VRAM **`28,133.6 / 30,720.0 MiB`** + Pinned RAM **`1,003.4 / 30,720.0 MiB`** = **`29,137.0 MiB`** combined (`<= 30,720 MiB`, `1,583.0 MiB` headroom; **`10,240 / 10,240` = 100% VRAM experts**, `0.0 MiB` UVA).
- **Host RSS**: **`1.46 / 30.00 GiB`** (down from `2.16 GiB`, `-0.70 GiB`), `OMP_NUM_THREADS=8`.
- **Build & C++ CPU Tests**: `make -C engines/zako core ARCH=sm_121a -j8` clean; `make -C engines/zako test` **4/4 PASS** (`test_contracts`, `test_hw_detect`, `test_cold_moe`, `test_gb10_and_ledger`).

---

## Round 4: Speculative `--mode lookup` PLE-Split Verify Graphs, `0-DIFF` Greedy Parity & Deterministic BF16 Prefill MoE (vs `84ee913`)

### Speculative Modes on DGX

- **`models/DFlash2`**: Not present on DGX (`gpu-node-1`); only `models/Swift-Qwen4-35B-A3B-Q5_K_M/swift_q5km.q4iq` is installed.
- **Active speculative mode**: `--mode lookup` (4-gram AIMD prompt lookup).

### Landed Optimizations (`engines/zako/csrc/core/`)

1. **Exact `0-DIFF` Greedy Parity on Speculative Verify (`engine_iq.cu`)**:
   - Matched `CALL_S8P` (`B > 1`) split-K threshold to `CALL_S8P_B1`: `(W.N <= 512 && W.K >= 4096) || (W.N <= 128 && W.K >= 1024)` -> `k_s8tc_packed_16r_sk8`.
   - Disabled `qsa_verify_f16tc` by default during verify (`is_verify`) unless `QWEN4_QSA_VERIFY_F16TC=1`, aligning verify GQA with `B=1` FP32 `nospec`. Eliminates greedy divergence on P0 (tok 67) and P1 (tok 21) -> **`128/128 0-DIFF`**.
2. **Host `ple_prev` Tracking & `T=1` PLE-Split CUDA Graph on `lookup` Misses (`engine_iq.cu`)**:
   - Tracked `host_ple_prev[2]` on host in both `generate_nospec()` and `generate_spec()`, removing `cpu_ple_stage_inputs()` D2H + `cudaStreamSynchronize` stall before Layer 0.
   - Routed `lookup` non-hit fallback (`!got_lookup && !dflash`) through `graph_t1_ple_l0` + overlapped `cpu_ple_compute_host(1, false)` + `graph_t1_ple_tail_{dense|sparse}` (`already_committed = true`), lifting non-hit `--mode lookup` decode from `46.6–46.7 -> 53.1–53.7 tok/s` (`+13.9%` to `+15.0%`, matching `nospec` with zero penalty).
3. **PLE-Split Verify CUDA Graphs for `T={4, 8, 16, 32}` & Adaptive `T=4` Probe (`engine_iq.cu`)**:
   - Captured `graph_tv_ple_l0[4]`, `graph_tv_ple_tail_dense[4]`, `graph_tv_ple_tail_sparse[4]` for `TV_PLE_B = {4, 8, 16, 32}` (when `ple_on_demand && !embed_on_demand && !use_lamq && !any_cpu_cold_layer`) and exposed them in `--profile-step`.
   - Added adaptive `T=4` verify probe when `!cold_adaptive && avail < 7 && !is_periodic && graph_tv_ple_l0[0]` and tightened `max_exp_grid = std::min(256, B * 8)` in `run_layer_routed_moe_canonical()`.
   - Cuts `T=8` verify from `34.93 -> 22.606 ms` (`-35.3%`) and `T=16` verify from `42.88 -> 27.255 ms` (`-36.4%`).
4. **Deterministic `BF16_OUT` Prefill MoE (`B > 64`) (`kernels_iq_w4.cuh`, `engine_iq.cu`)**:
   - Added `template<int DN_TYPE, bool BF16_OUT = false>` to `k_moe_down_s8tc_pf_wl` and `k_moe_reduce8_shared_bf16_iq`, halving `d_moe_part8` DRAM traffic (`128 -> 64 MiB`/layer across 40 layers) with zero `atomicAdd` and 100% deterministic output (`B=2048` `comb`: `49.45 -> 37.07 ms`, `-25.0%`; `gpu_moe`: `232.41 -> 226.75 ms`).

### Rejected & Reverted Experiments

- **`RPHW=4` on `k_moe_down_grouped_mr` (`sm_121a`)**: Regressed `T=8` verify graph by `+0.65 ms` (`22.40 -> 23.05 ms`) and `B=16` `gpu_moe` by `+9.18 ms` (`22.19 -> 31.37 ms`) due to register pressure / occupancy drop; reverted to `RPHW=2`.
- **`ATOMIC_SUM` (`atomicAdd` into `[B, 2048]` FP32) in `k_moe_down_s8tc_pf_wl`**: Cut `B=2048` prefill by `-29.46 ms` (`568.29 -> 538.83 ms`, `3,372.9 tok/s`), but FP32 `atomicAdd` is non-deterministic across runs; replaced with deterministic `BF16_OUT` (`3,349.5 tok/s`).

### Same-Session Live GB10 A/B Benchmarks (vs `84ee913`)

Command: `ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 <bin> --model models/Swift-Qwen4-35B-A3B-Q5_K_M/swift_q5km.q4iq --kv int8 --max-seq 262144 --max-new 128 --temp 0.0` (no `--ple-gguf`).

| Prompt / Metric | Baseline (`84ee913`) | Round 4 (`sm_121a`) | Delta / Parity |
| --- | --- | --- | --- |
| **`T=1` PLE-split (graph)** | `18.243 ms` | **`18.242 ms`** (best `18.168 ms`) | Neutral |
| **`T=4 / 8 / 16 / 32` verify (graph)** | Eager only (`T=8: 34.93 ms`, `T=16: 42.88 ms`) | **`20.771 / 22.606 / 27.255 / 36.999 ms`** | **`-35.3%` (`T=8`), `-36.4%` (`T=16`)** |
| **P0 (31 tok, Python) `nospec`** | `53.5 tok/s` (pf `339.3`, `0.091s`) | `53.5 tok/s` (pf `330.8`, `0.094s`) | Baseline match |
| **P0 (31 tok, Python) `lookup`** | `46.7 tok/s` (`acc=1.008`, **DIVERGED @ 67**) | **`53.7 tok/s`** (`acc=1.016`, pf `375.3`, `0.083s`) | **`+15.0%`**, **`128/128 0-DIFF`** |
| **P1 (47 tok, CUDA) `nospec`** | `53.3 tok/s` (pf `476.5`, `0.099s`) | `53.3 tok/s` (pf `475.0`, `0.099s`) | Baseline match |
| **P1 (47 tok, CUDA) `lookup`** | `46.6 tok/s` (`acc=1.016`, **DIVERGED @ 21**) | **`53.1 tok/s`** (`acc=1.000`, pf `486.6`, `0.097s`) | **`+13.9%`**, **`128/128 0-DIFF`** |
| **P2 (272 tok, C++ Edit) `nospec`** | `52.7 tok/s` (pf `923.9`, `0.294s`) | **`53.1 tok/s`** (pf `938.0`, `0.290s`) | `+0.8%` dec / `+1.5%` pf |
| **P2 (272 tok, C++ Edit) `lookup`** | `139.1 tok/s` (`acc=5.080`, pf `890.3`, `0.306s`) | **`151.8 tok/s`** (`acc=5.080`, pf `938.8`, `0.290s`) | **`+9.1%`** (**`2.86x` vs `nospec`**), **`128/128 0-DIFF`** |
| **P3 (2048 tok, Tech) `nospec`** | `51.6 tok/s` / pf `3,202.5` (`0.639s`) | `51.0 tok/s` / pf **`3,349.5`** (**`0.611s`**) | **`+4.6%` pf** (`-28 ms` TTFT) |
| **P3 (2048 tok, Tech) `lookup`** | `196.9 tok/s` (`acc=17.0`, pf `3,155.7`, `0.649s`) | `188.7 tok/s` (`acc=17.0`, pf **`3,264.9`**, **`0.627s`**) | **`+3.5%` pf** (`-22 ms` TTFT; straddles `pos=2051` sparse switch) |
| **`BW_PROFILE_LAYERS=2` `B=2048` Prefill** | `568.29 ms` (`gpu_moe=232.41`, `comb=49.45`) | **`552.10 ms`** (`gpu_moe=226.75`, `comb=37.07`) | **`-16.19 ms` (-2.8%)** (`comb -25.0%`) |

### Peak Memory & Verification

- **Peak `alloc_ledger`**: VRAM **`28,133.6 / 30,720.0 MiB`** + Pinned RAM **`1,003.4 / 30,720.0 MiB`** = **`29,137.0 MiB`** combined (`<= 30,720 MiB`, `1,583.0 MiB` headroom; **`10,240 / 10,240` = 100% VRAM experts**).
- **Host RSS**: **`1.46 / 30.00 GiB`**, `OMP_NUM_THREADS=8`, `max_seq=262144`.
- **Build & C++ CPU Tests**: `make -C engines/zako core ARCH=sm_121a -j8` clean; `make -C engines/zako test` **4/4 PASS** (`test_contracts`, `test_hw_detect`, `test_cold_moe`, `test_gb10_and_ledger`).

## Round 5: DFlash2 Bring-Up, PLE-Split Graph + Prefill Fusion, and Priority Bugfixes (vs `cf144dd`)

### Changes Landed (`engines/zako/csrc/core/` only, `gpu_sm_major >= 12` guarded where GB10/Blackwell-specific)
1. **Priority Bugfix 1 (`engine_iq.cu`, `--serve-stdin` `CANCEL`):** Added cooperative stdin cancellation (`std::cin.rdbuf()->in_avail() > 0 || poll(STDIN_FILENO)`) to `generate_nospec` and `generate_spec` matching `serve_zako.py` / `zako_lamq.cu`. Aborts generation cleanly without wiping KV cache, and drains/ignores stray `CANCEL` lines between requests so racing `DONE` responses never desync the next request.
2. **Priority Bugfix 2 (`engine_iq.cu`, `run_layer`):** Added `exact_path &&` guard to the dual `attn.k`+`attn.v` fusion branch so `exact_path == false` fallback at `B <= 128` is respected.
3. **DFlash2 Bring-Up (`models/DFlash2/dflash2_q4.q4iq`):** Packed `RadixArk/Qwen4-35B-A3B-Dflash2/model.safetensors` (`790 MB`) into `403 MiB` Q4IQ (`66` tensors) via `engines/zako/tools/pack_q4km.py`. Fits within the `30,720 MiB` cap (`29,873.1 MiB` combined `alloc_ledger`, `846.9 MiB` headroom; `10,042/10,240` VRAM experts + `198` unified UVA experts).
4. **Opt 1 — DFlash2 PLE-Split Verify Graphs + `T=6` Graph + `draft_blk` Parity Fix (`engine_iq.cu`):**
   - Expanded `TV_PLE_B` from `{4, 8, 16, 32}` to `{4, 6, 8, 16, 32}` (`TV_PLE_N = 5`) so adaptive `T=6` verify runs inside CUDA graph (`21.67 ms` no-df / `22.09 ms` df).
   - Enabled `graph_tv_ple_l0/tail` for DFlash2 verify on GB10 unified memory (`!hw_profile.unified_memory` gate for CPU cold-MoE fallback).
   - Fixed `host_ple_prev` / `draft_blk` corruption bug on `ple_on_demand` by copying `d_df_block` into `draft_blk`, eliminating greedy divergence across all 4 prompts (`128/128 0-DIFF` in both `dflash` and `hybrid`). Added `--mode dflash` CLI alias.
5. **Opt 2 — Fused BF16 MoE-Reduce8 + Shared Expert + 4-Stream HC Combine + RMSNorm (`kernels_iq_w4.cuh`, `engine_iq.cu`, `gpu_sm_major >= 12`):** Single-pass `k_moe_reduce8_bf16_hc_combine_norm_pf` (`<<<B, 256>>>`) with bit-exact BF16 rounding, eliminating `d_block_out` write + 4x read (`comb`: `37.09 -> 30.96 ms`, `-16.5%` on `B=2044`).
6. **Opt 3 — Cooperative `QT=4` FP16-TC Dense Causal GQA8 Prefill Attention (`kernels_iq_w4.cuh`, `engine_iq.cu`, `gpu_sm_major >= 12`):** `k_qsa_gqa8_f16tc_qt_iq<KV_MODE, 4>` shares `sK[16][264]` & `sV[16][264]` in SMEM across 4 query tokens (4x fewer INT8 KV DRAM reads/dequantizations, identical per-token MMA & softmax math; `qsa_attn`: `40.19 -> 26.12 ms`, `-35.0%` on `B=2044`).

### Rejected Experiment
- **`BW_CPU_COLD_MOE=0` fixed `T=4` / `T=8`:** Disabling `use_cpu_cold_moe` turned off `cold_adaptive`, locking DFlash2 to fixed `T=4` (`105.3 tok/s` P0) or fixed `T=8` (`68.6 / 65.5 tok/s` P1/P3, regressed by ~50 unique experts/step on 273 GB/s LPDDR5X). Keeping `cold_adaptive` ON with GB10 PLE-split graphs won across all prompts.

### Verification (`ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 --kv int8 --max-seq 262144 --max-new 128 --temp 0.0`, no `--ple-gguf`)
- **CPU Tests (`make -C engines/zako test`):** **4/4 PASS** (`test_contracts`, `test_hw_detect`, `test_cold_moe`, `test_gb10_and_ledger`).
- **Live `--serve-stdin` `CANCEL` Test:** **PASS** (mid-gen `CANCEL` aborted cleanly at 6 tok -> `DONE 6 151.6 51.9 1.000`; stray `CANCEL` between requests ignored cleanly -> next 8-tok `GEN` returned `DONE 8 161.6 50.8 1.000`).
- **Peak Memory (`alloc_ledger`):**
  - No DFlash2 (`nospec`/`lookup`): **`29,137.0 MiB`** (`28,133.6` VRAM + `1,003.4` Pinned RAM; `1,583.0 MiB` headroom `<= 30,720 MiB`).
  - With DFlash2 (`dflash`/`hybrid`): **`29,873.1 MiB`** (`28,192.5` VRAM + `1,680.6` Pinned RAM; `846.9 MiB` headroom `<= 30,720 MiB`).
- **`BW_PROFILE_LAYERS=2` (`B=2044` Prefill):** Total `552.55 -> 523.22 ms` (`-29.33 ms`, **`-5.3%`**); `attn` `274.63 -> 256.58 ms` (`qsa_attn` `40.19 -> 26.12 ms`, **`-35.0%`**); `gpu_moe` `227.78 -> 223.39 ms`; `comb` `37.09 -> 30.96 ms` (**`-16.5%`**).
- **`--profile-step` Graph Latencies (`cf144dd` -> New, no-df / df):**
  - `T=1`: `18.503 / 18.257 ms` -> **`18.207 / 18.233 ms`**
  - `T=4`: `20.303 / 20.762 ms` -> **`20.338 / 20.294 ms`**
  - `T=6`: eager -> **`21.665 / 22.094 ms`** (new graph)
  - `T=8`: `22.806 / 22.881 ms` -> **`22.992 / 22.602 ms`**
  - `T=16`: `27.506 / 27.458 ms` -> **`27.283 / 27.526 ms`**
  - `T=32`: `37.404 / 37.277 ms` -> **`36.858 / 37.158 ms`**
  - `DFlash2 draft`: `2.981 ms` -> **`2.898 ms`**

### Same-Session Live A/B vs `cf144dd`
| Prompt | Mode | Base `cf144dd` (tok/s \| pf \| TTFT) | New (tok/s \| pf \| TTFT) | Parity vs Base `nospec` |
|---|---|---|---|---|
| **P0** (28 tok, Python) | `nospec` | 53.3 \| 347.9 \| 0.080s | **53.6** \| 360.1 \| 0.078s | 128/128 0-DIFF |
| **P0** | `lookup` | 56.1 (acc 1.058) \| 362.9 \| 0.077s | **55.9** (acc 1.058) \| 347.3 \| 0.081s | 128/128 0-DIFF |
| **P0** | `dflash` | N/A | **121.5** (acc 4.097, **2.27x**) \| 325.2 \| 0.086s | 128/128 0-DIFF |
| **P0** | `hybrid` | 91.4 (DIVERGED @90) | **122.3** (acc 4.097, **+33.8%**, **2.28x**) \| 356.0 \| 0.079s | 128/128 0-DIFF |
| **P1** (33 tok, CUDA) | `nospec` | 52.8 \| 414.4 \| 0.080s | **53.2** \| 422.5 \| 0.078s | 128/128 0-DIFF |
| **P1** | `lookup` | 56.8 (acc 1.124, tie @35) \| 424.3 \| 0.078s | **56.7** (acc 1.124) \| 422.9 \| 0.078s | 128/128 vs base `lookup` |
| **P1** | `dflash` | N/A | **75.8** (acc 1.954, **1.42x**) \| 412.0 \| 0.080s | 128/128 0-DIFF |
| **P1** | `hybrid` | 87.7 (DIVERGED @35) | **78.7** (acc 2.190, **1.48x**) \| 389.0 \| 0.085s | 128/128 0-DIFF |
| **P2** (478 tok, C++ Edit) | `nospec` | 52.9 \| 1,216.4 \| 0.393s | **52.9** \| 1,259.0 \| 0.380s | 128/128 0-DIFF |
| **P2** | `lookup` | 54.4 (acc 1.124) \| 1,172.3 \| 0.408s | **54.7** (acc 1.124) \| 1,120.2 \| 0.427s | 128/128 0-DIFF |
| **P2** | `dflash` | N/A | **111.6** (acc 3.735, **2.11x**) \| 1,154.4 \| 0.414s | 128/128 0-DIFF |
| **P2** | `hybrid` | 96.7 (DIVERGED @9) | **111.1** (acc 3.735, **+14.9%**, **2.10x**) \| 1,188.0 \| 0.402s | 128/128 0-DIFF |
| **P3** (2044 tok, Tech) | `nospec` | 51.8 \| 3,389.2 \| 0.603s | **51.9** \| **3,499.0** (**+3.2%**) \| **0.584s** | 128/128 0-DIFF |
| **P3** | `lookup` | 51.5 (acc 1.000) \| 3,420.4 \| 0.598s | **51.2** (acc 1.000) \| **3,584.0** (**+4.8%**) \| **0.570s** | 128/128 0-DIFF |
| **P3** | `dflash` | N/A | **72.9** (acc 2.396, **1.40x**) \| 3,372.0 \| 0.606s | 128/128 0-DIFF |
| **P3** | `hybrid` | 67.9 (DIVERGED @86) | **72.8** (acc 2.396, **+7.2%**, **1.40x**) \| 3,367.6 \| 0.607s | 128/128 0-DIFF |

---

## Round 6: Distribution-Exact Speculative Rejection Sampling (`T > 0`), Prefill MoE Profiling, 64K/128K Needle-in-a-Haystack & Live `zako serve` Stress

### 1. Distribution-Exact Rejection-Sampled Speculative Decode (`T > 0`)
- **`k_df_selector_sample_iq` (`engines/zako/csrc/core/kernels_iq_sm86.cuh`)**: Stochastic DFlash2 selector kernel extracting per-position top-16 filtered draft distribution $q(x)$ (temperature, `top_k`, `top_p`, `min_p`) and sampling draft tokens directly on GPU while writing `(df_q_ids[7*16], df_q_probs[7*16])` into `PinnedStepIO` (+1,344 B pinned, **0 extra VRAM**). Leaves `k_df_selector_greedy_iq` untouched so `temp == 0` stays bit-identical (`128/128 0-DIFF`).
- **General Leviathan et al. (2023) Rejection Sampler (`engines/zako/csrc/core/engine_iq.cu`)**: Upgraded `sample_from_full_logits` to accept each draft token $d$ with probability $\min(1, p(d)/q(d))$ and on first reject sample from the exact residual distribution $(p - q)_+ / Z$, falling back cleanly to Dirac $q(d)=1$ when `draft_q_probs == nullptr` (`lookup` mode). Supports `think_temperature` phase-split across `</think>` (`248069`).
- **Live Sampled `hybrid` Benchmarks (`models/DFlash2/dflash2_q4.q4iq`, `seed=42`, `--kv int8 --max-seq 262144`)**:
  | Workload | Sampling Config | Base `e8284f1` (tok/s \| avg_acc) | New Exact Rejection (tok/s \| avg_acc) | Notes |
  |---|---|---|---|---|
  | **P0** (23 tok, Python) | `T=0.0` (greedy) | 145.8 \| 5.080 | **132.5–145.8** \| 4.536–5.080 | **128/128 0-DIFF PASS** (`nospec`/`hybrid`/`lookup`) |
  | **P0** (23 tok, Python) | `T=1.0, top_p=0.95, top_k=20, min_p=0.0` | 116.1 \| 4.536 | **103.9** \| 3.848 | Coherent thinking; `lookup` `46.3 tok/s` |
  | **Creative** (30 tok, Story) | `T=1.0, top_p=0.95, top_k=20, min_p=0.0` | 50.9 \| 1.427 | **75.5** \| 2.442 (**+48.3%**) | High-entropy stochastic draft lifts `avg_accept` +71% |
  | **P0** (384 tok) | `think_temp=1.0, temp=0.7, top_p=0.95, top_k=20` | — | **105.9** \| 3.948 | Coherent thinking + phase-split verified live in `zako serve` |

### 2. `sm_121a` Prefill MoE Profiling & A/B (`B=2044`)
- **Baseline `nsys` & `cuobjdump` Profile (`e8284f1`, `B=2044`, `3,572 tok/s`, `gpu_moe=218.2–220.2 ms`)**:
  - `k_moe_gu_silu_s8tc_pf_wl<13>` (`Q5_K`): `129.54 ms` (`3.24 ms/layer`, 23.2%, `80` regs, `22.3 KB` SMEM).
  - `k_moe_down_s8tc_pf_wl<14, true>` (`Q6_K`, `BF16_OUT`): `77.07 ms` (`1.93 ms/layer`, 13.8%, `64` regs, `21.1 KB` SMEM, 4 blocks/SM).
- **Two `gpu_sm_major >= 12` / `__CUDA_ARCH__ >= 1200` Designs Benchmarked & Cleanly Reverted (Zero-Regression Policy)**:
  1. **128-tok `sk=1` Gate+Up + Expert-Persistent `K=512`-in-SMEM Down**: `gpu_moe = 224.67 ms` vs `222.71 ms` baseline (`+1.96 ms`; `gu=130.21 ms`, `dn=79.15 ms`) — occupancy dropped from 4 to 3 blocks/SM (`31.7–32.9 KB` SMEM, `79–80` regs) and Zipfian hot experts widened straggler tail.
  2. **L2-Swizzled `dim3(16, wl_grid)` + Dual-Buffer `sXq[2]` Gate+Up + L2-Swizzled `dim3(64, wl_grid)` Down**: `0/29` bit-exact parity, `gpu_moe = 219.24 ms` vs `218.22 ms` baseline (`+1.02 ms`; `31 KB` SMEM -> 3 blocks/SM).
  - Both cleanly reverted; `k_moe_gu_silu_s8tc_pf_wl` / `k_moe_down_s8tc_pf_wl` remain optimal under GB10's `273 GB/s` LPDDR5X & `30,720 MiB` cap (`3,572 tok/s` at `B=2044`, zero regressions).

### 3. Long-Context 64K & 128K Needle-in-a-Haystack (`--kv int8 --max-seq 262144 --mode hybrid`)
| Context | Needle Depth | Recovery | Prefill (`tok/s` \| TTFT) | Decode (`tok/s` \| avg_acc) | Peak `alloc_ledger` |
|---|---|---|---|---|---|
| **64K** (`65,513` tok) | ~50% (`32,727` tok) | **PASS** (`OBSIDIAN-MANGO-7392-KILO`) | **3,573.1 tok/s** \| `18.335s` | **91.0 tok/s** \| `3.250` | **29,873.1 MiB** (`<= 30,720 MiB`) |
| **128K** (`131,036` tok) | ~50% (`65,487` tok) | **PASS** (`SAPPHIRE-DELTA-4815-ECHO`) | **3,513.7 tok/s** \| `37.293s` | **76.3 tok/s** \| `2.611` | **29,873.1 MiB** (`<= 30,720 MiB`) |

### 4. Live `zako serve` Smoke (`127.0.0.1:18080`, `ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8`, `--mode hybrid --sampling-preset qwen4 --think-temp 1.0 --default-temperature 0.7`)
- **Startup**: Ready in `7.5s` (`max_seq=262144`, `kv=int8`, `alloc_ledger` `29,873.1 MiB`, `engine_restarts=0`).
- **SSE + `reasoning_content` + Sampled `hybrid` (`think_temp=1.0 -> temp=0.7` across `</think>`)**: **PASS** (`68` SSE chunks in `0.63s`, both `reasoning_content` and final `content='17 × 23 = **391**...'` streamed cleanly).
- **Tool-Call JSON**: **PASS** (`16` SSE chunks in `0.68s`, emitted valid `get_weather` tool call JSON with `{"city": "Phnom Penh"}`).
- **Mid-Stream Client Disconnect `CANCEL` + Follow-Up**: **PASS** (client disconnected after `12` chunks / `0.23s`; subsequent shared-prefix request returned `AURORA-99` cleanly in `0.51s` with `engine_restarts=0`).
- **CPU Tests (`make -C engines/zako test`)**: **4/4 PASS**.

---

## Round 7: GB10 `sm_121a` 2K Prefill (`B=2044`) Past `4,000+ tok/s` (`attn` Kernel Fusion + `io_uring` Batched `O_DIRECT` PLE)

### 1. Guarded `sm_121a` Prefill Optimizations (`gpu_sm_major >= 12` / `__CUDA_ARCH__ >= 1200`)
All optimizations are strictly guarded so `sm_86` (`930b98a`) and `sm_89` code paths remain 100% untouched:
- **Precomputed RoPE (`rope_cos_sin_64` in `kernels_iq_sm86.cuh`)**: Replaced 23.5M FP64 `pow()/cos()/sin()` calls in `k_qsa_qkv_rope_store_kv_iq` with `INV_FREQ_64[32]` + FP64 range reduction + `sincosf`, cutting kernel time from `18.40 ms -> 4.08 ms` (**4.5x faster**).
- **Fused `hc_up` BF16-TC + 4-Stream Mix (`k_hc_up_mix_finalize_bf16tc_pf` in `kernels_iq_w4.cuh`)**: Eliminates 32 MB `d_hc_up` write + 32 MB read per call (`5.12 GB` saved across 80 calls at `B=2044`), cutting `hc_up` + `k_hc_mix_finalize_q8` from `45.08 ms -> 24.41 ms` (**1.85x faster**).
- **4-Stream Fused Attn HC Combine + RMSNorm (`k_hc_combine_norm_bf16_pf` in `kernels_iq_sm86.cuh`)**: Reads `block_out` once per token instead of 4x (`960 MB` saved across 40 layers).
- **Vectorized GDN Prefill (`k_pf_gdn_conv1d_silu_par_v4_iq` & `k_gdn_norm_gate_bf16_pf`)**: 4-channel vectorized GDN conv1d+SiLU and 1-warp-per-head BF16 norm+gate (`-0.57 ms` combined).
- **Linux `io_uring` QD=32 Batched `O_DIRECT` PLE (`cpu_ple_compute_range` in `engine_iq.cu`)**: Zero-dependency raw `io_uring` syscalls (`QD=32` per worker, automatic fallback to `pread_exact`) lifted `O_DIRECT` NVMe random 4KB read throughput **37.3x** (`772.5 ms -> 20.7 ms` for 24K reads), eliminating the `~60-100 ms` cold-PLE TTFT stall at `B=2044` with zero page-cache bloat.
- **Reverted MoE Experiment**: Tested `__launch_bounds__(256, 4)` on `k_moe_gu_silu_s8tc_pf_wl` (80 -> 64 regs); caused local-memory spills and regressed `gpu_moe` (`223.57 -> 247.84 ms`, `+24.3 ms`). Cleanly reverted.

### 2. `B=2044` Stage Breakdown (`BW_PROFILE_LAYERS=2`, `Swift-Qwen4-35B-A3B-Q5_K_M`, `ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 --kv int8 --max-seq 262144`)
| Stage | Base `930b98a` (ms) | New (ms) | Delta |
|---|---:|---:|---:|
| `embed` | 0.52 | 0.52 | 0.00 ms |
| `ple` (GPU) | 3.90 | 4.54 | +0.64 ms |
| `attn` (`qsa_idx` / `qsa_attn`) | 257.51 (`38.36` / `25.90`) | **216.67** (`21.48` / `26.74`) | **-40.84 ms (-15.9%)** |
| `router` | 5.22 | 5.43 | +0.21 ms |
| `gpu_moe` | 222.81 | 225.53 | +2.72 ms |
| `comb` | 30.92 | 30.86 | -0.06 ms |
| `lm` | 2.78 | 2.64 | -0.14 ms |
| **Total GPU Forward** | **523.65 ms** | **486.19 ms** | **-37.46 ms (-7.2%)** |

### 3. Same-Session Live A/B vs `930b98a` (`ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 --kv int8 --max-seq 262144`)
| Workload | Mode | Base `930b98a` | New | Delta / Parity |
|---|---|---|---|---|
| **2K Prefill (`B=2044`, cold PLE)** | `nospec` (`ZAKO_PREFIX_CACHE=0`) | `3,528.5 tok/s` (`0.579s`) | **`4,149.8 tok/s`** (`0.493s`) | **+17.6%** |
| **2K Prefill (`B=2044`, warm PLE)** | `nospec` (`ZAKO_PREFIX_CACHE=0`) | `3,941.8 tok/s` (`0.519s`) | **`4,248.4 tok/s`** (`0.481s`) | **+7.8%** |
| **2K Prefill (`B=2044`)** | `lookup` | `3,274.6 tok/s` (`0.624s`) \| `51.6` dec | **`3,935.3 tok/s`** (`0.519s`) \| `54.4` dec | **+20.2%** prefill |
| **2K Prefill (`B=2044`)** | `hybrid` (DFlash2) | `3,045.9 tok/s` (`0.671s`) \| `70.2` dec | **`3,697.3 tok/s`** (`0.553s`) \| `79.8` dec | **+21.4%** pf \| **128/128 0-DIFF** |
| **P0 (23 tok, Python)** | `nospec` decode | `53.5 tok/s` | **`53.6 tok/s`** | +0.2% |
| **P0 (23 tok, Python)** | `hybrid` `T=0` | `92.0 tok/s` (`acc 2.822`) | **`98.1 tok/s`** (`acc 3.024`) | **128/128 0-DIFF PASS** |
| **P0 (23 tok, Python)** | `hybrid` `T>0` (`1.0/0.95/20`) | `77.0 tok/s` (`acc 2.592`) | `70.6 tok/s` (`acc 2.268`) | Stochastic sampling PASS |

- **Build**: `make -C engines/zako core ARCH=sm_121a -j8` (`0` errors, `0` new warnings).
- **CPU Tests (`make -C engines/zako test`)**: **4/4 PASS**.
- **Peak Combined `alloc_ledger` Memory**: **`29,137.0 MiB`** (`nospec`/`lookup`: `28,133.6` VRAM + `1,003.4` Pinned) and **`29,873.1 MiB`** (`hybrid`: `28,192.5` VRAM + `1,680.6` Pinned) — strictly `<= 30,720 MiB`.

---

## Fused GPU Top-32 `T>0` Verify (`e89c059`, `0.0 MiB` Extra VRAM)

To eliminate the duplicate 248K LM-head pass, `8 MB` FP32 D2H transfer, and single-threaded ARM64 CPU heap scan on sampled (`T>0`) verify steps, `zako-core` fuses a 1-pass coalesced INT8-TC **Top-32 LM-Head** (`k_lmhead_packed_topk32_stage1` + `k_lmhead_topk32_stage2_iq`) directly inside the `T>0` verify CUDA graphs (`graph_t1_ple_tail_topk32_*`, `graph_tv_ple_tail_topk32_*`):

- **Zero extra VRAM:** Stage-1 partials alias dead `d_phase_arena`, and Stage-2 writes the sorted 32 candidates directly into zero-copy mapped pinned `PinnedStepIO` (`1 KB` for `T=8` vs `8 MB` full-vocab D2H).
- **Verified results:** `86.8 tok/s` at 22.4K `T>0` (`1.0/0.95/20`), `104.7 tok/s` (`avg_accept=3.297`) with `--think-temp 0.7`, `29,873.1 MiB` peak (`<= 30,720 MiB`), and `128/128 0-DIFF` `T=0` parity preserved.

### Default Quantization Update: `Swift-Qwen4-35B-A3B-Q4_K_XL` (`8e9ee8b`)

- **Default model on DGX:** `models/Swift-Qwen4-35B-A3B-Q4_K_XL/swift_q4kxl.q4iq` (`24.12 GB` / `22.46 GiB`, `IQ4_NL` `embed_tokens` + `Q6_K` `lm_head` + `L0–23 Q4_K` / `L24–39 Q5_K` MoE), launched via `TRACK=gb10 ./scripts/launch.sh`.
- **Peak unified memory (`alloc_ledger`):** **`27,837.2 / 30,720.0 MiB`** (`26,591.3` VRAM + `1,245.9` pinned, **`-2,035.9 MiB`** vs `Q5_K_M`, **`100.0%` (`10,240/10,240`) VRAM expert residency**).
- **256K Cold Prefill + NIAH (`256,000` tok, `HYBRID`, `T=0`):** **`3,597.3 tok/s`** (`71.25s` TTFT, `72.92s` wall), decode @ 256K **`76.0 tok/s`** (`2.822×` acc), exact needle retrieval at 62% depth (**PASS**).
- **32K Continuous Decode (`32,768` tok, `HYBRID`, `T=0`, `--ignore-eos`):** **`129.4 tok/s`** (`253.24s` wall, `4.481×` acc, `0` bad IDs; quartiles `88.2 / 86.9 / 172.1 / 445.0 tok/s`), `128/128 0-DIFF` greedy parity **PASS**.

### Native Gemma 4 (`zako-gemma4`) & Dual-Model RAG Serving

- **Target:** `make -C engines/zako zako-gemma4 ARCH=sm_121a` (isolated in `engines/zako/csrc/gemma4/`, zero changes to `zako-core` / `zako-lamq14`).
- **Packed Artifacts:** `gemma4_26b_a4b.g4fp4` (`14.68 GiB`, `1,402` tensors, `1.70s` load) + `gemma4_assistant.g4as` (`800.54 MiB`, `48` tensors).
- **Live Smoke (`--kv fp8`, `max_seq=8192`, `T=0`):** `98.52 tok/s` prefill, `31.81 tok/s` baseline decode, coherent bilingual English + Khmer output (`The capital of Cambodia is Phnom Penh. / រាជធានីនៃប្រទេសកម្ពុជាគឺ ភ្នំពេញ។`).
- **Production Dual-Model Launch:** `TRACK=dgx-dual ./scripts/launch.sh` (`zako-gemma4` pinned warm + `zako-core` lazy-loaded with `idle_timeout_sec=300` and `posix_fadvise(DONTNEED)` eviction).

#### `zako-gemma4` Phase 2 (TC Prefill + CUDA Graphs) & Phase 3 (`Gemma4AssistantDrafter` MTP)

- **2K Tensor Core Prefill (`2,048` tok, `B=1024` chunk):** **`1,733.29 tok/s`** (**`19.6×`** vs `88.40 tok/s` baseline); `256K` (`--max-seq 262144 --kv fp8`) boots at **`18,685 MiB` (`18.25 GiB`)**.
- **Speculative Decoding (`--assistant models/Gemma-4-26B-A4B-IT-Assistant/gemma4_assistant.g4as`, `gamma=4`, `17,022 MiB`):**
  - **Bilingual EN+KH (`64` tok, `T=0`):** `0/64 DIFF` (`NOSPEC` `38.32` vs `HYBRID` `37.48 tok/s`, `avg_accept=2.32`).
  - **Coding C++17 (`64` tok, `T=0`):** `0/64 DIFF` (`NOSPEC` `38.24` → `HYBRID` **`45.02 tok/s`**, `avg_accept=3.00`).

#### `zako-gemma4` Phase 4 (`e0eb0d9` → `6079174`: Q4 LM Head, cuBLAS FA2, Parallel Router & Vector Kernels)

- **On-Load Q4_0 Tied LM Head (`--lm-head q4|bf16`, default `q4`):** Quantizes tied `embed_tokens` `[262144, 2816]` on GPU load (`1,476 MB → 415 MB` main; `537 MB → 151 MB` assistant). `lm_head_q4_softcap_kernel` reaches `~245 GB/s` (**90%** of GB10 `273 GB/s` peak, `1.69 ms/tok`), paired with `lm_head_q4_softcap_batch_kernel<8>` for spec verify.
- **cuBLAS BF16 TensorCore Tiled FlashAttention (`B >= 16`):** `flash_attention_prefill_cublas` (`Q_BLK=256`, `K_BLK=1024`) lifts long-context prefill to **`2,890 tok/s`** (`6.5K`) and **`2,720 tok/s`** (`16K`).
- **Parallel 2-Stage MoE Router (`3.99 → 0.51 ms/tok`):** Replaces single-block `moe_router_top8_of_128_kernel` (47/48 SMs idle) with `moe_router_logits_parallel_kernel` (`grid=(16, B), block=256`, `s_x` cached) + `moe_router_select_top8_kernel` (CUDA-graph safe).
- **Vectorized Single-Pass RMSNorm (`7.0 → 2.94 µs/call`):** `float4` loads + `__nv_bfloat162` weights (`2.4×` faster across `241` calls/tok).
- **Branchless E2M1 + Shared Caching + Batched FP8 Verify:** Bit-twiddled `e2m1_nibble_to_f32` (avoids `s_fp8`/`s_lut2` shared-memory bank conflicts), `__shared__ s_x` / `s_act[8*704]` caching, `uint4` FP8 loads, and `gemm_f8_e4m3_batch_kernel<8>` (reads FP8 attention weights once across `B = 2..8` verify tokens).
- **Verified GB10 (`sm_121a`, `6079174`):** `nospec` (`T=0`) **`55.4 → 70.4 tok/s`** (`+27%`); `hybrid` EN (`T=0`) **`53.0 → 87.5 tok/s`** (`+65%`, `0/64 DIFF`); `hybrid` bilingual KH/EN (`T=0`) **`52.8 → 101.3 tok/s`** (`+92%`, `0/64 DIFF`); `16K` `nospec` **`2,720 tok/s` pf / `62.5 tok/s` dec**.
- **Strict CLI & Regression Suite:** Rejects invalid `--kv` or missing `--assistant` paths (fail-fast instead of silent fallback), covered by `tests/test_gemma4.py` (`4/4` pass).

#### `zako-gemma4` `v0.1.2` (Prefix KV Caching & 250K FlashDecoding Split-KV)

- **Multi-Turn Prefix KV Caching (`zako-gemma4`):** Reuses KV state across turns with a sliding-window ring-buffer overwrite guard (`ZAKO_GEMMA4_PREFIX_CACHE=0` toggle) and reports `cached_tokens` into OpenAI `usage.prompt_tokens_details.cached_tokens`. Verified on DGX GB10: **4.53x–6.54x faster Turn-2 TTFT** (`10,297 tok/s` cached prefill, `cached_tokens=1386`), **32/32 0-DIFF**.
- **Long-Context FlashDecoding Split-KV (`gemma4_flash_decode.cuh`):** GQA-8 grouped CTA + vectorized `uint4` FP8/BF16 loads + CUDA-graph-safe split-KV online softmax. Verified on DGX GB10 at 250K context: **2.06x faster** exact single-layer FP8 decode (`4.702 ms -> 2.280 ms`, **224.6 GB/s** = 82% of GB10 raw DRAM roof), plus optional `ZAKO_GEMMA4_SPARSE_TOPK=64` block-max sparse mode (`0.159 ms`, **29.51x**).
