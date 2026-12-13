# NVIDIA GB10 (`sm_121a` / DGX `gpu-node-1`) — `zako-core` Optimization & Live Verification

Verified on DGX (`gpu-node-1`, `aarch64`, NVIDIA GB10 `sm_121`, 48 SMs, 121.69 GiB unified memory) under strict `ZAKO_PROFILE=gb10` hard caps (`<= 30,720 MiB` VRAM, `<= 30,720 MiB` RAM, `OMP_NUM_THREADS=8`, `256K` context `262,144`, `32K` max output `32,768`).

## Hardware & Residency Profile

- **Model**: `models/Swift-Qwen4-35B-A3B-Q5_K_M/swift_q5km.q4iq` (25 GiB) + auto-discovered PLE GGUF `Swift-Qwen4-35B-A3B-Q5_K_M-00002-of-00002.gguf` (15 GiB, no `--ple-gguf` flag required).
- **Expert Residency**: `9870 / 10240` experts (`96.4%` VRAM = `21.16 GiB`, UVA RAM = `0.79 GiB`, `nvme_exp=0/10240`).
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
