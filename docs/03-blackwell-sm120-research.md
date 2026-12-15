# Blackwell `sm_120a` Research Notes (RTX 5070 Ti 16 GB · `v0.1.0`)

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#benchmarks) explains the practical-workload matrix and its distinction from peak throughput. This technical document retains its original measurement scope.

Empirical notes on running Qwen4-35B-A3B (`LookAtMyQuant-14.7GB`) at `262,144` context and `32,768` max output on an NVIDIA RTX 5070 Ti (`sm_120a`, 70 SMs, `16,303 MiB` GDDR7, `~896 GB/s`, PCIe Gen4 x16) paired with an Intel Core i7-14700F (`<= 12` threads) under strict workstation caps (`<= 11,412 MiB` / `70%` NVML VRAM, `<= 10,000 MiB` host RSS).

## 1. Optimization Progression (`sm_120a`)

| Stage | Commit | Key Mechanism | Measured Result |
| :---: | :---: | :--- | :--- |
| Wave 7–9 | `66e9588`..`eef2b8d` | `T=128` graphed verify, `K_TILE=256` TF32 MoE, 1-pass GQA-8 QSA, 4-split reg-resident GDN prefill, batch-4 dual-stream `d_w_dequant` | `1,923.6 tok/s` 130K prefill · `711.98` `DEF4096` |
| Wave 10–11 | `d9fdd3d`..`b17c7e8` | 4-split reg-resident GDN verify, batched MoE dequant (`B4` GU / `B8` DN), `pf_chunk=4096`, 3-pass `float4` QSA radix select | `2,511.65 tok/s` 130K prefill · `998.84` 131K / `891.21` 256K `DEF32768` |
| Wave 12 + P0–P2 | `5127f8a`..`37f31b0` | Two-Tier VRAM+UVA Q8 KV, `nth_element` sampled CUDA Graph, predictive routing (`lamq14_routing.bin`, `95.6%` HIT), `<= 512 MiB` prefix cache | `81.65` greedy / `63.39` sampled 5-task avg · `26.93×` multi-turn TTFT |
| M2–M3 + 256K | `3b8dd98`..`b16fb30` | `AdaptiveSpecCostModel`, dual-stream verify overlap, fused batched HC (`T=2..8`), 0-VRAM FP64 RoPE, 64K KV tier split, `O(1)` 4-gram index | Native 256K/32K inside `<= 70%` VRAM |
| Wave 5–6 (256K) | `0f0bfd4`..`65da033` | SMEM-tiled LM8 GEMM, loop-invariant MoE RTR, 256K cost-model priors (`+11.2%` Wave 5, `+5.7%` all-9 / `+10.7%` `gen_2048` Wave 6) | Faster 256K decode + sustained gen |
| **Wave 8–10 (cert)** | **`681e7ba`..`f142f2c`** | **Zero-VRAM union-KV prefill staging (`+53–99%` 32K–128K prefill) + M4 `v3`/`v4` coding drafter (444-prompt full-BF16/FP32-master trainer)** | **108.96 tok/s** prac-8 mean · **122.94** all-9 · **6/6** 256K harness |
| **Wave 16A–16G** | **`e88a29d`..`e8284f1`** | **2-row/warp MoE DN verify, batched HC-tail `<8>/<16>`, 2-barrier GDN, 8-tok KV tile QSA, `do_inj` BF16 fix, buffered `CANCEL`** | `2,916.6` 16K no-DF · `84.9` `NOSPEC` · `153.5` `HYBRID` (`11,064 MiB` VRAM) |
| **Wave 17** | **`df21a1f`** | **Custom Blackwell Grouped-GEMM BF16-TC MoE prefill + fused Top-32 sampled verify (`T>0`, `0-MiB`)** | **`3,084.5` / `3,544.0` 16K no-DF** · `81.9–99.1` `T>0` · `79.4–83.3` `think_temp` |
| **Wave 18 (`8864719`)** | **`a4dcc0e`** | **Streaming TC DFlash2 tap accumulation + batched TC KV commit + `0-MiB` `d_logits` aliasing (`ZAKO_PF_CHUNK`)** | **`1,503.2` 1K (`+103%`), `2,316.5` 4K (`+67.8%`), `2,536.5` 16K (`3,303.6` @ `pf=4096`) `+DFlash2` · `1,884.3` / `409,453.9` 64K · `83.6` `NOSPEC` · `153.5–337.1` `HYBRID` `T=0` · `81.9–234.5` `T>0` (`11,082.4 MiB` VRAM, `+0.0 MiB`)** |

## 2. Core Mechanisms (`sm_120a`)

1. **Zero-VRAM Union-KV Prefill Staging (`b868f5b`, `qwen4_ops_sm120.cuh`):** During `>64K` prefill that spills into Two-Tier UVA `q8_0` KV, `zako-lamq14` aliases the unused `32 MiB` `d_w_dequant` scratch buffer to stage contiguous KV writes before DMA, delivering **+53% to +99%** higher 32K–128K prefill throughput at `0` additional VRAM.
2. **Batch-4/8 Dual-Stream Double-Buffered MoE (`lamq_moe_ptr_sm120.cuh`):** Overlaps PCIe UVA dequantization on `stream2` with BF16 Tensor Core `cublasGemmEx` on `stream`. For wide verification (`T=64/128`), `K_TILE=256` TF32 Tensor Core MoE streams directly from pinned UVA.
3. **Register-Resident 4-Split GDN & 1-Pass GQA-8 QSA (`qwen4_ops_sm120.cuh`):** Holds `s_reg[32]` strictly in registers across GDN prefill and speculative verify/commit; QSA fuses `sigmoid(gate)` and uses a 3-pass `float4` SMEM radix select with zero split-K scratch.
4. **M4 `v3` Coding Drafter (`scripts/m4_drafter/`):** Trained on 444 coding/agentic prompts harvested directly from `zako-lamq14` using a full-BF16 / FP32-master streaming trainer (`681e7ba`). Exported as `models/DFlash2/dflash2_m4_coding_v3.q4iq`, lifting practical 8-workload mean to **108.96 tok/s** (`1.38×` vs `NOSPEC`, `0` regressions).
5. **Fast Sampled Decode & Prefix Cache (`zako_lamq.cu`):** 2-pass max + `max - 20*T` filter + `std::nth_element` cuts target sampling setup from `~3.5 ms` to `~0.12 ms` and keeps CUDA Graphs active during sampled decode. Cross-request prefix snapshots fit inside `<= 512 MiB` host RAM and `0` VRAM.

## 3. Measured `v0.1.0` 256K/32K Results (`docs/release_cert_256k_sm120.json` · `docs/eval_v010_sm120.json`)

Measured at `max_seq = 262,144`, `kv = q8_0`, `dflash = dflash2_m4_coding_v3.q4iq`, `Peak VRAM = 11,320.0 MiB` (`69.44% <= 70%`), `Peak Matrix RSS = 8,121.3 MiB` (`Peak Harness RSS = 9,423.4 MiB <= 10,000 MiB`):

| Workload | Prompt / Out | `NOSPEC` | `HYBRID` | Speedup | Avg Accept |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `novel_code` | `73` / `96` | `82.7` | **91.7 tok/s** | `1.11×` | `2.64` |
| `code_edit` | `219` / `96` | `83.0` | **104.3 tok/s** | `1.26×` | `2.64` |
| `tool_call` | `65` / `26` | `85.8` | **173.1 tok/s** | `2.02×` | `6.25` |
| `reasoning` | `101` / `96` | `76.7` | **101.6 tok/s** | `1.32×` | `3.07` |
| `long_needle` | `11,966` / `15` | `67.9` | **96.9 tok/s** | `1.43×` | `4.67` |
| `bug_fix` | `164` / `96` | `74.8` | **78.5 tok/s** | `1.05×` | `2.02` |
| `multi_tool_json` | `82` / `63` | `83.5` | **102.0 tok/s** | `1.22×` | `2.95` |
| `sql_analytics` | `67` / `96` | `79.2` | **123.6 tok/s** | `1.56×` | `4.75` |
| **Practical 8-Mean** | — | **`79.20`** | **`108.96 tok/s`** | **`1.38×`** | — |
| `synthetic_lookup_ceiling` | `134` / `92` | `84.7` | **234.8 tok/s** | `2.77×` | `10.11` |
| **All-9 Mean** | — | **`79.81`** | **`122.94 tok/s`** | **`1.54×`** | — |

- **256K Harness (`6/6` pass):** `61,203`-tok prefill at `1,229.1 tok/s` (`49.8s` TTFT, needle pass), `2,250`-tok sustained decode at `127.06 tok/s` (`122.48` e2e), prefix-cache repeat `2.706s -> 0.036s` TTFT (`0` diffs).
- **Parity & Dist-Eq:** `0/32` greedy diffs, `0` rollback diffs across PLE/GDN/KV/QSA + `0/18` token diffs, sampled dist-eq PASS (`HYBRID` pooled `TVD=0.0506`, `p_tvd=1.00`, `p_chi2=0.9855`).

## 4. Rejected / Falsified Experiments

- **Blackwell Native NVFP4 (`E2M1`) Requantization:** `LAMQ-14.7GB` already uses 3/4-bit rotated trellis LUTs (`RTR3`/`RTR4`); requantizing to NVFP4 adds error while `T=1..8` decode is GDDR7 + PCIe Gen4 x16 bandwidth-bound, not FLOP-bound. Rejected; BF16/FP32 Tensor Core precision preserved.
- **Hoisting `q8_1` registers in 8-warp SMEM MoE:** `-2.7 tok/s` (register pressure cut occupancy).
- **L2 persistence arena + streaming bypass:** `-0.8 tok/s` (evicted hot dense weights from L2).
- **Persistent-CTA MoE:** `-10 tok/s` (tail latency across imbalanced expert buckets).

For the historical P0/P1/P2 baseline (`37f31b0`) and prefix-cache study, see [`LAMQ14_P0_P1_P2_REPORT.md`](LAMQ14_P0_P1_P2_REPORT.md).

## 5. Theoretical Ceilings & `v0.1.0` Scope

- **Theoretical Ceilings:** `200 tok/s` practical decode is an unreached engineering target (current measured practical 8-workload mean: `108.96 tok/s`); PCIe UVA bandwidth on `~40%` off-GPU experts caps non-repetitive throughput under `<= 70%` VRAM.
- **Verified (`v0.1.0` at `8864719`):** Wave 18 (`--vram-target-mib 11000`, `OMP_NUM_THREADS=12`) reaches `3,056.8–3,084.5 tok/s` diverse / `3,544.0 tok/s` homo 16K no-DFlash2 prefill, `1,503.2` (1K) / `2,316.5` (4K) / `2,536.5` (16K; `3,303.6` @ `ZAKO_PF_CHUNK=4096`) `+DFlash2` prefill, `1,884.3` cold / `409,453.9` prefix-cached 64K `+DFlash2`, `83.6` `NOSPEC`, `153.5–337.1` `HYBRID` `T=0` (`0-DIFF`), `81.9–234.5` `HYBRID` `T>0`, `79.4–83.3` `think_temp=1.0 -> 0.7`, `11,082.4 / 11,412 MiB` VRAM (`+0.0 MiB` delta), `7,896.1 / 10,000 MiB` RSS, `STACK:0 LOCAL:0`, `4/4 test-gpu` PASS. Alongside Wave 13B release gates: full 32K continuous decode (`118.67 tok/s`, `0` invalid), `full_256k` cert gate, 12-task held-out coding (`11/12`, `136.39 tok/s`), 20-problem Python quality (`19/20`, `144.51 tok/s`), and HTTP soak+cancel (`36` reqs, `9/9` cancels, `+0.28 MiB` RSS drift) (`docs/eval_v010_sm120.json`).
- **Out-of-Scope for `v0.1.0`:** Independent third-party LLM engine baseline on identical `sm_120a` hardware (`ollama` on FTC only has `embeddinggemma-2:270m-q8_0-text`). *(Physical GB10 `sm_121a` + `Swift-Qwen4-35B-A3B-Q5_K_M` live verification is complete; see [`07-gb10-sm121a-dgx.md`](07-gb10-sm121a-dgx.md).)*

---

## Wave 16A: Prefill & Decode Micro-Architecture Pass (`sm_120a`)

### Shipped `0-DIFF` Optimizations
- **MoE & Dense Dequant (`lamq_moe_ptr_sm120.cuh`, `lamq_extra_kernels_sm120.cuh`):**
  - Added 2-row/warp `lamq_moe_ptr_rtr_grouped_dn512_sm120_kernel` (`sub = lane >> 4`, double-buffered `__ldg` `uint4` loads) for `T=2..16` MoE `DN` verify, lifting warp load utilization from `37.5%–50%` to `75%–100%`.
  - Backported Wave 5 loop-invariant RTR `wi0`/`off0`/`wi_step` + `__ldg` into `T=1` `lamq_moe_ptr_rtr_topk_sm120_kernel` and `lamq_moe_ptr_rtr_dn512_64r_sm120_kernel`.
  - Vectorized `dequant_rtr_expert_bf16_batch_kernel`, `dequant_rtr_to_bf16_kernel`, `dequant_lm8_to_bf16_kernel`, and row-wise `dequant_lm5_to_bf16_kernel` with 16-byte `uint4` packed BF16 stores.
- **GDN & QSA Prefill (`qwen4_ops_sm120.cuh`):**
  - Added 2D-parallel `qwen4_gdn_conv1d_prefill_2d_sm120_kernel` (`dim3((CH+255)/256, (T+15)/16)`) and multi-block `qwen4_indexer_compress_par_sm120_kernel`.
  - Cut per-token barriers in `qwen4_gdn_recurrence_reg_prefill_sm120_kernel` from `5` to `3` via in-warp `__shfl_sync` and single-thread `bt`/`gt` evaluation.
- **DFlash2 Drafter (`lamq_dflash2_sm120.cuh`):**
  - Precomputed `__constant__ double c_df_rope_inv_freq[64]` + `sincosf`, hoisted causal K RMSNorm+RoPE to a 2-KV-head pass (`df_k_norm_rope_sm120_kernel`, 8x less K work), parameterized `run_transformer` with dynamic `cur_T = n_draft + 1`, and switched tile Top-16 to warp-ballot compaction.
- **CPU PLE & Embed (`ple_embed_cpu.hpp`, `zako_lamq.cu`):**
  - Eliminated per-step `std::vector` allocations on `FlashPLENgramCPU`, added deduplicated offset-sorted `pread`, AVX2 bit-exact (no-FMA) `fwht_inv_row_cpu`/`decode_row_cpu`, bounded spin-wait in `PLEWorkerPool` (`<= 12` threads), and wired `lookup_bf16_overlapped` into `prefill()` and `decode_step()`.
  - Replaced pageable MoE prefill H2D (`h_sorted`, `small_tasks`) with pinned host buffers, overlapped `h_topk_pin` D2H with input FWHT via `ev1`, and removed synchronous `cudaMemcpy` from `sample_live_moe_miss_rate`.

### Verified Before / After (`RTX 5070 Ti`, `sm_120a`, `0-DIFF` + 4/4 `test-gpu` PASS)
| Metric | Baseline (`3c0c722`) | Wave 16A | Delta |
| :--- | ---: | ---: | :---: |
| Prefill 1K (`+DFlash2`, `--vram-target-mib 11000`) | 490.23 tok/s | **787.45 tok/s** | **+60.6%** |
| Prefill 4K (`+DFlash2`, `--vram-target-mib 11000`) | 825.08 tok/s | **1,281.49 tok/s** | **+55.3%** |
| Prefill 16K (`+DFlash2`, `--vram-target-mib 11000`) | 1,517.31 tok/s | **1,671.23 tok/s** | **+10.1%** |
| Prefill 16K (no DFlash2, `T=4096`) | 2,738.00 tok/s | **2,765.37 tok/s** | **+1.0%** |
| Decode `NOSPEC` (held-out 4-task mean, 4/4 pass) | 84.98 tok/s | **87.48 tok/s** (peak 90.6) | **+2.9%** |
| Decode `HYBRID` (held-out 4-task mean, 4/4 pass) | 153.49 tok/s | **154.33 tok/s** | **+0.5%** |

### Empirical Negative Findings (Rejected in Wave 16A)
- **Routing `c=1..3` experts to cuBLAS (`big_thresh=1`) + VRAM-all-first ordering:** Regressed 16K prefill by `-8.3%` (`1,517 -> 1,391 tok/s`) by wasting 4 MB BF16 dequant bandwidth on tiny experts and clustering UVA experts at the tail with zero VRAM GEMM overlap; reverted to `big_thresh=4` with interleaved VRAM+UVA order.
- **Un-overlapped `ZAKO_LM_TILE=2048` vs `8192`:** Regressed `HYBRID` mean decode by `-5.6%` (`154.33 -> 144.83 tok/s`) due to 4x more serial kernel launches (`363` vs `93` per vocab pass); kept `8192` default.
- **`overlap_dq=true` per dense projection on WSL2:** Cross-stream event syncs per dense projection cost `-7%` to `-10%` across 1K–64K prefill; kept `overlap_dq=false`.

---

## Wave 16B: Batched Verify, Fused GDN `a/b`, & Lock-Free Multi-CTA Argmax (`sm_120a`)

### Shipped `0-DIFF` Optimizations (All `STACK:0 LOCAL:0`, 0 Spills)
- **Batched HC-Tail `<8>` & `<16>` (`lamq_fast_dense_sm120.cuh`, `zako_lamq.cu`):** Extended all 4 fused HC-tail kernels (`nvfp4r_rht_mix`, `lm8_rht_mix`, `lm5_n8192_silu`, `lm8_wide_u4_silu`) to spill-free `<8>` (`T <= 8`, `44–64` regs) and `<16>` (`9 <= T <= 16`, `47–74` regs) paths, bumping `d_f32_a` from `8 * CH` to `16 * CH`.
- **Fused GDN `in_proj_ab` (`qwen4_ops_sm120.cuh`, `zako_lamq.cu`):** Wired `qwen4_gdn_in_proj_ab_bf16_sm120_kernel` (`40` regs, `0` spills) for `T <= 16`, eliminating one kernel launch per GDN layer on decode & verify.
- **Lock-Free Multi-CTA Argmax (`lamq_moe_ptr_sm120.cuh`, `zako_lamq.cu`):** Wired `qwen4_argmax_init_par_sm120_kernel` (`10` regs), `qwen4_argmax_chunk_update_par_sm120_kernel<4>` (`32` regs), and `qwen4_argmax_finalize_par_sm120_kernel` (`12` regs), aliasing `d_arg_v` at `0` extra VRAM.
- **Dynamic Grouped MoE (`lamq_moe_ptr_sm120.cuh`):** Added spill-free 64-reg `lamq_moe_ptr_rtr_grouped_dyn_sm120_kernel` (`__launch_bounds__(256, 4)`).

### Verified Same-Session A/B vs Wave 16A (`e88a29d`, `OMP_NUM_THREADS=12`, `--vram-target-mib 11000`)
- **`make -C engines/zako test-gpu`:** **4/4 PASS** (`0-DIFF` rollback across PLE/GDN/KV/QSA + `0/18` token diffs, `0-diff` hybrid/lookup/nospec parity).
- **Hard Caps Verified:** Peak VRAM **`11,064.4 MiB`** (`<= 11,412 MiB`, `0` MiB delta vs Wave 16A), Peak Host RAM RSS **`6,533.7 MiB`** coding / **`7,055 MiB`** (`6.89 GiB`) 16K prefill (`<= 10,000 MiB`), CPU threads **`12`** (`<= 12`).

| Metric | Wave 16A (`e88a29d`) | Wave 16B | Delta |
| :--- | ---: | ---: | :---: |
| Prefill 1K (`+DFlash2`, `max-seq 16384`) | 604.35 tok/s | 579.53 tok/s | -4.11% |
| Prefill 4K (`+DFlash2`, `max-seq 16384`) | 1,040.77 tok/s | **1,052.04 tok/s** | **+1.08%** |
| Prefill 16K (`+DFlash2`, `max-seq 20480`) | 1,670.90 tok/s | **1,675.75 tok/s** | **+0.29%** |
| Prefill 16K (no DFlash2, `T=4096`) | 2,783.17 tok/s | 2,754.91 tok/s | -1.02% |
| Decode `NOSPEC` (4-task coding mean, 4/4 pass) | 82.73 tok/s | 82.57 tok/s | -0.20% |
| Decode `HYBRID` (4-task coding mean, 4/4 pass) | 152.86 tok/s | **156.40 tok/s** | **+2.31%** |

*(At default `--profile 16k` / `12,280 MiB` VRAM, Wave 16B `HYBRID` averaged `174.4 tok/s`, peaking at `214.8 tok/s` on `json_schema_repair`, 4/4 pass.)*

### Empirical Negative Finding (Rejected in Wave 16B)
- **Chunkwise-64 Parallel WY GDN Prefill (`qwen4_gdn_wy_prep_sm120_kernel` + `qwen4_gdn_wy_state_sm120_kernel`):** Regressed 1K prefill by `-7.27%` (`614.24 -> 569.58 tok/s`), flat at 4K (`-0.10%`, `942.51 -> 941.61 tok/s`), regressed 16K `+DFlash2` by `-5.08%` (`1,695.25 -> 1,609.19 tok/s`), and gained only `+1.15%` at 16K no-DFlash2 (`2,718.43 -> 2,749.81 tok/s`) due to `5 MiB` per 64-token chunk (`80–320 MiB`) of FP32 scratch traffic through global VRAM vs `0` global scratch traffic in register-resident `qwen4_gdn_recurrence_reg_prefill_sm120_kernel`. Dispatch reverted in `zako_lamq.cu` (unused helper kernels remain inert in `qwen4_ops_sm120.cuh`).

---

## Wave 16C: `FMT_LM5` Fused HC-Tail, Prefill `block_inject` Fusion, & Vectorized `NVFP4R` Dequant (`sm_120a`)

### Shipped `0-DIFF` Optimizations (All `STACK:0 LOCAL:0`, 0 Spills Across Entire Binary)
- **Fused `FMT_LM5` `up_q` RHT + GEMV/GEMM + HC Mix (`lamq_fast_dense_sm120.cuh`, `zako_lamq.cu`):** Added `lamq_lm5_gemv_n256_rht_mix_kernel` (`40` regs, `T=1`) and `lamq_lm5_gemm_n256_rht_mix_batched_kernel<8/16>` (`44` regs, `T=2..16`), unlocking the `16/80` HC layers (`14` `attn_hc` + `2` `mlp_hc`) that use `FMT_LM5` `up_q` for fused `T=1` decode, `T=2..16` verify, and `T=1` MoE-to-next-layer-HC fusion (`-4.7%` `T=8` verify HC latency: `5.07 -> 4.83 ms`).
- **Fused `block_inject` in `T > 8` HC Prefill (`lamq_fast_dense_sm120.cuh`, `zako_lamq.cu`):** Fused `block_inject` (`[4, 8192]`) dot-product + sigmoid directly into `qwen4_hc_rmsnorm_fwht8192_bf16_batched_sm120_kernel` and `qwen4_hc_combine_rmsnorm_fwht8192_bf16_batched_sm120_kernel` (`40` regs, `0` spills), eliminating `80` cuBLAS `run_bf16_linear` launches and `d_h_norm` re-reads per prefill chunk.
- **Vectorized 8-Element `uint4` `NVFP4R` Dequant (`lamq_extra_kernels_sm120.cuh`, `zako_lamq.cu`):** Upgraded `dequant_nvfp4r_to_bf16_kernel` (`26` regs, `0` spills) from 2-element scalar stores to 8-element `uint4` packed BF16 stores (4x fewer threads & global store transactions).

### Verified Same-Session A/B vs Wave 16B (`bc91ddb`, `OMP_NUM_THREADS=12`, `--vram-target-mib 11000`)
- **`make -C engines/zako test-gpu`:** **4/4 PASS** (`0-DIFF` rollback across PLE/GDN/KV/QSA + `0/18` T=1 token diffs, `0-diff` hybrid/lookup/nospec parity).
- **Hard Caps Verified:** Peak VRAM **`11,064.4 MiB`** (`<= 11,412 MiB`, `0.0 MiB` delta vs `bc91ddb`), Peak Host RAM RSS **`6,531.0 MiB`** coding / **`6,819.8 MiB`** (`6.66 GiB`) 16K prefill (`<= 10,000 MiB`), CPU threads **`12`** (`<= 12`).

| Metric | Wave 16B (`bc91ddb`) | Wave 16C | Delta |
| :--- | ---: | ---: | :---: |
| Prefill 1K (`+DFlash2`, `max-seq 16384`) | 672.87 tok/s | **678.89 tok/s** | **+0.89%** |
| Prefill 4K (`+DFlash2`, `max-seq 16384`) | 1,030.37 tok/s | 1,023.69 tok/s | -0.65% |
| Prefill 16K (`+DFlash2`, `max-seq 20480`) | 1,738.08 tok/s | **1,768.84 tok/s** | **+1.77%** |
| Prefill 16K (no DFlash2, `T=4096`) | 2,865.87 tok/s | **2,941.89 tok/s** | **+2.65%** |
| Decode `NOSPEC` (4-task coding mean, 4/4 pass) | 82.84 tok/s | **84.20 tok/s** | **+1.64%** |
| Decode `HYBRID` (4-task coding mean, 4/4 pass) | 156.31 tok/s | **158.26 tok/s** | **+1.25%** |

### Empirical Negative Findings (Rejected in Wave 16C)
- **`cublasGemmGroupedBatchedEx` for MoE Prefill GU/DN:** Returned `CUBLAS_STATUS_NOT_SUPPORTED` (`15`) for `BF16 x BF16 -> FP32` (`CUDA_R_32F` output; cuBLAS only supports `CUDA_R_16BF` output for grouped batched BF16 GEMM). Removed cleanly to preserve `0-DIFF` FP32 accumulation.
- **64-Row/Block `dequant_rtr_expert_bf16_batch_dn512_kernel`:** Reduced SM block parallelism (`32` vs `64` blocks/expert) with `20.7 KB` smem and regressed `T=4096` MoE DN by `+1.2%` (`198.41 -> 200.87 ms`); reverted to `dequant_rtr_expert_bf16_batch_kernel<I_MOE>`.
- **`__launch_bounds__(256, 4)` + `need_hi` Branch on `lamq_moe_ptr_rtr_grouped_dn512_sm120_kernel` & `lamq_moe_ptr_rtr_tf32_sm120_kernel`:** Regressed `T=16` verify DN (`5.74–5.89 -> 5.99–6.03 ms`) and `HYBRID` coding throughput (`174.4 -> 170.55 tok/s` at 12,280 MiB); reverted cleanly.

---

## Wave 16D: Fused MoE Reduce+FWHT2048+HC-Combine+Next-Layer-HC, Shared-Expert SwiGLU+FWHT512, & GDN Norm+Gate+FWHT4096 (`sm_120a`)

### Shipped Optimizations
- **Fused MoE Reduce + FWHT2048 + HC Combine + Next-Layer Attn HC RMSNorm + FWHT8192 (`lamq_fast_dense_sm120.cuh`, `zako_lamq.cu`):** Added batched `qwen4_moe_reduce_hc_combine_rmsnorm_fwht8192_{f32,bf16}_batched_sm120_kernel`, `qwen4_moe_fwht2048_reduce_hc_combine_sm120_kernel`, and `qwen4_moe_fwht2048_reduce_hc_combine_rmsnorm_fwht8192_{f32,bf16}_batched_sm120_kernel` (with `block_inject` for `T > 16` prefill), plus the Zero-Scatter + Zero-`d_moe_dn` fast path (`-21.44 GB` per 4K chunk / `-85.8 GB` per 16K prefill).
- **Fused Shared-Expert SwiGLU + FWHT512 & Gate Dot (`lamq_fast_dense_sm120.cuh`, `zako_lamq.cu`):** Added `qwen4_sh_swiglu_fwht512_batched_sm120_kernel`, `lamq_router_shgate_gemv_u4_kernel`, and `lamq_sh_gate_dot_batched_sm120_kernel`.
- **Fused GDN Norm+Gate + FWHT4096 (`qwen4_ops_sm120.cuh`, `zako_lamq.cu`):** Added `qwen4_gdn_norm_gate_fwht4096_sm120_kernel` (`BF16` out for `T >= 9`, `F32` out for `T = 2..8`).

### Verified Same-Session A/B vs Wave 16C (`8198630`, `OMP_NUM_THREADS=12`, `--vram-target-mib 11000`)
- **`make -C engines/zako test-gpu`:** **4/4 PASS** (bit-exact GDN/PLE/KV/QSA rollback + `0/18` T=1 token diffs, `0-diff` hybrid/lookup/nospec parity).
- **Hard Caps Verified:** Peak VRAM **`11,064.4 MiB`** (`<= 11,412 MiB`, `0.0 MiB` delta vs `8198630`), Peak Host RAM RSS **`6,528.3 MiB`** coding / **`7,053.7 MiB`** (`6.89 GiB`) 16K prefill (`<= 10,000 MiB`), CPU threads **`12`** (`<= 12`).

| Metric | Wave 16C (`8198630`) | Wave 16D | Delta |
| :--- | ---: | ---: | :---: |
| Prefill 1K (`+DFlash2`, `max-seq 16384`) | 571.79 tok/s | **626.84 tok/s** | **+9.63%** |
| Prefill 4K (`+DFlash2`, `max-seq 16384`) | 992.51 tok/s | **1,051.70 tok/s** | **+5.96%** |
| Prefill 16K (`+DFlash2`, `max-seq 20480`) | 1,664.36 tok/s | **1,694.71 tok/s** | **+1.82%** |
| Prefill 16K (no DFlash2, `T=4096`) | 2,748.29 tok/s | **2,793.62 tok/s** | **+1.65%** |
| Decode `NOSPEC` (4-task coding mean, 4/4 pass) | 83.37 tok/s | **83.62 tok/s** | **+0.30%** |
| Decode `HYBRID` (4-task coding mean, 4/4 pass) | 159.10 tok/s | 152.57 tok/s | -4.10% |

### Wave 16E (`sm_120a`): HYBRID Verify Recovery, 4-Split Register-Resident GDN `T=1`, 32-Token Prefetched GDN Recurrence & 4-Token Tile-Max QSA

Wave 16E fixes the Wave 16D `-4.10%` `HYBRID` regression while pushing both `NOSPEC` decode and prefill higher with strict `0-DIFF` parity (`4/4 test-gpu` PASS, `0` spills on all modified kernels):

- **Landed**:
  1. **HYBRID `T=2..16` Verify Recovery (`zako_lamq.cu`)**: Restricted `is_verify` `qwen4_gdn_norm_gate_fwht4096_sm120_kernel` to `T > 16` and removed the `T=2..16` `qwen4_moe_reduce_hc_combine_rmsnorm_fwht8192_f32_batched_sm120_kernel` branch (whose `<<<T, 512>>>` grid starved 70 SMs at `T=8/16`), preserving all Wave 16D `T > 16` prefill fusions.
  2. **4-Split Register-Resident GDN `T=1` + Fused Norm+Gate+FWHT4096 (`qwen4_ops_sm120.cuh`, `zako_lamq.cu`)**: Added `qwen4_gdn_recurrence_reg_t1_4split_sm120_kernel<<<dim3(4, 32), 128, 0>>>` (128 blocks saturating all 70 SMs, `0` dynamic SMEM, `STACK:0 LOCAL:0`) paired with `qwen4_gdn_norm_gate_fwht4096_sm120_kernel<float><<<1, 512>>>` and `x_already_rot=true` in `run_dense_bf16out`, pushing `NOSPEC` past `85 tok/s`.
  3. **32-Token `s_bt`/`s_gt` Precompute + Register Prefetch in GDN Prefill/Verify/Commit (`qwen4_ops_sm120.cuh`)**: Parallel warp-0 `s_bt[32]`/`s_gt[32]` precomputation every 32 tokens plus software-pipelined `(qv_cur, kv_cur, vt_cur)` prefetch; drops `prefill` register pressure from `160 -> 127` (`STACK:0 LOCAL:0`).
  4. **4-Token Tile-Max Online Softmax in `qwen4_qsa_attend_gqa8_splitk` & `direct` (`qwen4_ops_sm120.cuh`)**: Rescales `l_sum` and `o_reg[0..15]` once per 4-token KV tile instead of per token (`8 -> 5` `expf` per 4 tokens, `REG:64 STACK:0 LOCAL:0`).
- **Rejected & Reverted**:
  - 2-rows/block `lamq_lm8_gemm_wide_u4_silu_batched_kernel` (`s_lut` lookups inside `t` loop increased SMEM traffic and regressed `T=2..16` HC).
  - 2-accumulator ILP (`vp0/vp1`, `op0/op1`) in GDN recurrence (introduced 1-ULP rounding shift breaking sampled `dflash2` parity).
  - `#pragma unroll 4` on `s_reg[32]` in `t1_4split` (caused `STACK:128` local spills).

| Benchmark (`OMP_NUM_THREADS=12`, `--vram-target-mib 11000`) | `690f660` (Wave 16D) | Wave 16E | Delta |
|---|---:|---:|---:|
| Prefill 1K (`+DFlash2`, `max-seq 16384`, diverse) | 722.25 tok/s | **746.86 tok/s** | **+3.41%** |
| Prefill 4K (`+DFlash2`, `max-seq 16384`, diverse) | 1,110.88 tok/s | **1,162.99 tok/s** | **+4.69%** |
| Prefill 16K (`+DFlash2`, `max-seq 20480`, diverse / homo) | 1,513.46 / 2,735.20 tok/s | 1,505.15 / **2,772.23 tok/s** | -0.55% / **+1.35%** |
| Prefill 16K (no DFlash2, `T=4096`, diverse / homo) | 1,914.40 / 3,305.04 tok/s | **1,964.85 / 3,486.86 tok/s** | **+2.64% / +5.50%** |
| Decode `NOSPEC` (4-task coding mean, 4/4 pass) | 83.72 tok/s | **85.90 tok/s** | **+2.60%** |
| Decode `HYBRID` (4-task coding mean, 4/4 pass) | 149.17 tok/s | **155.87 tok/s** | **+4.49%** |

- **Hardware Caps Verified**: Peak VRAM `11,006.4 MiB` (`11,058.4 MiB` in `test-gpu`, cap `<= 11,412 MiB`), Peak RSS `6,529.5 MiB` coding / `6,786.2 MiB` 16K prefill (cap `<= 10,000 MiB`), `12` threads, `4/4 test-gpu` PASS (`0-DIFF`).

### Wave 16F (`sm_120a`): 2-Barrier GDN Recurrence, 8-Token KV Tile QSA Direct, 16-Lane Parallel HC Batched Mix, `need_hi` `T=1` MoE GU/DN & `T=1` DN UVA->L2 Prefetch

Wave 16F delivers a clean sweep across every prefill and decode benchmark on top of `84ee913` with strict `0-DIFF` parity (`4/4 test-gpu` PASS, `STACK:0 LOCAL:0` on all modified kernels):

- **Landed**:
  1. **2-Barrier GDN Recurrence (`qwen4_ops_sm120.cuh`)**: Fused the end-of-token `s_op` barrier with the next-token `s_red2` + `s_bt`/`s_gt` barrier (`3 -> 2` `__syncthreads()` per token) in both `qwen4_gdn_recurrence_reg_prefill_sm120_kernel` (`REG:127 STACK:0 LOCAL:0`) and `qwen4_gdn_recurrence_reg_verify_sm120_kernel` (`REG:64 STACK:0 LOCAL:0`), cutting `T=3968` prefill `gdn` by `-9.7%` (`400.59 -> 361.63 ms`).
  2. **8-Token KV Tile with 4-Token Sub-Tile Online Softmax in QSA Direct (`qwen4_ops_sm120.cuh`)**: Upgraded `qwen4_qsa_attend_gqa8_direct_kernel` to load 8 KV tokens per `__syncthreads()` via `__ldg` (`s_k[8][16]`, `s_v[8][16]`, `s_ks[8][8]`, `s_vs[8][8]`) while retaining exact 4-token sub-tile online softmax rescaling (`REG:64 STACK:0 LOCAL:0`, 0-ULP bit-exact), cutting `T=3968` prefill `fa` by `-2.9%` (`302.90 -> 293.98 ms`).
  3. **16-Lane Parallel Token Epilogue in Batched HC Mix (`lamq_fast_dense_sm120.cuh`)**: Replaced `lane16==0` serialized `s_mix_acc[16][MAX_T]` SMEM accumulation in `lamq_{lm8,nvfp4r,lm5}_gemm_n256_rht_mix_batched_kernel` with `__shfl_xor_sync` + per-lane register `mix_acc` (`lane16 == t`), eliminating `1 KB` SMEM/block and parallelizing `expf` + `h_norm` loads + `mixed_out` stores across all `T` lanes (`REG:42–64 STACK:0 LOCAL:0`), cutting `T=8` verify `hc` by `-13.7%` (`4.75 -> 4.10 ms`).
  4. **`need_hi` Single-Word Unpack on `T=1` MoE GU/DN + Async `T=1` `L.dn` UVA->L2 Prefetch (`lamq_moe_ptr_sm120.cuh`, `zako_lamq.cu`)**: Added `need_hi = (off0 > 20u)` single-word fast path to `lamq_moe_ptr_rtr_topk_sm120_kernel` (`REG:40 STACK:0 LOCAL:0`) and `lamq_moe_ptr_rtr_dn512_64r_sm120_kernel` (`REG:40 STACK:0 LOCAL:0`) (~70% fewer `my_row[wi+1]` LDS loads), plus nullable `d_num_tasks` in `lamq_moe_prefetch_uva_l2_sm120_kernel` (`REG:14 STACK:0 LOCAL:0`) to overlap `T=1` `L.dn` UVA->L2 prefetch on `stream2` behind `L.gu` (0 extra VRAM, CUDA-Graph safe).
- **Rejected & Reverted**:
  - `ROWS_PER_WARP=8` on `T=2..16` verify GU (`lamq_moe_ptr_rtr_grouped_dyn_sm120_kernel<H, K_TOP, 8>`): Halved per-expert X-grid from `32 -> 16` blocks on 70 SMs and regressed `T=8` verify `gu` (`17.0 -> 21.5 ms`); reverted to `ROWS_PER_WARP=4`.

| Benchmark (`OMP_NUM_THREADS=12`, `--vram-target-mib 11000`) | `84ee913` (Wave 16E) | Wave 16F | Delta |
|---|---:|---:|---:|
| Prefill 1K (`+DFlash2`, `max-seq 16384`, diverse) | 568.70 tok/s | **592.05 tok/s** | **+4.11%** |
| Prefill 4K (`+DFlash2`, `max-seq 16384`, diverse) | 981.27 tok/s | **988.13 tok/s** | **+0.70%** |
| Prefill 16K (`+DFlash2`, `max-seq 20480`, diverse / homo) | 1,548.16 / 2,720.91 tok/s | **1,595.94 / 2,867.06 tok/s** | **+3.09% / +5.37%** |
| Prefill 16K (no DFlash2, `T=4096`, diverse / homo) | 2,755.28 / 3,409.39 tok/s | **2,785.47 / 3,504.98 tok/s** | **+1.10% / +2.80%** |
| Decode `NOSPEC` (4-task coding mean, 4/4 pass) | 84.10 tok/s | **85.35 tok/s** | **+1.49%** |
| Decode `HYBRID` (4-task coding mean, 4/4 pass) | 145.53 tok/s | **150.50 tok/s** | **+3.42%** |

- **Hardware Caps Verified**: Peak VRAM `11,064.4 MiB` (`11,058.4 MiB` in `test-gpu`, cap `<= 11,412 MiB`, `0.0 MiB` delta vs `84ee913`), Peak RSS `6,530.8 MiB` coding / `7,075.8 MiB` (`6.91 GiB`) 16K prefill (cap `<= 10,000 MiB`), `12` threads, `4/4 test-gpu` PASS (`0-DIFF`).

### Wave 16G (`sm_120a`): Priority Bugfixes, 2-Row-Parallel `N_DIM=512` Batch Dequant, `need_hi` Dense `T=1` GEMV & 2D `TILE_T=4` GDN Conv1D Verify

Wave 16G lands 3 priority correctness fixes alongside 3 spill-free `sm_120a` optimizations on top of `cf144dd`, delivering a strict zero-regression sweep across every prefill and decode benchmark (`4/4 test-gpu` PASS, `0-DIFF` parity, `STACK:0 LOCAL:0` on all modified kernels):

- **Priority Bugfixes Landed**:
  1. **HIGH — Fused `do_inj` Qwen4 Sigmoid (`lamq_fast_dense_sm120.cuh`)**: Fixed `qwen4_moe_fwht2048_reduce_hc_combine_rmsnorm_fwht8192_bf16_batched_sm120_kernel` to round `sum` to BF16 (`float ir = __bfloat162float(__float2bfloat16(sum));`) and compute Qwen4's `2.0f / (1.0f + expf(-(ir * 0.25f)))` instead of `1.0f / (1.0f + expf(-sum))`. Audited all other `do_inj` / `inj_out` epilogues in `lamq_fast_dense_sm120.cuh` (lines 789, 902, 1051, 1127, 1326, 1816, 1926, 2669) — all already matched Qwen4's exact formula.
  2. **LOW — Stale Expert-Count Residency Reset (`zako_lamq.cu`)**: Reset `exp_counts_pin_primed = false;` alongside `cudaMemsetAsync(d_exp_counts, 0, ...)` inside `prefill()` so prefix-cache hits never read stale expert counts during residency rebalancing.
  3. **LOW — Buffered `CANCEL\n` Detection (`zako_lamq.cu`)**: Guarded `check_stdin_cancel` with `std::cin.rdbuf()->in_avail() > 0 || (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN))` so `CANCEL\n` already buffered inside `std::cin` is never missed.
- **Optimizations Landed**:
  1. **2-Row-Parallel `uint4` Loads & Halved SMEM in `dequant_rtr_expert_bf16_batch_kernel<512>` (`lamq_moe_ptr_sm120.cuh`)**: Specialized `if constexpr (N_DIM == 512)` while preserving `32` rows/block (`64` blocks/expert), shrinking `s_row` SMEM (`SHARED: 25728 -> 21760 B`, `REG:40 STACK:0 LOCAL:0`) and loading 2 rows concurrently per warp (`sub = lane >> 4`, `l16 = lane & 15`, 2 `__syncwarp()` per 4 rows instead of 6), cutting `T=3968` prefill `dn` by `-4.15%` (`221.21 -> 212.02 ms`).
  2. **Loop-Invariant Bit-Packing + `need_hi` + `__ldg` on `lamq_rtr_gemv_fast_kernel` (`lamq_fast_dense_sm120.cuh`)**: Hoisted `bp0`/`wi0`/`off0`/`need_hi = (off0 > 20u)`/`wi_step = KBITS` and switched `lut4`/`x4`/`src4`/`nsrc4`/`scales` to `__ldg` (`REG:39–40 STACK:0 LOCAL:0`).
  3. **2D `TILE_T=4` Parallel `qwen4_gdn_conv1d_verify_sm120_kernel` (`qwen4_ops_sm120.cuh`, `zako_lamq.cu`)**: Upgraded launch grid from `(CH+255)/256` to `dim3((CH+255)/256, (T+3)/4)` (64 blocks at `T=8`, 128 blocks at `T=16`) with a single 8-byte `uint2` `__ldg` weight load (`REG:37 -> 29 STACK:0 LOCAL:0`).
- **Rejected & Reverted**:
  - `need_hi` single-word branch on `lamq_rtr_gemm_t_sm120_kernel` (`lamq_dflash2_sm120.cuh`): Introduced warp divergence in the high-register `MAX_T=8/16` inner loop and regressed `HYBRID` 4-task coding (`149.53 -> 147.28 tok/s`); reverted cleanly.
  - 4-token tile-max softmax in `df_attn_sm120_kernel` (`lamq_dflash2_sm120.cuh`): Raised registers (`REG:40 -> 48`), added `0.02 ms` to draft time (`1.47 -> 1.49 ms`), and introduced a 1-ULP acceptance shift; reverted cleanly.

| Benchmark (`OMP_NUM_THREADS=12`, `--vram-target-mib 11000`) | `cf144dd` (Wave 16F) | Wave 16G | Delta |
|---|---:|---:|---:|
| Prefill 1K (`+DFlash2`, `max-seq 16384`, diverse) | 587.57 tok/s | **597.47 tok/s** | **+1.68%** |
| Prefill 4K (`+DFlash2`, `max-seq 16384`, diverse) | 1,003.65 tok/s | **1,025.33 tok/s** | **+2.16%** |
| Prefill 16K (`+DFlash2`, `max-seq 20480`, diverse / homo) | 1,691.49 / 1,473.17 tok/s | **1,709.90 / 1,492.03 tok/s** | **+1.09% / +1.28%** |
| Prefill 16K (no DFlash2, `T=4096`, diverse / homo) | 2,883.82 / 2,842.69 tok/s | **2,916.55 / 2,868.24 tok/s** | **+1.13% / +0.90%** |
| Decode `NOSPEC` (4-task coding mean, 4/4 pass) | 84.68 tok/s | **84.86 tok/s** | **+0.21%** |
| Decode `HYBRID` (4-task coding mean, 4/4 pass) | 149.53 tok/s | **153.46 tok/s** | **+2.63%** |

- **Hardware Caps Verified**: Peak VRAM `11,064.4 MiB` (`11,058.4 MiB` in `test-gpu`, cap `<= 11,412 MiB`, `0.0 MiB` delta vs `cf144dd`), Peak RSS `6,543.9 MiB` coding / `7,056.3 MiB` (`6.89 GiB`) 16K prefill (cap `<= 10,000 MiB`), `12` threads, `4/4 test-gpu` PASS (`0-DIFF`).

### Wave 17 (`sm_120a`): Fused Top-32 Sampled Speculative Verify (`T > 0`), Custom Blackwell Grouped-GEMM MoE Prefill (`3,084.54 tok/s`), 64K Long-Context & Live `zako serve` Verification

Wave 17 lands two spill-free (`STACK:0 LOCAL:0`) `sm_120a` upgrades on top of `e8284f1`, pushing 16K prefill (no DFlash2) past the `3,000+ tok/s` barrier while accelerating distribution-exact rejection-sampled speculative decoding (`T > 0`) and verifying 64K long-context + live `zako serve` SSE/reasoning/tool-call/CANCEL paths:

- **Landed**:
  1. **Fused L2-Hot Tile Top-32 Sampled Verify Graph & Eager Calibration (`zako_lamq.cu`)**: Added `qwen4_topk32_init_sm120_kernel` and `qwen4_logits_tile_topk32_update_sm120_kernel` (`STACK:0 LOCAL:0`, exact lower-index-wins tie-break), `run_lm_head_topk32_tc`, and `graph_ver_t4_topk32` / `graph_ver_t8_topk32` (reusing `d_scand_v`/`d_scand_i` with `0 MiB` extra VRAM) to bypass full `[T, VOCAB]` `d_logits` scatter during exact Leviathan rejection sampling (`top_k <= 32`, supporting `temp=1.0, top_p=0.95, top_k=20, min_p=0.0` and `think_temperature` phase-split across `</think>` `248069`). Added eager `capture_spec_sample_graphs()` in `run_spec_decode()` so step-0 AR calibration is not poisoned by CUDA Graph capture latency (`30.99 -> 13.84 ms`), and calibrated sampled `ar_hysteresis=0.96f, ar_probe_interval=6`. Cuts sampled verify latency from `28.9 -> 24.7 ms`, delivering `81.88–99.08 tok/s` (`temp=1.0, top_p=0.95, top_k=20, min_p=0.0`) and `79.38–83.34 tok/s` (`think_temp=1.0, temp=0.7`) with coherent `</think>` phase-split output.
  2. **Custom Blackwell `sm_120a` Grouped BF16 Tensor-Core MoE Prefill GEMM (`lamq_moe_ptr_sm120.cuh`, `zako_lamq.cu`)**: Implemented `lamq_moe_grouped_bf16_gemm_sm120_kernel<M_OUT, K_DIM, BM_OUT, BN_TOK, STAGES>` using 3-stage/2-stage `cp.async.cg.shared.global`, XOR-swizzled bank-conflict-free SMEM (`c4 ^ ((row >> 1) & 3)`), `ldmatrix.sync.aligned.m8n8.x4.shared.b16`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, coalesced `float2` stores, and compile-time-indexed `MoEGroupedGemmArgs` in constant memory (`REG:62–91 STACK:0 LOCAL:0` across all 4 instantiations). Replaces the `B4` (GU) and `B8D` (DN) per-expert `cublasGemmEx` loops with a single grouped launch per batch (`20,480 -> 3,840` launches per 4K chunk), saturating all 70 SMs while preserving `stream2` async PCIe UVA dequant overlap.

| Benchmark (`OMP_NUM_THREADS=12`, `--vram-target-mib 11000`) | `e8284f1` (Wave 16G) | Wave 17 | Delta |
|---|---:|---:|---:|
| Prefill 1K (`+DFlash2`, `max-seq 16384`, diverse) | 609.01 tok/s | **655.41 tok/s** | **+7.62%** |
| Prefill 4K (`+DFlash2`, `max-seq 16384`, diverse) | 1,031.66 tok/s | **1,129.50 tok/s** | **+9.48%** |
| Prefill 16K (`+DFlash2`, `max-seq 20480`, diverse) | 1,698.57 tok/s | **1,857.75 tok/s** | **+9.37%** |
| Prefill 16K (no DFlash2, `T=4096`, diverse / homo) | 2,891.42 / 3,483.83 tok/s | **3,084.54 / 3,544.02 tok/s** | **+6.68% / +1.73%** |
| Decode `NOSPEC` (`T=0`, 256 tok) | 81.52 tok/s | **82.68 tok/s** | **+1.42%** |
| Decode `HYBRID` (`T=0`, 256 tok) | 86.60 tok/s | **86.06 tok/s** | -0.62% |
| Decode `HYBRID` (`T=1.0, top_p=0.95, top_k=20, min_p=0.0`) | 79.04 tok/s | **81.88 tok/s** (ringbuf) / **99.08 tok/s** (fib) | **+3.59%** |
| Decode `HYBRID` (`think_temp=1.0, temp=0.7, top_p=0.95, top_k=20`) | — | **79.38 tok/s** (`</think>` phase-split) / **83.34 tok/s** (fib) | verified |

- **64K Long-Context + Live `zako serve` Smoke (`--vram-target-mib 11000`)**:
  - **64K Prefill + Prefix Cache (`max-seq 65536`, `+DFlash2`)**: Cold `64,475`-token prefill `38.461 s` (`1,676.4 tok/s`, decode `63.83 tok/s`, `2.953x` accept); prefix-cached `64,468`-token follow-up (`cache_hit=1, start=64384`) `0.214 s` (**`300,954.2 tok/s`** effective, `180x` speedup, decode `74.31 tok/s`, `3.654x` accept); Peak VRAM `11,066.4 MiB` (`<= 11,412 MiB`), Peak RSS `7,787.3 MiB` (`<= 10,000 MiB`).
  - **Live `zako serve` (`127.0.0.1:18081`)**: Verified `/health` ready (`lamq14`), SSE streaming with `reasoning_content` + `content` + `[DONE]` (`141.6 tok/s`, `5.33x` accept, `399`), tool-call JSON (`get_weather({"city": "Phnom Penh"})`, `finish=tool_calls`), and mid-stream client disconnect `CANCEL` with preserved KV prefix cache (`cache_hit=1, start=256`, `0.131 s`, Peak VRAM `11,064.4 MiB`, Peak RSS `6,182.2 MiB`).
- **Hardware Caps Verified**: `0` register spills (`STACK:0 LOCAL:0`) on all new/modified kernels, `4/4 test-gpu` PASS (`0-DIFF` greedy parity & rollback integrity), Peak VRAM `<= 11,082.4 MiB` (`<= 11,412 MiB` cap), Peak RSS `<= 7,787.3 MiB` (`<= 10,000 MiB` cap).

### Wave 18 (`sm_120a`): Eliminating the `+DFlash2` Prefill Tax (Streaming TC Tap Accumulation, Batched TC KV Commit & `0-MiB` `d_logits` Aliasing)

Wave 18 eliminates the `+DFlash2` prefill bottleneck on top of `930b98a` (`df21a1f` for `lamq14`) with **0.0 MiB extra VRAM** (`dflash=172.9 MiB`, `MoE=58.3% VRAM` unchanged), **zero decode regression**, `STACK:0 LOCAL:0` on all new/modified kernels, `0-DIFF` greedy parity, and `4/4 test-gpu` PASS:

- **Exact Root Causes of the `+DFlash2` Prefill Tax**:
  1. **`MAX_CHUNK = 128` Clamp on the Last `2,048` Tokens (`zako_lamq.cu:prefill`)**: Because `dflash.d_taps` (`[128, 10240]`, `2.5 MiB`) only held 128 tokens, `prefill()` clamped `step_cap = MAX_CHUNK (128)` for every token in `[total - 2048, total)` — forcing `8×` (`1K`) or `16×` (`4K/16K/64K`) extra MoE UVA PCIe & dense weight passes (`~0.73 s` on 1K, `~1.38–1.46 s` on ≥4K).
  2. **Scalar-FMA `T = 16` Loop in `dflash.commit_ctx()` (`lamq_dflash2_sm120.cuh`)**: Stepped `off += 16` (128 iterations for 2,048 tokens), re-dequantizing `d_fc` (`[2048, 10240]` Q4_0) and all 5 `layers[l].qkv` K/V blocks (`[512, 2048]` Q4_0) 128× via scalar-FMA instead of Blackwell BF16 Tensor Cores.
  3. **Conservative `pf_chunk` Sizing Under `spec_enabled` (`zako_lamq.cu`)**: `pf_chunk` dropped to `128` (`max_seq <= 4096`) and `512` (`4096 < max_seq <= 8192`) when `spec_enabled` was set.
- **Landed (`lamq_dflash2_sm120.cuh`, `zako_lamq.cu`)**:
  1. **Streaming BF16 Tensor-Core Tap Accumulation (`accumulate_tap_tc`)**: Added `df_dequant_q4_0_slice_bf16_sm120_kernel` (`REG:18 STACK:0 LOCAL:0`) to dequantize each `[2048, 2048]` Q4_0 slice of `d_fc` into reusable `d_w_dequant` (`32 MiB`) and accumulate via `cublasGemmEx` (`beta = tap_idx ? 1.0f : 0.0f`) at target layers `20, 24, 28, 32, 36` directly into `d_df_ctx_f32` — eliminating `MAX_CHUNK = 128` clamping during prefill (while preserving `d_taps` / `commit_ctx` for `T <= 16` CUDA graphs and `--dump-dflash-train`).
  2. **Batched BF16 Tensor-Core KV Prefill Commit (`commit_ctx_from_f32_tc`)**: Added `df_plain_rmsnorm_f32_to_bf16_sm120_kernel` (`REG:33 STACK:0 LOCAL:0`), followed by 5-layer `d_w_dequant` dequant + `cublasGemmEx` K/V projection (`2 MiB W + 2 MiB KV` inside `d_w_dequant`) + `df_store_ctx_kv_sm120_kernel` (`REG:26 STACK:0 LOCAL:0`).
  3. **`0-MiB` `d_logits` Aliasing & Tunable `pf_chunk`**: Committed `commit_ctx_from_f32_tc()` inside `run_body()` immediately after layer 39 (before `lm_head`), allowing `d_df_ctx_f32` (`<= 8.0 MiB` at `pf_chunk=1024`) to alias `d_logits` (`15.16 MiB`) with **0.0 MiB** extra VRAM — preserving exact `58.3%` MoE VRAM residency (`11,932` sides) and zero decode regression. Raised default `pf_chunk` to `1024` for `1024 <= max_seq < 262144` and added `ZAKO_PF_CHUNK` (`128..4096`, step 128; e.g. `ZAKO_PF_CHUNK=4096` pushes `16K +DFlash2` to **`3,303.58 tok/s`** for prefill-heavy workloads).

| Benchmark (`OMP_NUM_THREADS=12`, `--vram-target-mib 11000`, `--serve-stdin` unless noted) | `930b98a` (`df21a1f`) | Wave 18 (default `pf=1024`) | Delta |
|---|---:|---:|---:|
| Prefill 1K (`+DFlash2`, `max-seq 20480`, diverse) | 740.43 tok/s (1.383s) | **1,503.20 tok/s (0.682s)** | **+103.0%** |
| Prefill 4K (`+DFlash2`, `max-seq 20480`, diverse) | 1,380.74 tok/s (2.968s) | **2,316.47 tok/s (1.770s)** | **+67.8%** |
| Prefill 16K (`+DFlash2`, `max-seq 20480`, diverse) | 2,163.51 tok/s (7.576s) | **2,536.51 tok/s (6.463s)** (`3,303.58` w/ `ZAKO_PF_CHUNK=4096`) | **+17.2%** (`-1.3%` vs same-`pf` no-DF) |
| Prefill 16K (no DFlash2, CLI `T=4096`, diverse) | 3,009.87 tok/s (5.443s) | **3,056.82 tok/s (5.360s)** | **+1.6%** |
| Prefill 64K Cold (`+DFlash2`, `64,475` tok, `max-seq 65536`) | 1,676.4 tok/s (38.461s) | **1,884.3 tok/s (34.217s)** (decode `98.35`, `3.875x`) | **+12.4%** (`-4.24s`) |
| Prefill 64K Cached (`+DFlash2`, `64,468` tok, `start=64384`) | 300,954.2 tok/s (0.214s) | **409,453.9 tok/s (0.157s)** (decode `107.09`, `3.875x`) | **+36.1%** (`-26.6%` lat) |
| Decode `NOSPEC` (`T=0`, 256 tok, warmed) | 83.55 tok/s | **83.57 tok/s** (`0-DIFF` 256/256) | **+0.02%** |
| Decode `HYBRID` (`T=0`, 256 tok, warmed) | 336.54 tok/s (`12.143x`) | **337.06 tok/s (`12.143x`)** (`0-DIFF` 256/256) | **+0.15%** |
| Decode `HYBRID` (`T=1.0, top_p=0.95, top_k=20, min_p=0.0`) | 233.37 tok/s (`6.538x`) | **234.53 tok/s (`6.538x`)** | **+0.50%** |

- **Hardware Caps Verified**: `STACK:0 LOCAL:0` on all new/modified kernels (`df_dequant_q4_0_slice_bf16_sm120_kernel` 18 regs, `df_plain_rmsnorm_f32_to_bf16_sm120_kernel` 33 regs, `df_store_ctx_kv_sm120_kernel` 26 regs), `4/4 test-gpu` PASS (`0-DIFF`), Peak VRAM `11,082.4 MiB` (decode) / `11,066.4 MiB` (64K) (`<= 11,412 MiB` cap, `0.0 MiB` delta), Peak RSS `7,896.1 MiB` (64K) / `6,848.3 MiB` (16K) (`<= 10,000 MiB` cap).

---

## `v0.1.2` on RTX 5070 Ti (`sm_120a`): Gemma 4 UVA Cold-Expert Spill & Qwen4 GPU Top-64 + APX

- **Gemma 4 via UVA Cold-Expert Spill (`gemma4_uva_spill.cuh`):** Fits `14.68 GiB` NVFP4 weights inside RTX 5070 Ti's `11,412 MiB` VRAM cap (`11,408.96 MiB` planned: 59–66% hot experts in GDDR7 VRAM, 34–41% cold experts in mapped UVA pinned host RAM), **0-DIFF bit-exact** on production NVFP4 MoE kernels.
- **Qwen4 (`zako-lamq14`) GPU Top-64 + `select_apx_precision()`:** Ported Phase 1 GPU Top-64 (`+0.00 MiB` VRAM, **64/64 0-DIFF**, **+17.7%** sampled decode `70.88 -> 83.45 tok/s` on RTX 5070 Ti `sm_120a`) and Phase 3/4 static APX precision dispatch with `ZAKO_APX_FORCE`.
