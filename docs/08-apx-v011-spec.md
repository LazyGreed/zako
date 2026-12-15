# Zako v0.1.1 Spec & Roadmap: Adaptive Precision Execution (APX)

## Thesis

Zako should favor low-bit integers and native low-precision floats for storage and selected compute, without becoming an integer-only inference engine. Mixed precision is the superior architecture: use 4-bit/5-bit storage (`INT4` / `INT5` / `NVFP4`) to minimize memory bandwidth, hardware-native Tensor Cores (`INT8` on Ampere `sm_86`, `NVFP4`/`FP8` on Blackwell `sm_120a`/`sm_121a`) on compute-bound operators, and `FP32`/`BF16` on numerically sensitive paths. Integer-only nonlinearities (e.g., I-BERT polynomial/bit-shift Softmax and RMSNorm) are explicitly out of scope: they add no speed on modern GPUs and degrade numerical stability.

## 1. Effective Precision & Hardware Reality

| Format | Raw Bytes/val | Effective bpw (w/ metadata) | Primary Advantage |
| --- | ---: | ---: | --- |
| `FP32` | `4.0` | `32.0` | Numerical stability (RMSNorm, Softmax, MoE routing, sampling) |
| `BF16` | `2.0` | `16.0` | Wide dynamic range (DeltaNet recurrent state, residual stream) |
| `FP8` (E4M3) | `1.0` | `~8.0` | 2× BF16 Tensor Core throughput on Blackwell; Gemma 4 KV dynamic range |
| `INT8` | `1.0` | `~8.0–8.5` | Only low-bit Tensor Core on Ampere (`sm_86`); Qwen4 KV cache |
| `INT4` (`Q4_K_M`) | `0.5` | `~4.85` | Memory & bandwidth floor on `sm_86` and unified memory |
| `NVFP4` | `0.5` | `~4.5` (FP8/16 scale) | **2× INT8/FP8 Tensor Core peak TOPS** on Blackwell (`sm_120a` / `sm_121a`) |

## 2. Operator Precision Contract

| Component | Precision Strategy |
| --- | --- |
| Weight storage | `Q4_K_M` / `Q5_K_M` / `LAMQ` / `NVFP4` |
| `B=1` decode GEMV | Memory-bandwidth bound; dequant-on-fly to `FP32`/`BF16` (no `W4A8` activation quant overhead at `B=1`) |
| Prefill GEMM & `B>1` verify | `INT8-TC` (`mma_m16n8k32_s8`, `INT32` acc) on `sm_86`; `NVFP4` / `FP8` TC vs `INT8-TC` on `sm_120a`/`sm_121a` |
| LM-Head | Fused 1-pass Top-K (`INT8-TC` on `zako-core`, tiled `BF16-TC` on `zako-lamq14`, fused `Q4` Top-K target on `zako-gemma4`) |
| KV cache | `INT8` / `INT4` (Qwen4), `FP8` (Gemma 4) |
| RMSNorm, Softmax, MoE router, sampling | Locked `FP32` reductions |
| Recurrent DeltaNet state | Locked `BF16` / `FP32` |

## 3. Verified Baseline Evidence Inside Zako

- **Ampere `sm_86` (`e89c059`):** 1-pass coalesced INT8-TC fused Top-32 LM-head (`k_lmhead_packed_topk32_stage1` + `stage2`) inside `T>0` verify CUDA graphs achieved **`46.0 tok/s`** `T>0` sampled `hybrid` decode (vs `40.0 tok/s` `T=0` `hybrid` and `40.5 tok/s` `dflash`; gains driven primarily by kernel fusion and eliminating duplicate LM-head passes, the `8 MB` FP32 D2H transfer, and CPU heap scans).
- **Parity-Exact `B>1` Kernels (`930b98a`):** Quantizing Layer 1 PLE and output hyper-connection projections to exact `is_s8tc` INT8-TC eliminated `B=1` vs `B>1` parity splits (`128/128 0-DIFF` on `sm_86` and `sm_121a`, `+10–18%` faster).
- **Literature Scope:** SmoothQuant (ICML 2023, up to `1.56×`) targets dense `W8A8` prefill/batched decode and does not directly transfer to `B=1` `W4` MoE GEMV.

## 4. APX Formulation

$$p^* = \arg\min_p T_{\text{execution}}(p)$$

Subject to four hard constraints:
1. **Memory caps:** `sm_86 <= 5.69 GiB`, `sm_120a <= 11,412 MiB`, `sm_121a <= 30,720 MiB`.
2. **Quality & Long-Context:** NIAH PASS (`24K` `sm_86`, `256K` `sm_120a`/`sm_121a`), `0` invalid IDs across 32K continuous decode.
3. **`B=1` ↔ `B>1` Speculative Parity:** `128/128 0-DIFF` at `T=0` and zero acceptance-rate regression (`acc`) at `T>0`.
4. **Energy:** Track `J/token` via NVML power integration across all three hosts.

## 5. Phased Roadmap (`v0.1.1` → `v0.2.0`)

1. **Phase 0 — Unified APX Microbench & Baseline Lock (Week 1)**
   - Add `scripts/bench_apx.py` measuring prefill TPS, decode TPS, TTFT, `J/token`, speculative `acc`, and `B=1`/`B>1` `0-DIFF` across Nightcord (`sm_86`), FTC (`sm_120a`), and DGX Spark (`sm_121a`).
   - Record locked `v0.1.0` JSON baselines on all three machines.
2. **Phase 1 — Fused GPU Top-K (`K=64`) for `zako-gemma4` (Week 2)**
   - Port 1-pass fused GPU Top-K into `zako_gemma4.cu` to eliminate the `B × 262K` FP32 D2H transfer and CPU heap scan on `T>0` sampled decode/verify.
   - **Exit gate:** `>= +15%` `T>0` speculative decode TPS on DGX GB10, `0-DIFF` parity against CPU `build_filtered_dist`.
3. **Phase 2 — Prefill & `B>1` Verify Precision Shootout (Weeks 3–4)**
   - `sm_86`: benchmark `W4A8` INT8-TC vs `W4A16` on dense + MoE prefill and `B>1` verify.
   - `sm_120a` & `sm_121a`: benchmark native `NVFP4` TC vs `FP8` TC vs `INT8-TC` on Qwen4 and Gemma 4 prefill (`2K`/`16K`/`64K`) and `B=5..9` verify.
   - **Exit gate:** adopt winner per architecture only if `T_execution` improves `>= 5%` with zero parity or NIAH regression.
4. **Phase 3 — KV Cache Precision & Long-Context Tiering (Week 5)**
   - Benchmark `INT4` vs `INT8` (Qwen4) and `FP8` vs `INT4` (Gemma 4) at `64K` and `256K` NIAH + decode TPS on GB10 and `sm_86`.
   - **Exit gate:** `256K` NIAH 100% PASS with automatic context-threshold KV tier selection.
5. **Phase 4 — Static APX Dispatch Table & `v0.1.1` Release (Week 6)**
   - Encode winning `(arch, operator, phase, batch_size) -> kernel` mapping in `engine_contracts.hpp` (zero runtime autotune jitter, deterministic override via `ZAKO_APX_FORCE=`).
   - Run full 3-host release gate (soak, cancel, NIAH, `0-DIFF`, `J/token`) and tag `v0.1.1`.

## 6. Empirical APX Phase 1 & Phase 2 Measurements

### Phase 1 — GPU Top-64 Sampling Reduction (`zako-gemma4`, DGX GB10 `sm_121a`, `dc4078e`)

`temp=0.8, top_p=0.95, top_k=64, min_p=0.05, seed=42` (`scripts/bench_apx.py`):

| Mode | Path | Parity | Decode TPS | Acc | Avg W | J/tok |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `auto` (spec) | CPU Top-K D2H | `189/189` | `70.44` | `0.579` | `27.51` | `0.3906` |
| `auto` (spec) | GPU Top-64 APX | **`0-DIFF`** | `69.99` (`-0.64%`) | `0.579` | `21.15` | **`0.3022`** (`-22.6%`) |
| `nospec` | CPU Top-K D2H | `240/240` | `67.33` | `1.000` | `20.24` | `0.3007` |
| `nospec` | GPU Top-64 APX | **`0-DIFF`** | **`67.65`** (`+0.48%`) | `1.000` | `21.65` | `0.3201` |

### Phase 2 — 3-Host Multi-Precision GEMM Shootout (`zako-apx-bench`, `870b6d0`)

`cublasLt` TN GEMM (`BF16` vs `INT8-TC` vs `FP8-E4M3` vs `NVFP4-E2M1 VEC16_UE4M3`):

| Host / Arch | Shape (`N × K`) | `B` | `BF16` (us) | `INT8` (us) | `FP8` (us) | `NVFP4` (us) | Winner | vs `BF16` | Peak TFLOPS/TOPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **Nightcord** (`sm_86`, RTX 3050) | `qwen4_dense` (`6144×2048`) | `8` | `167.20` | `224.04` | — | — | `bf16` | `1.00×` | `1.20` |
| **Nightcord** (`sm_86`, RTX 3050) | `qwen4_dense` (`6144×2048`) | `1024` | `1846.31` | **`639.50`** | — | — | **`int8`** | **`2.89×`** | `40.30` |
| **Nightcord** (`sm_86`, RTX 3050) | `gemma4_mlp` (`15360×3840`) | `2048` | `13104.25` | **`5289.04`** | — | — | **`int8`** | **`2.48×`** | `45.68` |
| **FTC** (`sm_120a`, RTX 5070 Ti) | `qwen4_dense` (`6144×2048`) | `64` | `51.37` | **`11.12`** | `16.61` | `14.48` | **`int8`** | **`4.62×`** | `144.80` |
| **FTC** (`sm_120a`, RTX 5070 Ti) | `qwen4_dense` (`6144×2048`) | `2048` | `584.79` | `183.87` | `267.19` | **`82.91`** | **`nvfp4`** | **`7.05×`** | `621.67` |
| **FTC** (`sm_120a`, RTX 5070 Ti) | `gemma4_mlp` (`15360×3840`) | `64` | `362.70` | `79.40` | `79.46` | **`39.15`** | **`nvfp4`** | **`9.26×`** | `192.83` |
| **FTC** (`sm_120a`, RTX 5070 Ti) | `gemma4_mlp` (`15360×3840`) | `2048` | `2531.16` | `725.29` | `1269.65` | **`355.16`** | **`nvfp4`** | **`7.13×`** | `680.24` |
| **FTC** (`sm_120a`, RTX 5070 Ti) | `gemma4_lmhead` (`262144×3840`) | `8` | `2408.21` | `1221.79` | `1214.58` | **`695.88`** | **`nvfp4`** | **`3.46×`** | `23.14` |
| **DGX** (`sm_121a`, GB10) | `qwen4_dense` (`6144×2048`) | `64` | `60.42` | **`14.44`** | `28.89` | `20.68` | **`int8`** | **`4.18×`** | `111.53` |
| **DGX** (`sm_121a`, GB10) | `qwen4_dense` (`6144×2048`) | `1024` | `264.64` | `227.56` | `130.31` | **`84.77`** | **`nvfp4`** | **`3.12×`** | `304.01` |
| **DGX** (`sm_121a`, GB10) | `gemma4_mlp` (`15360×3840`) | `8` | `536.90` | `552.61` | `264.05` | **`143.04`** | **`nvfp4`** | **`3.75×`** | `6.60` |
| **DGX** (`sm_121a`, GB10) | `gemma4_mlp` (`15360×3840`) | `2048` | `2445.54` | `1753.07` | `1181.84` | **`865.29`** | **`nvfp4`** | **`2.83×`** | `279.20` |
| **DGX** (`sm_121a`, GB10) | `gemma4_lmhead` (`262144×3840`) | `8` | `8735.34` | `9376.71` | `4534.15` | **`2470.82`** | **`nvfp4`** | **`3.54×`** | `6.52` |

**Key Phase 2 Takeaway:** Every GPU has a distinct optimal precision frontier — `INT8-TC` (`2.5–2.9×`) on Ampere `sm_86` prefill, `INT8-TC` (`B<=64` Qwen4) + **`NVFP4-TC` (`680 TFLOPS`, `7.1–9.3×` vs BF16)** on GeForce Blackwell `sm_120a` (where `INT8` beats `FP8`), and **`NVFP4-TC` (`304 TFLOPS`, `2.8–4.6×` vs BF16)** on DGX GB10 `sm_121a` (where `FP8` beats `INT8`). Replacing `zako-gemma4`'s `dequant_nvfp4_to_bf16 + BF16 cublasGemmEx` prefill path with native `NVFP4` `cublasLt` on Blackwell is the single highest-ROI kernel upgrade for Phase 2B.

### Phase 2C — End-to-End Blackwell Native FP8 QKV/O + Padded MoE NVFP4 Prefill (`zako-gemma4`, DGX GB10 `sm_121a`, `1ce70b4`)

`ZAKO_GEMMA4_APX_NVFP4=1` + `ZAKO_GEMMA4_APX_FP8=1` vs BF16 dequant baseline (`nospec`, `T=0`):

| Prompt Length | BF16 Dequant Prefill | APX Phase 2C (`FP8` + `NVFP4`) | Prefill Gain | Decode TPS |
| ---: | ---: | ---: | ---: | ---: |
| `2,042` tok | `2,382.55 tok/s` | **`2,626.28 tok/s`** | **`+10.2%`** (PASS `>= 5%` gate) | `65.90 tok/s` |
| `8,192` tok | `2,905.84 tok/s` | **`2,972.33 tok/s`** | **`+2.3%`** (FlashAttention-bound) | `65.58 tok/s` |

### Phase 3 & Phase 4 — KV Tiering, Long-Context Bugfix & Static APX Dispatch (`ee2d6d4`, `69999b7`)

- **Critical Long-Context Bug Fixed (`69999b7`):** `zako-gemma4` previously allocated sliding-window layers with `kv.cache_cap = sliding_window (1024)` while prefilling chunks up to `chunk_cap = 4096`, causing intra-chunk ring-buffer wraparound to overwrite earlier tokens before FlashAttention read them. Raising `kv.cache_cap = min(max_seq, sliding_window + chunk_cap)` eliminated the corruption cleanly.
- **Khmer+English RAG NIAH Validation (DGX GB10 `sm_121a`, APX `FP8` + `NVFP4` prefill + `--kv fp8`):**
  - `16,384` tokens (`needle_pos=10038`, depth `61.3%`): **`PASS=True | exact_match=True`** (`ZAKO-KHMER-256K-9472-ANGKOR`), `prefill=2,319.64 tok/s`, `TTFT=7.07s`.
  - `FP8` KV vs `BF16` KV decode throughput at 16K: `+11.9%` faster (`63.70` vs `56.91 tok/s`) with identical greedy output.
- **Static APX Dispatch Table (`ee2d6d4`, `engines/zako/csrc/core/engine_contracts.hpp`):** Encoded `select_apx_precision(tier, op, phase, batch_size, context_len, force_env)` across `RTX3050_6GB`, `RTX5070TI_16GB`, and `GB10_30GB` with locked `FP32` reductions, `INT4`/`INT8`/`FP8` KV tiering, and deterministic `ZAKO_APX_FORCE=` override, verified by `make -C engines/zako test` across all three hosts.
- **v0.1.2 Qwen4 (`zako-lamq14`) Port:** Ported Phase 1 GPU Top-64 (`+0.00 MiB` VRAM, **64/64 0-DIFF**, **+17.7%** sampled decode `70.88 -> 83.45 tok/s` on RTX 5070 Ti `sm_120a`) and Phase 3/4 `select_apx_precision()` static dispatch with `ZAKO_APX_FORCE` into `zako-lamq14`. Fused GPU-side JSON/grammar bitmasking (`gpu_grammar_mask.cuh`) also runs directly inside Phase 1's GPU Top-64 kernel with zero full-vocab D2H transfer.
