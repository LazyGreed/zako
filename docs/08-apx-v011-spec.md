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
