# Fitting 35 Billion Parameters Inside 11.1 GiB VRAM (`sm_120a`)

*Empirical systems notes on running Qwen4-35B-A3B (`LookAtMyQuant-14.7GB` at 131K–262K and `Cyber Q4_K_M` at 131K) on an RTX 5070 Ti 16 GB Blackwell GPU under strict workstation caps (`<= 70%` NVML VRAM, `< 10 GiB` host RAM, `<= 12` CPU threads).*

## Abstract

On an NVIDIA RTX 5070 Ti (`sm_120a`, 70 SMs, `16,303 MiB` GDDR7, `~896 GB/s` peak) paired with an Intel Core i7-14700F (`8P + 12E`, `79.76 GB/s` measured DDR5 roofline) under WSL2, desktop stability caps global VRAM at `11,412 MiB` (`70%`) and host RSS at `< 10 GiB` (`10,240 MiB`). Neither `Cyber Q4_K_M` (`30.62 GiB`) nor `LookAtMyQuant-14.7GB` (`14.7 GiB` + KV + scratch) fits wholly in VRAM.

By replacing `llama.cpp` and PyTorch with a standalone C++/CUDA engine (`zako-lamq14` + `zako-core`), pipelining trellis dequantization into `K_TILE = 256` TF32 Tensor Core MoE kernels, and stacking native `sm_120a` 131K kernels across Waves 8–9 (`669f908`, `eef2b8d`) — direct 1-pass GQA-8 attention, register-resident 4-split GDN prefill, batch-4 dual-stream double-buffered `d_w_dequant` MoE, and dynamic `pf_chunk = 2048` — we reached **1,923.6 tok/s** 130K prefill (**7.50x** over the `256.4 tok/s` baseline), **711.98 tok/s** 131K `HYBRID` (`DEF4096`, **2.12x** over `336.36 tok/s`), and **549.22 tok/s** sustained across 16,384 generated tokens (`DEF16384`) — all under **`10,042 MiB` NVML VRAM (`61.6%`)** and **`7.36–7.59 GiB` RSS**.

---

## 1. Blackwell Optimization Waves (`zako-lamq14`)

| Wave | Commit | Mechanism | Autoregressive (`NOSPEC`) | Speculative (`HYBRID`) | Prefill | NVML VRAM | Host RSS |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Base | `1f856eb` | Standalone `sm_120a` safetensors-mmap engine, dual-stream GDN/FA, 256K NIAH `ALL_PASS` | `87.77 tok/s` (`91.02` peak) | — | — | `10.70 GiB` (`67.2%`) | `4.34 GiB` |
| 5 | `1f9c49f` | Software-pipelined RTR/MoE, fused HC/GDN/SH/LM scatter | `94.1–96.7 tok/s` | — | — | `<= 70%` | `<= 6 GiB` |
| 6A–6D | `e6fb669` | Low-overhead Blackwell dense/MoE scheduling & kernel fusion | **99.09 tok/s** pure (`94.99` wall) | — | — | `69.88%` | `<= 6 GiB` |
| 7 | `66e9588` | DFlash2 + `HYBRID` `T = 128` graphed verify, `K_TILE = 256` TF32 TC MoE, VRAM Q8 KV, tiled BF16 TC LM-head, 8192-entry PLE cache | `97.73 tok/s` pure (`93.50` wall) | `575.4 tok/s` (`def 512`, 2K ctx) | `256.4 tok/s` (130K) | `10,042 MiB` (`61.6%`) | `5.90 GiB` |
| 8 | `669f908` | Native 131K VRAM Q8 KV (`1,360 MiB`), BF16 TC QSA group scorer + 4-pass 8-bit SMEM Radix Select top-512, 64 KB SMEM GDN prefill, double-buffered pinned H2D, dynamic `pf_chunk = 1024`, skip DFlash2 `commit_ctx` outside `DF_SLIDING_WIN = 2048` | `56.73 tok/s` pure at `pos = 130K` | `576.10 tok/s` (`DEF4096` 131K) · `517.06` (`DEF16384` 131K) · `495.95` (`DEF512` 131K) | `1,142.1 tok/s` (130K, `113.8s`) | `10,044 MiB` (`61.6%`) | `7.07–7.59 GiB` |
| **9** | **`eef2b8d`** | **1-pass direct GQA-8 QSA attention (`nt >= 32`, zero split-K scratch/reduce, fused `sigmoid(gate)` epilogue), register-resident 4-split GDN prefill (`s_reg[32]`), batch-4 dual-stream double-buffered `d_w_dequant` MoE, dynamic `pf_chunk = 2048` (`!spec`) / `1024` (`spec`), `PLE_CACHE_SZ = 65536`** | `56.73 tok/s` pure at `pos = 130K` | **711.98 tok/s** (`DEF4096` 131K) · **549.22** (`DEF16384` 131K) · **504.34** (`DEF512` 131K) · **581.37** (`DEF512` 2K) | **1,923.6 tok/s** (130K, `67.58s`) · **1,807.4** (4K) | **10,042 MiB** (`61.6%`) | **7.36 GiB** |

All Wave 5–9 results verified at `512/512` `0-DIFF` greedy parity (`DEF512` at both 2K and 131K, plus `32/32` `0-DIFF` at 4K) and `make -C engines/zako test` PASS.

---

## 2. Key Mechanisms (`sm_120a`)

1. **Batch-4 Dual-Stream Double-Buffered `d_w_dequant` MoE (`lamq_moe_ptr_sm120.cuh`, `zako_lamq.cu`):** Overlaps PCIe UVA dequantization on `stream2` with BF16 Tensor Core `cublasGemmEx` on `stream` using explicit `ev1` entry barriers, cutting MoE prefill from `781 ms` to **`527 ms` (`1.48x`)**. For `T = 64 / 128` verification, `K_TILE = 256` TF32 Tensor Core MoE saturates Blackwell Tensor Cores directly from pinned UVA memory.
2. **Register-Resident 4-Split GDN Prefill (`qwen4_gdn_recurrence_reg_prefill_sm120_kernel`):** Launches 128 blocks holding `s_reg[32]` strictly in registers with zero shared-memory matrix traffic, slashing GDN prefill from `432 ms` to **`157.8 ms` (`2.74x`)**.
3. **1-Pass Direct GQA-8 QSA Attention + BF16 TC Scorer + 4-Pass 8-Bit SMEM Radix Select (`qwen4_ops_sm120.cuh`):** Combines `qwen4_qsa_score_groups_tc_sm120_kernel`, 4-pass 8-bit SMEM radix top-512 (with block early-exit for `T = 1`), and `qwen4_qsa_attend_gqa8_direct_kernel` (`nt >= 32`) with zero split-K scratch/reduce and fused `sigmoid(gate)` epilogue — cutting `T = 128` verify from `179 ms` to **`135.7 ms`**.
4. **Dynamic `pf_chunk = 2048` / `1024` + `PLE_CACHE_SZ = 65536` (`zako_lamq.cu`):** Uses `pf_chunk = 2048` (`!spec && max_seq > 8192`) and `1024` (`spec && max_seq > 8192`) with 128-token QSA score tiling and zero-extra-VRAM MoE scratch aliasing alongside native 131K VRAM Q8 KV (`1,360 MiB`) and an 8x larger PLE cache, driving 130,000-token prefill to **`1,923.6 tok/s`** (`67.58s`).
5. **Zero-Sync DFlash2 + `HYBRID` `T = 128` Mega-Graph + Sliding-Window Commit Skip (`lamq_dflash2_sm120.cuh`):** Collapses WDDM launch latency across 40 layers into CUDA Graph launches and skips DFlash2 `commit_ctx` outside `DF_SLIDING_WIN = 2048`, sustaining **`711.98 tok/s`** on `DEF4096` and **`549.22 tok/s`** over 16,384 generated tokens at 131K.

---

## 3. Falsified Hypotheses (Reverted with Measurements)

Three plausible optimizations regressed performance on `sm_120a` and were reverted:

- **Hoisting `q8_1` registers in 8-warp SMEM MoE:** `-2.7 tok/s` (register pressure reduced occupancy).
- **L2 persistence arena + streaming bypass:** `-0.8 tok/s` (evicted hot dense weights from L2).
- **Persistent-CTA MoE:** `-10 tok/s` (tail latency across imbalanced expert buckets).
