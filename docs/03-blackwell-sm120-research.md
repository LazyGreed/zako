# Fitting 35 Billion Parameters Inside 11.1 GiB VRAM (`sm_120a`)

*Empirical systems notes on running Qwen4-35B-A3B (`LookAtMyQuant-14.7GB` at 262K and `Cyber Q4_K_M` at 131K) on an RTX 5070 Ti 16 GB Blackwell GPU under strict workstation caps (`<= 70%` NVML VRAM, `<= 15 GiB` host RAM, `<= 12` CPU threads).*

## Abstract

On an NVIDIA RTX 5070 Ti (`sm_120a`, 70 SMs, `16,303 MiB` GDDR7, `~896 GB/s` peak) paired with an Intel Core i7-14700F (`8P + 12E`, `79.76 GB/s` measured DDR5 roofline) under WSL2, desktop stability caps global VRAM at `11,412 MiB` (`70%`) and host RSS at `15,360 MiB`. Neither `Cyber Q4_K_M` (`30.62 GiB`) nor `LookAtMyQuant-14.7GB` (`14.7 GiB` + KV + scratch) fits wholly in VRAM.

By replacing `llama.cpp` and PyTorch with a standalone C++/CUDA engine (`zako-lamq14` + `zako-core`), pipelining trellis dequantization into `K_TILE = 256` TF32 Tensor Core MoE kernels, and coupling DFlash2 with `T = 128` graphed `HYBRID` verification (`66e9588`), we reached **575.4 tok/s** wall (`def 512`, `512/512 0-DIFF`) and **97.73 tok/s** pure autoregressive (`NOSPEC`) at **`10,042 MiB` NVML VRAM (`61.6%`)** and **`5.90 GiB` RSS**.

---

## 1. Blackwell Optimization Waves (`zako-lamq14`)

| Wave | Commit | Mechanism | Autoregressive (`NOSPEC`) | Speculative (`HYBRID`) | NVML VRAM | Host RSS |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| Base | `1f856eb` | Standalone `sm_120a` safetensors-mmap engine, dual-stream GDN/FA, 256K NIAH `ALL_PASS` | `87.77 tok/s` (`91.02` peak) | — | `10.70 GiB` (`67.2%`) | `4.34 GiB` |
| 5 | `1f9c49f` | Software-pipelined RTR/MoE, fused HC/GDN/SH/LM scatter | `94.1–96.7 tok/s` | — | `<= 70%` | `<= 6 GiB` |
| 6A–6D | `e6fb669` | Low-overhead Blackwell dense/MoE scheduling & kernel fusion | **99.09 tok/s** pure (`94.99` wall) | — | `69.88%` | `<= 6 GiB` |
| 7 | `66e9588` | DFlash2 + `HYBRID` `T = 128` graphed verify, `K_TILE = 256` TF32 TC MoE, VRAM Q8 KV, tiled BF16 TC LM-head, 8192-entry PLE cache | `97.73 tok/s` pure (`93.50` wall) | **567.2–575.4 tok/s** (`def 512`) · **438.9–451.0** (`def 256`) | **10,042 MiB** (`61.6%`) | **5.90 GiB** |

All Wave 5–7 results verified at `256/256` to `512/512` `0-DIFF` greedy parity.

---

## 2. Key Mechanisms (`sm_120a`)

1. **`K_TILE = 256` TF32 Tensor Core MoE (`lamq_moe_ptr_sm120.cuh`):** Tiling `K = 256` per shared-memory stage saturates Blackwell Tensor Cores during `T = 64 / 128` verification while reading cold experts directly from pinned UVA memory.
2. **Tiled BF16 Tensor Core LM-Head (`lamq_fast_dense_sm120.cuh`):** Evaluates the `248,320`-row vocabulary projection across `T = 128` verification tokens without spilling to scalar GEMV.
3. **VRAM Q8 KV Cache + 8192-Entry PLE Cache:** Keeps active KV traffic on `896 GB/s` GDDR7 while bounding host RSS at `5.90 GiB` (well under the `15 GiB` workstation cap).
4. **Zero-Sync DFlash2 + `HYBRID` `T = 128` Mega-Graph (`lamq_dflash2_sm120.cuh`):** Collapses WDDM launch latency across 40 layers into CUDA Graph launches, scaling speculative throughput past `575 tok/s`.

---

## 3. Falsified Hypotheses (Reverted with Measurements)

Three plausible optimizations regressed performance on `sm_120a` and were reverted:

- **Hoisting `q8_1` registers in 8-warp SMEM MoE:** `-2.7 tok/s` (register pressure reduced occupancy).
- **L2 persistence arena + streaming bypass:** `-0.8 tok/s` (evicted hot dense weights from L2).
- **Persistent-CTA MoE:** `-10 tok/s` (tail latency across imbalanced expert buckets).
