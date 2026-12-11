# Fitting 35 Billion Parameters Inside 11.1 GiB VRAM (`sm_120a`)

*Empirical systems notes on running Qwen4-35B-A3B (`LookAtMyQuant-14.7GB` at 131K–262K and `Cyber Q4_K_M` at 131K) on an RTX 5070 Ti 16 GB Blackwell GPU under strict workstation caps (`<= 70%` NVML VRAM, `< 10 GiB` host RAM, `<= 12` CPU threads).*

## Abstract

On an NVIDIA RTX 5070 Ti (`sm_120a`, 70 SMs, `16,303 MiB` GDDR7, `~896 GB/s` peak, PCIe Gen 4 x16) paired with an Intel Core i7-14700F (`8P + 12E`, capped to `<= 12` threads) under WSL2, desktop stability caps global NVML VRAM at `11,412 MiB` (`70%`) and host RSS at `< 10 GiB` (`10,240 MiB`). Neither `Cyber Q4_K_M` (`30.62 GiB`) nor `LookAtMyQuant-14.7GB` (`14.7 GiB` + KV + scratch) fits wholly in VRAM.

Across Waves 5–12 and P0/P1/P2 (`1f9c49f` through `37f31b0`), `zako-lamq14` reached:
- **Synthetic / long-context ceilings:** **2,511.65 tok/s** 130K prefill (`51.76s`), **2,398.11 tok/s** 256K prefill (`106.75s`), **998.84 tok/s** sustained 131K+32K `HYBRID` (`DEF32768`), and **891.21 tok/s** sustained 256K+32K `HYBRID` (`DEF32768`) — all under `<= 69.8%` NVML VRAM and `6.25–7.94 GiB` RSS.
- **Practical non-repetitive workloads (`37f31b0`, 40-run P2 suite):** **81.65 tok/s** `greedy/hybrid` (`+19.6%`, `reasoning` `108.66 tok/s`), **69.34 tok/s** `sampled/lookup` (`+25.9%`), **64.29 tok/s** `sampled/nospec` (`+26.9%`), **63.39 tok/s** `sampled/hybrid` (`+44.1%`), and **26.93×** multi-turn TTFT speedup (`296.3 ms` vs `7,980.3 ms`, `0/32` diffs) via bounded `<= 512 MiB` prefix caching — all at `Peak RSS = 5.40 GiB` and `Peak NVML = 11,392 MiB (69.88%)`.

## 1. Blackwell Optimization Waves (`zako-lamq14`)

| Wave | Commit | Mechanism | Autoregressive (`NOSPEC`) | Speculative (`HYBRID`) | Prefill | NVML VRAM | Host RSS |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Base | `1f856eb` | Standalone `sm_120a` safetensors-mmap engine, dual-stream GDN/FA, 256K NIAH `ALL_PASS` | `87.77 tok/s` (`91.02` peak) | — | — | `10.70 GiB` (`67.2%`) | `4.34 GiB` |
| 5 | `1f9c49f` | Software-pipelined RTR/MoE, fused HC/GDN/SH/LM scatter | `94.1–96.7 tok/s` | — | — | `<= 70%` | `<= 6 GiB` |
| 6A–6D | `e6fb669` | Low-overhead Blackwell dense/MoE scheduling & kernel fusion | **99.09 tok/s** pure (`94.99` wall) | — | — | `69.88%` | `<= 6 GiB` |
| 7 | `66e9588` | DFlash2 + `HYBRID` `T = 128` graphed verify, `K_TILE = 256` TF32 TC MoE, VRAM Q8 KV, tiled BF16 TC LM-head, 8192-entry PLE cache | `97.73 tok/s` pure (`93.50` wall) | `575.4 tok/s` (`def 512`, 2K ctx) | `256.4 tok/s` (130K) | `10,042 MiB` (`61.6%`) | `5.90 GiB` |
| 8 | `669f908` | Native 131K VRAM Q8 KV (`1,360 MiB`), BF16 TC QSA group scorer + 4-pass 8-bit SMEM Radix Select top-512, 64 KB SMEM GDN prefill, dynamic `pf_chunk = 1024` | `56.73 tok/s` pure at `pos = 130K` | `576.10` (`DEF4096` 131K) · `517.06` (`DEF16384` 131K) | `1,142.1 tok/s` (130K) | `10,044 MiB` (`61.6%`) | `7.07–7.59 GiB` |
| 9 | `eef2b8d` | 1-pass direct GQA-8 QSA attention, register-resident 4-split GDN prefill, batch-4 dual-stream double-buffered `d_w_dequant` MoE, `pf_chunk = 2048`, `PLE_CACHE_SZ = 65536` | `56.73 tok/s` pure at `pos = 130K` | `711.98` (`DEF4096` 131K) · `549.22` (`DEF16384` 131K) | `1,923.6 tok/s` (130K) | `10,042 MiB` (`61.6%`) | `7.36 GiB` |
| 10 | `d9fdd3d` | 4-split reg-resident GDN verify/commit, periodic 1024-tok hot-swap, direct-BF16 FWHT/dense TC, batched MoE dequant (`B4` GU / `B8` DN), `pf_chunk = 4096`, async CPU embed/PLE prefetch | — | **940.85 tok/s** (`DEF16384` 131K) · **891.13** (`DEF4096` 131K) | **2,511.65 tok/s** (130K, `51.76s`) | `11,034 MiB` (`67.7%`) | `6.68–7.13 GiB` |
| 11 | `b17c7e8` | Native 262K VRAM Q8 KV, disjoint scratch reclamation (`-320 MiB`), 3-pass `float4` QSA top-512 radix select | — | **998.84 tok/s** (`DEF32768` 131K) · **891.21** (`DEF32768` 256K) | **2,398.11 tok/s** (256K, `106.75s`) | `11,382 MiB` (`69.8%`) | `6.25–7.94 GiB` |
| 12 + P0 | `5127f8a` | Two-Tier KV (VRAM + UVA overflow), unified `serve_zako.py --track lamq14` HTTP/SSE/tools/cancel/400 overflow, distribution-preserving spec sampling, `--self-test-rollback`, `test-gpu` | `64.05 tok/s` pure @ `256K` | `0-DIFF` parity + `32/32` seed-sensitive sampled spec | `776.6 tok/s` (256K Two-Tier) | `11,310 MiB` (`69.37%`) | `5.90–7.65 GiB` |
| **P1 + P2** | **`37f31b0`** | **Fast sampled decode + CUDA Graph (`nth_element`), adaptive `T=4/8` + `graph_df_draft_t4`, predictive routing residency (`lamq14_routing.bin`, `95.6%` HIT), bounded `<= 512 MiB` prefix cache** | **68.18** greedy / **64.29** sampled (5-task avg) | **81.65** greedy / **63.39** sampled (5-task non-rep avg; `reasoning` **108.66**) | **26.93×** multi-turn TTFT (`296.3 ms`) | **11,392 MiB** (`69.88%`) | **5.40 GiB** |

## 2. Key Mechanisms (`sm_120a`)

1. **Batch-4/8 Dual-Stream Double-Buffered `d_w_dequant` MoE (`lamq_moe_ptr_sm120.cuh`, `zako_lamq.cu`):** Overlaps PCIe UVA dequantization on `stream2` with BF16 Tensor Core `cublasGemmEx` on `stream`. For `T = 64 / 128` verification, `K_TILE = 256` TF32 Tensor Core MoE saturates Blackwell Tensor Cores directly from pinned UVA memory.
2. **Register-Resident 4-Split GDN Prefill & Verify/Commit (`qwen4_gdn_recurrence_reg_prefill_sm120_kernel`):** Holds `s_reg[32]` strictly in registers with zero shared-memory matrix traffic across prefill and speculative verify/commit.
3. **1-Pass Direct GQA-8 QSA Attention + BF16 TC Scorer + 3-Pass `float4` SMEM Radix Select (`qwen4_ops_sm120.cuh`):** Eliminates split-K scratch/reduce and fuses `sigmoid(gate)` epilogue.
4. **Fast Sampled Decoding + Adaptive `T=4`/`T=8` (`zako_lamq.cu`):** 2-pass max + `max - 20*T` filter + `std::nth_element` cuts target distribution build from `~3.5 ms` to `~0.12 ms` and re-enables CUDA Graphs in sampled `decode_step` (`+26.9%` `sampled/nospec`, `+44.1%` `sampled/hybrid`). Adaptive `T=4`/`T=8` with 3-head `graph_df_draft_t4` prevents `T=8` verify stalls on hard non-repetitive code.
5. **Predictive Expert Residency & Bounded Prefix Cache (`zako_lamq.cu`):** Pre-sorts MoE experts by measured routing frequency (`profiles/lamq14_routing.bin`, `95.6%` HIT) before VRAM/UVA placement; snapshots full GDN/PLE/KV/QSA/DFlash state at `prompt_len - 1` within `<= 512 MiB` host RAM and `0` VRAM.

## 3. Falsified & Rejected Hypotheses (With Measurements)

- **Blackwell Native NVFP4 (`E2M1`) Requantization (Rejected):** Qwen4-35B-A3B-LAMQ-14.7GB uses 3/4-bit rotated Trellis LUTs (`RTR3`/`RTR4`); requantizing weights + activations to NVFP4 adds quantization error while `T = 1..8` decode is GDDR7 + PCIe Gen 4 x16 UVA bandwidth-bound, not Tensor-Core-FLOP-bound. BF16/FP32 Tensor Core precision is preserved.
- **Hoisting `q8_1` registers in 8-warp SMEM MoE:** `-2.7 tok/s` (register pressure reduced occupancy).
- **L2 persistence arena + streaming bypass:** `-0.8 tok/s` (evicted hot dense weights from L2).
- **Persistent-CTA MoE:** `-10 tok/s` (tail latency across imbalanced expert buckets).

See [LAMQ14_P0_P1_P2_REPORT.md](LAMQ14_P0_P1_P2_REPORT.md) for the complete 40-run raw empirical tables, SHA256 hashes, and measured vs. theoretical ceiling analysis.
