# Inference Under Constraint

Running 26B–35B sparse MoE models on consumer GPUs (6–16 GiB VRAM) or unified-memory workstations without sacrificing long-context concurrency requires treating **memory bandwidth and placement** as primary design constraints.

## Core Design Principles

1. **Hot/Cold Expert Split (`zako-lamq14`)**: Keep shared dense layers, QSA attention, GDN recurrent state, and hot routed experts resident in VRAM (`<= 10 GiB` Profile A); stream cold experts from pinned host RAM over PCIe overlapped with compute.
2. **Paged Quantized KV + GD-Size Radix Cache**: INT8/FP8/INT4 paged KV cuts memory 2–4× vs BF16, while Greedy-Dual-Size leaf eviction retains high-recompute-cost shared prefixes (`19.26×` Turn-2 speedup on 4K Gemma 4 prompts; `32/32 PASS` on `128K` context @ `B=32` Qwen 4).
3. **Batch-Regime Kernel Selection**: At low decode occupancy (`cnt ~ 1..2` tokens/expert at `B=16` on 128-expert Gemma 4), scalar `cp.async` (`154.5 tok/s`) outperforms BF16 `m16n8k16` Tensor Core (`139.6 tok/s`, `-9.6%`) due to coalescing and N-padding overhead. Zako gates TC grouped MoE to `B >= 32` prefill/large-batch automatically.
4. **Zero-NVMe Operation**: Production workers run with `ZAKO_NO_NVME_WRITES=1` and `CUDA_CACHE_DISABLE=1`, keeping scratch and benchmark artifacts strictly in RAM (`/dev/shm`).
5. **Mixed-Precision KV Retention (`KeepL0` + `NVFP4_MIXED`)**: Naive 4-bit KV quantization degrades deep multi-turn coding tasks; Zako protects Layer 0 in BF16 (`K[0]` on `zako-core`/`zako-lamq14`, `K[0]+V[0]` via `keep_l0_v` on `zako-gemma4`/`zako-glimmer` FP8) and keeps SWA layers in BF16 (`NVFP4_MIXED` with `swa_ring_cap() = sliding_window + chunk_cap` on `zako-glimmer`). Verified via `scripts/bench_kv_multiturn.py` (`docs/kv_multiturn_sm121.json`): both `gemma-4-26b-a4b-it` (FP8 + KeepL0 K+V, `85.3 tok/s`) and `muse-glimmer-1.5` (`NVFP4_MIXED`, `43.1 tok/s`) score `12/12` turns and `2/2` late-turn invariant recall.
