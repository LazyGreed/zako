# Inference Under Constraint

Running 26B–35B sparse MoE models on consumer GPUs (6–16 GiB VRAM) or unified-memory workstations without sacrificing long-context concurrency requires treating **memory bandwidth and placement** as primary design constraints.

## Core Design Principles

1. **Hot/Cold Expert Split (`zako-lamq14`)**: Keep shared dense layers, QSA attention, GDN recurrent state, and hot routed experts resident in VRAM (`<= 10 GiB` Profile A); stream cold experts from pinned host RAM over PCIe overlapped with compute.
2. **Paged Quantized KV + GD-Size Radix Cache**: INT8/FP8/INT4 paged KV cuts memory 2–4× vs BF16, while Greedy-Dual-Size leaf eviction retains high-recompute-cost shared prefixes (`19.26×` Turn-2 speedup on 4K Gemma 4 prompts; `32/32 PASS` on `128K` context @ `B=32` Qwen 4).
3. **Batch-Regime Kernel Selection**: At low decode occupancy (`cnt ~ 1..2` tokens/expert at `B=16` on 128-expert Gemma 4), scalar `cp.async` (`154.5 tok/s`) outperforms BF16 `m16n8k16` Tensor Core (`139.6 tok/s`, `-9.6%`) due to coalescing and N-padding overhead. Zako gates TC grouped MoE to `B >= 32` prefill/large-batch automatically.
4. **Zero-NVMe Operation**: Production workers run with `ZAKO_NO_NVME_WRITES=1` and `CUDA_CACHE_DISABLE=1`, keeping scratch and benchmark artifacts strictly in RAM (`/dev/shm`).
