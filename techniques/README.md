# Optimization Techniques Index

Focused engineering notes covering accepted mechanisms and falsified hypotheses in `zako`.

## Accepted Mechanisms

- [`lamq_14_7gb_256k.md`](lamq_14_7gb_256k.md) — `LookAtMyQuant-14.7GB` (`262K`) standalone `sm_120a` engine, dual-stream GDN/FA, and 256K NIAH verification.
- [`hybrid-cpu-gpu-moe-offload.md`](hybrid-cpu-gpu-moe-offload.md) — Hybrid GDDR + AVX-VNNI MoE offload, zero-copy `cudaHostAllocMapped`, and LPT work-stealing.
- [`dflash2-block-speculative-decoding.md`](dflash2-block-speculative-decoding.md) — `Q4_0` DFlash2 drafter mega-graph, confidence-gated adaptive `vt`, and `0-DIFF` greedy parity.
- [`gdn-register-resident-recurrence.md`](gdn-register-resident-recurrence.md) — Single-pass register-resident Gated DeltaNet recurrence across all 30 GDN layers.
- [`async-ple-embed-prefill-and-decode-overlap.md`](async-ple-embed-prefill-and-decode-overlap.md) — Zero-page-cache `O_DIRECT` PLE and embedding prefetch overlapped with Layer-0 GPU execution.
- [`idle-slab-prefill-staging-and-mru-cache.md`](idle-slab-prefill-staging-and-mru-cache.md) — Reusing prefill staging slabs as a live MRU/LFU hot-expert VRAM cache during decode.
- [`multislot-cuda-graphs-and-paged-kv.md`](multislot-cuda-graphs-and-paged-kv.md) — Multi-slot CUDA Graphs and dynamic 256-token paged KV cache.

## Falsified & Rejected Hypotheses

- [`rejected-dflash2-soft-kl-distillation.md`](rejected-dflash2-soft-kl-distillation.md) — 2M-token DFlash2 top-K soft-KL distillation failed the live coding acceptance gate.
- [`rejected-host-ram-and-cold-gpu-pct-knobs.md`](rejected-host-ram-and-cold-gpu-pct-knobs.md) — Static host-RAM / cold-GPU split knobs underperformed dynamic residency.
- [`rejected-tree-spec-and-4width-verify-grid.md`](rejected-tree-spec-and-4width-verify-grid.md) — Tree speculation and 4-width verify grids added more verification latency than acceptance gain.
