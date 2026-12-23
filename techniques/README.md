# Optimization Techniques Index

> **Research companion:** [Inference Under Constraint](../website/public/research/inference-under-constraint.html#next) covers the research synthesis and proposed follow-up experiments.

Focused engineering notes covering accepted mechanisms and falsified hypotheses in `zako`.

## Accepted Mechanisms

- [`lamq_14_7gb_256k.md`](lamq_14_7gb_256k.md) — Historical `LookAtMyQuant-14.7GB` (`262K`) bring-up log (superseded by historical commit `085779b` snapshots of [`docs/03-blackwell-sm120-research.md`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/03-blackwell-sm120-research.md) and [`docs/LAMQ14_P0_P1_P2_REPORT.md`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/LAMQ14_P0_P1_P2_REPORT.md), later removed from `HEAD`; see [`docs/01-architecture.md`](../docs/01-architecture.md) and [`docs/04-benchmarks.md`](../docs/04-benchmarks.md) for current docs).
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

- **Blackwell NVFP4 (`E2M1`) requantization** — Rejected in the historical commit `085779b` snapshot of [`docs/LAMQ14_P0_P1_P2_REPORT.md`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/LAMQ14_P0_P1_P2_REPORT.md) (file later removed from `HEAD`; degrades RTR3/RTR4 quality while `T = 1..8` decode is GDDR7/PCIe UVA bandwidth-bound).
