# Optimization Techniques Knowledge Base

Markdown-first technical deep-dives (searchable via `python3 scripts/techniques_db.py`) covering every accepted mechanism and every falsified hypothesis across the 135-commit `zako` journey.

## Accepted Mechanisms
- [`lamq_14_7gb_256k.md`](lamq_14_7gb_256k.md) — **LAMQ-14.7GB (`262K/32K`) & Unified `zako` Engine (Waves 0–22)**: Full 256K NIAH torture (`100%` recall), ditching PyTorch/Triton for zero-PyTorch `sm_120a` (`87.77 tok/s` pure / `91.02` peak, `4.34 GiB` RSS), dual-stream GDN/FA, and BF16 TC MoE prefill.
- [`hybrid-cpu-gpu-moe-offload.md`](hybrid-cpu-gpu-moe-offload.md) — **Hybrid GDDR7 + 12T AVX-VNNI MoE Offload**: 4-row zero-spill `MT=1..4` Q4_K microkernels, zero-copy `cudaHostAllocMapped`, LPT work-stealing (`8P+4E`), and fused cold reduction.
- [`dflash2-block-speculative-decoding.md`](dflash2-block-speculative-decoding.md) — **DFlash2 Block Speculative Decoding**: `Q4_0` drafter mega-graph, confidence-gated adaptive `vt ∈ {4, 6, 8}`, and strict `0-DIFF` greedy parity.
- [`gdn-register-resident-recurrence.md`](gdn-register-resident-recurrence.md) — **Register-Resident Gated DeltaNet Recurrence**: Single-pass `sm_120a` recurrent state updates across all 30 GDN layers.
- [`async-ple-embed-prefill-and-decode-overlap.md`](async-ple-embed-prefill-and-decode-overlap.md) — **Zero-Page-Cache `O_DIRECT` PLE & Embeddings**: Overlapping Layer-0 GPU compute with NVMe `O_DIRECT` fetches to stay under `15 GiB` host RAM.
- [`idle-slab-prefill-staging-and-mru-cache.md`](idle-slab-prefill-staging-and-mru-cache.md) — **Idle-Slab Prefill Staging & MRU/LFU Expert Cache**: Reusing prefill staging buffers as a live hot-expert VRAM cache during decode.
- [`multislot-cuda-graphs-and-paged-kv.md`](multislot-cuda-graphs-and-paged-kv.md) — **Multi-Slot CUDA Graphs & Dynamic 256-Tok Paged KV**: `228 tok/s` aggregate (`B=8`) at `59.5%` VRAM with guaranteed `131K/16K` per user.

## Falsified & Rejected Hypotheses
- [`rejected-dflash2-soft-kl-distillation.md`](rejected-dflash2-soft-kl-distillation.md) — **2M-Token DFlash2 Top-K Soft-KL Distillation (Wave 112)**: Failed live coding acceptance gate → rejected fail-closed.
- [`rejected-host-ram-and-cold-gpu-pct-knobs.md`](rejected-host-ram-and-cold-gpu-pct-knobs.md) — **Static Host-RAM & Cold-GPU Split Knobs**: Inferior to dynamic residency + DDR5 roofline scheduling.
- [`rejected-tree-spec-and-4width-verify-grid.md`](rejected-tree-spec-and-4width-verify-grid.md) — **Tree Speculation & 4-Width Verify Grid**: Verification overhead outweighed acceptance gains.
