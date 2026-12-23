---
id: async-ple-embed-prefill-and-decode-overlap
name: On-Demand Token Embeddings + Double-Buffered Async PLE Prefill & Layer-0 Decode Overlap
category: prefill-and-io
verdict: kept
waves: Waves 65B, 109, 113
hardware: RTX 5070 Ti 16GB (sm_120a) + x86_64 AVX-VNNI CPU (12T) + NVMe
receipts: benchmarks/wave113_occupied_sweep_128k.json, benchmarks/wave109_lpt_ple_overlap_n3.json
---

> **Research companion:** [Inference Under Constraint](../website/public/research/inference-under-constraint.html#memory) covers tiered memory and on-demand data movement.

## Problem
Keeping full `embed_tokens` + Per-Layer Embeddings (PLE) pinned in RAM violates the `<= 15 GiB` host RAM cap, while synchronous `pread` lookups stall the GPU on cold-corpus prefills.

## Technique
- Wave 65B: Direct-mapped 16 MiB hot-token CPU cache + on-demand `pread` saves `0.95 GiB` pinned RAM.
- Wave 109: Overlap decode PLE host computation with Layer-0 GPU execution (`use_decode_ple_overlap`).
- Wave 113 (`BW_PREFILL_PLE_PIPE=1`): Double-buffer pinned host staging (`h_embed_hyper_pf_alt` 8 MiB + `h_ple_emb_pf_alt` 2 MiB, `ev_pf_h2d_done[2]`) with parallel QD=12 embed prefetch for `B <= 512` chunks in `prefill()` and `prefill_slot()`.

## Result
- Cold repo corpus A/B: `8K_cold 782.8 -> 866.7 tok/s` (`+10.7%`), `32K_cold 838.8 -> 878.4 tok/s` (`+4.7%`).
- Certified 131K occupied sweep (`RELEASE_GATE: PASS`, `6/6` needle PASS): flat `882–885 tok/s` prefill and `83.9–106.4 tok/s` decode up to `128K` at `9,684 MiB (59.4%)` VRAM.
