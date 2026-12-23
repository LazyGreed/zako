---
id: rejected-tree-spec-and-4width-verify-grid
name: 1-Level Top-2 Tree Speculation, 4-Width {2,4,6,8} Grid & In-Graph MoE Masking (Rejected/Subsumed)
category: speculative
verdict: rejected
waves: Waves 108, 111, 116
hardware: RTX 5070 Ti 16GB (sm_120a) + x86_64 AVX-VNNI CPU (12T)
receipts: docs/roadmap.md
---

> **Research companion:** [Inference Under Constraint](../website/public/research/inference-under-constraint.html#speculation) covers why speculative acceptance must be balanced against verification cost.

## Summary of Dead Ends
- **Wave 111 (1-level Top-2 tree spec):** First-principles math showed only `~+0.07–0.10 E[acc]` on 30-layer GDN + 10-layer QSA in exchange for invasive tree-mask recurrence and rollback state complexity; killed before coding.
- **4-width `{2,4,6,8}` verify grid:** Adding `T=2` degraded net `tok/s` because `E[acc]` drops faster than step latency below `T=4` on CPU-offloaded MoE.
- **Wave 116 (In-graph verify truncation via MoE routing masking):** Strictly subsumed by our existing `{4,6,8}` `ConfidenceVerifyPolicy` + per-width layer graphs (`g_l_pre` / `g_l_moe`), which skip GDN, QSA, shared expert, and LM head work in addition to cold MoE.
