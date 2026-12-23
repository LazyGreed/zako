---
id: dflash2-block-speculative-decoding
name: Lossless DFlash2 Block Speculative Decoding with ConfidenceVerifyPolicy {4,6,8}
category: speculative
verdict: kept
waves: Waves 50-109
hardware: RTX 5070 Ti 16GB (sm_120a) + x86_64 AVX-VNNI CPU (12T)
receipts: benchmarks/wave109_lpt_ple_overlap_n3.json
---

> **Research companion:** [Inference Under Constraint](../website/public/research/inference-under-constraint.html#speculation) covers speculative decoding as a latency/acceptance trade-off.

## Problem
Single-token decode on hybrid CPU/GPU MoE is bandwidth-bound on cold CPU experts (`~40–50 tok/s`).

## Technique
- Run a compact Q4 DFlash2 drafter (`dflash2_q4.q4iq`, 403 MiB) inside a captured CUDA graph (`graph_df_draft`) to propose up to 7 draft tokens.
- Use `ConfidenceVerifyPolicy` over `{4, 6, 8}` pre-captured per-width target verify graphs (`g_l_pre` / `g_l_moe`) to maximize `E[acc] / lat_ms` per step while skipping GDN, QSA, shared expert, MoE, and LM head work on smaller widths.
- Verify strictly greedily (`0-DIFF` bit-exact against non-speculative decode) with exact GDN/PLE state rollback on rejection.

## Result
- Standard `n=3` certified baseline (`Wave 109`): `VERBATIM_EDIT 224.8` (peak `252.3 tok/s`, `5.28x`), `CODE_EDIT_1K 155.7` (peak `183.0`), `CODE_1K 140.5`, `RUST_1K 132.7`, `REASONING_4K 135.7`, `SUSTAINED_16K 120.2`, `0-DIFF`, `5/5` Tool Calling.
