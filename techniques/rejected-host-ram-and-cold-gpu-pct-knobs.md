---
id: rejected-host-ram-and-cold-gpu-pct-knobs
name: Rejected Host-Memory, Prefetch, and Partial GPU-Cold Knobs
category: moe
verdict: rejected
waves: Waves 90-110
hardware: RTX 5070 Ti 16GB (sm_120a) + x86_64 AVX-VNNI CPU (12T) + WSL2
receipts: docs/roadmap.md
---

> **Research companion:** [Inference Under Constraint](../website/public/research/inference-under-constraint.html#next) covers why negative results define optimization boundaries.

## Rejected Knobs & Root Causes
- **`BW_GPU_COLD_PCT=20`:** Breaks strict `0-DIFF` greedy parity due to mixed CPU/GPU accumulation order on cold experts; permanently frozen at `0`.
- **`BW_MAPPED_SYNC`, `BW_UVA_HUGEPAGE`, `M==3` 4-row VNNI (Wave 110):** Neutral or regressed on WSL2 DDR5 + 12T AVX-VNNI.
- **`_MM_HINT_NTA` + block-ahead prefetch:** Evicts hot L2/L3 expert weights reused across tokens in a verify block.
- **`QWEN4_PF_CHUNK > 512`:** Inflates activation scratch VRAM without improving `883 tok/s` prefill throughput.
- **Cross-request persistent `ConfidenceVerifyPolicy`:** Stale latency/acceptance EMA from high-accept code edits hurts subsequent low-accept reasoning turns; reset per request.
