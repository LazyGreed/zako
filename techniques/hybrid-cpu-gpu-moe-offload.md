---
id: hybrid-cpu-gpu-moe-offload
name: Hybrid GDDR7 Hot-Expert + AVX-VNNI Cold-Expert MoE Offload
category: moe
verdict: kept
waves: Waves 1-75
hardware: RTX 5070 Ti 16GB (sm_120a) + x86_64 AVX-VNNI CPU (12 physical cores, AVX-VNNI)
receipts: benchmarks/wave109_lpt_ple_overlap_n3.json
---

> **Research companion:** [Inference Under Constraint](../website/public/research/inference-under-constraint.html#memory) covers tiered expert residency.

## Problem
`Qwen4-35B-A3B-Cyber-Q4_K_M.gguf` (32.89 GB) exceeds 16 GB VRAM under a strict `<= 70%` (`11,412 MiB`) global VRAM cap and `<= 15 GiB` host RAM cap.

## Technique
- Pin all dense weights, 30 GDN layers, 10 QSA layers, KV cache (`131,072` tokens INT8), and ~25–27% hottest MoE experts in GDDR7 (`BW_VRAM_CAP_MB=10850`).
- Stream/execute remaining cold experts directly on 12 pinned physical CPU cores (`BW_CPU_THREADS=12`) using hand-tuned AVX-VNNI Q4_K kernels (`cpu_cold_moe.hpp`), overlapping CPU cold MoE with GPU shared + hot routed experts.
- Enforce `BW_GPU_COLD_PCT=0` to preserve strict `0-DIFF` greedy parity.

## Result
- Fits 35B-A3B Q4_K_M at `~9.7 GiB` (`59.4%–59.9%`) VRAM and `~12.3–13.4 GiB` host RAM with `0-DIFF` parity and `5/5` Tool Calling.
