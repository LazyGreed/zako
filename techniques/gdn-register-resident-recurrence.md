---
id: gdn-register-resident-recurrence
name: 512-CTA Register-Resident 128x128 GDN Recurrence (vs Fused Gated-Norm Audit)
category: linear-attention-ssm
verdict: audited
waves: Waves 1-118
hardware: RTX 5070 Ti 16GB (sm_120a, 70 SMs)
receipts: engines/blackwell_q4km/csrc/kernels_iq_sm86.cuh
---

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#hardware) covers hardware-aware specialization.

## Technique & Audit
- `k_gdn_recurrence_iq` already keeps each thread's `float S[8]` slice of the `128x128` recurrent state in FP32 registers across the `B`-token loop (`float4` load once, store once), tiling `128` V-rows across `16` blocks × `32` V-heads = **`512` CTAs** (`7.3` CTAs/SM on 70-SM RTX 5070 Ti).
- Wave 118 audited fusing `k_gdn_norm_gate_q8` (which requires all 128 V-rows in one CTA for RMSNorm) into `k_gdn_recurrence_iq`: fusing would collapse grid size from `512` → `32` CTAs (`0.45` CTAs/SM), severely under-occupying 70 SMs.

## Verdict
- Kept existing 512-CTA register-resident recurrence + separate `k_gdn_norm_gate_q8`.
