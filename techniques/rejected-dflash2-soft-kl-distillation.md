---
id: rejected-dflash2-soft-kl-distillation
name: 2M TRC2 + Soft-KL / Hard-CE QAT DFlash2 Coding Distillation (Rejected)
category: speculative
verdict: rejected
waves: Wave 112
hardware: RTX 5070 Ti 16GB (sm_120a)
receipts: docs/roadmap.md
---

> **Research companion:** [Inference Under Constraint](../website/public/research/inference-under-constraint.html#next) covers why negative results define optimization boundaries.

## Experiment
Collected `2,000,720` tokens (`10` shards, `3,795` traces, `96.98%` teacher `final_h` argmax parity) from on-policy Cyber-Q4_K_M + `ise-uiuc/Magicoder-OSS-Instruct-75K` and trained 3 DFlash2 distillation regimes:
1. Soft-KL QAT (`kl=0.5`, `lr=1e-4`)
2. `--bf16-only` hard-CE (`lr=3e-5`, `kl=0.05`)
3. Low-LR QAT hard-CE (`lr=2e-5`, `kl=0.05`)

## Why Rejected (Fail-Closed)
- All 3 runs lowered validation cross-entropy (`3.123 -> 2.810`) yet **degraded greedy acceptance `E[acc]`** below stock `dflash2_q4.q4iq` (`3.899` on-policy / `3.946` all-val → `3.790` peak).
- Lesson: Lower next-token CE on a coding subset does not guarantee higher multi-token block acceptance; always gate drafter checkpoints directly on end-to-end `E[acc]` and `0-DIFF` `tok/s`.
