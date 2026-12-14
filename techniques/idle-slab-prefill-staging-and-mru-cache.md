---
id: idle-slab-prefill-staging-and-mru-cache
name: Dual-Purpose Prefill H2D Staging Slab + Zero-D2H Decode MRU Expert Cache
category: moe
verdict: kept
waves: Waves 65, 77, 117
hardware: RTX 5070 Ti 16GB (sm_120a) + PCIe
receipts: benchmarks/wave117_multislot_stage_prefill.json, benchmarks/wave113_occupied_sweep_128k.json
---

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#memory) covers resource-constrained data placement and reuse.

## Problem
During prefill, streaming cold experts from UVA RAM via PCIe into a `~332 MiB` VRAM staging buffer (`d_exp_stage`) doubles prefill throughput, but leaves that VRAM idle during decode. In multi-slot `--serve-batch`, `use_async_pf_stage` was historically disabled (`max_slots > 1`), capping multi-user prefill at `~385 tok/s`.

## Technique
- Keep `use_async_pf_stage` enabled for both `max_slots == 1` and `max_slots > 1` (Wave 117).
- During prefill, asynchronously H2D-stage one layer's cold experts into `d_exp_stage` on `exp_copy_stream` overlapped with compute.
- During decode, repurpose the idle `d_exp_stage` slab (`~196` expert slots) as a zero-D2H async MRU hot-expert VRAM cache, evicting cleanly before the next prefill.

## Result
- Single-user 131K prefill: `882–885 tok/s` across `8K–128K` contexts.
- Wave 117 multi-slot (`max_slots=8`): 24K prefill jumped `383.7 -> 840.0 tok/s` (`+118.9%` / `2.19x`), and `B=8` aggregate decode jumped `219.4 -> 248.6 tok/s` (`+13.3%`, `31.1 tok/s/user`, `32/32 0-DIFF`) at lower peak VRAM (`10.41` vs `10.47 GiB`).
