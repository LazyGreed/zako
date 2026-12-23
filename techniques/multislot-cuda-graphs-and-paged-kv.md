---
id: multislot-cuda-graphs-and-paged-kv
name: Dynamic 256-Token Paged KV Pool + Uniform Reservation + Multi-B LRU CUDA Graph Cache
category: serving-and-batching
verdict: kept
waves: Waves 62, 114, 115, 115b
hardware: RTX 5070 Ti 16GB (sm_120a) + x86_64 AVX-VNNI CPU (12T)
receipts: benchmarks/wave114_batch_graphs.json, benchmarks/wave115_paged_kv_dynamic.json
---

> **Research companion:** [Inference Under Constraint](../website/public/research/inference-under-constraint.html#service) covers serving reliability and runtime budgets.

## Problem
Eager multi-slot `--serve-batch` suffered `21.04 ms/step` of WDDM CUDA kernel launch overhead, and static KV slicing (`131K / max_slots`) capped solo users on an 8-slot server to `16,384` tokens while striding KV pages apart in L2.

## Technique
- Wave 114 (`BW_BATCH_GRAPHS=1`): Lazy per-layer CUDA graphs (`g_mb_pre_cache` / `g_mb_moe_cache`) eliminate eager WDDM launch overhead (`+19.2%` @ `B=2`, `+11.5%` @ `B=4`, `+9.9%` @ `B=8`).
- Wave 115 (`BW_PAGED_KV=1`): Shared 512-page (`256`-tok/page = `131,072` tok) paged KV block table (`32 KiB` VRAM) across `k_qsa_qkv_rope_store_kv_iq`, `k_qsa_splitkv_gqa8_iq`, and Tensor Core `k_qsa_gqa8_f16tc_iq`, plus LRU multi-`B` graph cache (`BW_BATCH_GRAPH_CACHE_MAX=8`).
- Wave 115b: Admission KV-page reservation (`slot_kv_reserved_pages[16]`) + uniform `16,384` `max_tokens` clamp guarantees every admitted user its full `131K` ctx / `16K` output without mid-decode starvation.

## Result
- Wave 115 paired A/B (`BW_PAGED_KV=0->1`): `B=4 145.7 -> 177.1 tok/s` (`+21.5%`), `B=8 199.6 -> 225.3 tok/s` (`+12.9%`, `28.2 tok/s/user`), `32/32 0-DIFF`, `+0 MiB` VRAM (`9,734 MiB / 59.7%`) due to contiguous low-page L2 locality.
- Live `--serve-batch --max-slots 8` (`READY 8 131072`): solo `24K` PASS, asymmetric burst + mid-flight page reuse PASS with `24/24 0-DIFF` fragmented-page parity at `9,764 MiB (59.89%)` VRAM.
