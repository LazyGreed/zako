# Architecture and Kernels

Zako separates inference into two layers: **native C++/CUDA engine binaries** (zero Python on the hot path) and a **Rust serving plane** (`zako-worker` + `zako-fe`) communicating over local/private HTTP.

## System Topology

1. **Gateway (`zako-fe`, Rust, port `8990`)**: Terminates OpenAI-compatible `/v1/*` requests, RBAC/API-key auth, rate limits, warm-prefix KV-aware routing (`cluster/serial.rs`), SSE streaming, and serves `/chat`, `/account`, `/admin`, and `/docs`.
2. **Worker (`zako-worker`, Rust, port `8989`)**: Manages model lifecycles (`pool.json`), lazy loading, idle unloading, grammar/JSON schema constraints (`response_format`), and IPC with engine subprocesses.
3. **CUDA Engines (`engines/zako/csrc/`)**:
   - `zako-core`: Full-residency Qwen 4 MoE (`sm_86` / `sm_120a` / `sm_121a`) with paged INT8/INT4 KV, radix prefix cache, and DFlash2 speculative decoding.
   - `zako-lamq14`: Memory-constrained Qwen 4 MoE streaming cold experts from pinned host RAM over PCIe while keeping hot experts, QSA attention, and GDN state inside `<= 10 GiB` VRAM.
   - `zako-gemma4`: Gemma 4 dense (`12B`) and MoE (`26B-A4B`) engine with NVFP4 weights, sliding-window + global paged FP8 KV, vision tower, and batched CUDA Graph decode.
   - `zako-glimmer`: Muse Glimmer 1.5 (`30B`) dense `52L` `3:1` SWA-2048 / Global-NoPE GQA NVFP4 CUDA engine with `swa_ring_cap() = sliding_window + chunk_cap` ring-buffer sizing (preventing chunked-prefill overwrite), DFlash-2 `5L` speculative decoding (`glimmer_dflash2.cuh`), vision tower (`glimmer_vision.cuh`), and ZKIP UDS serving.

## Core CUDA Kernels

- **Grouped NVFP4 MoE (`zako-gemma4`)**:
  - Decode (`B < 32`): CTA-shared SMEM `cp.async` kernel (`56–72 regs`, `0 spills`, `16 KiB` SMEM) — preserves 256B coalesced K-reads and zero N-padding when average tokens/expert `cnt ~ 1..2`.
  - Prefill / large batch (`B >= 32`): BF16 Tensor Core `mma.sync.aligned.m16n8k16` grouped kernel (`40/53 regs`, `0 spills`, `4 KiB` SMEM, cosine parity `>= 0.9999978`), controllable via `ZAKO_GEMMA4_MOE_TC=0|1|2|3` (`3` opts into native Blackwell FP4 Tensor Core `mma.sync.kind::mxf4nvf4`, `K=64`, on `sm_120a`/`sm_121a`).
- **Fused KV Write (`kv_norm_rope_write_fp8_batched_kernel`)**: Fuses QK-norm, RoPE, and FP8 E4M3 paged KV scatter in one pass (`32 regs`, `0 spills`).
- **Batch Decode Graph Cache (`BatchDecodeGraphCache`)**: Captures up to `B <= 16` (`kMaxEntries=32`, LRU) and pre-warms configured batch sizes before `READY` (`ZAKO_GEMMA4_WARMUP_BATCHES`, `9–52 ms`).
- **LAMQ14 Hybrid Streaming (`zako-lamq14`)**: Vectorized 16-element/thread `block16_rht_in_sm120_kernel` (`33 regs`, `0 spills`), SM120 PDL QSA `score_groups -> topk512`, dynamic `qsa_choose_splits`, and per-slot PLE n-gram history (eliminates cross-slot stutter at `B > 1`).
- **Speculative Decoding (`zako-core` & `zako-gemma4`)**: Multi-slot adaptive `verify_T` controller (`adaptive_spec_ctrl`), sync-free frozen-KV assistant draft loop (`d_draft_out[16]` + pinned host staging), and `ZAKO_BATCH_INVARIANT=1` determinism switch.

## Memory & KV Cache Architecture

- **Tier-0 VRAM / UMA Paged KV**: Eagerly allocated by default (`ZAKO_DYNAMIC_KV=0`) at engine load (`engine_iq_init.cuh` / `zako_gemma4_loader.cuh`) up to `max_seq`, indexed through `d_page_table` + `d_k_page_ptrs` / `d_v_page_ptrs`.
- **Opt-In Dynamic KV Slab Grow & Idle Shrink (`ZAKO_DYNAMIC_KV=1`)**: Caps initial Tier-0 VRAM to `ZAKO_KV_MIN_WARM_SLABS * 16` pages (`default 2` slabs = `32` pages) and grows on demand via `cudaMallocAsync` (`cudaMemPoolAttrReleaseThreshold = 0`) with zero-copy `cudaHostAllocMapped` fallback. Idle slabs with `refcount == 0` past `ZAKO_KV_SHRINK_IDLE_SEC` (`default 60s`) are reclaimed via `cudaFreeAsync` + `cudaMemPoolTrimTo`, updating pre-allocated `d_k_page_ptrs`/`d_v_page_ptrs` in place with zero CUDA Graph invalidation and bounded physical page ID reuse (`kv_page_pool.hpp`).
- **Tier-1 Host Spill Slabs (`PagedKvPool`, `kv_page_pool.hpp`)**: Dynamically allocated on demand in `slab_pages_` chunks guarded by `MemAvailableGuard` (`ZAKO_HOST_KV_CAP_MIB`, `ZAKO_HOST_KV_HEADROOM_MIB`).
- **KeepL0 Mixed-Precision KV Protection (`--keep-l0-k` / `keep_l0_k`, arXiv:2612.38796)**: Opt-in static placement policy keeping Layer 0 post-RoPE Keys (`K[0]`) in `BF16` on `zako-core`/`zako-lamq14` (`1×` Eq. (8) delta: `+H_KV * d * (2 - bytes_per_elem)` B/tok) and both `K[0]` + `V[0]` in `BF16` on `zako-gemma4`/`zako-glimmer` FP8 (`2×` delta via `keep_l0_v`), using variable-stride paged slabs with one shared block table.
- **Prefix Caching (`radix_kv_tree.hpp`, `gemma4_prefix_cache.hpp`)**: Greedy-Dual-Size (GD-Size) leaf eviction weighted by recompute cost / page count + fork/end-only GDN checkpoint pruning.

## Open Engineering Tracks

1. **Native FP4 Tensor Core MoE (`mma.sync.kind::mxf4nvf4`)**: Blackwell native `K=64` FP4 MMA to cut decode weight bandwidth 4× vs BF16 TC at `B=16`.
2. **Zero-NVMe Strict Mode**: Keep `ZAKO_NO_NVME_WRITES=1` and `CUDA_CACHE_DISABLE=1` enforced across all production workers.

## v0.2.4 Engine & Gateway Additions

- **Stream-explicit `zako-lamq14` cache reset**: `EngineCache::reset(cudaStream_t stream)` uses `cudaMemsetAsync` on the active execution stream instead of the legacy default stream `0`.
- **`zako-glimmer` premature-EOS guard**: Prevents silent empty completions by rejecting/resampling premature `EOS`/`EOT` tokens emitted inside `<think>` or on the first post-`</think>` token while `answer_tokens == 0`.
- **ZKIP v1 Embed Opcodes**: Backward-compatible `Opcode::Embed` (`0x07`) and `Opcode::EmbedResp` (`0x89`) in `services/zako-ipc`.
- **Bounded Gateway Memory (`services/zako-mem`)**: 5-zone bounded `.zmem` store with atomic CAS + SHA-256 persistence, strict `U > T > A` trust ring, `A_commit` pin lane, BM25 + graph diffusion + Gram-Schmidt Log-Det diversity + LOO leverage eviction, and KV-prefix-safe injection.

## v0.2.5 Engine & Gateway Additions

- **GPU-side logprobs & fused cache resets (`zako-lamq14`, `zako-glimmer`)**: Replaced full-vocab D2H logit copies in `zako-lamq14` `compute_row_logprobs` and `zako-glimmer` `resample_without_eos` with warp-reduced GPU kernels (~168 B D2H), eliminated 14 heap copies on `EngineCache::bind_slot` via `std::array`, fused 81 `cudaMemsetAsync` calls into a single reset kernel, lifted `MoEGroupedGemmArgs`/`BatchDeqArgs` expert caps from 8 to 16, and wired `glimmer`/`muse` dispatch in `zako_main.cpp`.
- **Concurrent dual-model worker accounting**: Corrected Gemma 4 26B-A4B hybrid KV fallback (`5L/2H/512d` + SWA per-slot budget) and scoped `SessionTracker::find_warm_node` by `model_key` so pinned `qwen4-35b-a3b` + `gemma-4-26b-a4b-it` co-reside safely on GB10 UMA.
- **Multilingual search & hardened gateway memory**: Added Khmer/Thai/CJK overlapping character n-gram tokenization, zero-alloc FNV-1a char-slice hashing, saturating BM25 normalization, script-aware non-ASCII token estimation, `spawn_blocking` recall with `x-zako-memory-status` header, lock-free store open, nonce-isolated CAS temp files, and `/v1/memory/{id}` (`GET`/`POST`/`DELETE`) CRUD routes.
