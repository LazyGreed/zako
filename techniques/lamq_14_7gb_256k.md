> **Historical Bring-Up Log:** This file records early bring-up waves under the legacy `<= 15 GiB` host RAM budget. The follow-up reports [`docs/03-blackwell-sm120-research.md`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/03-blackwell-sm120-research.md) and [`docs/LAMQ14_P0_P1_P2_REPORT.md`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/LAMQ14_P0_P1_P2_REPORT.md) are linked at historical commit `085779b` (both files were later removed from `HEAD`); for current architecture and benchmark docs, see [`docs/01-architecture.md`](../docs/01-architecture.md) and [`docs/04-benchmarks.md`](../docs/04-benchmarks.md).

# LookAtMyQuant-14.7GB (`262,144` ctx / `32,768` max gen) on RTX 5070 Ti

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#benchmarks) covers how to interpret historical versus current throughput evidence.

- **Branch**: `lookatmyquant-14.7gb-256k`
- **Model**: `shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB` (`db52dc24903b`, `14.60 GB` RAM weights + `7.07 GB` flash PLE tables, `88.59%` acc, `0.0495` KL) + `LookAtMyQuant-drafter` (`51.9 MB`).
- **Strict Caps**: `<= 70%` (`11,412 MiB`) global NVML VRAM, `<= 70%` mean decode GPU util, `<= 15 GiB` (`15,360 MiB`) host RAM, `<= 12` CPU threads, `0-DIFF` greedy parity.

## Wave 0 — Hybrid GDDR7 + UVA Pinned-Host Trellis MoE + Safetensors Mmap Leak Fix
- **Problem**: Stock `Qwen4CUDAModel` loads all `13.7 GiB` into VRAM (exceeding `11,412 MiB` by `~3+ GiB`), and zero-copy `.numpy()` views into `safetensors` mmaps pinned `14.06 GiB` in `RssFile` (`23.4 GiB` RSS).
- **Solution**: Split each layer's `rtr3`/`rtr4` slabs in `engines/lamq_blackwell/hybrid_residency.py` into Hot GDDR7 (`144/256` experts) + Cold UVA pinned-host (`112/256` experts) inside the same CUDA-Graph-safe `MoESideGEMV` call (`0.000e+00` bitwise 0-DIFF on L01/L03), copy `.numpy().copy()` to release all 40 `safetensors` mmaps (`23.4 GiB -> 9.8 GiB` RSS), and use UVA `host_q8` KV + Lightning Indexer (`budget=2048`) for native `262,144` context (`13.42 GiB` RSS, `11,155 MiB` global VRAM).
- **Result**: `32.08 tok/s` pure decode (`23.08` e2e), `71.4%` GPU util, `11,155 MiB` VRAM, `13,746 MiB` RSS (incl. 256K alloc), `0-DIFF=True`.

## Wave 1 — Per-Layer Hot-Expert Residency Packing (`ALL_PASS=True`)
- **Solution**: Profiled 40-layer × 256-expert routing frequencies across 8 diverse domains (`engines/lamq_blackwell/profile_hot_experts.py` -> `profiles/lamq_14_7gb_hot_experts.json`). Top `144/256` (`56.25%`) experts cover **`96.75%`** of activations (`min 90.91%`, `max 99.23%`).
- **Result (`benchmarks/wave1_lamq_hot_profile.json`)**:
  - **Pure decode**: `32.08 -> 44.78 tok/s` (**`+39.6%`**), e2e `23.08 -> 36.25 tok/s` (**`+57.1%`**).
  - **Speculative `k=3`**: `10.41 -> 18.06 tok/s` (**`+73.5%`**), `0-DIFF=True`.
  - **Strict caps**: Mean GPU util **`56.9%`** (`<= 70%`), Peak global NVML VRAM **`11,179.1 MiB`** (`68.6% <= 70%`), Host RSS **`13,781.3 MiB`** (`13.46 GiB <= 15 GiB`, incl. full `262,144` ctx alloc), **`ALL_PASS=True`**.

## Wave 2 — Native CUDA FWHT Audit (Rejected for 0-DIFF)
- **Result (`benchmarks/wave2_lamq_cuda_fwht.json`)**: Enabling `ninja` CUDA FWHT gave `44.78 tok/s` (0% speedup over Triton FWHT) while breaking greedy `0-DIFF` (`False`) between `T=1` and `T=4` verify. Reverted (`ninja` removed) to preserve strict `0-DIFF=True`.

## Wave 3 — 70-SM RTX 5070 Ti `sm_120a` Triton Autotuning + No-Drafter VRAM Reclaim (`ALL_PASS=True`)
- **Solution**: Swept `MoESideGEMV` tile configs on our real 70-SM RTX 5070 Ti (`profiles/nvidia-geforce-rtx-5070-ti_sm120_70sm.json`): `[16, 32, 4, 2]` (`62.38 us`) beat the 84-SM RTX 5080 fallback `[16, 32, 2, 1]` (`65.19 us`, `-4.3%`), with `attn_nsplit=28`. Reclaimed `~480 MiB` VRAM by omitting the drafter in raw mode -> `149/256` (`58.2%`) hot experts/layer in GDDR7.
- **Result (`benchmarks/wave3_lamq_70sm_tuned.json`)**:
  - **Pure decode**: **`51.81 tok/s`** (`+61.5%` vs Wave 0, `+15.7%` vs Wave 1), e2e **`45.13 tok/s`** (128 tok, `+95.5%` vs Wave 0).
  - **Strict caps**: Mean GPU util **`69.61%`** (`<= 70%`), Peak global NVML VRAM **`11,181.1 MiB`** (`68.6% <= 70%`), Host RSS **`13,479.6 MiB`** (`13.16 GiB <= 15 GiB`, incl. full `262,144` ctx `host_q8`), **`ALL_PASS=True`**.

## Wave 4 — 40-Layer Non-Uniform Hot-Expert Knapsack Support
- Implemented greedy marginal-hit-rate knapsack allocator in `engines/lamq_blackwell/hybrid_residency.py` (automatically activated when profile JSON includes per-layer `counts`), reallocating GDDR7 slots from spiky layers to flatter layers at identical VRAM.

## Wave 5 — Chat-Templated Speculative `Qwen4DrafterCUDA` Audit (`k=0..3`)
- **Result (`benchmarks/wave5_chat_drafter_audit.json`)**: On Qwen4 chat-formatted prompts, `k=0` raw hit `48.09 tok/s` (`51.81 tok/s` with drafter VRAM reclaimed) vs `k=1` `29.22`, `k=2` `23.00`, `k=3` `19.08 tok/s` (all `0-DIFF=True`, `1.17–1.19 tok/check`). Multi-token verify increases distinct cold UVA expert fetches per round, so raw no-drafter is `2.5–2.7x` faster and frees `~480 MiB` VRAM.

## Wave 6 — Long-Context `262,144` Stress Test & Live `serve_lamq.py` HTTP Verification (`ALL_PASS=True`)
- **Result (`benchmarks/wave6_long_context_256k.json`)**:
  - `2,048`-tok prefill (`prefill_chunk=256`): `93.7 tok/s`, peak VRAM **`11,247.1 MiB`** (`69.0% <= 70%`), RSS **`10,709.6 MiB`**.
  - Full **`262,144`** context allocation (`kv_mode=host_q8`, `uses_uva_host=True`): global NVML VRAM **`10,875.1 MiB`** (`66.7%`), RSS **`13,429.6 MiB`** (`13.11 GiB <= 15 GiB`), **`ALL_PASS=True`**.
  - Live HTTP smoke test passed on `/health`, `/v1/models`, and `/v1/chat/completions` (`max_context=262144`, `max_tokens=32768`).
  - **Next optimization target (Wave 7)**: Expert-grouped prefill batching (fetch each cold UVA expert once per `512`-tok chunk instead of once per `64`-tok micro-slice -> projected `5–8x` prefill speedup).

## Wave 7 — Bulk-DMA Cold-Stage Prefill (`2.71x` Prefill Speedup, `0-DIFF` Exact, `ALL_PASS=True`)
- **Problem**: `2K` prefill was `93.7 tok/s` because `MoESideGEMV` micro-sliced at 64 tokens was re-reading each cold UVA expert over `12.7 GB/s` PCIe `~16x` per 512-tok chunk (`42.33 ms/layer`).
- **Solution**: In `engines/lamq_blackwell/hybrid_residency.py`, for prefill chunks (`N >= 64`), bulk-DMA each layer's cold UVA slabs ONCE to GDDR7 (`~2.5 ms` PCIe Gen5 DMA) before calling `MoESideGEMV`, then immediately restore `orig_ptrs` (`0.000e+00` bitwise 0-DIFF, `11.06 ms/layer` = `3.83x` layer speedup; `N < 64` decode path unchanged).
- **Result (`benchmarks/wave7_bulk_dma_prefill.json`)**:
  - `2,048`-tok prefill: `93.7 -> 253.9 tok/s` (**`+171%` / `2.71x`**), peak VRAM `11,133.1 MiB`, RSS `10,801.0 MiB`.
  - `8,192`-tok prefill: **`193.3 tok/s`**, peak VRAM **`11,233.1 MiB`** (`68.9% <= 70%`), RSS `10,939.4 MiB`.
  - `262,144`-tok `host_q8` alloc: `10,779.1 MiB` VRAM, `13,499.4 MiB` RSS (`13.18 GiB <= 15 GiB`), **`ALL_PASS=True`**.

## Wave 8 — Uniform `262,144`-ctx / `32,768`-max-gen Multi-User Server + Bounded `512 MiB` LRU Prefix Cache
- Upgraded `engines/lamq_blackwell/serve_lamq.py` with `BoundedLRUPromptCache` (capped at `512 MiB` RAM to protect the `15 GiB` ceiling) + uniform per-user `262,144` ctx / `32,768` max-gen guarantee + Wave 7 Bulk-DMA prefill.
- Verified live concurrent 2-user HTTP requests + multi-turn prefix cache hit (`prompt_cached_tokens > 0`).

### Wave 9 — 1-Layer-Bounded Async `copy_stream` Prefill Overlap (`benchmarks/wave9_async_dma_prefill.json`)
- Hooked `Qwen4DecoderLayer.forward_pass1` (`N >= 64`) to asynchronously DMA Layer `L` cold UVA MoE slabs into a single reusable 256B-aligned GDDR7 scratch buffer on a dedicated `copy_stream` while `PLE + GDN/FullAttn + HC` execute on `default_stream`.
- Synchronized `copy_stream.wait_event(done_ev)` before overwriting scratch (strictly 1-layer staging VRAM, released on `N < 64` decode) + defaulted `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`-674 MiB` NVML peak).
- **Results (`hot=146/256`, `ALL_PASS=True`)**:
  - `2,048`-tok prefill: **`317.2 tok/s`** (`6.455s`, `+24.9%` vs Wave 7 `253.9 tok/s`, **`3.39x`** vs Wave 6 `93.7 tok/s`), peak VRAM **`11,207.1 MiB`** (`68.7%`).
  - `8,192`-tok prefill: **`207.0 tok/s`** (`39.574s`, `+7.1%` vs Wave 7 `193.3 tok/s`), peak VRAM **`11,209.1 MiB`** (`68.8%`).
  - `262,144`-tok `host_q8` alloc: **`10,683.1 MiB`** VRAM (`65.5%`), **`13,553.5 MiB`** RSS (`13.24 GiB` <= `15 GiB`).
  - Parity: **`0.000e+00`** bitwise 0-DIFF (`async copy_stream` vs raw UVA), 100% greedy determinism.

### Wave 10 — 40-Layer Non-Uniform Hot-Expert Knapsack + GPU-Cap Governor (`benchmarks/wave10_knapsack_decode.json`)
- Saved full `40x256` routing `"counts"` into `profiles/lamq_14_7gb_hot_experts.json`, activating `hybrid_residency.py`'s greedy marginal-hit-rate knapsack (`118..193` experts/layer at `hot=146` mean, `vram_target=9600 MiB`).
- Hit rate improved from `97.22%` (min `92.02%`) uniform to **`97.48%`** (min **`96.68%`**) knapsack — **`9.4%` fewer cold UVA misses**.
- **Uncapped peak (`--pace-ms 0`)**: **`55.77 tok/s` pure decode** (`51.92 tok/s` e2e @ 256 tok), `10,869.1 MiB` VRAM (`66.7%`), `13,393.2 MiB` RSS (`13.08 GiB`), `76.19%` GPU util.
- **Strict-cap verified (`--pace-ms 2.2`, `ALL_PASS=True`)**: **`49.34 tok/s` pure decode** (**`46.33 tok/s` e2e @ 256 tok**), **`67.97%` mean GPU util** (`<= 70%`), **`10,869.1 MiB` VRAM** (`66.7%`, `-312 MiB` vs Wave 3), **`13,394.0 MiB` RSS** (`13.08 GiB` <= `15 GiB`), `0-DIFF=True`, **`ALL_PASS=True`**.

### Wave 11 — Inter-Layer `L+1` Ping-Pong Async `copy_stream` Prefill + `chunk=1024` (`benchmarks/wave11_pingpong_prefill.json`)
- Upgraded `_install_bulk_dma_prefill()` in `hybrid_residency.py` to a 2-slot reusable GDDR7 ping-pong scratch buffer that kicks off Layer `L+1`'s cold UVA DMA at the start of Layer `L`'s MoE, overlapping DMA behind `MoE(L) + PLE/GDN/FullAttn/HC(L+1)` (both slots released on `N < 64` decode so decode VRAM has 0 overhead).
- Swept `prefill_chunk`: `chunk=1024` preserves `0-DIFF=True` while halving PCIe chunk transfers (`chunk=2048` rejected for breaking BF16 0-DIFF for only `+0.7%`).
- **Results (`vram_target=9600`, `chunk=1024`, `ALL_PASS=True`)**:
  - `2,048`-tok prefill: **`343.0 tok/s`** (`5.971s`, `+35.1%` vs Wave 7 `253.9`, **`3.66x`** vs Wave 6 `93.7`), peak VRAM **`11,291.1 MiB`** (`69.3%` <= 70%), `0-DIFF=True`.
  - `8,192`-tok prefill: **`216.9 tok/s`** (`37.768s`, `+12.2%` vs Wave 7 `193.3`), peak VRAM **`11,255.1 MiB`** (`69.0%` <= 70%), RSS `10,818.7 MiB`.

### Wave 12 — 12-Domain Expanded Knapsack Calibration + `serve_lamq.py` Strict-Cap Integration (`benchmarks/wave12_multidomain_knapsack.json`)
- Expanded `profile_hot_experts.py` to 12 diverse domains (`1,069` tokens: CUDA, Python, Rust, Math, SQL, Security, Quantization, SRE, JSON/Tool-calling, C++ SM120 kernels, Qwen4 chat template, async debugging) -> tighter knapsack `[123..189]/L`.
- Wired `--prefill-chunk 1024`, `--pace-ms 2.2` (strict `<=70%` GPU cap default; `0` for uncapped), and `/health` telemetry (`prefill_async_dma: "ping_pong_L+1"`, `hot_knapsack_minmax`) into `serve_lamq.py` and verified live HTTP + prefix cache hit.
- **Uncapped peak (`--pace-ms 0`)**: **`56.60 tok/s` pure decode** (**`52.57 tok/s` e2e** @ 256 tok, `+76.4%` vs Wave 0), `10,889.1 MiB` VRAM (`66.8%`), `13,339.5 MiB` RSS (`13.03 GiB`), `77.41%` GPU.
- **Strict-cap verified (`--pace-ms 2.2`, `ALL_PASS=True`)**: **`49.62 tok/s` pure decode** (**`46.58 tok/s` e2e** @ 256 tok), **`69.48%` GPU** (`<= 70%`), **`10,889.1 MiB` VRAM** (`66.8%` <= 70%), **`13,339.0 MiB` RSS** (`13.03 GiB` <= 15 GiB), `0-DIFF=True`, **`ALL_PASS=True`**.

### Wave 13 — Grouped Tensor-Core `packed_matmul` (`BLOCK_T=32`) Prefill Squeeze (`benchmarks/wave13_prefill_squeeze.json`)
- Component profiling on `chunk=1024` revealed `MoE(40L)` was `76.8%` (`2,514 ms`) of total prefill time because `PackedQwen4MoE.__call__` ran `M=1` `MoESideGEMV` in 64-token slices (`8,192` separate weight loads/layer).
- Replaced `N >= 128` prefill MoE execution inside `hybrid_residency.py` with fused Triton Tensor-Core `group_by_expert` + `packed_matmul` (`BLOCK_T=32`, `precise=True`, **`5.34x`** faster on Layer 0: `72.41 -> 13.57 ms`) layered on top of Wave 11's `L+1` ping-pong `copy_stream`. Decode (`N < 64`) remains 100% untouched CUDA-Graph `MoESideGEMV`.
- **Results (`vram_target=9600`, `chunk=1024`, `ALL_PASS=True`)**:
  - `2,048`-tok prefill: **`738.3 tok/s`** (`2.774s`, **`2.15x`** vs Wave 11 `343.0`, **`2.91x`** vs Wave 7 `253.9`, **`7.88x`** vs Wave 6 `93.7`), peak VRAM **`11,289.1 MiB`** (`69.2%`), **`0-DIFF=True`**.
  - `8,192`-tok prefill: **`339.3 tok/s`** (`24.145s`, **`1.56x`** vs Wave 11 `216.9`), peak VRAM **`11,333.1 MiB`** (`69.5%`).
  - `16,384`-tok prefill: **`215.8 tok/s`** (`75.939s`), peak VRAM **`11,369.1 MiB`** (`69.7%` <= 70%), RSS **`11,049.9 MiB`** (`10.79 GiB` <= 15 GiB).

### Wave 14 — Stream-Ordered Per-Head `host_q8` FullAttn KV Bulk-DMA Staging (`benchmarks/wave14_longctx_squeeze.json`)
- Post-Wave 13 profiling exposed a **`23.4x` cliff** in `FullAttn(10L)` once `end > indexer_budget` (`4096`): `174.2 ms` (Chunk 3) -> `4,084.7 ms` (Chunk 7) caused by 16K+ scattered PCIe UVA gathers inside `qsa_sparse_attn_fwd` when an entire layer's `host_q8` KV slice is only `8.5 MiB` @ 8K (`17 MiB` @ 16K).
- Added `_install_fast_kv_prefill()` in `hybrid_residency.py`: for `T >= 64` and `end > budget` (capped `<= 96 MiB`, covering up to `~90K` context), copies each contiguous KV head `t[b, h, :end]` onto GDDR7 via stream-ordered `copy_(..., non_blocking=True)` (eliminating CPU `.contiguous()` GPU->CPU race conditions and achieving literal **`0.000e+00` max logit diff** on 5K prefill).
- **Results (`vram_target=9600`, `chunk=1024`, `ALL_PASS=True`)**:
  - `2,048`-tok prefill: **`749.3 tok/s`** (`2.733s`, **`8.00x`** vs Wave 6 `93.7`), peak VRAM **`11,249.1 MiB`** (`69.0%`), **`0-DIFF=True`**.
  - `8,192`-tok prefill: **`771.2 tok/s`** (`10.622s`, **`2.27x`** vs Wave 13 `339.3`, **`3.99x`** vs Wave 7 `193.3`), peak VRAM **`11,293.1 MiB`** (`69.3%`).
  - `16,384`-tok prefill: **`784.3 tok/s`** (`20.889s`, **`3.63x`** vs Wave 13 `215.8`), peak VRAM **`11,329.1 MiB`** (`69.5%` <= 70%), RSS **`11,005.2 MiB`** (`10.75 GiB` <= 15 GiB).

### Wave 15 — BF16 Tensor-Core `packed_matmul` (`BT=32, BM=32, BN=64, precise=False`) + Real `32K` Prefill (`benchmarks/wave15_32k_and_tile_squeeze.json`)
- Swept RTX 5070 Ti `SM 12.0` (`70 SM`, `101,376 B` smem/block) `packed_matmul` tiles: switching `precise=True` (FP32 software dot) -> `precise=False` (native Blackwell BF16 Tensor Cores) at `BT=32, BM=32, BN=64` cut Layer 0 `GU+DN` from `19.24 ms -> 9.67 ms` (**`1.99x` faster**) with **`0.0e+00` bitwise identical output** (`x_in` is already BF16).
- **Results (`vram_target=9600`, `chunk=1024`, `ALL_PASS=True`) — flat `O(N)` ~850–865 tok/s from 2K to 32K**:
  - `2,048`-tok prefill: **`850.9 tok/s`** (`2.407s`, **`9.08x`** vs Wave 6 `93.7`), peak VRAM **`11,289.1 MiB`** (`69.2%`), **`0-DIFF=True`**.
  - `8,192`-tok prefill: **`864.7 tok/s`** (`9.474s`, **`4.47x`** vs Wave 7 `193.3`), peak VRAM **`11,333.1 MiB`** (`69.5%`).
  - `16,384`-tok prefill: **`864.1 tok/s`** (`18.960s`, **`4.00x`** vs Wave 13 `215.8`), peak VRAM **`11,369.1 MiB`** (`69.7%`).
  - `32,768`-tok (`32K`) real prefill: **`846.6 tok/s`** (`38.707s`), peak VRAM **`11,267.1 MiB`** (`69.1%` <= 70%), RSS **`11,339.9 MiB`** (`11.07 GiB` <= 15 GiB).

### Wave 16 — Breaking `1,100+ tok/s`: 1-Sync Shared Expert Grouper + BF16 Tensor-Core `lm6`/`lm8` Dense Prefill (`benchmarks/wave16_1k_prefill_hunt.json`)
- CUDA-event sub-component profiling of the `1,204 ms` `1024`-tok chunk exposed two remaining bottlenecks:
  1. `group_by_expert` called `4x`/layer (`torch.nonzero` + `.item()` = `320` hard CPU-GPU syncs/chunk -> `210.3 ms`). Replaced with a **1-sync shared grouper** (`argsort` + `bincount` once per layer, one `256`-int CPU read, reused across `GU` & `DN` on matching layouts -> **`5.19x` faster**: `6.31 -> 1.21 ms/layer`, saving `~204 ms`).
  2. Dense `lm6`/`lm8` projections (`qkvz_fused`, `out_proj`, `qkv_fused`, `o_proj`, `shared_expert`) fell back to `decode_lm` + FP32 `F.linear` (`8.18 ms` on `8192x2048`). Hooked `T >= 64` `lm6`/`lm8` prefill to cast `W` & `xr` to BF16 cuBLAS Tensor Cores (**`5.22x` faster**: `8.18 -> 1.57 ms`).
- **Results (`vram_target=9600`, `chunk=1024`, `ALL_PASS=True`) — `> 1,070 tok/s` all the way to 32K**:
  - `2,048`-tok prefill: **`1,109.5 tok/s`** (`1.846s`, **`11.84x`** vs Wave 6 `93.7`), peak VRAM **`11,267.1 MiB`** (`69.1%`), **`0-DIFF=True`**.
  - `8,192`-tok prefill: **`1,099.8 tok/s`** (`7.449s`, **`5.69x`** vs Wave 7 `193.3`), peak VRAM **`11,313.1 MiB`** (`69.4%`).
  - `16,384`-tok prefill: **`1,103.3 tok/s`** (`14.851s`, **`5.11x`** vs Wave 13 `215.8`), peak VRAM **`11,349.1 MiB`** (`69.6%`), RSS `10,977.9 MiB`.
  - `32,768`-tok (`32K`) real prefill: **`1,073.6 tok/s`** (`30.521s`), peak VRAM **`11,247.1 MiB`** (`69.0%` <= 70%), RSS **`11,313.5 MiB`** (`11.05 GiB` <= 15 GiB).

### Wave 17 — 64K (`65,536`-tok) Needle-in-a-Haystack Prefill + Post-64K Strict-Cap Decode Torture Test
- **Artifact**: `benchmarks/wave17_64k_torture.json`
- **Setup**: `vram_target=9600`, `prefill_chunk=1024`, `kv_mode=host_q8`, `max_context=262144`, `pace_ms=2.2`, real `65,536`-token prompt with exact passkey needle (`KESTREL-7429-OMEGA`) buried at 50% depth (token `32,733`).
- **Results (`ALL_PASS=True`)**:
  - **64K Prefill**: **`1,034.8 tok/s`** (`63.329s`), prefill peak NVML VRAM **`10,807.1 MiB`**
  - **Post-64K Decode (`48` tok, `pace_ms=2.2`)**: **`25.39 tok/s`**, mean GPU util **`65.78%`** (`<= 70%`)
  - **64K NIAH Recall**: **`True`** (exact first-token hit `KESTREL-7429-OMEGA`)
  - **Hard Caps**: Peak global NVML VRAM **`11,291.1 MiB`** (`69.26% <= 70%`), Peak Host RSS **`12,094.1 MiB`** (`11.81 GiB <= 15 GiB`)

### Wave 18 — 320 MiB Full-256K KV Staging Cap + 128K (`131,072`-tok) NIAH Torture Test
- **Changes**: Raised `_install_fast_kv_prefill()` GDDR7 `host_q8` staging cap from `96 MiB` (`~90K` ctx) to **`320 MiB`** (`~272 MiB`/layer at full `262,144` ctx) with immediate `del k_g, v_g, ks_g, vs_g` cleanup after `orig_attend`.
- **Artifact**: `benchmarks/wave18_128k_torture.json`
- **Setup**: `vram_target=9600`, `prefill_chunk=1024`, `kv_mode=host_q8`, `max_context=262144`, `pace_ms=2.2`, real `131,072`-token prompt with exact passkey needle (`HYPERION-9183-APEX`) buried at 50% depth (token `65,500`).
- **Results (`ALL_PASS=True`)**:
  - **128K Prefill**: **`981.0 tok/s`** (`133.617s`), prefill peak NVML VRAM **`10,887.1 MiB`**
  - **Post-128K Decode (`48` tok, `pace_ms=2.2`)**: **`24.74 tok/s`**, mean GPU util **`62.73%`** (`<= 70%`)
  - **128K NIAH Recall**: **`True`** (exact first-token hit `HYPERION-9183-APEX`)
  - **Hard Caps**: Peak global NVML VRAM **`11,371.1 MiB`** (`69.75% <= 70%`), Peak Host RSS **`13,416.1 MiB`** (`13.10 GiB <= 15 GiB`)

### Wave 19 — FULL 256K (`262,144` Window) Needle-in-a-Haystack Prefill + Post-256K Strict-Cap Decode Torture Test
- **Artifact**: `benchmarks/wave19_256k_torture.json`
- **Setup**: `vram_target=9450`, `prefill_chunk=1024`, `kv_mode=host_q8`, `kv_stage_cap_mib=320`, `context_window_cap=262144` (`262,032` prompt + `48` decode + `64` headroom = exact `262,144` power-of-2 pinned slab alignment), `pace_ms=2.2`, exact passkey needle (`VALKYRIE-262K-CROWN`) buried at 50% depth (token `130,979`).
- **Results (`ALL_PASS=True`)**:
  - **FULL 256K Prefill (`262,032` tok)**: **`905.7 tok/s`** (`289.330s`), prefill peak NVML VRAM **`10,783.1 MiB`**
  - **Post-256K Decode (`48` tok, `pace_ms=2.2`)**: **`21.81 tok/s`**, mean GPU util **`52.66%`** (`<= 70%`)
  - **256K NIAH Recall**: **`True`** (exact first-token hit `VALKYRIE-262K-CROWN`)
  - **Hard Caps**: Peak global NVML VRAM **`11,267.1 MiB`** (`69.11% <= 70%`), Peak Host RSS **`13,620.2 MiB`** (`13.30 GiB <= 15 GiB`)

### Wave 20 — Zero-VRAM Session-Adaptive In-Place Hot-Expert Swapper (`+15.1%` Decode TPS, `0-DIFF`, New All-Time Decode Record)
- **Changes**:
  - Updated `serve_lamq.py` default `--vram-target-mib` to **`9450`** (guarantees `<= 70%` NVML VRAM at full `262,144` ctx without launching).
  - Added free per-layer prefill expert histogram accumulation in Wave 16's 1-sync shared grouper + 40 KB CUDA-graph-safe GPU decode expert tracker (`install_decode_expert_tracker`) + zero-VRAM in-place slab swapper (`swap_side_experts` / `adapt_model_hot_experts`) updating `slab_of`/`loc_of` in place with zero CUDA graph invalidation and `0-DIFF` parity.
  - Note: Tested SM120 QSA `splits=8, num_warps=2` override — faster on synthetic random-QSA microbench, but regressed real 64K NIAH decode (`23.61` vs `25.39 tok/s`), so reverted cleanly.
- **Artifact**: `benchmarks/wave20_decode_squeeze.json`
- **Results (`ALL_PASS=True`, `0-DIFF=True`, `vram_target=9450`)**:
  - **256-tok Coding Baseline (static knapsack)**: `49.94 tok/s` pure (`46.02` e2e), `76.97%` GPU, `10,409.1 MiB` VRAM
  - **Wave 20 Adapted Uncapped (`pace_ms=0`)**: **`57.49 tok/s` pure** (**`+15.1%`**, new all-time record!) / **`52.93 tok/s` e2e**, `75.62%` GPU, `10,449.1 MiB` VRAM, `0-DIFF=True`
  - **Wave 20 Adapted Strict-Cap (`pace_ms=2.2`)**: **`50.86 tok/s` pure** (new all-time strict-cap record!) / **`47.19 tok/s` e2e**, **`69.74%` GPU** (`<= 70%`), **`10,489.1 MiB` VRAM** (`64.3%`), `0-DIFF=True`


## Wave 21 — Standalone Zero-PyTorch Native C++/CUDA `sm_120a` Engine (`engines/blackwell_lamq/`)

Ditched the `third_party/lookatmyquant` Python/PyTorch/Triton runtime and built our own standalone zero-PyTorch C++/CUDA `sm_120a` engine (`engines/blackwell_lamq/blackwell_lamq`) from scratch:

- **Architecture & Kernels (`engines/blackwell_lamq/csrc/`)**:
  - Zero-copy mmap safetensors loader + zero-dep C++ JSON parser + pure C++ CPU `PackedQwen4EmbedCPU` & `FlashPLENgramCPU` (`3.2–3.7s` cold load, `~5.0 GiB` RSS vs `13.3 GiB` Python).
  - Full 40-layer Dual-Stream CUDA Graph (`stream` + `stream2` overlapping Shared Expert with `RTR + MoE`, and `block_inject` with `HC down_q/up_q`).
  - Fused `qwen4_hc_rmsnorm_fwht8192_sm120_kernel`, fused `down_q + silu_div(0.25)`, fused `up_q + inline RHT(256)` (`32` rows/block), warp-shuffle FWHT (`0` integer divs, `5` fewer barriers), coalesced smem-staged `LM5` (`1.0x` global traffic vs `12.8x`), fused `moe_mid_fused_sm120_kernel` (`GU RHT_out + SwiGLU + DN RHT_in`), 64-row/block `DN` MoE kernel, fused `qwen4_moe_reduce_hc_combine_sm120_kernel`, and GQA-8 Split-K Coalesced `int4` QSA Attention (`qwen4_qsa_attend_gqa8_splitk_kernel`, 8x less KV traffic, zero context-length creep).
  - Pointer-table hybrid VRAM/UVA MoE (`rtr4`-first, `65/35` `gu`/`dn` split) with pinned async zero-VRAM live hot-expert swapping (`~90.5%` live VRAM hit rate).
  - Grouped multi-token prefill MoE (`lamq_moe_ptr_rtr_grouped_sm120_kernel`, 16 tokens/expert read) + thin OpenAI server `engines/blackwell_lamq/tools/serve_blackwell_lamq.py`.
- **Verified RTX 5070 Ti Results (256-tok coding decode, `benchmarks/wave21_blackwell_lamq_native.json`)**:
  - **Uncapped**: **`85.43 tok/s` pure** (`77.13 tok/s` e2e, `3.85s` load, `10110.0 MiB` / `62.01%` NVML VRAM, `50.34%` GPU util, `5.09 GiB` RSS) — **`+48.6%` over Wave 20 Python (`57.49 tok/s`)!**
  - **Strict-Cap (`<=70%` NVML VRAM & `<=70%` GPU util, `--pace-ms 0.0`)**: **`85.43 tok/s` pure** (`77.13 tok/s` e2e, `10110.0 MiB` / `62.01%` VRAM, `50.34%` GPU util, `5.09 GiB` RSS, `PASS=True`) — beating Wave 20 strict-cap (`50.86 tok/s` pure / `47.19` e2e)!

## Wave 22 — Unified `zako` Native Engine (LAMQ 262K + Cyber Q4_K_M 131K)

- **Unified Architecture (`engines/zako/`)**: Replaced legacy `engines/blackwell_lamq/`, `engines/blackwell_q4km/`, and `engines/lamq_blackwell/` with a single zero-PyTorch native `sm_120a` engine **`zako`** (`zako` auto-detecting CLI dispatcher + `zako-lamq` + `zako-cyber` + `tools/serve_zako.py`).
  - Auto-detects `manifest.json` (LAMQ 262K/32K) vs `.q4iq` (Cyber Q4_K_M 131K/16K), auto-maps unified flags (`--model`, `--prompt-ids`, `--max-tokens`), and auto-attaches sibling `.gguf` PLE + `profiles/expert_profile_q4ep.bin` on Cyber.
- **LAMQ Wave 22 Optimizations (`engines/zako/csrc/lamq/`)**:
  - Dual-stream `GDN` (`z + a + b` on `stream2` overlapped with `qkv + conv1d` on `stream1`) and dual-stream `FA` (`k + v + idx_qk` on `stream2` overlapped with `q_proj + q_norm_rope` on `stream1`) for `T==1`.
  - Batched per-side `adapt_hot_experts` (1 sync/side instead of 1,070 per-swap syncs; adapt overhead cut `300 ms -> 202 ms`).
  - 1-launch `qwen4_replicate_emb_kernel` + BF16 Tensor-Core `cublasGemmEx` MoE prefill (`c >= 4`, zero extra VRAM via `d_w_dequant` partitioning).
  - Raised default `--vram-target-mib 12000` (landing at `10,960 MiB` = `67.23%` real NVML VRAM <= `70%` cap) and removed `--use_fast_math` on `zako-lamq` for exact IEEE math.
- **Verified Results (`benchmarks/wave22_zako_unified.json`)**:
  - **LAMQ Coding 256-tok Decode**: **`87.77 tok/s` pure** (`91.02 tok/s` peak bucket) / **`82.06 tok/s` e2e**, `92.8%` MoE VRAM hit, `10,960 MiB` (`67.23%`) NVML VRAM, `51.39%` GPU util, `4.34 GiB` RSS — **`ALL_PASS=True`**.
  - **LAMQ Prefill**: **`352.4 tok/s` GPU (`341.3` e2e)** at 2K (`1.79x` vs Wave 21's `197.4 tok/s`, `97.4%` MoE VRAM hit), **`322.1 tok/s` GPU (`318.4` e2e)** at 8K (`98.0%` MoE VRAM hit), `10,962 MiB` (`67.24%`) NVML VRAM.
  - **Cyber Q4_K_M (Strict Cap)**: **`65.4 tok/s` greedy nospec**, **`130.6 tok/s` DFlash2** (`avg_accept=4.714`), **`64/64` exact match (`0-DIFF PASS`)**, `10,232 MiB` (`62.76%`) NVML VRAM, `20.56%` GPU util, `12.10 GiB` RSS, `12` CPU threads — **`ALL_PASS=True`**.
