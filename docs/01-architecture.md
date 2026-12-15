# Architecture (`v0.1.0`)

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#memory) explains memory hierarchy, hardware contracts and adaptive verification. This technical document retains its original measurement scope.

Zako has three native inference backends. The HTTP server routes models to persistent native workers and serves the browser chat on the same endpoint (default port 8989).

| Backend | Model family | Hardware |
| --- | --- | --- |
| `zako-core` | Qwen4, packed GGUF | sm_86, sm_120a, sm_121a |
| `zako-lamq14` | Qwen4, native LAMQ14 weights | sm_120a |
| `zako-gemma4` | Gemma 4 26B-A4B, NVFP4 | GB10 measured; other targets require validation |

The two Qwen tracks share memory contracts and speculative verification machinery. Gemma has its own kernels and assistant MTP path; do not infer identical certification coverage. The diagram below describes the original Qwen dispatcher. See [GB10 research](07-gb10-sm121a-dgx.md) for native Gemma measurements and the dual-model router.

```text
+-------------------------------------------------------------------------+
|  zako (engines/zako/csrc/zako_main.cpp)                                 |
|  Inspects --backend / --model -> execv(zako-core | zako-lamq14)         |
+------------------------------------+------------------------------------+
                 +-------------------+-------------------+
                 v                                       v
+-------------------------------------+ +---------------------------------+
|  zako-core (csrc/core/)             | |  zako-lamq14 (csrc/lamq14_sm120)|
|  - engine_iq.cu (sm_86/120a/121a)   | |  - zako_lamq.cu (sm_120a only)  |
|  - kernels_iq_sm86.cuh (QSA/GDN/TC) | |  - lamq_kernels_sm120.cuh       |
|  - kernels_iq_w4.cuh (S8TC/BF16-TC) | |  - lamq_moe_ptr_sm120.cuh       |
|  - kernels_lamq_sm86.cuh (TF32 MoE) | |  - qwen4_ops_sm120.cuh          |
|  - cpu_cold_moe.hpp (x86_64/aarch64)| |  - lamq_dflash2_sm120.cuh       |
|  - engine_contracts.hpp (hard caps) | |  - safetensors_mmap.hpp         |
+-------------------------------------+ +---------------------------------+
```

## Repository boundaries

The native engine owns inference and hardware constraints; Python owns serving and model lifecycle. Keep these boundaries explicit instead of adding generic framework layers.

| Area | Responsibility |
| --- | --- |
| `engines/zako/csrc/` | Native kernels, model formats, allocation contracts and GPU execution. |
| `engines/zako/tools/model_registry.py` | Checkpoint identities, formats and hardware-profile selection. |
| `engines/zako/tools/serve_zako.py` | Stable CLI, process composition, model-pool wiring and compatibility exports. |
| `engines/zako/tools/zako_serving/` | Serving domains and transport adapters (see below). |
| `scripts/` and `benchmarks/` | Evaluation, reproduction, tuning and developer commands; not runtime dependencies. |
| `profiles/` | Explicit hardware budgets and routing data. |
| `tests/` | Contract, regression and integration tests. |
| `docs/`, `techniques/` | Canonical documentation, experiments and historical receipts. |
| `website/` | Documentation presentation, generated from canonical sources. |

### Serving modules

| Module | Owns |
| --- | --- |
| `configuration.py` | Hardware discovery, model resolution and engine command construction. |
| `conversation.py` | Message normalization, tokenizers, tool-call parsing and incremental decoding. |
| `telemetry.py` | Native DONE extras, usage accounting, cache provenance and metrics. |
| `native.py` | Subprocess lifecycle, stdin protocol, cancellation and resource observation. |
| `service.py` | Admission control, runtime state, model pool routing and request policy. |
| `http_adapter.py` + `web/` | HTTP/SSE endpoints, API envelopes and browser client. |

Dependency direction: the CLI assembles components; HTTP calls the serving service; the service uses conversation, telemetry and native transport. Native transport uses telemetry. Configuration, conversation and telemetry never import HTTP or the composition root. Concrete components are injected at construction; no container, service locator or speculative abstraction is required.

Keep behavior changes separate from file moves. Use the existing native contracts and protocol rather than reproducing their rules in the UI. Verify with the CPU contracts, Python tests and documentation build before changing kernel behavior. Historical benchmark and provenance reports describe the recorded revision; their original paths and measurements are not rewritten by refactoring.

## 1. Hardware Contracts (`engine_contracts.hpp` & `hw_detect.hpp`)

`HardwareProfile::detect(vram_total_mb, getenv("ZAKO_PROFILE"))` resolves the active profile (`rtx3050-6gb`, `rtx5070ti-16gb`, or `gb10-30gb`) before allocating GPU or host buffers. Unsupported compute capabilities (`< sm_80`), unknown `ZAKO_PROFILE` overrides, and context overflows fail closed.

| Contract | `rtx3050-6gb` (`sm_86`) | `rtx5070ti-16gb` (`sm_120a`) | `gb10-30gb` (`sm_121a`, DGX Spark) |
| :--- | :---: | :---: | :---: |
| Host architecture | `x86_64` | `x86_64` | `aarch64` (Grace CPU) |
| Default context / output | `262,144` / `32,768` | `262,144` / `32,768` | `262,144` / `32,768` |
| Pinned CPU threads | `<= 8` | `<= 12` | `<= 8` |
| Host RSS cap | `<= 10,000 MiB` | `<= 10,000 MiB` (`7,896.1 MiB` peak) | Combined pool `<= 30,720 MiB` (`<= 30 GiB`) |
| VRAM cap | `<= 5,050 MiB` (`4.60 GiB` ledger / `4.90 GiB` `nvidia-smi`, `<= 5.69 GiB`) | `<= 11,412 MiB` (`70%` NVML; `11,082.4 MiB` peak @ `--vram-target-mib 11000`) | Combined unified VRAM+RAM `<= 30,720 MiB` (`29,137.0` / `29,873.1 MiB` verified) |
| Discrete PCIe staging | Enabled (UVA) | Enabled (UVA) | Disabled (zero discrete PCIe staging) |
| KV cache precision | `int8` / `int4` (zero-copy UVA overflow) | `q8_0` (Two-Tier VRAM + UVA) | `int8` (`2.66 GiB` at `256K`, unified) |
| Speculative parity | `128/128 0-DIFF` greedy + exact `T>0` rejection | `0-DIFF` greedy + exact `T>0` rejection | `128/128 0-DIFF` greedy + exact `T>0` rejection |

`SpeculativeStateGuard` and `--self-test-rollback` verify bit-exact restoration of GDN recurrent/conv buffers, PLE conv states, KV scales, and QSA compressed keys after speculative rejection.

## 2. Three-Tier Memory Hierarchy, `io_uring` PLE & Prefill Fusion

Qwen4-35B-A3B comprises 40 layers (30 Gated DeltaNet + 10 Sparse Full Attention QSA-Top2048), 10,240 routed MoE experts (`256`/layer, top-8 active), `248,320`-row BF16 embeddings, and a Per-Layer Embedding (PLE) table (`10.73 GiB` `IQ4_NL` or `14.31 GiB` `Q5_1` for `Swift-Qwen4-35B-A3B` `Q5_K_M`, auto-detected).

| Tier | Medium | `zako-core` (RTX 3050 6 GB) | `zako-lamq14` (RTX 5070 Ti 16 GB) | `zako-core` (DGX Spark `gb10-30gb`) |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | **GPU VRAM / Unified** | Dense weights (`2.52 GiB`), DFlash2 (`159 MiB` VRAM), QSA keys, hot routed experts (`4.60 GiB` ledger / `4.90 GiB` `nvidia-smi`) | Dense weights, DFlash2 (`172.9 MiB`), routing-sorted hot MoE (`58.3–70.2%` VRAM; `95.6%` HIT via `lamq14_routing.bin`), `64K` hot Q8 KV (`<= 11,412 MiB`) | `swift_q5km.q4iq` (`10,240/10,240` = 100% VRAM experts in `nospec`/`lookup`), `256K` `int8` KV (`2.66 GiB`), + `dflash2_q4.q4iq` (`403 MiB`) within `29,137.0` / `29,873.1 MiB <= 30,720 MiB` |
| **Tier 2** | **Pinned UVA RAM** | Warm routed experts (`~7.56 GiB` over PCIe Gen4 x8), 0-VRAM DFlash2 UVA codebooks, 256K zero-copy UVA `int4`/`int8` KV | Spill MoE experts + `>64K..256K` Two-Tier UVA `q8_0` KV + bounded `<= 512 MiB` prefix cache | Bypassed (coherent unified memory, zero discrete PCIe staging) |
| **Tier 3** | **Direct NVMe SSD** | `embed_tokens`, PLE (`io_uring` `O_DIRECT` / `pread`), and cold MoE experts fetched on 8 CPU threads | `embed_tokens` and PLE via mmap/direct reads without bloating RSS | `embed_tokens` + `14.31 GiB` `Q5_1` PLE (or `10.73 GiB` `IQ4_NL`) streamed via zero-dep Linux `io_uring` QD=32 `O_DIRECT` (`37.3×` faster NVMe reads, `~0 GiB` RAM, `<= 8` CPU threads) |

- **Zero-VRAM Union-KV Staging & Wave 17–18 Prefill (`sm_120a`):** During long-context prefill (`32K–256K`), `zako-lamq14` reuses its unused `32 MiB` `d_w_dequant` buffer to stage contiguous UVA KV writes (`+53–99%` 32K–128K prefill). Wave 17 adds a custom Blackwell grouped BF16 Tensor-Core MoE prefill GEMM (`3,056.8–3,084.5 tok/s` diverse / `3,544.0 tok/s` homo at 16K), and Wave 18 eliminates the `+DFlash2` prefill tax via streaming BF16-TC tap accumulation and `0-MiB` `d_logits` aliasing (`1,503.2` 1K, `2,316.5` 4K, `2,536.5` 16K or `3,303.6` @ `ZAKO_PF_CHUNK=4096`).
- **GB10 `sm_121a` Prefill Fusion (`zako-core`):** Precomputed RoPE LUT (`4.5×`), fused `hc_up` BF16-TC + 4-stream mix (`1.85×`, `-5.12 GB` traffic), vectorized GDN prefill, and zero-dep Linux `io_uring` QD=32 `O_DIRECT` PLE (`37.3×` faster NVMe reads) lift 2K prefill (`B=2044`) to `4,149.8 tok/s` cold PLE / `4,248.4 tok/s` warm PLE (`nospec`), `3,935.3 tok/s` (`lookup`), and `3,697.3 tok/s` (`hybrid`).
- **0-VRAM FP64 RoPE:** Long-context rotary embeddings (`262,144` positions) are computed on the fly in FP64 (with `INV_FREQ_64` LUT + FP64 range reduction on `sm_121a`) without storing a large position table in VRAM.
- **Parity-Exact Batched `B>1` Kernels (`930b98a`):** Small-N BF16 `B>1` projections route through `k_bf16_mmv_batched<8>`, and Layer 1 PLE (`w_ple_key`/`w_ple_val`) plus `compute_output_hc_hidden` (`w_out_hc_down`/`w_out_hc_up`) quantize to exact `is_s8tc` INT8-TC, eliminating all `B=1` vs `B>1` parity splits (`128/128 0-DIFF` on both `sm_86` and `sm_121a`, `+10–18%` faster).

## 3. Hybrid Speculative Decode (`T=0` & `T>0`) & `AdaptiveSpecCostModel`

Both `zako-core` and `zako-lamq14` run a single verification pipeline merging two drafters under `0-DIFF` greedy parity and **distribution-exact `T>0` rejection sampling** (`min(1, p/q)` acceptance + Leviathan residual sampling `(p - q)_+ / Z`, with no silent greedy fallback for nonzero temperature, `top_p`, `top_k`, `min_p`, or `think_temperature` `</think>` `248069` phase-split):

- **DFlash2 Block Drafter:** 5-layer quantized drafter conditioned on target hidden taps at layers `{20, 24, 28, 32, 36}`.
  - `sm_120a` (`zako-lamq14`): `models/DFlash2/dflash2_m4_coding_v4.q4iq` (distilled from `zako-lamq14`).
  - `sm_121a` (`zako-core`, GB10): `models/DFlash2/dflash2_q4.q4iq` (`403 MiB` unified).
  - `sm_86` (`zako-core`, 6 GB): `models/DFlash2/dflash2_q4.q4iq` (`402 MiB` file, `159 MiB` VRAM + 0-VRAM UVA codebooks; `40.5 tok/s` `dflash`, `40.0 tok/s` `hybrid`, `46.0 tok/s` `T>0` sampled `hybrid`).
- **Fused GPU Top-32 `T>0` Verify (`0.0 MiB` Extra VRAM):** Eliminates duplicate full-vocab LM-head passes, `8 MB` FP32 D2H transfers, and CPU heap scans on sampled verify steps. `zako-core` (`e89c059`) fuses 1-pass coalesced INT8-TC `k_lmhead_packed_topk32_stage1` + `k_lmhead_topk32_stage2_iq` inside `T>0` verify CUDA graphs (partials alias dead `d_phase_arena`, writing `1 KB` sorted Top-32 directly into zero-copy mapped `PinnedStepIO` for `sample_from_topk`); `zako-lamq14` (`df21a1f`) fuses L2-hot tiled BF16-TC Top-32 (`qwen4_logits_tile_topk32_update_sm120_kernel`, `STACK:0 LOCAL:0`) inside `graph_ver_t4_topk32` / `graph_ver_t8_topk32`.
- **Periodic / Suffix N-Gram (`O(1)` 4-gram index):** Matches prompt and output spans up to `B <= 256` tokens, amortizing one PCIe/LPDDR5X MoE sweep over large verbatim copies.
- **`AdaptiveSpecCostModel` (`engine_contracts.hpp`):** Tracks unbiased acceptance MLE and measured verification latency to pick verify width (`T=4/6/8` or lookup) dynamically, eliminating verify regressions on low-acceptance novel code (`0` regressions across all 8 practical workloads on both discrete GPUs).

## 4. Multi-Session Prefix Cache, Zero-Stall SSE & Production Server (`e7bb2f0`..`961d64e`)

- **Bounded Prefix Cache (`<= 512 MiB` Host RAM, `0` VRAM) + `PrefixCacheTracker` LRU:** Snapshots full GDN/PLE/KV/QSA/DFlash state at `prompt_len - 1` (`64K` prefix-cached prefill reaches `409,453.9 tok/s` / `0.157s` on `sm_120a`). `serve_zako.py` tracks multi-session LRU state (`ZAKO_PREFIX_CACHE_SESSIONS=8`), reports OpenAI-compatible `usage.prompt_tokens_details.cached_tokens` (both sync and SSE `stream_options.include_usage`), and exposes `/health` `prefix_cache` telemetry.
- **Incremental `<tool_call>` SSE Streaming (`StreamingToolCallParser`, `d22f090`) & Keepalives:** Streams tool-call parameter deltas incrementally as JSON-escaped chunks with schema-aware coercion for non-string types, and emits periodic `: keepalive` SSE comments every `>= 2.0s` during long prefill or reasoning spans, eliminating multi-second client stalls.
- **Official Qwen4 Sampling & Cooperative `CANCEL`:** Defaults to Qwen4 Thinking (`1.0 / 0.95 / 20 / pres=0.0`) and Non-Thinking (`0.7 / 0.80 / 20 / pres=1.5`, with explicit `temperature=0` preserving `0-DIFF` greedy). Mid-stream client disconnect sends cooperative `CANCEL` over stdin to both `zako-core` and `zako-lamq14`, preserving warm KV with `engine_restarts=0`. Production deployment uses `deploy/zako-serve.service` (`105+` pytest).

## 5. Hardware Capability Detection & Verification Status (`v0.1.0`)

- **Hardware Classification:** [`engines/zako/csrc/include/hw_detect.hpp`](../engines/zako/csrc/include/hw_detect.hpp) classifies GPUs into `AMPERE_SM86_DISCRETE`, `BLACKWELL_SM120_DISCRETE`, `GB10_UNIFIED_MEMORY`, and `GENERIC_CUDA`, disabling discrete PCIe staging when coherent unified memory is available (`integrated || (pageable_memory_access && sm >= 120)`).
- **Verified Live on All Three Silicon Targets (`sm_86`, `sm_120a`, `sm_121a`):**
  - **`sm_121a` (DGX Spark `gpu-node-1`, `aarch64`):** `Swift-Qwen4-35B-A3B-Q5_K_M` + `DFlash2` live-verified at `256K` context / `32K` output inside `<= 30,720 MiB` (`29,137.0` / `29,873.1 MiB`), `4,149.8–4,248.4 tok/s` 2K prefill, `98.1–160.4 tok/s` `hybrid` `T=0` (`128/128 0-DIFF`), `86.8 tok/s` at 22.4K `T>0` `hybrid`, `104.7–105.9 tok/s` with `think_temp=0.7`, and 64K/128K NIAH PASS.
  - **`sm_120a` (FTC RTX 5070 Ti 16 GB):** 6/6 release gates PASS, Wave 18 `1,503.2–3,303.6 tok/s` `+DFlash2` prefill, `3,056.8–3,544.0 tok/s` 16K no-DFlash2, `153.5–337.1 tok/s` `HYBRID` `T=0`, `81.9–234.5 tok/s` `T>0`, `4/4 test-gpu` PASS, `STACK:0 LOCAL:0`.
  - **`sm_86` (Nightcord RTX 3050 6 GB):** 6/6 release gates PASS, `930b98a` `128/128 0-DIFF`, DFlash2 inside 6 GB (`40.5 tok/s` `dflash`, `40.0 tok/s` `hybrid`, `46.0 tok/s` `T>0` via fused GPU Top-32 verify, `4.60 GiB` ledger / `4.90 GiB` `nvidia-smi`), 24K NIAH PASS (`228` pf / `29.9` dec), `4/4` CPU tests PASS.
  - **`zako-gemma4` (`sm_121a` / `sm_120a` / `sm_86`, isolated in `engines/zako/csrc/gemma4/`):** Native NVFP4 + FP8 KV + on-load Q4_0 tied LM-head + cuBLAS FA2 prefill + `Gemma4AssistantDrafter` (`gamma=4`, `0/64 DIFF`) engine for `Gemma-4-26B-A4B-IT-NVFP4`, reaching **`70.4 tok/s`** `nospec` and **`87.5–101.3 tok/s`** `hybrid` on GB10 (`HOST=0.0.0.0 PORT=8989 TRACK=dgx-dual ./scripts/launch.sh`).
- **Out-of-Scope for `v0.1.0`:** Independent third-party LLM engine baseline on identical hardware.
