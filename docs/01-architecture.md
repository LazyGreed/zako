# Architecture

Zako separates native model execution from HTTP serving and cluster scheduling.

## Request path

```text
Client (browser / OpenAI API)
  -> Gateway: authentication, capacity routing, usage accounting
  -> Worker: tokenizer, model lifecycle, prefix cache, streaming
  -> Native CUDA backend: prefill, KV cache, decode, sampling
```

Standalone serving bypasses the gateway. Cluster workers own independent model instances; this is request routing, not tensor or pipeline parallelism across hosts.

## Execution and resource contracts

- Qwen and Gemma use model-specific native C++/CUDA backends.
- Prefill consumes input tokens; autoregressive decode produces output tokens. Speculation proposes tokens using DFlash2 or Gemma MTP and verifies them against the target.
- KV and expert residency depend on the backend, precision, hardware and configured limits. A configured context limit is not proof that every concurrent session can occupy it.
- Prefix caching reuses matching token prefixes; cache state is volatile. Account state and usage are handled separately by the gateway.
- APX selects supported precision paths, including Blackwell FP8/NVFP4 and GPU sampling. Do not assume the same kernel path on Ampere.
- The gateway routes requests according to model availability, capacity, context budget and health. Saturation can produce HTTP 429 rather than oversubscription.

## Implementation reference

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#memory) explains memory hierarchy, hardware contracts and adaptive verification. This technical document retains its original measurement scope.

Zako has three native inference backends. The HTTP server routes models to persistent native workers and serves the browser chat on the same endpoint (default port 8989).

| Backend | Model family | Hardware |
| --- | --- | --- |
| `zako-core` | Qwen4, packed GGUF | sm_86, sm_120a, sm_121a |
| `zako-lamq14` | Qwen4, native LAMQ14 weights | sm_120a |
| `zako-gemma4` | Gemma 4 26B-A4B, NVFP4 | GB10 measured; other targets require validation |

The two Qwen tracks share memory contracts and speculative verification machinery. Gemma has its own kernels and assistant MTP path; do not infer identical certification coverage. The diagram below describes the original Qwen dispatcher. See [GB10 research](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/07-gb10-sm121a-dgx.md) for native Gemma measurements and the dual-model router.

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

The native engine owns inference and hardware constraints; Rust (`zako-fe` and `zako-worker`) owns HTTP/SSE serving, cluster scheduling, and model lifecycle over the `ZKIP` Unix domain socket (`--ipc-uds`). Keep these boundaries explicit instead of adding generic framework layers.

| Area | Responsibility |
| --- | --- |
| `engines/zako/csrc/` | Native kernels, model formats, allocation contracts and GPU execution. |
| `engines/zako/tools/model_registry.py` | Checkpoint identities, formats and hardware-profile selection. |
| `services/zako-fe/` | Rust HTTP/SSE gateway, RBAC, web console, and PD/radix router (`zako-fe`). |
| `services/zako-worker/` | Rust multi-model inference worker over `ZKIP` UDS (`zako-worker`). |
| `services/zako-pack/` | Pure-Rust offline weight packer CLI for `.g4fp4`, `.g4as`, `.g4vis`, and `.q4iq` (`zako-pack`). |
| `engines/zako/tools/zako_serving/` | Static web UI assets (`web/`), native engine/conversation/multimodal/telemetry helpers. |
| `scripts/` and `benchmarks/` | Evaluation, reproduction, tuning and developer commands; not runtime dependencies. |
| `profiles/` | Explicit hardware budgets and routing data. |
| `tests/` | Contract, regression and integration tests. |
| `docs/`, `techniques/` | Canonical documentation, experiments and historical receipts. |
| `website/` | Documentation presentation, generated from canonical sources. |

### Serving modules

| Component | Owns |
| --- | --- |
| `services/zako-fe/` | Rust HTTP/SSE gateway, RBAC, session/API-key auth, web console (`/admin`, `/account`, `/chat`, `/docs`), protocol translation, PD/radix routing, and batched SQLite WAL usage accounting. |
| `services/zako-worker/` | Rust multi-model inference worker, `ModelPool` lifecycle (`pin`, `lazy_load`, `idle_timeout_sec`), tokenizer/chat-template handling, prefix-cache tracking, and streaming SSE. |
| `services/zako-ipc/` | Binary `ZKIP` Unix domain socket (`--ipc-uds`) framing between `zako-worker` and native C++/CUDA engine subprocesses (`ADD`, `CANCEL`, token/metric frames). |
| `services/zako-mm/` | Rust multimodal preprocessing (Gemma 4 vision patchify, `ZKVI` SHM payloads, token expansion, and WAV/STT). |
| `services/zako-pack/` | Pure-Rust offline weight packer CLI (`gemma4-nvfp4`, `gemma4-assistant`, `gemma4-vision`, `q4iq-*`, `verify`). |
| `engines/zako/tools/zako_serving/web/` | Static web console and chat UI assets served by `zako-fe`. |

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

- **Bounded Prefix Cache (`<= 512 MiB` Host RAM, `0` VRAM) + `PrefixCacheTracker` LRU:** Snapshots full GDN/PLE/KV/QSA/DFlash state at `prompt_len - 1` (`64K` prefix-cached prefill reaches `409,453.9 tok/s` / `0.157s` on `sm_120a`). `zako-worker` tracks multi-session LRU state, reports OpenAI-compatible `usage.prompt_tokens_details.cached_tokens` (both sync and SSE `stream_options.include_usage`), and exposes `/health` `prefix_cache` telemetry.
- **Incremental `<tool_call>` SSE Streaming (`StreamingToolCallParser`, `d22f090`) & Keepalives:** Streams tool-call parameter deltas incrementally as JSON-escaped chunks with schema-aware coercion for non-string types, and emits periodic `: keepalive` SSE comments every `>= 2.0s` during long prefill or reasoning spans, eliminating multi-second client stalls.
- **Official Qwen4 Sampling & Cooperative `CANCEL`:** Defaults to Qwen4 Thinking (`1.0 / 0.95 / 20 / pres=0.0`) and Non-Thinking (`0.7 / 0.80 / 20 / pres=1.5`, with explicit `temperature=0` preserving `0-DIFF` greedy). Mid-stream client disconnect sends cooperative `CANCEL` over the `ZKIP` Unix domain socket (`--ipc-uds`) from `zako-worker` to native engines (`zako-core`, `zako-lamq14`, `zako-gemma4`), preserving warm KV with `engine_restarts=0`. Production deployment uses `deploy/zako-fe.service` and `deploy/zako-worker.service`.

## 5. Hardware Capability Detection & Verification Status (`v0.1.0`)

- **Hardware Classification:** [`engines/zako/csrc/include/hw_detect.hpp`](../engines/zako/csrc/include/hw_detect.hpp) classifies GPUs into `AMPERE_SM86_DISCRETE`, `BLACKWELL_SM120_DISCRETE`, `GB10_UNIFIED_MEMORY`, and `GENERIC_CUDA`, disabling discrete PCIe staging when coherent unified memory is available (`integrated || (pageable_memory_access && sm >= 120)`).
- **Verified Live on All Three Silicon Targets (`sm_86`, `sm_120a`, `sm_121a`):**
  - **`sm_121a` (GB10 host, `aarch64`):** `Swift-Qwen4-35B-A3B-Q5_K_M` + `DFlash2` live-verified at `256K` context / `32K` output inside `<= 30,720 MiB` (`29,137.0` / `29,873.1 MiB`), `4,149.8–4,248.4 tok/s` 2K prefill, `98.1–160.4 tok/s` `hybrid` `T=0` (`128/128 0-DIFF`), `86.8 tok/s` at 22.4K `T>0` `hybrid`, `104.7–105.9 tok/s` with `think_temp=0.7`, and 64K/128K NIAH PASS.
  - **`sm_120a` (RTX 5070 Ti 16 GB):** 6/6 release gates PASS, Wave 18 `1,503.2–3,303.6 tok/s` `+DFlash2` prefill, `3,056.8–3,544.0 tok/s` 16K no-DFlash2, `153.5–337.1 tok/s` `HYBRID` `T=0`, `81.9–234.5 tok/s` `T>0`, `4/4 test-gpu` PASS, `STACK:0 LOCAL:0`.
  - **`sm_86` (RTX 3050 host, 6 GB):** 6/6 release gates PASS, `930b98a` `128/128 0-DIFF`, DFlash2 inside 6 GB (`40.5 tok/s` `dflash`, `40.0 tok/s` `hybrid`, `46.0 tok/s` `T>0` via fused GPU Top-32 verify, `4.60 GiB` ledger / `4.90 GiB` `nvidia-smi`), 24K NIAH PASS (`228` pf / `29.9` dec), `4/4` CPU tests PASS.
  - **`zako-gemma4` (`sm_121a` / `sm_120a`, isolated in `engines/zako/csrc/gemma4/`):** Native NVFP4 + FP8 KV + on-load Q4_0 tied LM-head + cuBLAS FA2 prefill + `Gemma4AssistantDrafter` (`gamma=4`, `0/64 DIFF`) engine for `Gemma-4-26B-A4B-IT-NVFP4`, reaching **`70.4 tok/s`** `nospec` and **`87.5–101.3 tok/s`** `hybrid` on GB10 (`HOST=0.0.0.0 PORT=8989 TRACK=dgx-dual ./scripts/launch.sh`).
- **Out-of-Scope for `v0.1.0`:** Independent third-party LLM engine baseline on identical hardware.

## Kernel and cache reference

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#speculation) explains how optimization mechanisms interact, with evidence and limitations. This technical document retains its original measurement scope.

`zako` (`v0.1.0`) achieves its throughput and memory budgets by combining hardware-specific CUDA kernels, zero-spill quantization math, dead-arena VRAM aliasing, distribution-exact speculative decoding, and zero-stall HTTP/SSE serving. Every technique below is verified against `4/4` unit/GPU tests, `0-DIFF` greedy parity (`T=0`), and per-profile memory caps in `engine_contracts.hpp`.

### Technique Map Across Hardware Profiles

| Domain | Core Technique | Primary Target | Verified Impact |
| :--- | :--- | :--- | :--- |
| **Quantization & Dequant** | `.q4iq` (`Q4_K_M`/`Q5_K_M`) & `LAMQ-14.7GB` (`NVFP4R` + `FMT_LM5` + FWHT) | All / `sm_120a` | `0` spills (`STACK:0 LOCAL:0`), `11.08 GiB` / `11.41 GiB` VRAM on 16 GB |
| **Memory & Zero-Extra-VRAM** | 3-tier MoE residency, `io_uring` `O_DIRECT` PLE, `0-MiB` arena aliasing | All | `4.60 GiB` (`sm_86`), `29.9 / 30.0 GiB` unified (`sm_121a`), `0.0 MiB` Top-32 overhead |
| **Prefill Kernels** | Blackwell Grouped-GEMM MoE (`sm_120a`), native BF16-TC + attn fusion (`sm_121a`) | `sm_120a` / `sm_121a` | `3,085 tok/s` (16K `sm_120a`), `4,248 tok/s` (2K `sm_121a`) |
| **Decode Fusion & Graphs** | PLE-split CUDA Graphs, Wave 16D–16G GDN/HC/FWHT fusions, `need_hi` GEMV | All | `153–337 tok/s` (`sm_120a`), `98–160 tok/s` (`sm_121a`), `40.5–84.7 tok/s` (`sm_86`) |
| **Long Context (256K)** | QSA-Top2048 sparse attention + `INT8` / UVA `INT4` KV cache + 4/8-tok tiling | All | `262,144` ctx / `32,768` out; NIAH pass at 24K (`sm_86`), 64K (`sm_120a`), 128K (`sm_121a`) |
| **Speculative Decode** | DFlash2 (`K=7`) + n-gram lookup, `AdaptiveSpecCostModel`, parity-exact `B>1` | All | `128/128 0-DIFF` (`T=0`), distribution-exact `T>0` rejection sampling |
| **Fused GPU Top-32 Verify** | 1-pass INT8-TC LM-head Top-32 writing `1 KB` into mapped `PinnedStepIO` | All | `sm_86` `T>0` `37.0 → 46.0 tok/s` (`+24.3%`); DGX `86.8` / `104.7 tok/s` |
| **Serving & Streaming** | `<= 512 MiB` LRU prefix cache, `StreamingToolCallParser`, `: keepalive`, `CANCEL` | Server | `409.5K tok/s` cached 64K prefill, zero SSE stalls, scale-to-zero |

---

### 1. Quantization, Weight Packing & Zero-Spill Dequantization

- **Flat `.q4iq` Binary Format (`zako-pack`, `pack_q4km.py`, `pack_lamq_experts.py`)**: Packs GGUF `Q4_K_M`, `Q5_K_M`, split `gate`/`up` `AD-Q4-NoMTP` (`Q4_K`/`Q5_K`), and `Q5_1` PLE tensors into 64-byte page-aligned flat layouts consumable directly by CUDA kernels and `O_DIRECT` readers without runtime parsing overhead.
- **Gemma 4 Multimodal Vision Pack (`.g4vis`, `ZKG4VIS1`)**: `zako-pack gemma4-vision` extracts the Gemma 4 vision tower and multimodal projector into a 64-byte-aligned `.g4vis` checkpoint loaded by `zako-gemma4 --vision <path>`, paired with `zako-mm` patchify and `ZKVI` shared-memory transport.
- **`LAMQ-14.7GB` (`NVFP4R` + `FMT_LM5` + FWHT, `zako-lamq14`)**: Uses Fast Walsh-Hadamard Transform rotations (`FWHT512`, `FWHT2048`, `FWHT4096`) with `NVFP4R` vectorized dequantization (Wave 16C) and `FMT_LM5` fused HC-tail kernels to fit 35B-A3B inside `11.08 GiB` VRAM on RTX 5070 Ti (`sm_120a`).
- **Zero-Stack Register Discipline (`STACK:0 LOCAL:0`)**: Eliminates local/stack spills in `Q4_K`/`Q5_K` (`ba3db2d`), TF32 Trellis MoE (`c95756d`), and every `zako-lamq14` kernel (Waves 16B–16C), keeping hot inner loops strictly in registers.
- **`need_hi` Conditional Bit Decode (`cf144dd`, `e8284f1`)**: Skips high-bit unpack work in `T=1` MoE gate/up/down and dense GEMV paths when scales/blocks do not require it, paired with `2-row-parallel` `N_DIM=512` batch dequantization (Wave 16G).

### 2. Memory Hierarchy, Dead-Arena Aliasing & `io_uring` PLE

- **Hard Hardware Contracts (`engine_contracts.hpp` & `hw_detect.hpp`)**: Enforces compile- and runtime caps per GPU family — `<= 5.69 GiB` VRAM (`sm_86`), `<= 11,412 MiB` VRAM + `<= 10,000 MiB` RSS (`sm_120a`), and `<= 30,720 MiB` combined unified memory (`sm_121a`) with fixed OpenMP thread caps (`OMP_NUM_THREADS=12` on `sm_120a`, `8` on `sm_121a`).
- **Three-Tier MoE Residency**: Places hot routed experts in VRAM, warm experts in pinned host RAM / UVA (with `T=1` DN UVA→L2 prefetch on `sm_120a`, `cf144dd`), and cold experts/PLE on `O_DIRECT` NVMe. On DGX Spark GB10 (`sm_121a`), `100%` of routed experts stay VRAM-resident (`ba3db2d`).
- **Batched `io_uring` `O_DIRECT` PLE Streaming (`8864719`) & Two-Pass NVMe Overlap (`sm_86`)**: Replaces blocking pread loops with batched asynchronous `io_uring` `O_DIRECT` reads for per-layer embeddings (`PLE`), overlapping NVMe I/O with GPU compute.
- **`0.0 MiB` Dead-Arena VRAM Aliasing (`e89c059`, `a4dcc0e`)**: Reuses non-overlapping dead scratch buffers instead of allocating new VRAM — stage-1 Top-32 LM-head partials alias `d_phase_arena`, and `zako-lamq14` Wave 18 aliases `d_logits` at `0 MiB` extra footprint.
- **Zero-Copy Mapped `PinnedStepIO` (`e89c059`)**: Streams tiny per-step outputs (`1 KB` sorted Top-32 values/indices) directly from GPU kernels into host-mapped pinned memory, removing `8 MB` FP32 logit D2H transfers and host-side scans.

### 3. CUDA Graphs & Kernel Fusion (Decode & Prefill)

- **PLE-Split CUDA Graphs (`bb00c64`, `201e2e8`, `e89c059`)**: Splits transformer layers cleanly around host/NVMe PLE boundaries into replayable CUDA Graphs (`graph_t1_ple_tail`, `graph_tv_ple_tail`, and `topk32` dense/sparse variants for `T>0` verify), amortizing launch latency across all 40 layers.
- **`sm_120a` Decode Mega-Fusions (Waves 16B–16G)**:
  - **Wave 16B**: Batched verify, fused GDN `a/b`, and lock-free multi-CTA argmax.
  - **Wave 16D (`eea2aef`)**: Fused MoE Reduce + `FWHT2048` + HC-Combine + next-layer HC; fused shared-expert SwiGLU + `FWHT512`; fused GDN Norm + Gate + `FWHT4096`.
  - **Wave 16E–16G (`84ee913`, `cf144dd`, `e8284f1`)**: 4-split register-resident GDN `T=1`, 32-token prefetched GDN recurrence, 2-barrier GDN recurrence, 16-lane parallel HC batched mix, and 2D `TILE_T=4` GDN Conv1D verify.
- **High-Throughput Prefill Fusion (`sm_120a` & `sm_121a`)**:
  - **Blackwell `sm_120a` Grouped-GEMM MoE Prefill (`df21a1f`)**: Custom grouped-GEMM kernel hitting `3,084.54 tok/s` at 16K prefill.
  - **Zero-Tax `+DFlash2` Prefill (`a4dcc0e`, Wave 18)**: Streaming Tensor-Core tap accumulation + batched TC KV commit eliminates the prefill overhead of enabling DFlash2.
  - **GB10 `sm_121a` Native BF16-TC & Attention Fusion (`ba3db2d`, `bb00c64`, `201e2e8`, `8864719`)**: Deterministic BF16 prefill MoE, `QT=4` GQA8 + fused MoE/HC prefill, and attention fusion + `io_uring` PLE pushing 2K prefill (`B=2044`) past `4,150–4,248 tok/s` (all `sm_121a`-specific paths strictly guarded with `gpu_sm_major >= 12` / `__CUDA_ARCH__ >= 1200`).

### 4. Long-Context 256K Attention & KV Compression

- **QSA-Top2048 Sparse Attention**: Selects the top-2048 relevant KV blocks per head for long-context decode, keeping attention bandwidth bounded up to `262,144` tokens.
- **Tiled QSA Scoring (`84ee913`, `cf144dd`)**: `4-token` tile-max QSA and `8-token` direct KV-tile QSA kernels reduce shared-memory traffic and improve warp occupancy during long-context verify/decode.
- **Quantized KV Caches (`INT8` & UVA `INT4`)**: Uses `INT8` KV on `sm_120a` and `sm_121a` and UVA `INT4` KV on 6 GB `sm_86` (`99d4956`) to fit full 256K context + 32K output within each box's memory contract without losing retrieval fidelity (verified via 24K / 64K / 128K NIAH tests).

### 5. Speculative Decoding (`T=0` & `T>0`) & Fused GPU Top-32 Verify

- **Hybrid DFlash2 + N-Gram Lookup (`AdaptiveSpecCostModel`)**: Pairs target-matched DFlash2 (`K=7` draft tokens) with zero-overhead n-gram lookup, dynamically adapting draft depth via `AdaptiveSpecCostModel` to avoid negative-ROI speculation.
- **Parity-Exact Batched `B>1` Kernels (`930b98a`, `bb00c64`)**: Eliminates floating-point accumulation drift between `B=1` decode and `B>1` verify/prefill paths, guaranteeing **`128/128 0-DIFF`** greedy parity (`nospec` vs `lookup` vs `hybrid`) at `T=0`.
- **Distribution-Exact `T>0` Rejection Sampling (`7fcb790`)**: Implements exact speculative rejection sampling under temperature/top-p/top-k/min-p/presence-penalty constraints, aligned with official Qwen4 thinking (`1.0 / 0.95 / 20 / min_p=0.0 / pres=0.0`) and non-thinking (`0.7 / 0.80 / 20 / min_p=0.0 / pres=1.5`) defaults (`961d64e`).
- **Phase-Split `--think-temp` (`e7f5794`, `690f660`)**: Allows a cooler temperature inside `<think>...</think>` blocks (e.g. `--think-temp 0.7`) while keeping `T=1.0` for final answers — lifting DGX `T>0` throughput from `86.7–88.6 tok/s` (`avg_accept=2.58–2.72`) to **`104.7 tok/s`** (`avg_accept=3.297`) with no diversity collapse.
- **Fused GPU Top-32 LM-Head Verify (`e89c059`, `df21a1f`)**: Replaces duplicate LM-head passes, `8 MB` FP32 logit D2H copies, and 2M-float CPU heap scans with a 1-pass coalesced INT8-TC `k_lmhead_packed_topk32_stage1<GTYPE>` + `k_lmhead_topk32_stage2_iq` captured directly inside `graph_t1/tv_ple_tail_topk32_{dense,sparse}`. Delivers `+24.3%` on `sm_86` (`37.0 → 46.0 tok/s`) and `86.8 tok/s` at 22.4K `T>0` on DGX at **`0.0 MiB`** extra VRAM.

### 6. Serving, Prefix Caching & Zero-Stall Streaming

- **Bounded Multi-Session Prefix Cache (`e7bb2f0`)**: Stores KV/recurrent snapshots in a `<= 512 MiB` host-RAM LRU cache, reporting `prompt_tokens_details.cached_tokens` in OpenAI responses and LRU telemetry on `/health` (`409.5K tok/s` cached 64K prefill on `sm_120a`).
- **Incremental Tool-Call Streaming & SSE Keepalives (`d22f090`)**: `StreamingToolCallParser` emits `<tool_call>` JSON deltas incrementally as tokens arrive while periodic `: keepalive` SSE comments prevent proxy/client idle timeouts during long prefills or deep thinking.
- **Cooperative `CANCEL` & Scale-to-Zero (`201e2e8`)**: Propagates client disconnects via `ZKIP` UDS (`--ipc-uds`) `CANCEL` directly into the native decode loop for immediate preemption, paired with `worker-pool.json` `lazy_load` / `idle_timeout_sec`, per-request `reasoning_effort` (`xhigh`/`high`/`low`/`off`), and `systemd` user services (`deploy/zako-fe.service`, `deploy/zako-worker.service`).

### 7. Verification Gates & Negative Findings

Every merged technique must pass:
1. `4/4` CPU/GPU self-tests (`test-gpu` on `sm_120a`, rollback & unit tests on `sm_86` / `sm_121a`).
2. `0-DIFF` greedy token parity (`T=0`) across `nospec`, `lookup`, and `hybrid` (and `0` register spills on `sm_120a`).
3. Strict adherence to per-host VRAM, RSS, and unified-memory ceilings with zero cross-architecture regressions.

Rejected or falsified experiments (e.g. non-beneficial tile sizes, divergent warp reductions, or regressions under register pressure) are documented alongside their measurements in the per-GPU research logs: [Ampere `sm_86`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/02-ampere-sm86-research.md), [Blackwell `sm_120a`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/03-blackwell-sm120-research.md), and [DGX Spark GB10 `sm_121a`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/07-gb10-sm121a-dgx.md).

### 8. Native Gemma-4 NVFP4 & Speculative Techniques (`zako-gemma4`, `6079174`)

1. **On-Load Q4_0 Tied LM-Head Quantization (`--lm-head q4|bf16`):** Compresses `embed_tokens` `[262144, 2816]` on GPU startup (`1,476 MB → 415 MB` main; `537 MB → 151 MB` assistant) while keeping `BF16` embeddings for lookup, achieving `~245 GB/s` (**90%** of GB10 peak) in `lm_head_q4_softcap_kernel`.
2. **cuBLAS BF16 TensorCore Tiled FlashAttention (`B >= 16`):** `flash_attention_prefill_cublas` (`Q_BLK=256`, `K_BLK=1024`) pairs with `cublasGemmEx` prefill to reach `2,890 tok/s` (`6.5K`) and `2,720 tok/s` (`16K`) on GB10.
3. **Parallel 2-Stage MoE Router (`3.99 → 0.51 ms/tok`):** Splits `128 × 2816` BF16 router GEMV across `16` blocks (`moe_router_logits_parallel_kernel`) followed by `moe_router_select_top8_kernel`, eliminating 47/48-SM underutilization inside CUDA graphs.
4. **Vectorized Single-Pass RMSNorm (`2.4×` speedup):** Uses `float4` vector loads and `__nv_bfloat162` weights in `rmsnorm_f32_kernel` (`7.0 → 2.94 µs/call` × `241` calls/tok).
5. **Bank-Conflict-Free E2M1 + Register-Batched FP8 Verify:** Replaces `kMag`/shared LUTs (negative finding: `s_fp8[256]`/`s_lut2[256]` caused 32-way bank conflicts) with branchless IEEE-754 bit-twiddling `e2m1_nibble_to_f32`, `uint4` FP8 loads, `__shared__ s_x` / `s_act`, and `gemm_f8_e4m3_batch_kernel<8>` (`0/64 DIFF` parity, **`87.5 tok/s`** EN / **`101.3 tok/s`** bilingual on GB10).

### 9. `v0.1.2` Capabilities (Prefix Cache, Split-KV FlashDecoding, UVA Spill, GPU Grammar & Batching, Qwen4 APX)

1. **Gemma 4 Prefix KV Caching (`zako-gemma4`):** Multi-turn KV reuse guarded against sliding-window ring-buffer overwrites (`ZAKO_GEMMA4_PREFIX_CACHE=0` to disable), feeding `cached_tokens` into OpenAI `usage.prompt_tokens_details.cached_tokens`. Verified on DGX GB10: **4.53x–6.54x faster Turn-2 TTFT** (`10,297 tok/s` cached prefill, `cached_tokens=1386`), **32/32 0-DIFF**.
2. **Gemma 4 Long-Context FlashDecoding Split-KV (`gemma4_flash_decode.cuh`):** GQA-8 grouped CTA + vectorized `uint4` FP8/BF16 loads + CUDA-graph-safe split-KV online softmax. Verified on DGX GB10 at 250K context: **2.06x faster** exact single-layer FP8 decode (`4.702 ms -> 2.280 ms`, **224.6 GB/s** = 82% of GB10 raw DRAM roof), plus optional `ZAKO_GEMMA4_SPARSE_TOPK=64` block-max sparse mode (`0.159 ms`, **29.51x**).
3. **Gemma 4 on RTX 5070 Ti `sm_120a` via UVA Cold-Expert Spill (`gemma4_uva_spill.cuh`):** Fits `14.68 GiB` NVFP4 weights inside RTX 5070 Ti's `11,412 MiB` VRAM cap (`11,408.96 MiB` planned: 59–66% hot experts in GDDR7 VRAM, 34–41% cold experts in mapped UVA pinned host RAM), **0-DIFF bit-exact** on production NVFP4 MoE kernels.
4. **GPU-Side JSON/Grammar Constrained Decoding + 2–4 Slot Continuous Batching (`gpu_grammar_mask.cuh`, `zako-worker`):** Fused bitmask masking directly inside Phase 1's GPU Top-64 kernel (zero full-vocab D2H transfer), OpenAI `response_format` (`json_object` / `json_schema`), and `--serve-batch --max-slots 2..4` continuous batching for multi-agent coding harnesses.
5. **Qwen4 (`zako-lamq14`) GPU Top-64 + `select_apx_precision()`:** Ported Phase 1 GPU Top-64 (`+0.00 MiB` VRAM, **64/64 0-DIFF**, **+17.7%** sampled decode `70.88 -> 83.45 tok/s` on RTX 5070 Ti `sm_120a`) and Phase 3/4 static APX precision dispatch with `ZAKO_APX_FORCE`.

## Historical APX specification

- [08-apx-v011-spec](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/08-apx-v011-spec.md) — historical snapshot.
