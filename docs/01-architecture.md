# Architecture (`v0.1.0`)

`zako` splits Qwen4-35B-A3B inference into two GPU-tuned native binaries behind one CLI dispatcher (`zako`) and one OpenAI-compatible HTTP/SSE server (`serve_zako.py`). Both tracks share hardware budget contracts, quantization math, speculative verification, and rollback self-tests.

```text
+-------------------------------------------------------------------------+
|  zako (engines/zako/csrc/zako_main.cpp)                                 |
|  Inspects --backend / --model -> execv(zako-core | zako-lamq14)         |
+------------------------------------+------------------------------------+
                 +-------------------+-------------------+
                 v                                       v
+-------------------------------------+ +---------------------------------+
|  zako-core (csrc/core/)             | |  zako-lamq14 (lamq14_sm120/)    |
|  - engine_iq.cu (sm_86 & sm_120a)   | |  - zako_lamq.cu (sm_120a only)  |
|  - kernels_iq_sm86.cuh (QSA/GDN/TC) | |  - lamq_kernels_sm120.cuh       |
|  - kernels_lamq_sm86.cuh (TF32 MoE) | |  - lamq_moe_ptr_sm120.cuh       |
|  - cpu_cold_moe.hpp (AVX-VNNI LPT)  | |  - qwen4_ops_sm120.cuh          |
|  - engine_contracts.hpp (hard caps) | |  - safetensors_mmap.hpp         |
+-------------------------------------+ +---------------------------------+
```

## 1. Hardware Contracts (`engine_contracts.hpp` & `hw_detect.hpp`)

`HardwareProfile::detect(vram_total_mb, getenv("ZAKO_PROFILE"))` resolves the active profile before allocating GPU or host buffers. Unsupported compute capabilities (`< sm_80`), unknown `ZAKO_PROFILE` overrides, and context overflows fail closed.

| Contract | `rtx3050-6gb` (`sm_86`) | `rtx5070ti-16gb` (`sm_120a`) |
| :--- | :---: | :---: |
| Default context / output | `262,144` / `32,768` | `262,144` / `32,768` |
| Pinned CPU threads | `<= 8` | `<= 12` |
| Host RSS cap | `<= 10,000 MiB` | `<= 10,000 MiB` |
| VRAM cap | `<= 5,050 MiB` | `<= 11,412 MiB` (`70%` NVML) |
| KV cache precision | `int4` (zero-copy UVA overflow) | `q8_0` (Two-Tier VRAM + UVA) |
| Speculative parity | `0-DIFF` greedy + dist-eq sampled | `0-DIFF` greedy + dist-eq sampled |

`SpeculativeStateGuard` and `--self-test-rollback` verify bit-exact restoration of GDN recurrent/conv buffers, PLE conv states, KV scales, and QSA compressed keys after speculative rejection.

## 2. Three-Tier Memory Hierarchy & Union-KV Staging

Qwen4-35B-A3B comprises 40 layers (30 Gated DeltaNet + 10 Sparse Full Attention QSA-Top2048), 10,240 routed MoE experts (`256`/layer, top-8 active), `248,320`-row BF16 embeddings, and a `10.73 GiB` Per-Layer Embedding (PLE) table.

| Tier | Medium | `zako-core` (RTX 3050 6 GB) | `zako-lamq14` (RTX 5070 Ti 16 GB) |
| :--- | :--- | :--- | :--- |
| **Tier 1** | **GPU VRAM** | Dense weights (`2.52 GiB`), DFlash2 (`159 MiB`), QSA keys, hot routed experts (`<= 5,050 MiB`) | Dense weights, DFlash2, routing-sorted hot MoE (`95.6%` HIT via `lamq14_routing.bin`), `64K` hot Q8 KV (`<= 11,412 MiB`) |
| **Tier 2** | **Pinned UVA RAM** | Warm routed experts (`~7.56 GiB` over PCIe Gen4 x8) + 256K zero-copy UVA `int4` KV | Spill MoE experts + `>64K..256K` Two-Tier UVA `q8_0` KV + bounded `<= 512 MiB` prefix cache |
| **Tier 3** | **Direct NVMe SSD** | `embed_tokens`, PLE (`O_DIRECT`/`pread`), and cold MoE experts fetched on 8 CPU threads | `embed_tokens` and PLE via mmap/direct reads without bloating RSS |

- **Zero-VRAM Union-KV Staging:** During long-context prefill (`32K–256K`), `zako-lamq14` reuses its unused `32 MiB` `d_w_dequant` buffer as a contiguous staging arena for UVA KV writes (`+53–99%` 32K–128K prefill). `zako-core` applies the same zero-VRAM staging pattern for 256K UVA `int4` KV.
- **0-VRAM FP64 RoPE:** Long-context rotary embeddings (`262,144` positions) are computed on the fly in FP64 without storing a large position table in VRAM.

## 3. Hybrid Speculative Decode & `AdaptiveSpecCostModel`

Both backends run a single verification pipeline that merges two drafters under exact rejection sampling (no silent greedy fallback for nonzero temperature, `top_p`, `top_k`, or penalties):

- **DFlash2 Block Drafter:** 5-layer quantized drafter conditioned on target hidden taps at layers `{20, 24, 28, 32, 36}`. On `sm_120a`, the Wave 9 M4 `v3` drafter (`dflash2_m4_coding_v3.q4iq`) is distilled from 444 coding/agentic prompts harvested from `zako-lamq14`.
- **Periodic / Suffix N-Gram (`O(1)` 4-gram index):** Matches prompt and output spans up to `B <= 256` tokens, amortizing one PCIe MoE sweep over large verbatim copies.
- **`AdaptiveSpecCostModel` (`engine_contracts.hpp`):** Tracks unbiased acceptance MLE and measured verification latency to pick verify width (`T=4/6/8` or lookup) dynamically, eliminating verify regressions on low-acceptance novel code (`0` regressions across all 8 practical workloads on both GPUs).

## 4. Bounded Prefix Cache & Unified HTTP/SSE Server

- **Bounded Prefix Cache (`<= 512 MiB` Host RAM, `0` VRAM):** Snapshots full GDN/PLE/KV/QSA/DFlash state at `prompt_len - 1`. Verified `0` token diffs on exact repeats in the 256K harness (`2.706s -> 0.036s` TTFT on `sm_120a`; `2.187s -> 0.105s` on `sm_86`).
- **Unified Server (`engines/zako/tools/serve_zako.py`):** Serves `/v1/chat/completions` with streaming SSE, tool-call JSON parsing, `reasoning_effort`, `--dflash` overrides, mid-stream disconnect recovery, bounded `--max-queue` HTTP `429` backpressure, and HTTP `400 context_length_exceeded` validation.

## 5. Hardware Capability Detection & `v0.1.0` Scope

- **Measured / Implemented:** [`engines/zako/csrc/include/hw_detect.hpp`](../engines/zako/csrc/include/hw_detect.hpp) classifies GPUs into `AMPERE_SM86_DISCRETE`, `BLACKWELL_SM120_DISCRETE`, `GB10_UNIFIED_MEMORY`, and `GENERIC_CUDA`, disabling discrete PCIe staging when unified memory is available (`integrated || (pageable_memory_access && sm >= 120)`).
- **Verified (`v0.1.0`):** End-to-end 250K needle + 32K continuous decode, held-out coding, 20-problem Python quality, HTTP soak+cancel, and unified `--track auto` + `--model` registry (including `Swift-Qwen4-35B-A3B` `xhigh` default) pass on both `sm_120a` and `sm_86`.
- **Out-of-Scope / Unverified for `v0.1.0`:** Physical GB10 (`sm_121`) silicon execution (contract + host tests only), independent third-party LLM baseline on identical hardware, and live `Swift-Qwen4-35B-A3B` weight benchmarks.
