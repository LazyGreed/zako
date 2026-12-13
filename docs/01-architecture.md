# Architecture (`v0.1.0`)

`zako` splits Qwen4-35B-A3B inference into two GPU-tuned native binaries behind one CLI dispatcher (`zako`) and one OpenAI-compatible HTTP/SSE server (`serve_zako.py`). Both tracks share hardware budget contracts, quantization math, exact `T=0`/`T>0` speculative verification, and rollback self-tests.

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

## 3. Hybrid Speculative Decode (`T=0` & `T>0`) & `AdaptiveSpecCostModel`

Both `zako-core` and `zako-lamq14` run a single verification pipeline merging two drafters under `0-DIFF` greedy parity and **distribution-exact `T>0` rejection sampling** (`min(1, p/q)` acceptance + Leviathan residual sampling `(p - q)_+ / Z`, with no silent greedy fallback for nonzero temperature, `top_p`, `top_k`, `min_p`, or `think_temperature` `</think>` `248069` phase-split):

- **DFlash2 Block Drafter:** 5-layer quantized drafter conditioned on target hidden taps at layers `{20, 24, 28, 32, 36}`.
  - `sm_120a` (`zako-lamq14`): `models/DFlash2/dflash2_m4_coding_v4.q4iq` (distilled from `zako-lamq14`).
  - `sm_121a` (`zako-core`, GB10): `models/DFlash2/dflash2_q4.q4iq` (`403 MiB` unified).
  - `sm_86` (`zako-core`, 6 GB): `models/DFlash2/dflash2_q4.q4iq` (`402 MiB` file, `159 MiB` VRAM + 0-VRAM UVA codebooks; `40.5 tok/s` `dflash`, `40.0 tok/s` `hybrid`, `37.0 tok/s` `T>0` sampled `hybrid`).
- **Periodic / Suffix N-Gram (`O(1)` 4-gram index):** Matches prompt and output spans up to `B <= 256` tokens, amortizing one PCIe/LPDDR5X MoE sweep over large verbatim copies.
- **`AdaptiveSpecCostModel` (`engine_contracts.hpp`):** Tracks unbiased acceptance MLE and measured verification latency to pick verify width (`T=4/6/8` or lookup) dynamically, eliminating verify regressions on low-acceptance novel code (`0` regressions across all 8 practical workloads on both discrete GPUs).

## 4. Multi-Session Prefix Cache & Production HTTP/SSE Server (`e7bb2f0`)

- **Bounded Prefix Cache (`<= 512 MiB` Host RAM, `0` VRAM) + `PrefixCacheTracker` LRU:** Snapshots full GDN/PLE/KV/QSA/DFlash state at `prompt_len - 1` (`64K` prefix-cached prefill reaches `409,453.9 tok/s` / `0.157s` on `sm_120a`). `serve_zako.py` tracks multi-session LRU state (`ZAKO_PREFIX_CACHE_SESSIONS=8`), reports OpenAI-compatible `usage.prompt_tokens_details.cached_tokens` (both sync and SSE `stream_options.include_usage`), and exposes `/health` `prefix_cache` telemetry.
- **Cooperative `CANCEL` & Systemd Deployment:** Mid-stream client disconnect sends cooperative `CANCEL` over stdin to both `zako-core` and `zako-lamq14`, preserving warm KV with `engine_restarts=0`. Production deployment uses the [`deploy/zako-serve.service`](../deploy/zako-serve.service) systemd user unit template (`100 passed` pytest).

## 5. Hardware Capability Detection & Verification Status (`8864719`)

- **Hardware Classification:** [`engines/zako/csrc/include/hw_detect.hpp`](../engines/zako/csrc/include/hw_detect.hpp) classifies GPUs into `AMPERE_SM86_DISCRETE`, `BLACKWELL_SM120_DISCRETE`, `GB10_UNIFIED_MEMORY`, and `GENERIC_CUDA`, disabling discrete PCIe staging when coherent unified memory is available (`integrated || (pageable_memory_access && sm >= 120)`).
- **Verified Live on All Three Silicon Targets (`sm_86`, `sm_120a`, `sm_121a`):**
  - **`sm_121a` (DGX Spark `gpu-node-1`, `aarch64`):** `Swift-Qwen4-35B-A3B-Q5_K_M` + `DFlash2` live-verified at `256K` context / `32K` output inside `<= 30,720 MiB` (`29,137.0` / `29,873.1 MiB`), `4,149.8–4,248.4 tok/s` 2K prefill, `98.1–160.4 tok/s` `hybrid` `T=0` (`128/128 0-DIFF`), `75.5–103.9 tok/s` `T>0` `hybrid`, `105.9 tok/s` `think_temp=1.0 -> 0.7`, and 64K/128K NIAH PASS.
  - **`sm_120a` (FTC RTX 5070 Ti 16 GB):** 6/6 release gates PASS, Wave 18 `1,503.2–3,303.6 tok/s` `+DFlash2` prefill, `3,056.8–3,544.0 tok/s` 16K no-DFlash2, `153.5–337.1 tok/s` `HYBRID` `T=0`, `81.9–234.5 tok/s` `T>0`, `4/4 test-gpu` PASS, `STACK:0 LOCAL:0`.
  - **`sm_86` (Nightcord RTX 3050 6 GB):** 6/6 release gates PASS, `930b98a` `128/128 0-DIFF`, DFlash2 inside 6 GB (`40.5 tok/s` `dflash`, `40.0 tok/s` `hybrid`, `37.0 tok/s` `T>0`, `4.60 GiB` ledger / `4.90 GiB` `nvidia-smi`), 24K NIAH PASS (`228` pf / `29.9` dec), `4/4` CPU tests PASS.
- **Out-of-Scope for `v0.1.0`:** Independent third-party LLM engine baseline on identical hardware.
