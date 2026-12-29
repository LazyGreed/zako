# Models and Formats

No weights are bundled. Place local weights and tokenizers under your configured `--models-dir` (or explicit `pool.json` paths).

## Supported Models

| Model ID | Backend | Quantization | Context Cap | Deployed Memory | Notes |
| --- | --- | --- | ---: | --- | --- |
| `qwen4-35b-a3b` | `zako-core` | `.q4iq` (Q4_K_M / Q5_K_M) + DFlash2 | 128K–256K | ~51.8 GiB UMA (32 slots, GB10) | Full residency + radix prefix cache |
| `qwen4-35b-a3b` | `zako-lamq14` | `.q4iq` LAMQ14 hybrid | 128K–256K | 9,958 MiB VRAM + pinned RAM (8 slots) | Consumer `<= 10 GiB` VRAM Profile A |
| `gemma-4-26b-a4b-it` | `zako-gemma4` | NVFP4 MoE (128 experts, top-8) | 128K–256K | ~48.5 GiB UMA (16 slots, GB10) | Sliding + global FP8 KV + vision |
| `gemma-4-12b-it` | `zako-gemma4` | NVFP4 dense | 128K | 12,876 MiB VRAM (4 slots, RTX 5070 Ti) | Sliding + global FP8 KV + vision |
| `muse-glimmer-1.5` | `zako-glimmer` | NVFP4 dense (`52L` `3:1` SWA/Global) | 256K–512K | ~25.5 GiB UMA (16 slots, GB10) | `NVFP4_MIXED` (BF16 SWA + NVFP4 Global) + DFlash-2 5L |

## Weight Container Formats

- **`.q4iq`**: 64-byte-aligned flat binary container repacked from Hugging Face / GGUF checkpoints for zero-copy `mmap` loading without startup repacking. Bit-exact quantization blocks (`Q4_K_M`, `Q5_K_M`, DFlash2 drafters).
- **NVFP4 (`zako-gemma4`)**: Blackwell block-scaled FP4 (`e2m1` + FP8 `e4m3` scales) loaded directly to GPU/UMA with optional BF16 fallback layers.

## KV Cache Precision

- **Qwen 4 (`zako-core` / `zako-lamq14`)**: `BF16` (`kv_mode=0`), `INT8` (`kv_mode=1`, default on UMA), or `INT4` (`kv_mode=2`, default on 6–16 GiB discrete GPUs for 256K context).
- **Gemma 4 (`zako-gemma4`)**: `FP8 E4M3` / `Turbo4` / `Turbo3` paged global KV + sliding-window ring buffers (with `ZAKO_ZERO_EXTRA_VRAM=1` mapped UVA option for extra slots).
- **Glimmer 1.5 (`zako-glimmer`)**: `NVFP4_MIXED` (BF16 SWA + NVFP4 Global), `FP8 E4M3`, or `BF16`, with `swa_ring_cap() = sliding_window + chunk_cap` (`chunk_cap >= max(512, DFlash2Assistant::kMaxDraftTokens)`) preventing chunked-prefill ring overwrite.
- **KeepL0 (`keep_l0_k: true` / `--keep-l0-k`)**: Supported across all four native engines (`zako-core`, `zako-gemma4`, `zako-glimmer`, and `zako-lamq14`; no-op when already `BF16` or `NVFP4_MIXED`). Keeps Layer 0 post-RoPE `K[0]` in `BF16` on `zako-core`/`zako-lamq14` (`1×` Eq. (8) delta: `H_KV * d * (2 - bytes_per_elem)`) and both `K[0]` + `V[0]` in `BF16` on `zako-gemma4`/`zako-glimmer` FP8 (`2×` delta via `keep_l0_v`) in `zako-worker` resource accounting.

## Model Discovery

`engines/zako/tools/model_registry.py` auto-discovers local packs under `models/` and maps them to backend binary, tokenizer, optional drafter, and default reasoning effort. In cluster mode, `pool.json` explicitly binds each `model_id` to its binary, `max_seq`, `max_slots`, `lazy_load`, and `idle_timeout_sec`.
