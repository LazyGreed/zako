# Models and Formats

No weights are bundled. Place local weights and tokenizers under your configured `--models-dir` (or explicit `pool.json` paths).

## Supported Models

| Model ID | Backend | Quantization | Context Cap | Deployed Memory | Notes |
| --- | --- | --- | ---: | --- | --- |
| `qwen4-35b-a3b` | `zako-core` | `.q4iq` (Q4_K_M / Q5_K_M) + DFlash2 | 128K–256K | ~51.8 GiB UMA (32 slots, GB10) | Full residency + radix prefix cache |
| `qwen4-35b-a3b` | `zako-lamq14` | `.q4iq` LAMQ14 hybrid | 128K–256K | 9,958 MiB VRAM + pinned RAM (8 slots) | Consumer `<= 10 GiB` VRAM Profile A |
| `gemma-4-26b-a4b-it` | `zako-gemma4` | NVFP4 MoE (128 experts, top-8) | 128K–256K | ~48.5 GiB UMA (16 slots, GB10) | Sliding + global FP8 KV + vision |
| `gemma-4-12b-it` | `zako-gemma4` | NVFP4 dense | 128K | 12,876 MiB VRAM (4 slots, RTX 5070 Ti) | Sliding + global FP8 KV + vision |

## Weight Container Formats

- **`.q4iq`**: 64-byte-aligned flat binary container repacked from Hugging Face / GGUF checkpoints for zero-copy `mmap` loading without startup repacking. Bit-exact quantization blocks (`Q4_K_M`, `Q5_K_M`, DFlash2 drafters).
- **NVFP4 (`zako-gemma4`)**: Blackwell block-scaled FP4 (`e2m1` + FP8 `e4m3` scales) loaded directly to GPU/UMA with optional BF16 fallback layers.

## KV Cache Precision

- **Qwen 4 (`zako-core` / `zako-lamq14`)**: `BF16` (`kv_mode=0`), `INT8` (`kv_mode=1`, default on UMA), or `INT4` (`kv_mode=2`, default on 6–16 GiB discrete GPUs for 256K context).
- **Gemma 4 (`zako-gemma4`)**: `FP8 E4M3` paged global KV + sliding-window ring buffers (with `ZAKO_ZERO_EXTRA_VRAM=1` mapped UVA option for extra slots).

## Model Discovery

`engines/zako/tools/model_registry.py` auto-discovers local packs under `models/` and maps them to backend binary, tokenizer, optional drafter, and default reasoning effort. In cluster mode, `pool.json` explicitly binds each `model_id` to its binary, `max_seq`, `max_slots`, `lazy_load`, and `idle_timeout_sec`.
