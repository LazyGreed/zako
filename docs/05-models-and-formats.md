# Models and hardware

Choose the backend for the model family and GPU architecture before downloading or packing weights. Quantization, tokenizer, drafter and runtime build must match. No weights are bundled.

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#memory) explains why placement and quantization matter to the execution budget. This technical document retains its original measurement scope.

`zako` uses a unified model registry ([`engines/zako/tools/model_registry.py`](../engines/zako/tools/model_registry.py)) that auto-discovers local Qwen4-35B-A3B weight packs under `<repo_root>/models/` (or `--models-dir`) and pairs them with the right backend track, tokenizer, drafter, and default reasoning effort.

## What is `.q4iq`?

`.q4iq` is `zako`'s custom 64-byte-aligned flat binary weight format (used for `cyber_q4km.q4iq`, `swift_q5km.q4iq`, `dflash2_q4.q4iq`, `dflash2_m4_coding_v4.q4iq`, etc.). It is **not** a new quantization scheme—it is a zero-loss pre-repacked container built from standard Hugging Face / GGUF checkpoints so the engine can mmap and stream weights without startup repacking overhead:

- **Byte-exact tensors:** Keeps quantized tensors (`IQ1_M`..`IQ3_S`, `IQ4_XS`, `Q4_K`..`Q6_K`, `Q8_0`, `BF16`, `F32`) byte-identical with zero re-quantization loss.
- **Contiguous per-expert blobs:** Packs each layer's 256 MoE experts as `[gate_e | up_e | down_e]` so the engine can split hot experts into Tier-1 VRAM, warm experts into Tier-2 pinned UVA RAM, and cold experts onto Tier-3 `O_DIRECT` NVMe on discrete GPUs—or keep `10,240/10,240` (100%) of experts GPU-resident in unified memory on DGX Spark (`gb10-30gb`).
- **Strips unused MTP layer:** Drops `blk.40.*` to reduce footprint.
- **Compact DFlash2 drafters:** Packs 5-layer DFlash2 drafters into `.q4iq` (`dflash2_q4.q4iq`: `402–403 MiB` file; on `sm_86` uses `159 MiB` VRAM + 0-VRAM UVA codebooks to fit inside 6 GB; on `sm_121a` uses `403 MiB` unified within the `30,720 MiB` cap; on `sm_120a` `dflash2_m4_coding_v4.q4iq` uses `172.9 MiB` VRAM).

## Prepare a model

Run `uv sync --locked` from the repository root. Download the checkpoint and its tokenizer files from the upstream publisher, following their model license. The bundled Hugging Face client is available as `uv run hf download --help`; pass the exact repository ID and filenames for your chosen release. Preserve the original GGUF needed for PLE and keep tokenizer metadata beside the weights.

For a Qwen GGUF (use the first shard for split files):

```sh
uv run --locked python engines/zako/tools/pack_q4km.py --gguf /path/to/model.gguf --out /path/to/model.q4iq
```

Move the resulting pack and required source files into the matching model directory below, or use explicit server model paths. See the registered models and profile-specific drafter requirements before launching.

## Weight Conversion Tools

### 1. Pure-Rust Offline Weight Packer (`zako-pack`, recommended)

[`services/zako-pack`](../services/zako-pack/src/main.rs) packs all native Zako binary formats (`.g4fp4`, `.g4as`, `.g4vis`, `.q4iq`) without PyTorch or Python runtime overhead and includes built-in verification:

```bash
cargo build --manifest-path services/Cargo.toml --release -p zako-pack
./services/target/release/zako-pack --help

# Qwen4 GGUF (including AD-Q4-NoMTP split gate/up MoE) -> .q4iq
./services/target/release/zako-pack q4iq-target --gguf /path/to/model.gguf --out /path/to/ad_q4_nomtp.q4iq

# Gemma 4 NVFP4 target, assistant, and multimodal vision tower -> .g4fp4 / .g4as / .g4vis
./services/target/release/zako-pack gemma4-nvfp4 --src /path/to/Gemma-4-26B-A4B-IT-NVFP4 --out /path/to/gemma4_26b_a4b.g4fp4
./services/target/release/zako-pack gemma4-assistant --src /path/to/Gemma-4-26B-A4B-IT-Assistant --out /path/to/gemma4_assistant.g4as
./services/target/release/zako-pack gemma4-vision --src /path/to/Gemma-4-26B-A4B-IT-NVFP4 --out /path/to/gemma4_vision.g4vis

# Verify any packed file
./services/target/release/zako-pack verify --packed /path/to/model.q4iq
```

### 2. Legacy Python GGUF -> `.q4iq` (`pack_q4km.py`)

Zero-PyTorch Python converter in [`engines/zako/tools/pack_q4km.py`](../engines/zako/tools/pack_q4km.py) for Qwen4-35B-A3B GGUFs (`AD-Q4-NoMTP`, `Q5_K_M`, `Q4_K_M`, `GSQ-RCO-IQ3_XXS`, `IQ3_S`, `UD-IQ4_XS`, `UD-Q4_K_XL`) and DFlash2 drafters:

```bash
uv run python engines/zako/tools/pack_q4km.py --help
```

### 3. LAMQ-5.3 Hot Experts (`pack_lamq_experts.py`)

Packs `LookAtMyQuant-5.3-13.5GB` native `rtr3`/`rtr4` experts and switchable routers (`stock`, `balanced`, `sweetspot`, `turbo`) into `lamq_experts.bin` + `lamq_meta.bin` for `zako-core`:

```bash
uv run --locked --extra pack python engines/zako/tools/pack_lamq_experts.py --help
```

### 4. `LAMQ-14.7GB` (`zako-lamq14`)

`zako-lamq14` mmaps `Qwen4-35B-A3B-LookAtMyQuant-14.7GB` safetensors/manifest directories directly (`manifest.json`, `embed_packed.safetensors`, `head_packed.safetensors`, `config.json`) without converting to `.q4iq`.

## `Swift-Qwen4-35B-A3B` `Q5_K_M` & `Q5_1` PLE (DGX Spark `gb10-30gb`)

For the GB10 host (NVIDIA GB10 `sm_121a`, `aarch64` Grace CPU), `zako-core` runs `Swift-Qwen4-35B-A3B-Q5_K_M` (`ukisai/Swift-Qwen4-35B-A3B-GGUF`) + `DFlash2` (`dflash2_q4.q4iq`, `403 MiB`) under the `gb10-30gb` hardware profile (`<= 30 GiB` / `30,720 MiB` unified cap, `OMP_NUM_THREADS=8`, `256K` context `262,144`, `32K` max output `32,768`, zero discrete PCIe staging):

- **Pareto-optimal 5-bit quality:** `0.0347` KLD vs BF16, `92.31%` same top-p.
- **100% GPU-resident main weights:** `swift_q5km.q4iq` (`10,240/10,240` = 100% VRAM experts in `nospec`/`lookup`) alongside `256K` `int8` KV (`2.66 GiB`) peaks at **`29,137.0 MiB`** (`nospec`/`lookup`) or **`29,873.1 MiB`** (`hybrid` + `dflash2_q4.q4iq` `403 MiB`), strictly `<= 30,720 MiB`.
- **Zero-RAM `io_uring` `Q5_1` PLE streaming:** The `14.31 GiB` `Q5_1` Per-Layer Embedding table streams directly from NVMe via zero-dependency Linux `io_uring` QD=32 `O_DIRECT` (`37.3×` faster NVMe reads, `~0 GiB` RAM) and is auto-detected alongside `IQ4_NL` (`10.73 GiB`) PLE tables.
- **Live GB10 verification (`8864719`):** 2K prefill (`B=2044`) `4,149.8 tok/s` cold / `4,248.4 tok/s` warm (`nospec`), `3,935.3 tok/s` (`lookup`), `3,697.3 tok/s` (`hybrid`); decode `53.6` (`nospec`), `98.1–160.4 tok/s` (`hybrid` `T=0`, `128/128 0-DIFF`), `75.5–103.9 tok/s` (`hybrid` `T>0`), `105.9 tok/s` (`think_temp=1.0 -> 0.7`, `acc 3.948`); 64K & 128K NIAH PASS. See [`07-gb10-sm121a-dgx.md`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/07-gb10-sm121a-dgx.md).

## Registered Models & Hardware Tracks

| Model / Alias | Format | Default Track | Default Reasoning | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `lamq14` / `Qwen4-35B-A3B-LookAtMyQuant-14.7GB` | Safetensors mmap | `lamq14` (`sm_120a`) | `high` | Primary RTX 5070 Ti 16 GB track (Wave 18 verified) |
| `Cyber-Q4_K_M` (`cyber_q4km.q4iq`) | `.q4iq` + `IQ4_NL` PLE GGUF | `core` (`sm_86`, `sm_120a`) | `high` | Primary RTX 3050 6 GB track (`40.5` `dflash` / `40.0` `hybrid` inside `4.60 GiB` ledger) |
| `LookAtMyQuant-5.3-13.5GB` | `lamq_experts.bin` + `lamq_meta.bin` | `core` (`sm_86`, `sm_120a`) | `high` | Hot-expert overlay for `zako-core` |
| `Atomic-Qwen4-35B-A3B-AD-Q4-NoMTP` (`ad_q4_nomtp.q4iq`, **DGX default**) | `.q4iq` (split `gate`/`up` `Q4_K`/`Q5_K` MoE) + PLE GGUF | `gb10` / `core` (`auto`) | **`high`** | Active DGX Spark `gb10` production default (`dflash2_q4.q4iq` hybrid, `FP4` KV, `131072` ctx) |
| `Swift-Qwen4-35B-A3B-Q4_K_XL` (`swift_q4kxl.q4iq`) | `.q4iq` (`22.46 GiB`) + `IQ4_NL` PLE GGUF (`10.73 GiB`) | `gb10` / `core` (`auto`) | **`xhigh`** | Optional / historical DGX Spark `gb10-30gb` profile (`27,837 MiB` unified, `100%` VRAM experts, `3,597 tok/s` 256K prefill, `129.4 tok/s` 32K decode) |
| `Swift-Qwen4-35B-A3B-Q5_K_M` (`swift_q5km.q4iq`) | `.q4iq` (`~24.2 GiB`) + `Q5_1` PLE GGUF (`14.31 GiB`) | `gb10` / `core` (`auto`) | **`xhigh`** | DGX Spark `gb10-30gb` live-verified (`0.0347` KLD, `92.31%` same top-p); `io_uring` `O_DIRECT` `Q5_1` PLE |
| `Swift-Qwen4-35B-A3B*` (other formats) | `.q4iq` / LAMQ14 / GGUF | Auto by GPU | **`xhigh`** | Auto-defaults to `xhigh` reasoning (`off`/`low`/`high`/`xhigh` supported) |
| `iq3_xxs` | `.q4iq` | `iq3_xxs` | `high` | Ultra-compact quant track |
| `nvfp4` | NVFP4 | `nvfp4` / `gb10` | `high` | Blackwell / GB10 unified-memory track |

## Target-Matched Drafter Pairing

Speculative decode acceptance (`E[acc]`) depends on matching the drafter to the target quant (always pass `--dflash <path>` whenever running `--mode hybrid` or `--mode dflash` on the CLI):

- **`zako-lamq14` (`sm_120a`):** use `models/DFlash2/dflash2_m4_coding_v4.q4iq` (or `v3`), distilled directly from `zako-lamq14` via [`scripts/m4_drafter/`](../scripts/m4_drafter/).
- **`zako-core` (`sm_121a` DGX Spark):** use `models/DFlash2/dflash2_q4.q4iq` (`403 MiB` unified, `98.1–160.4 tok/s` `hybrid` `T=0`, `128/128 0-DIFF`).
- **`zako-core` (`sm_86` RTX 3050 6 GB):** use `models/DFlash2/dflash2_q4.q4iq` (`402 MiB` file, `159 MiB` VRAM + 0-VRAM UVA codebooks, `40.5 tok/s` `dflash` / `40.0 tok/s` `hybrid`, `128/128 0-DIFF`). Pairing `v4`/`v3` with `Cyber-Q4_K_M` or `LAMQ-5.3` lowers acceptance rate.

## Expected `models/` Directory Layout

```text
models/
├── Qwen4-35B-A3B-LookAtMyQuant-14.7GB/   # manifest.json, *.safetensors, tokenizer.json
├── Cyber-Q4_K_M/                         # cyber_q4km.q4iq, Qwen4-35B-A3B-Cyber-Q4_K_M.gguf
├── LookAtMyQuant-5.3-13.5GB/             # lamq_experts.bin, lamq_meta.bin
├── DFlash2/                              # dflash2_q4.q4iq, dflash2_m4_coding_v4.q4iq
├── Atomic-Qwen4-35B-A3B-AD-Q4-NoMTP/       # ad_q4_nomtp.q4iq, matching GGUF PLE, tokenizer (DGX default)
├── Swift-Qwen4-35B-A3B-Q4_K_XL/            # optional / historical profile
├── Swift-Qwen4-35B-A3B-Q5_K_M/             # optional historical profile
├── Gemma-4-26B-A4B-IT-NVFP4/               # gemma4_26b_a4b.g4fp4, gemma4_vision.g4vis, tokenizer
├── Gemma-4-26B-A4B-IT-Assistant/         # gemma4_assistant.g4as
└── tokenizer-compat/                     # fallback tokenizer.json / tokenizer_config.json
```

Inspect what `zako` discovers locally without touching the GPU:

```bash
uv run python engines/zako/tools/model_registry.py --models-dir models
```

## Model Weight Licenses

`zako` source code is licensed under GPL-3.0 ([`LICENSE`](../LICENSE)) with a GPLv3 Section 7 linking exception for NVIDIA CUDA and cuBLAS ([`LICENSE-CUDA-EXCEPTION`](../LICENSE-CUDA-EXCEPTION)); see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for preserved upstream kernel/table notices.

Model weights, tokenizers, quantized packs (`.q4iq`, GGUF, LAMQ safetensors), and DFlash2 drafter checkpoints are separate artifacts that retain their respective upstream licenses (e.g., Apache-2.0 for Qwen4-35B-A3B and `ukisai/Swift-Qwen4-35B-A3B`) and are not covered by `zako`'s GPL-3.0 code license.

## `Gemma-4-26B-A4B-IT-NVFP4` (`.g4fp4` / `.g4as` / `.g4vis`, Native `zako-gemma4`)

- **Packer:** [`services/zako-pack`](../services/zako-pack/src/main.rs) (or legacy [`engines/zako/tools/pack_gemma4.py`](../engines/zako/tools/pack_gemma4.py)) packs `models/Gemma-4-26B-A4B-IT-NVFP4/model.safetensors` → `gemma4_26b_a4b.g4fp4` (`14.68 GiB` / `1,402` tensors; strips 356 vision tensors, coalesces 128 experts/layer), `Gemma-4-26B-A4B-IT-Assistant` → `gemma4_assistant.g4as` (`800.54 MiB` / `48` BF16 tensors), and the vision tower + multimodal projector → `gemma4_vision.g4vis` (`ZKG4VIS1` 64-byte-aligned binary format loaded via `zako-gemma4 --vision <path>`).
- **Engine:** `engines/zako/zako-gemma4` (`engines/zako/csrc/gemma4/`): `BF16` tied embeddings, `F8_E4M3` attention + calibrated `k_scale`/`v_scale` FP8 KV cache (25 sliding `W=1024` + 5 global `K==V` proportional RoPE `0.25`), `NVFP4` (`E2M1` + `F8_E4M3` blk-16) top-8 of 128 MoE + shared GeGLU MLP, optional `.g4vis` multimodal vision encoder, and `30.0` logit softcap.
