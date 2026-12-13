# Models, Weight Formats (`.q4iq`), and Conversion

`zako` uses a unified model registry ([`engines/zako/tools/model_registry.py`](../engines/zako/tools/model_registry.py)) that auto-discovers local Qwen4-35B-A3B weight packs under `<repo_root>/models/` (or `--models-dir`) and pairs them with the right backend track, tokenizer, drafter, and default reasoning effort.

## What is `.q4iq`?

`.q4iq` is `zako`'s custom 64-byte-aligned flat binary weight format (used for `cyber_q4km.q4iq`, `swift_q5km.q4iq`, `dflash2_q4.q4iq`, `dflash2_m4_coding_v4.q4iq`, etc.). It is **not** a new quantization scheme—it is a zero-loss pre-repacked container built from standard Hugging Face / GGUF checkpoints so the engine can mmap and stream weights without startup repacking overhead:

- **Byte-exact tensors:** Keeps quantized tensors (`IQ1_M`..`IQ3_S`, `IQ4_XS`, `Q4_K`..`Q6_K`, `Q8_0`, `BF16`, `F32`) byte-identical with zero re-quantization loss.
- **Contiguous per-expert blobs:** Packs each layer's 256 MoE experts as `[gate_e | up_e | down_e]` so the engine can split hot experts into Tier-1 VRAM, warm experts into Tier-2 pinned UVA RAM, and cold experts onto Tier-3 `O_DIRECT` NVMe on discrete GPUs—or keep 100% of experts GPU-resident in unified memory on DGX Spark (`gb10-30gb`).
- **Strips unused MTP layer:** Drops `blk.40.*` to reduce footprint.
- **Compact DFlash2 drafters:** Packs 5-layer DFlash2 drafters into Q4_0 (`~165 MiB`) or Q8_0 (`~300 MiB`).

## Weight Conversion Tools

### 1. GGUF -> `.q4iq` (`pack_q4km.py`)

Zero-PyTorch converter in [`engines/zako/tools/pack_q4km.py`](../engines/zako/tools/pack_q4km.py) for Qwen4-35B-A3B GGUFs (`Q5_K_M`, `Q4_K_M`, `GSQ-RCO-IQ3_XXS`, `IQ3_S`, `UD-IQ4_XS`, `UD-Q4_K_XL`) and DFlash2 drafters:

```bash
python3 engines/zako/tools/pack_q4km.py --help
```

### 2. LAMQ-5.3 Hot Experts (`pack_lamq_experts.py`)

Packs `LookAtMyQuant-5.3-13.5GB` native `rtr3`/`rtr4` experts and switchable routers (`stock`, `balanced`, `sweetspot`, `turbo`) into `lamq_experts.bin` + `lamq_meta.bin` for `zako-core`:

```bash
python3 engines/zako/tools/pack_lamq_experts.py --help
```

### 3. `LAMQ-14.7GB` (`zako-lamq14`)

`zako-lamq14` mmaps `Qwen4-35B-A3B-LookAtMyQuant-14.7GB` safetensors/manifest directories directly (`manifest.json`, `embed_packed.safetensors`, `head_packed.safetensors`, `config.json`) without converting to `.q4iq`.

## `Swift-Qwen4-35B-A3B` `Q5_K_M` & `Q5_1` PLE (DGX Spark `gb10-30gb`)

For DGX Spark (`NVIDIA GB10`, `sm_121`, `aarch64` Grace CPU), `zako-core` targets `Swift-Qwen4-35B-A3B` `Q5_K_M` (`ukisai/Swift-Qwen4-35B-A3B-GGUF`) under the `gb10-30gb` hardware profile (`<= 30 GiB` / `30,720 MiB` combined unified VRAM+RAM cap, `<= 8` CPU threads, `256K` context, `32K` max output, zero discrete PCIe staging):

- **Pareto-optimal 5-bit quality:** `0.0347` KLD vs BF16, `92.31%` same top-p.
- **100% GPU-resident main weights:** `swift_q5km.q4iq` (`~24.2 GiB`) sits completely resident in unified memory alongside `256K` `int8` KV (`2.66 GiB`) inside the `30,720 MiB` combined budget.
- **Zero-RAM `Q5_1` PLE streaming:** The `14.31 GiB` `Q5_1` Per-Layer Embedding table streams directly from NVMe via `O_DIRECT` (`~0 GiB` RAM) and is auto-detected alongside `IQ4_NL` (`10.73 GiB`) PLE tables.
- **Verification status:** ARM64 `aarch64` build, `gb10-30gb` contracts, `Q5_1` PLE codec, and registry/serving unit tests are verified on DGX CPU; live physical GB10 GPU benchmark/certification is pending GPU availability.

## Registered Models & Hardware Tracks

| Model / Alias | Format | Default Track | Default Reasoning | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `lamq14` / `Qwen4-35B-A3B-LookAtMyQuant-14.7GB` | Safetensors mmap | `lamq14` (`sm_120a`) | `high` | Primary RTX 5070 Ti 16 GB track |
| `Cyber-Q4_K_M` (`cyber_q4km.q4iq`) | `.q4iq` + `IQ4_NL` PLE GGUF | `core` (`sm_86`, `sm_120a`) | `high` | Primary RTX 3050 6 GB track |
| `LookAtMyQuant-5.3-13.5GB` | `lamq_experts.bin` + `lamq_meta.bin` | `core` (`sm_86`, `sm_120a`) | `high` | Hot-expert overlay for `zako-core` |
| `Swift-Qwen4-35B-A3B` `Q5_K_M` (`swift_q5km.q4iq`) | `.q4iq` (`~24.2 GiB`) + `Q5_1` PLE GGUF (`14.31 GiB`) | `gb10` / `core` (`auto`) | **`xhigh`** | DGX Spark `gb10-30gb` target (`0.0347` KLD, `92.31%` same top-p); `O_DIRECT` `Q5_1` PLE (`~0 GiB` RAM) |
| `Swift-Qwen4-35B-A3B*` (other formats) | `.q4iq` / LAMQ14 / GGUF | Auto by GPU | **`xhigh`** | Auto-defaults to `xhigh` reasoning (`off`/`low`/`high`/`xhigh` supported) |
| `iq3_xxs` | `.q4iq` | `iq3_xxs` | `high` | Ultra-compact quant track |
| `nvfp4` | NVFP4 | `nvfp4` / `gb10` | `high` | Blackwell / GB10 unified-memory track |

## Target-Matched Drafter Pairing

Speculative decode acceptance (`E[acc]`) depends on matching the drafter to the target quant:

- **`zako-lamq14` (`sm_120a`):** use `models/DFlash2/dflash2_m4_coding_v4.q4iq` (or `v3`), distilled directly from `zako-lamq14` via [`scripts/m4_drafter/`](../scripts/m4_drafter/).
- **`zako-core` (`sm_86`):** use `models/Cyber-Q4_K_M/dflash2_q4.q4iq`. Pairing `v4`/`v3` with `Cyber-Q4_K_M` or `LAMQ-5.3` lowers acceptance rate.

## Expected `models/` Directory Layout

```text
models/
├── Qwen4-35B-A3B-LookAtMyQuant-14.7GB/   # manifest.json, *.safetensors, tokenizer.json
├── Cyber-Q4_K_M/                         # cyber_q4km.q4iq, Qwen4-35B-A3B-Cyber-Q4_K_M.gguf, dflash2_q4.q4iq
├── LookAtMyQuant-5.3-13.5GB/             # lamq_experts.bin, lamq_meta.bin
├── DFlash2/                              # dflash2_m4_coding_v4.q4iq
├── Swift-Qwen4-35B-A3B/                  # swift_q5km.q4iq, Swift-Qwen4-35B-A3B-Q5_K_M.gguf (Q5_1 PLE), tokenizer
└── tokenizer-compat/                     # fallback tokenizer.json / tokenizer_config.json
```

Inspect what `zako` discovers locally without touching the GPU:

```bash
python3 engines/zako/tools/model_registry.py --models-dir models
```

## Model Weight Licenses

`zako` source code is licensed under GPL-3.0 ([`LICENSE`](../LICENSE)) with a GPLv3 Section 7 linking exception for NVIDIA CUDA and cuBLAS ([`LICENSE-CUDA-EXCEPTION`](../LICENSE-CUDA-EXCEPTION)); see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for preserved upstream kernel/table notices.

Model weights, tokenizers, quantized packs (`.q4iq`, GGUF, LAMQ safetensors), and DFlash2 drafter checkpoints are separate artifacts that retain their respective upstream licenses (e.g., Apache-2.0 for Qwen4-35B-A3B and `ukisai/Swift-Qwen4-35B-A3B`) and are not covered by `zako`'s GPL-3.0 code license.
