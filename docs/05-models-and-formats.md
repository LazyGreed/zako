# Models, Weight Formats (`.q4iq`), and Conversion

`zako` uses a unified model registry ([`engines/zako/tools/model_registry.py`](../engines/zako/tools/model_registry.py)) that auto-discovers local Qwen4-35B-A3B weight packs under `<repo_root>/models/` (or `--models-dir`) and pairs them with the right backend track, tokenizer, drafter, and default reasoning effort.

## What is `.q4iq`?

`.q4iq` is `zako`'s custom 64-byte-aligned flat binary weight format (used for `cyber_q4km.q4iq`, `dflash2_q4.q4iq`, `dflash2_m4_coding_v4.q4iq`, etc.). It is **not** a new quantization scheme—it is a zero-loss pre-repacked container built from standard Hugging Face / GGUF checkpoints so the engine can mmap and stream weights without startup repacking overhead:

- **Byte-exact tensors:** Keeps quantized tensors (`IQ1_M`..`IQ3_S`, `IQ4_XS`, `Q4_K`..`Q6_K`, `Q8_0`, `BF16`, `F32`) byte-identical with zero re-quantization loss.
- **Contiguous per-expert blobs:** Packs each layer's 256 MoE experts as `[gate_e | up_e | down_e]` so the engine can split hot experts into Tier-1 VRAM, warm experts into Tier-2 pinned UVA RAM, and cold experts onto Tier-3 `O_DIRECT` NVMe through one unified pointer table.
- **Strips unused MTP layer:** Drops `blk.40.*` to reduce footprint.
- **Compact DFlash2 drafters:** Packs 5-layer DFlash2 drafters into Q4_0 (`~165 MiB`) or Q8_0 (`~300 MiB`).

## Weight Conversion Tools

### 1. GGUF -> `.q4iq` (`pack_q4km.py`)

Zero-PyTorch converter in [`engines/zako/tools/pack_q4km.py`](../engines/zako/tools/pack_q4km.py) for Qwen4-35B-A3B GGUFs (`Q4_K_M`, `GSQ-RCO-IQ3_XXS`, `IQ3_S`, `UD-IQ4_XS`, `UD-Q4_K_XL`) and DFlash2 drafters:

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

## Registered Models & Hardware Tracks

| Model / Alias | Format | Default Track | Default Reasoning | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `lamq14` / `Qwen4-35B-A3B-LookAtMyQuant-14.7GB` | Safetensors mmap | `lamq14` (`sm_120a`) | `high` | Primary RTX 5070 Ti 16 GB track |
| `Cyber-Q4_K_M` (`cyber_q4km.q4iq`) | `.q4iq` + PLE GGUF | `core` (`sm_86`, `sm_120a`) | `high` | Primary RTX 3050 6 GB track |
| `LookAtMyQuant-5.3-13.5GB` | `lamq_experts.bin` + `lamq_meta.bin` | `core` (`sm_86`, `sm_120a`) | `high` | Hot-expert overlay for `zako-core` |
| `Swift-Qwen4-35B-A3B*` | `.q4iq` / LAMQ14 / GGUF | Auto by GPU | **`xhigh`** | Auto-defaults to `xhigh` reasoning |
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
├── Swift-Qwen4-35B-A3B/                  # optional Swift checkpoint + tokenizer
└── tokenizer-compat/                     # fallback tokenizer.json / tokenizer_config.json
```

Inspect what `zako` discovers locally without touching the GPU:

```bash
python3 engines/zako/tools/model_registry.py --models-dir models
```
