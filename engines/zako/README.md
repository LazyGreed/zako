# `engines/zako`

Multi-architecture C++17/CUDA inference engine (`sm_86` Ampere and `sm_120a` Blackwell) with zero PyTorch or `llama.cpp` runtime dependencies.

## Layout

- `csrc/zako_main.cpp` — CLI dispatcher (`zako`) routing to `zako-core` or `zako-lamq14`.
- `csrc/core/` — Shared multi-arch engine (`zako-core`): Cyber `Q4_K_M`, `LookAtMyQuant-5.3-13.5GB` (`rtr3`/`rtr4`, zero-stack TF32 Tensor Core MoE, 1-pass `LAMQ_CHUNK_B = 512`), 64-token 1-pass QSA INT8-TC indexer, FP16-TC sparse GQA8 verify, DFlash2 speculative decoding, paged `INT4`/`INT8` KV cache, AVX-VNNI cold MoE, Tier-4 `O_DIRECT` NVMe offload, and `HardwareProfile` contracts.
- `csrc/lamq14_sm120/` — Blackwell `sm_120a` standalone engine (`zako-lamq14`) for `LookAtMyQuant-14.7GB` (`262K` safetensors mmap, `K_TILE = 256` TF32 TC MoE, `T = 128` graphed `HYBRID` verify).
- `tools/` — `serve_zako.py`, `serve_lamq14.py`, `pack_q4km.py`, `pack_lamq_experts.py`.
- `profiles/` — Measured Q4EP expert frequency histograms for Tier-1 VRAM pinning.

## Build & Test

```bash
make -C engines/zako info
make -C engines/zako -j$(nproc)
make -C engines/zako test
```
