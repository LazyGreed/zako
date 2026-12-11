# `engines/zako`

Unified multi-architecture C++/CUDA inference engine (`sm_86` Ampere + `sm_120a` Blackwell) with zero PyTorch or `llama.cpp` runtime dependencies.

## Layout

- `csrc/zako_main.cpp` — Unified CLI dispatcher (`zako`) auto-routing to `zako-core` or `zako-lamq14`.
- `csrc/core/` — Shared multi-arch engine (`zako-core`): Cyber `Q4_K_M`, `LookAtMyQuant-5.3-13.5GB` (`rtr3`/`rtr4` + 4 routers), DFlash2 speculative decoding, Paged KV (`INT4`/`INT8`), AVX-VNNI cold MoE, Tier-4 `O_DIRECT` NVMe offload, and `HardwareProfile` contracts.
- `csrc/lamq14_sm120/` — Blackwell `sm_120a` standalone engine (`zako-lamq14`) for `LookAtMyQuant-14.7GB` (`262K` safetensors mmap).
- `tools/` — `serve_zako.py` (OpenAI server for `zako-core`), `serve_lamq14.py` (OpenAI server for `zako-lamq14`), `pack_q4km.py`, `pack_lamq_experts.py`.
- `profiles/` — Measured Q4EP expert frequency histograms for Tier-1 VRAM pinning.

## Build & Test

```bash
make -C engines/zako info
make -C engines/zako -j$(nproc)
make -C engines/zako test
```
