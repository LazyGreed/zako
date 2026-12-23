# `engines/zako`

> **Research companion:** [Inference Under Constraint](../../website/public/research/inference-under-constraint.html#memory) introduces the native engine's memory contracts, verification and measurement methodology.

Multi-architecture C++17/CUDA inference engine (`sm_86` Ampere, `sm_120a` discrete Blackwell, and `sm_121a` GB10) with zero PyTorch or `llama.cpp` runtime dependencies.

## Layout

- `csrc/zako_main.cpp` — CLI dispatcher (`zako`) routing to `zako-core` or `zako-lamq14`.
- `csrc/core/` — Shared multi-arch engine (`zako-core`): Cyber `Q4_K_M`, `LookAtMyQuant-5.3-13.5GB` (`rtr3`/`rtr4`, zero-stack TF32 Tensor Core MoE, 1-pass `LAMQ_CHUNK_B = 2048`), 64-token 1-pass QSA INT8-TC indexer, FP16-TC sparse GQA8 verify, DFlash2 speculative decoding, paged `INT4`/`INT8` KV cache, AVX-VNNI cold MoE, Tier-4 `O_DIRECT` NVMe offload, and `HardwareProfile` contracts.
- `csrc/lamq14_sm120/` — Blackwell `sm_120a` standalone engine (`zako-lamq14`) for `LookAtMyQuant-14.7GB` (`131K–262K` safetensors mmap, Wave 12 Two-Tier KV, `K_TILE = 256` TF32 TC MoE, adaptive `T = 4/8` DFlash2 + `T = 128` graphed `HYBRID` verify, distribution-preserving speculative sampling, `--routing-profile`, bounded `<= 512 MiB` prefix cache, `--self-test-rollback`).
- `csrc/gemma4/` — Blackwell `sm_120a`/`sm_121a` standalone engine (`zako-gemma4`) for Gemma 4 NVFP4/vision/assistant inference.
- `csrc/apx/` — Experimental APX kernel microbenchmarks (`zako-apx-bench`).
- `tools/` — Model registry (`model_registry.py`), weight packers (`pack_q4km.py`, `pack_lamq_experts.py`, `pack_gemma4.py`), and `zako_serving/` (`web/` static console assets plus native/conversation/multimodal/telemetry helpers). HTTP/SSE serving is handled by Rust `services/zako-fe` and `services/zako-worker`.
- `profiles/` — Measured expert routing frequency histograms (`lamq14_routing.bin` in repo root `profiles/` + Q4EP profiles) for Tier-1 VRAM pinning.

## Build & Test

```bash
make -C engines/zako info
make -C engines/zako -j$(nproc)
make -C engines/zako test
make -C engines/zako test-gpu   # Blackwell sm_120a GPU regression suite
```
