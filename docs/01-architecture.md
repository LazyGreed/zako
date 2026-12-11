# `zako` Unified Architecture (Domain-Driven Design)

`zako` unifies the RTX 3050 6GB (`sm_86`) and RTX 5070 Ti 16GB (`sm_120a`) inference engines into a single codebase with four bounded contexts:

1. **Dispatch Context (`engines/zako/csrc/zako_main.cpp`)**
   - Inspects `--backend` and `--model` (`.q4iq` / `--lamq-experts` vs `manifest.json` directory) and `execv`s either `zako-core` or `zako-lamq14`.
2. **Hardware Contract Context (`engines/zako/csrc/core/engine_contracts.hpp`, `profiles/`)**
   - `HardwareProfile::detect(vram_total_mb, getenv("ZAKO_PROFILE"))` selects `rtx3050-6gb` (`≤8` threads, `≤10,000 MiB` RAM, `≤5,050 MiB` VRAM) or `rtx5070ti-16gb` (`≤12` threads, `≤15,360 MiB` RAM, `≤11,412 MiB` VRAM).
   - `MemoryBudgetContract::enforce_caps()`, `SpeculativeStateGuard`, `ConfidenceVerifyPolicy`, and `ColdSchedulePolicy` enforce invariants in one place.
3. **Core Multi-Arch Engine (`engines/zako/csrc/core/`)**
   - Single `engine_iq.cu` binary supporting both **Cyber `Q4_K_M`/`IQ4_NL`** and **LookAtMyQuant-5.3-13.5GB (`rtr3`/`rtr4` + 4 switchable routers)** with CUDA-graph-safe `B>1` grouped kernels, DFlash2 block speculative decoding, paged `INT4`/`INT8` KV cache, AVX-VNNI LPT cold MoE, and Tier-4 `O_DIRECT` NVMe offload.
   - Compiles cleanly on both `sm_86` and `sm_120a`.
4. **Blackwell 262K Backend (`engines/zako/csrc/lamq14_sm120/`)**
   - Standalone `sm_120a` safetensors-mmap engine (`zako-lamq14`) built automatically when `ARCH=sm_120*`.
