# Third-Party Notices

This repository incorporates or adapts third-party lookup tables and binary
layout definitions under their respective upstream licenses, and implements
clean-room support for third-party quantization and speculative decoding
formats.

## 1. `ggml` / `llama.cpp` (MIT License)

The following files in `zako` adapt quantization codebook tables, GGUF v3
binary block structs, wire type enums, and K-quant scale-unpacking routines
from `ggml-org/llama.cpp` (`ggml/include/ggml.h`, `ggml/src/ggml-common.h`,
`ggml/src/ggml-quants.c`, and GGML CUDA quantization headers):

- `engines/zako/csrc/core/ggml_iq_tables.cuh` — GGML I-quant codebook tables
  (`kmask_iq2xs`, `ksigns_iq2xs`, `iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`,
  `iq3xxs_grid`, `iq3s_grid`, `kvalues_iq4nl`, `iq1s_grid_gpu`).
- `engines/zako/csrc/core/ggml_iq_common.cuh` — GGML/GGUF block struct layouts
  (`block_q4_0`, `block_q8_0`, `block_q8_1`, `block_q4_K`, `block_q5_K`,
  `block_q6_K`, `block_iq4_nl`, `block_iq4_xs`, `block_iq3_s`, `block_iq3_xxs`,
  `block_iq2_s`, `block_iq2_xs`, `block_iq2_xxs`, `block_iq1_s`, `block_iq1_m`),
  `kvalues_iq4nl` table constants, and K-quant scale unpacking
  (`get_scale_min_k4`).
- `engines/zako/csrc/core/cpu_cold_moe.hpp` (lines 116–124) — K-quant 6-bit
  scale/min unpacking routine (`cpu_get_scale_min_k4`) adapted from GGML's
  `get_scale_min_k4` for CPU-offloaded MoE dequantization.
- `engines/zako/csrc/core/engine_contracts.hpp` (lines 931–939) — K-quant
  6-bit scale/min unpacking lambda (`get_sc_min`) adapted from GGML's
  `get_scale_min_k4` for host Q5_K/Q4_K contract verification.
- `engines/zako/csrc/core/model_format_iq.hpp` (lines 11–87) — GGUF v3 / GGML
  wire type enum (`GgmlType` IDs `GGML_TYPE_F32` through `GGML_TYPE_IQ4_XS`)
  and corresponding block-size / type-byte-size lookup tables for GGUF v3
  binary format compatibility.
- `tests/test_contracts.cpp` (lines 288–290) — GGML `kvalues_iq4nl` 16-entry
  non-linear IQ4_NL lookup table used in host dequantization contract tests.

Upstream copyright and MIT license notice:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Format & Architecture Attributions

No upstream source code is copied for the following components; `zako` provides
clean-room C++17/CUDA and Python implementations compatible with their
published formats and algorithms:

- **LookAtMyQuant (LAMQ) / Rotated Trellis (`RTR3` / `RTR4`) Layouts:**
  `zako` includes loaders and CUDA/CPU dequantization kernels compatible with
  LookAtMyQuant (`LAMQ-14.7GB`, `LAMQ-5.3-13.5GB`) `rtr3`/`rtr4` rotated
  trellis expert layouts and switchable router metadata.
- **DFlash2 Speculative Decoding Architecture:**
  `zako` implements a 5-layer quantized block drafter and hybrid speculative
  verification loop based on the DFlash2 speculative decoding architecture.
- **OpenAI GPT-2 Byte-Level BPE Mapping (`bytes_to_unicode`):**
  `engines/zako/tools/zako_serving/conversation.py` (formerly `serve_zako.py`) and
  `scripts/bench_p2_matrix.py` (lines 55–64) implement the published GPT-2 /
  Qwen byte-to-Unicode reversible BPE alphabet mapping for tokenizer decoding
  compatibility.

## 3. Model Weights, Tokenizers, and Drafter Checkpoints

Model weights, tokenizers, quantized packs, and drafter checkpoints are
distributed separately and retain their respective upstream licenses (for
example, Apache-2.0 for Qwen4-35B-A3B and `ukisai/Swift-Qwen4-35B-A3B`). They
are not covered by `zako`'s GPL-3.0 code license.
