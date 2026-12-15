# Source provenance

Historical audit evidence; not a certification of later changes. Retain attribution and third-party notices when changing the engine.

- **Audited Zako Commit:** `4a75089aeaaedde39cd34730412e42bc30578458` (`2026-12-14T13:09:23+07:00`)
- **Audit Generated (UTC):** `2026-12-14T06:36:58.480525+00:00`
- **Repository License:** `GPL-3.0-only WITH CUDA-Exception` (`LICENSE`, `LICENSE-CUDA-EXCEPTION`, `THIRD_PARTY_NOTICES.md`)
- **Reproducible Script:** `scripts/audit_provenance.py`
- **Machine-Readable Report:** `docs/provenance_audit.json` (schema `v1`)

> **Mandatory Provenance Caveat:** Zero exact, normalized-identifier, or structural matches against pinned upstream `HEAD` snapshots **NEVER proves independent ancestry**. Refactored, rewritten, algorithmically translated, or historically removed upstream code can evade automated token and AST/structural comparison. This report documents verifiable code-overlap evidence as of the pinned revisions below, not a mathematical proof of clean-room origin.

## 1. Git & Pre-Import History

- **Total commits in `LazyGreed/zako`:** 120
- **Root commit:** `ac06b29c515312606fa7318c8593d7e30dfe76d3` (`2026-12-11T13:11:04+07:00`, `Initial commit`)
- **Initial unified engine import:** `1f856eb707031acb3daa4eb676674b0651641aca` (`feat(zako): unify sm_86 Ampere + sm_120a Blackwell Qwen4-35B-A3B engine`)
- **GitHub fork metadata:** `fork = False`, `parent = None` (recorded for completeness only; not treated as provenance proof)

### Pre-Import Ancestor Repositories (Verified Public on GitHub)

| Repository | Status | Created | Last Pushed | Verified HEAD | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `LazyGreed/qwen4-35b-a3b-rtx3050` | `public_verified` | `2026-12-05T12:46:54Z` | `2026-12-11T05:03:29Z` | `a6e51cf3` | Ampere sm_86 engine lineage prior to unified zako import on 2026-12-11. |
| `LazyGreed/qwen4-35b-a3b-rtx5070ti` | `public_verified` | `2026-12-08T04:19:17Z` | `2026-12-11T06:10:40Z` | `ca134669` | Blackwell sm_120a LAMQ engine lineage prior to unified zako import on 2026-12-11. |

## 2. Pinned Upstream Repositories

| Upstream | Repository | License | Status | Pinned Commit | Scanned Files | Exact | Normalized | Structural |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `llama.cpp` | `ggml-org/llama.cpp` | MIT | `pinned_head_shallow_clone` | `0c3b20525649` | 2,163 | 62 | 374 | 56 |
| `vllm` | `vllm-project/vllm` | Apache-2.0 | `pinned_head_shallow_clone` | `5a57e6854063` | 7,792 | 9 | 173 | 5 |
| `tintero` | `GodGMN/tintero` | MIT | `pinned_head_shallow_clone` | `7970b7677b47` | 282 | 55 | 95 | 2 |
| `basalt` | `jesdga95/basalt` | MIT | `pinned_head_shallow_clone` | `7bef9ec3416f` | 2,199 | 183 | 613 | 12 |
| `strata` | `Niko1221/Strata` | MIT | `pinned_head_shallow_clone` | `68d642db54d4` | 4,364 | 641 | 1583 | 53 |
| `ninfer` | `Neroued/ninfer` | Apache-2.0 | `pinned_head_shallow_clone` | `dc60e8e94c35` | 3,094 | 23 | 478 | 2 |
| **Total** | **6 upstreams** | — | — | — | **19,894** | **973** | **3316** | **130** |

Full upstream commit SHAs:
- `ggml-org/llama.cpp`: `0c3b2052564943d0020427d7b6b8f18bde41d1e4` (`2026-12-14T07:27:30+01:00`)
- `vllm-project/vllm`: `5a57e6854063c46e88103fe26f5d89fe596da1fd` (`2026-12-14T14:21:14+08:00`)
- `GodGMN/tintero`: `7970b7677b47af5424f85e2d9457d74eb6f0b715` (`2026-12-13T19:19:16+01:00`)
- `jesdga95/basalt`: `7bef9ec3416f0efc8afefed55cce26d8d8ca0963` (`2026-12-14T05:59:44Z`)
- `Niko1221/Strata`: `68d642db54d4e41054f74ff09d9d173dbcaa446d` (`2026-12-12T02:47:57+01:00`)
- `Neroued/ninfer`: `dc60e8e94c3562386389b3ded024223e7000ffd1` (`2026-12-07T23:42:55+08:00`)

## 3. Methodology & Parser Limitations

`scripts/audit_provenance.py` executes three complementary detection passes across all covered Zako files (`c_cpp_cuda`, `python`, `shell`):

1. **Exact token-span comparison:** Language-aware tokenization (Python stdlib `tokenize` + C/C++/CUDA and Shell regex lexers stripping comments/whitespace), indexing `20`-token k-grams and extending maximal contiguous matches with `>= 28` tokens.
2. **Normalized-identifier token comparison:** Canonical alpha-renaming of non-keyword identifiers (`V0, V1, ...` in order of first appearance within `28`-token windows, preserving language/CUDA keywords and operators) with bijective span extension (`>= 40` tokens) to detect renamed-code copying.
3. **Structural / AST fingerprinting:** Python uses full stdlib `ast` (`python_stdlib_ast`) node-type skeletons + 6-gram Jaccard (`>= 0.55`) on functions/classes with `>= 35` AST nodes. C/C++/CUDA uses a deterministic lexical-structural & brace/control-flow skeleton extractor (`lexical_brace_control_flow_skeleton`).

**C/C++/CUDA Parser Limitation:** C/C++/CUDA structural comparison uses a deterministic regex lexer and brace/control-flow skeleton extractor rather than a full Clang/libclang AST. Preprocessor macro expansion, C++ template instantiation, and semantic type resolution are not evaluated.

## 4. Categorized Substantive Findings & Attribution Dispositions

Category totals across all 4,419 raw automated hits (exact + normalized + structural):
- `public_algorithm_format_compat`: **3930**
- `shared_third_party_constants`: **262**
- `unresolved_or_needs_review`: **227**

### 4.1 Shared Third-Party Constants & Routines (`shared_third_party_constants`)

| ID | Zako File & Lines | Upstream Provenance | Evidence | Attribution Disposition |
| :--- | :--- | :--- | :--- | :--- |
| F-01 | `engines/zako/csrc/core/ggml_iq_tables.cuh:1-849` | `ggml-org/llama.cpp` (`ggml/src/ggml-cuda/common.cuh`, `ggml/src/ggml-quants.c`) | 11 exact spans totaling 9,651 matched tokens (max span 4,096 tokens) against llama.cpp; also matched in downstream GGML consumers (strata, basalt, tintero). | Attributed under MIT License in THIRD_PARTY_NOTICES.md Section 1 (preserved). |
| F-02 | `engines/zako/csrc/core/ggml_iq_common.cuh:1-1060` | `ggml-org/llama.cpp` (`ggml/src/ggml-common.h`, `ggml/src/ggml-cuda/dequantize.cuh`) | 21 exact spans totaling 921 matched tokens (max span 108 tokens): GGML block structs, kvalues_iq4nl, get_scale_min_k4. | Attributed under MIT License in THIRD_PARTY_NOTICES.md Section 1 (preserved). |
| F-03 | `engines/zako/csrc/core/cpu_cold_moe.hpp:116-124` | `ggml-org/llama.cpp` (`ggml/src/ggml-cuda/dequantize.cuh:177-182`, `ggml/src/ggml-sycl/dequantize.hpp:1131-1137`) | 94 exact tokens / 98 normalized tokens (cpu_get_scale_min_k4 K-quant 6-bit scale/min unpacking routine). | Newly added to THIRD_PARTY_NOTICES.md Section 1 under MIT License (ggml / llama.cpp). |
| F-04 | `engines/zako/csrc/core/engine_contracts.hpp:931-939` | `ggml-org/llama.cpp` (`ggml/src/ggml-cuda/dequantize.cuh:177-182`) | 85 normalized tokens (get_sc_min lambda implementing GGML K-quant 6-bit scale/min bit unpacking for host Q5_K verification). | Newly added to THIRD_PARTY_NOTICES.md Section 1 under MIT License (ggml / llama.cpp). |
| F-05 | `tests/test_contracts.cpp:288-290` | `ggml-org/llama.cpp` (`ggml/src/ggml-quants.c`) | 46 exact tokens (16-entry kvalues_iq4nl lookup table used in contract unit tests). | Newly noted in THIRD_PARTY_NOTICES.md Section 1 under MIT License (ggml / llama.cpp). |

### 4.2 Public Algorithm / Format Compatibility & Standard Idioms (`public_algorithm_format_compat`)

| ID | Zako File & Lines | Matched Upstream(s) | Evidence | Disposition |
| :--- | :--- | :--- | :--- | :--- |
| F-06 | `engines/zako/csrc/core/model_format_iq.hpp:11-87` | `ggml-org/llama.cpp` (`ggml/include/ggml.h:218-242`) | 89 exact tokens (enum GgmlType wire IDs 0..23) and 1.000 lexical-structural Jaccard on ggml_type_size/ggml_blck_size switch tables. | GGUF v3 binary wire format compatibility; noted in THIRD_PARTY_NOTICES.md Section 1. |
| F-07 | `engines/zako/tools/serve_zako.py:1116-1123` | `ggml-org/llama.cpp` (`gguf-py/gguf/vocab.py:736-743`) | 71 exact tokens (also at serve_zako.py:2599-2606 and scripts/bench_p2_matrix.py:56-64; 0.770 AST Jaccard): canonical OpenAI GPT-2 byte-level BPE bytes_to_unicode() mapping. | Public GPT-2/Qwen byte-level BPE specification; noted in THIRD_PARTY_NOTICES.md Section 2. |
| F-08 | `engines/zako/csrc/core/kernels_iq_sm86.cuh:3492-3503` | `Niko1221/Strata` (`engine/src/inkling2/hip/ink_hip_strixhalo_decode.hip.h:1558-1569`) | 126 exact tokens: standard 256-thread shared-memory tree argmax reduction with lowest-index tie-breaking. | Standard CUDA/HIP parallel reduction idiom; no third-party notice required. |
| F-09 | `engines/zako/csrc/lamq14_sm120/lamq_dflash2_sm120.cuh:731-740` | `Niko1221/Strata` (`engine/src/inkling2/cuda/ink_dflash2_kernels.cuh:663-672`) | 124 exact / 140 normalized tokens (also lamq_fast_dense_sm120.cuh:1802-1807, 1911-1916): 8-way unrolled fmaf(wfN.x/y, xfN.x/y, a) dot-product inner loop. | Standard unrolled CUDA fmaf accumulation idiom; no third-party notice required. |
| F-10 | `engines/zako/csrc/lamq14_sm120/qwen4_ops_sm120.cuh:1797-1801` | `Niko1221/Strata, Neroued/ninfer, vllm-project/vllm` (`engine/src/kernels/cuda/native_bf16.cu:737-740`, `src/ops/common/cuda/mma.cuh:69-71`) | 53-78 exact tokens (also kernels_lamq_sm86.cuh:926-929): NVIDIA PTX mma.sync.aligned inline-assembly operand constraint lists. | Required NVIDIA PTX ISA inline-assembly syntax; no third-party notice required. |
| F-11 | `engines/zako/csrc/core/engine_contracts.hpp:799-826` | `jesdga95/basalt, Niko1221/Strata` (`src/program/quality_suite.cpp:36-62`, `engine/sycl/src/core/native_dense.cpp:86-109`) | 1.000 lexical-structural Jaccard: IEEE-754 binary16-to-binary32 bit-field conversion (sign/exp/subnormal/inf/NaN). | Standard IEEE-754 specification; no third-party notice required. |
| F-12 | `scripts/build_manifest.py:64-69` | `Niko1221/Strata, Neroued/ninfer, jesdga95/basalt` (`terminal/strata_control/calibration.py:84-89`, `tools/bench/ttft/corpus.py:30-35`) | 1.000 Python AST Jaccard: 6-line chunked hashlib.sha256 file hashing helper. | Trivial Python stdlib idiom; no third-party notice required. |

### 4.3 Actual Copied / Adapted Implementation (`copied_or_adapted_implementation`)

- **0 substantive non-GGML copied or adapted implementations detected** against the pinned `HEAD` snapshots of `vllm-project/vllm`, `GodGMN/tintero`, `jesdga95/basalt`, `Niko1221/Strata`, `Neroued/ninfer`, or non-attributed parts of `ggml-org/llama.cpp`.
- All verified third-party code reuse is confined to MIT-licensed `ggml` / `llama.cpp` quantization lookup tables, block layouts, and K-quant 6-bit scale-unpacking routines (`F-01`–`F-05`), which are now comprehensively attributed in `THIRD_PARTY_NOTICES.md`.

## 5. Unavailable Historical Sources & Unresolved Residual Matches

### 5.1 Unavailable / Unscanned Historical Sources

- **`upstream_historical_pre_head_commits`** (`all_pinned_upstreams`): `shallow_depth_1_clones_do_not_include_deleted_or_refactored_historical_upstream_files`
- **Pre-2026-12-05 local prototypes / unarchived scratch branches:** No public git history exists prior to `LazyGreed/qwen4-35b-a3b-rtx3050` (created `2026-12-05`) or `LazyGreed/qwen4-35b-a3b-rtx5070ti` (created `2026-12-08`).
- **Proprietary / unpublished reference implementations:** Any non-public LookAtMyQuant or DFlash2 training/conversion scripts not present in the 6 pinned repositories were not scanned.

### 5.2 Unresolved / Low-Signal Residual Matches

- **227 residual automated hits** remain tagged `unresolved_or_needs_review` in `docs/provenance_audit.json`. Manual sampling confirmed these are short coincidental alpha-renamed expressions (e.g., 8-way unrolled `fmaf(...)` matching `__dp4a(...)`, CLI flag chains, `#include` blocks, or generic tensor-name string literals). None exceeded 140 normalized tokens or showed non-trivial function-level algorithmic copying, but they remain preserved in `docs/provenance_audit.json` for full transparency and future manual inspection.

## 6. Complete File Inventory

### 6.1 Covered Files (81 files, 664,721 tokens)

| Path | Language | Lines | Tokens | Bytes |
| :--- | :--- | ---: | ---: | ---: |
| `engines/zako/csrc/zako_main.cpp` | `c_cpp_cuda` | 135 | 835 | 4,919 |
| `engines/zako/csrc/core/cpu_cold_lamq.hpp` | `c_cpp_cuda` | 357 | 3,737 | 14,917 |
| `engines/zako/csrc/core/cpu_cold_moe.hpp` | `c_cpp_cuda` | 1,512 | 15,995 | 67,185 |
| `engines/zako/csrc/core/engine_contracts.hpp` | `c_cpp_cuda` | 969 | 6,784 | 38,870 |
| `engines/zako/csrc/core/engine_iq.cu` | `c_cpp_cuda` | 7,989 | 86,409 | 451,711 |
| `engines/zako/csrc/core/ggml_iq_common.cuh` | `c_cpp_cuda` | 1,096 | 12,428 | 48,470 |
| `engines/zako/csrc/core/ggml_iq_tables.cuh` | `c_cpp_cuda` | 849 | 9,651 | 74,597 |
| `engines/zako/csrc/core/kernels_iq_sm86.cuh` | `c_cpp_cuda` | 4,649 | 47,228 | 204,006 |
| `engines/zako/csrc/core/kernels_iq_w4.cuh` | `c_cpp_cuda` | 4,681 | 57,604 | 219,853 |
| `engines/zako/csrc/core/kernels_lamq_sm86.cuh` | `c_cpp_cuda` | 1,133 | 13,522 | 54,541 |
| `engines/zako/csrc/core/lamq_rtr_common.hpp` | `c_cpp_cuda` | 52 | 182 | 1,287 |
| `engines/zako/csrc/core/model_format_iq.hpp` | `c_cpp_cuda` | 169 | 779 | 5,568 |
| `engines/zako/csrc/include/alloc_ledger.hpp` | `c_cpp_cuda` | 416 | 2,705 | 15,014 |
| `engines/zako/csrc/include/gb10_backend.hpp` | `c_cpp_cuda` | 303 | 1,842 | 12,963 |
| `engines/zako/csrc/include/hw_detect.hpp` | `c_cpp_cuda` | 194 | 1,270 | 8,152 |
| `engines/zako/csrc/include/serve_protocol.hpp` | `c_cpp_cuda` | 386 | 2,376 | 12,944 |
| `engines/zako/csrc/lamq14_sm120/json_lite.hpp` | `c_cpp_cuda` | 120 | 970 | 3,859 |
| `engines/zako/csrc/lamq14_sm120/lamq_alloc_ledger.hpp` | `c_cpp_cuda` | 149 | 1,003 | 5,755 |
| `engines/zako/csrc/lamq14_sm120/lamq_dflash2_sm120.cuh` | `c_cpp_cuda` | 2,135 | 19,734 | 89,002 |
| `engines/zako/csrc/lamq14_sm120/lamq_extra_kernels_sm120.cuh` | `c_cpp_cuda` | 608 | 5,819 | 25,235 |
| `engines/zako/csrc/lamq14_sm120/lamq_fast_dense_sm120.cuh` | `c_cpp_cuda` | 3,406 | 34,249 | 138,156 |
| `engines/zako/csrc/lamq14_sm120/lamq_kernels_sm120.cuh` | `c_cpp_cuda` | 401 | 3,200 | 15,293 |
| `engines/zako/csrc/lamq14_sm120/lamq_moe_ptr_sm120.cuh` | `c_cpp_cuda` | 2,132 | 19,010 | 88,269 |
| `engines/zako/csrc/lamq14_sm120/ple_embed_cpu.hpp` | `c_cpp_cuda` | 885 | 7,891 | 35,861 |
| `engines/zako/csrc/lamq14_sm120/qwen4_ops_sm120.cuh` | `c_cpp_cuda` | 3,676 | 30,873 | 150,237 |
| `engines/zako/csrc/lamq14_sm120/safetensors_mmap.hpp` | `c_cpp_cuda` | 185 | 1,834 | 6,982 |
| `engines/zako/csrc/lamq14_sm120/zako_lamq.cu` | `c_cpp_cuda` | 5,428 | 62,156 | 316,486 |
| `engines/zako/tools/model_registry.py` | `python` | 848 | 4,032 | 28,340 |
| `engines/zako/tools/pack_lamq_experts.py` | `python` | 191 | 1,671 | 8,431 |
| `engines/zako/tools/pack_q4km.py` | `python` | 542 | 4,826 | 23,808 |
| `engines/zako/tools/serve_lamq14.py` | `python` | 23 | 122 | 705 |
| `engines/zako/tools/serve_zako.py` | `python` | 3,927 | 25,838 | 171,127 |
| `scripts/bench_256k_full.py` | `python` | 551 | 3,309 | 21,855 |
| `scripts/bench_baselines.py` | `python` | 572 | 3,757 | 21,851 |
| `scripts/bench_energy_thermal.py` | `python` | 1,879 | 9,691 | 71,050 |
| `scripts/bench_heldout_coding.py` | `python` | 1,028 | 4,298 | 44,804 |
| `scripts/bench_p2_matrix.py` | `python` | 416 | 2,766 | 18,815 |
| `scripts/bench_protocol_v2.py` | `python` | 872 | 6,142 | 36,593 |
| `scripts/bench_quality.py` | `python` | 822 | 2,788 | 34,307 |
| `scripts/bench_workloads.py` | `python` | 522 | 3,250 | 20,978 |
| `scripts/build_manifest.py` | `python` | 217 | 1,246 | 6,734 |
| `scripts/common.sh` | `shell` | 23 | 82 | 1,369 |
| `scripts/eval_humaneval_plus.py` | `python` | 126 | 869 | 4,761 |
| `scripts/eval_lcb_v6.py` | `python` | 200 | 1,322 | 7,389 |
| `scripts/eval_long_context.py` | `python` | 1,630 | 8,663 | 64,260 |
| `scripts/launch.sh` | `shell` | 73 | 169 | 2,537 |
| `scripts/quality_check.py` | `python` | 563 | 4,660 | 25,871 |
| `scripts/soak_serve.py` | `python` | 1,838 | 11,548 | 76,924 |
| `scripts/verify_equivalence_gates.py` | `python` | 2,236 | 14,323 | 86,680 |
| `scripts/m4_drafter/bench_drafter_ab.py` | `python` | 252 | 1,879 | 12,644 |
| `scripts/m4_drafter/bench_p2_dflash_ab.py` | `python` | 37 | 225 | 1,174 |
| `scripts/m4_drafter/dflash2_model.py` | `python` | 314 | 3,192 | 13,918 |
| `scripts/m4_drafter/export_drafter.py` | `python` | 76 | 410 | 2,652 |
| `scripts/m4_drafter/harvest_coding_data.py` | `python` | 287 | 2,223 | 11,971 |
| `scripts/m4_drafter/inspect_drafter.py` | `python` | 138 | 939 | 5,780 |
| `scripts/m4_drafter/prompt_bank.py` | `python` | 254 | 1,347 | 41,127 |
| `scripts/m4_drafter/prompt_bank_ext.py` | `python` | 777 | 4,866 | 91,298 |
| `scripts/m4_drafter/q4iq_io.py` | `python` | 202 | 1,656 | 8,026 |
| `scripts/m4_drafter/test_m4_drafter.py` | `python` | 116 | 1,034 | 4,800 |
| `scripts/m4_drafter/train_dflash2_coding.py` | `python` | 542 | 4,505 | 23,139 |
| `benchmarks/bench_cross_engine.py` | `python` | 2,596 | 15,422 | 106,345 |
| `benchmarks/bench_lamq14_practical.py` | `python` | 230 | 1,490 | 10,006 |
| `engines/zako/tests/test_gb10_and_ledger.cpp` | `c_cpp_cuda` | 439 | 3,752 | 21,509 |
| `tests/test_256k_harness.py` | `python` | 1,051 | 6,883 | 45,409 |
| `tests/test_build_manifest.py` | `python` | 62 | 487 | 2,636 |
| `tests/test_cold_moe.cpp` | `c_cpp_cuda` | 166 | 2,245 | 7,521 |
| `tests/test_contracts.cpp` | `c_cpp_cuda` | 324 | 3,103 | 15,923 |
| `tests/test_cross_engine_bench.py` | `python` | 358 | 2,034 | 14,881 |
| `tests/test_energy_thermal.py` | `python` | 387 | 2,239 | 16,235 |
| `tests/test_equivalence_gates.py` | `python` | 375 | 2,359 | 15,289 |
| `tests/test_eval_suite.py` | `python` | 358 | 2,754 | 15,596 |
| `tests/test_gpu_regression.py` | `python` | 153 | 1,234 | 7,891 |
| `tests/test_hw_detect.cpp` | `c_cpp_cuda` | 133 | 862 | 5,440 |
| `tests/test_lamq14_gpu.sh` | `shell` | 120 | 609 | 5,843 |
| `tests/test_long_context_eval.py` | `python` | 293 | 1,674 | 12,584 |
| `tests/test_model_registry.py` | `python` | 419 | 2,867 | 18,911 |
| `tests/test_release_gate.py` | `python` | 209 | 1,473 | 8,763 |
| `tests/test_serve_worker.py` | `python` | 82 | 449 | 2,926 |
| `tests/test_serve_zako.py` | `python` | 2,460 | 17,601 | 110,359 |
| `tests/test_soak_and_cert.py` | `python` | 831 | 5,178 | 34,294 |
| `tests/test_spec_distribution.py` | `python` | 295 | 2,272 | 12,874 |

### 6.2 Excluded Files & Directories (25 entries)

| Path | Exclusion Reason |
| :--- | :--- |
| `.git/` | `vcs_metadata` |
| `.github/` | `ci_workflow_config` |
| `.pytest_cache/` | `test_cache` |
| `.venv/` | `python_virtualenv` |
| `deploy/` | `systemd_deployment_unit` |
| `docs/` | `documentation_and_generated_json_reports` |
| `models/` | `model_weights_and_checkpoints` |
| `profiles/` | `runtime_hardware_and_routing_profiles` |
| `techniques/` | `research_notes_markdown` |
| `website/` | `documentation_website_and_node_modules` |
| `.gitignore` | `root_metadata_or_license` |
| `LICENSE` | `root_metadata_or_license` |
| `LICENSE-CUDA-EXCEPTION` | `root_metadata_or_license` |
| `README.md` | `root_metadata_or_license` |
| `THIRD_PARTY_NOTICES.md` | `root_metadata_or_license` |
| `pyproject.toml` | `root_metadata_or_license` |
| `scripts/audit_provenance.py` | `audit_tooling` |
| `benchmarks/results_lamq14_baseline.json` | `generated_json_or_data` |
| `benchmarks/results_lamq14_p1.json` | `generated_json_or_data` |
| `benchmarks/results_lamq14_prefix_cache.json` | `generated_json_or_data` |
| `engines/zako/Makefile` | `build_makefile` |
| `engines/zako/README.md` | `documentation_or_non_source` |
| `engines/zako/profiles/` | `binary_profiles_or_non_source_dir` |
| `engines/zako/zako` | `compiled_build_binary` |
| `engines/zako/zako-core` | `compiled_build_binary` |
