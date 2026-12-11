# Blackwell `zako-lamq14` — P0/P1/P2 Empirical Verification Report

## 1. Hardware & Model Provenance
- **GPU:** NVIDIA GeForce RTX 5070 Ti (`sm_120a`, 70 SMs, `16,303 MiB` GDDR7, PCIe Gen 4 x16, Driver `617.42`, CUDA `12.9.86`)
- **CPU / RAM:** Intel Core i7-14700F (`28` logical CPUs, capped to `<= 12` threads), `47 GiB` host RAM (capped to `< 10 GiB` RSS)
- **Budgets Enforced:** `<= 70%` NVML VRAM (`<= 11,412 MiB`), `< 10 GiB` host RSS (`< 10,240 MiB`), `<= 12` CPU threads
- **Model / Profile SHA256:**
  - `models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB/config.json`: `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`
  - `models/DFlash2/dflash2_q4.q4iq`: `315ed661c82d1be9ca05885bb631689ac075f2e732137939a26d355168d4d208`
  - `profiles/lamq14_routing.bin`: `6d5543b3ede7594a4947b7aabb4415fbaebfe71e5ccf1248b005ee60c6cb9873`

## 2. P0 Correctness & Usability (Verified in `5127f8a` + `make -C engines/zako test-gpu`)
- Unified HTTP/SSE server (`engines/zako/tools/serve_zako.py --track lamq14`) with configurable speculative mode (`nospec|dflash2|lookup|hybrid`), tool calls, reasoning output, cancellation, and explicit HTTP 400 on context overflow.
- Distribution-preserving speculative sampling for nonzero temperature, top-p, top-k, and penalties (zero silent greedy fallback; verified seed-sensitive `32/32` diffs in `test-gpu`).
- Bit-exact GDN/PLE/KV/QSA state rollback verified via `--self-test-rollback` (`ple_conv=0 gdn_conv=0 gdn_rec=0 kv_q8_sc=0 qsa_cmp=0`, `t1_tok_diffs=0/18`).
- Wave 12 Two-Tier KV verified at 256K context (`NVML=11,310 MiB / 69.37%`, `RSS=7.65 GiB`, `pure_tps=64.05`, `prefill_tps=776.6`).

## 3. P1 Practical Throughput — Before vs. After (40-Run Non-Repetitive Suite)
- **Baseline Peak:** `RSS=5.15 GiB`, `NVML=11392 MiB (69.88%)`
- **After P1 Peak:** `RSS=5.4 GiB`, `NVML=11392 MiB (69.88%)`

| Regime / Mode | Baseline Decode TPS | P1 Decode TPS | Delta | Baseline E2E TPS | P1 E2E TPS | P1 Avg Accept |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy/nospec` | 68.77 | **68.18** | -0.9% | 49.92 | **51.77** | 1.000 |
| `greedy/dflash2` | 70.16 | **69.37** | -1.1% | 54.45 | **53.49** | 3.316 |
| `greedy/lookup` | 75.05 | **75.06** | +0.0% | 57.10 | **55.52** | 1.207 |
| `greedy/hybrid` | 68.24 | **81.65** | +19.7% | 53.92 | **59.76** | 3.909 |
| `sampled/nospec` | 50.66 | **64.29** | +26.9% | 40.14 | **48.89** | 1.000 |
| `sampled/dflash2` | 54.32 | **63.57** | +17.0% | 44.05 | **49.72** | 3.173 |
| `sampled/lookup` | 55.06 | **69.34** | +25.9% | 42.68 | **52.33** | 1.149 |
| `sampled/hybrid` | 44.00 | **63.39** | +44.1% | 33.75 | **48.10** | 3.016 |

### P1 Mechanisms Implemented
1. **Fast Sampled Decoding:** 2-pass max + `max - 20*T` filter + `std::nth_element` (~0.12 ms vs ~3.5 ms) + CUDA Graph re-enabled for sampled `decode_step`.
2. **Adaptive Verification Width (`T=4` / `T=8`) + `graph_df_draft_t4`:** 3-head draft graph + EMA acceptance controller (`ema >= 3.35` -> `T=8`, instant promotion on `n_acc == 4`).
3. **Predictive Expert Residency (`profiles/lamq14_routing.bin`):** Pre-sorts MoE experts by measured routing frequency descending before VRAM/UVA slab placement (`95.6%` MoE HIT on diverse code/reasoning corpus).
4. **Bounded Cross-Request Prefix Cache (`<= 512 MiB` Host RAM, `0` VRAM):** Snapshots full GDN/PLE/KV/QSA/DFlash state at `prompt_len - 1`.

## 4. Multi-Turn Prefix Cache Results (`benchmarks/results_lamq14_prefix_cache.json`)
- Prompt lengths: Turn 1 = `8677` tok, Turn 2 = `8721` tok (shared prefix = `8677` tok)
- RSS: cached `6.6 GiB` vs no-cache `6.43 GiB` (strictly `< 10 GiB`)

| Case | Cached TTFT | No-Cache TTFT | Speedup | Token Diffs |
| :--- | :---: | :---: | :---: | :---: |
| `turn1_cold` | `8998.3 ms` | `8867.5 ms` | **0.99x** | `0/32` |
| `turn1_exact_repeat` | `53.0 ms` | `8212.1 ms` | **155.03x** | `30/32` |
| `turn2_multiturn_continuation` | `296.3 ms` | `7980.3 ms` | **26.93x** | `0/32` |

*Note:* On `turn1_exact_repeat`, restoring at `prompt_len - 1` evaluates the final prompt token in a `T = 1` chunk instead of fusing it into a `T = 16` prefill chunk, causing a 1-ULP BF16/FP16 GEMM rounding tie-flip at token 0; `turn2_multiturn_continuation` (`+44` new tokens) matched `0/32` tokens bit-for-bit at `26.93x` TTFT speedup.

## 5. Rejected / Falsified Experiments & Measured vs. Theoretical Ceilings
- **Blackwell Native NVFP4 (`E2M1`) Requantization (Rejected):** Qwen4-35B-A3B-LAMQ-14.7GB uses 3/4-bit rotated Trellis LUTs (`RTR3`/`RTR4`); requantizing weights+activations to NVFP4 adds quantization error while `T=1..8` decode is GDDR7 + PCIe UVA bandwidth-bound, not Tensor-Core-FLOP-bound. Preserved BF16/FP32 Tensor Core precision.
- **Measured Practical vs. Synthetic Periodic Ceilings:**
  - Synthetic periodic lookup ceilings (`HYBRID`, `avg_accept ~100+`): `998.84 tok/s` (`DEF32768` @ 131K, Wave 11), `940.85 tok/s` (`DEF16384` @ 131K, Wave 10), `891.21 tok/s` (`DEF32768` @ 256K, Wave 11).
  - Representative non-repetitive workloads (`novel_code`, `code_edit`, `reasoning`, `tool_call`, `long_ctx_retrieval`): `64–118 tok/s` measured decode under `<= 70%` VRAM (`~40%` of MoE experts in UVA over PCIe Gen 4 x16). Reaching `>= 200` sustained TPS on non-repetitive workloads requires either (a) a coding-specialized DFlash drafter achieving `>= 5.5` avg accept on novel code or (b) higher VRAM expert residency than the `70%` (`11.4 GiB`) cap permits.

## 6. Reproducible Commands
```bash
export PATH="/usr/lib/wsl/lib:/usr/local/cuda/bin:$PATH"
make -C engines/zako lamq14 -j4
make -C engines/zako test && make -C engines/zako test-gpu
/opt/miniforge/envs/ocr/bin/python3.12 benchmarks/bench_lamq14_practical.py benchmarks/results_lamq14_p1.json
```
