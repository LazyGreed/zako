# Blackwell `zako-lamq14` — P0/P1/P2 Baseline & Wave 10 Delta (`v0.1.0` Historical Baseline)

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#context) explains prefix reuse and the distinction between cached and cold prefill. This technical document retains its original measurement scope.

Historical verification report for the P0/P1/P2 optimization milestone (`5127f8a` -> `37f31b0`) on RTX 5070 Ti 16 GB (`sm_120a`), plus its progression to the Wave 10 256K/32K snapshot (`b868f5b`, certified in [`release_cert_256k_sm120.json`](release_cert_256k_sm120.json)). For current `v0.1.0` (`8864719`) Wave 16–18 results, see [`03-blackwell-sm120-research.md`](03-blackwell-sm120-research.md) and [`04-benchmarks.md`](04-benchmarks.md).

## 1. Hardware & Provenance

- **GPU:** NVIDIA GeForce RTX 5070 Ti (`sm_120a`, 70 SMs, `16,303 MiB` GDDR7, PCIe Gen4 x16, Driver `617.42`, CUDA `12.9.86`)
- **CPU / RAM:** Intel Core i7-14700F (`<= 12` threads), `47 GiB` host RAM (`<= 10,000 MiB` RSS cap, `<= 11,412 MiB` / `70%` NVML VRAM cap)
- **SHA-256 Hashes:**
  - `models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB/config.json`: `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`
  - `models/DFlash2/dflash2_q4.q4iq` (P1/P2 baseline): `315ed661c82d1be9ca05885bb631689ac075f2e732137939a26d355168d4d208`
  - `models/DFlash2/dflash2_m4_coding_v3.q4iq` (Wave 10): `cf1938ccf5beae0afb35ef5c05c67d1e2a80383951cbce53234c9d551727bbc0`
  - `profiles/lamq14_routing.bin`: `6d5543b3ede7594a4947b7aabb4415fbaebfe71e5ccf1248b005ee60c6cb9873`

## 2. P0 Correctness & Wave 10 Status

- Unified OpenAI HTTP/SSE server (`serve_zako.py --track lamq14`) with `nospec|dflash2|lookup|hybrid`, `--dflash` override, tool calls, reasoning, cancellation, HTTP 429 queue cap, and HTTP 400 overflow rejection.
- Distribution-preserving speculative sampling verified seed-sensitive (`31/32`–`32/32` diffs) and permutation-equivalent (`HYBRID` pooled `TVD=0.0506`, `p_tvd=1.00` in Wave 10).
- Bit-exact rollback verified via `--self-test-rollback` (`0` diffs across PLE, GDN conv/rec, KV Q8 scales, QSA keys, and `0/18` token diffs).

## 3. P1 Practical Throughput — Before vs. After (40-Run Suite, `37f31b0`)

Measured on `benchmarks/bench_lamq14_practical.py` (`Peak RSS = 5.40 GiB`, `Peak NVML = 11,392 MiB / 69.88%`):

| Regime / Mode | Baseline Decode | P1 Decode | Delta | Baseline E2E | P1 E2E | P1 Avg Accept |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `greedy/nospec` | `68.77` | **68.18** | `-0.9%` | `49.92` | **51.77** | `1.000` |
| `greedy/dflash2` | `70.16` | **69.37** | `-1.1%` | `54.45` | **53.49** | `3.316` |
| `greedy/lookup` | `75.05` | **75.06** | `+0.0%` | `57.10` | **55.52** | `1.207` |
| `greedy/hybrid` | `68.24` | **81.65** | `+19.7%` | `53.92` | **59.76** | `3.909` |
| `sampled/nospec` | `50.66` | **64.29** | `+26.9%` | `40.14` | **48.89** | `1.000` |
| `sampled/dflash2` | `54.32` | **63.57** | `+17.0%` | `44.05` | **49.72** | `3.173` |
| `sampled/lookup` | `55.06` | **69.34** | `+25.9%` | `42.68` | **52.33** | `1.149` |
| `sampled/hybrid` | `44.00` | **63.39** | `+44.1%` | `33.75` | **48.10** | `3.016` |

P1 mechanisms: `nth_element` fast sampled decode (`~3.5 ms -> ~0.12 ms`) with CUDA Graphs re-enabled, adaptive `T=4/8` (`graph_df_draft_t4`), predictive routing residency (`95.6%` MoE HIT), and bounded `<= 512 MiB` prefix cache.

**Wave 10 (`b868f5b`) measured delta:** Adding `AdaptiveSpecCostModel`, SMEM-tiled LM8 GEMM, loop-invariant MoE RTR, Zero-VRAM union-KV prefill staging (`+53–99%` 32K–128K prefill), and the M4 `v3` coding drafter lifted 256K practical 8-workload mean from `81.65` (P1 5-task) to **108.96 tok/s** (`122.94` all-9 mean, `0` regressions, `11,320 MiB` peak VRAM).

## 4. Multi-Turn Prefix Cache (`benchmarks/results_lamq14_prefix_cache.json`)

Prompt lengths: Turn 1 = `8,677` tok, Turn 2 = `8,721` tok (`8,677` shared prefix). RSS: `6.60 GiB` cached vs `6.43 GiB` uncached.

| Case | Cached TTFT | No-Cache TTFT | Speedup | Token Diffs |
| :--- | :---: | :---: | :---: | :---: |
| `turn1_cold` | `8,998.3 ms` | `8,867.5 ms` | `0.99×` | `0 / 32` |
| `turn1_exact_repeat` | `53.0 ms` | `8,212.1 ms` | **155.03×** | `30 / 32`* |
| `turn2_multiturn_continuation` | `296.3 ms` | `7,980.3 ms` | **26.93×** | `0 / 32` |

*\*In the `37f31b0` study, restoring at `prompt_len - 1` evaluated the final prompt token at `T=1` instead of `T=16`, causing a 1-ULP BF16 tie-flip at token 0; Wave 10's 256K harness `turn1_exact_repeat` (`1,062` tok) passed with `0` diffs (`2.706s -> 0.036s` TTFT).*

## 5. Rejected Experiment, Theoretical Ceilings & `v0.1.0` Scope

- **NVFP4 (`E2M1`) Requantization (Rejected):** Adding NVFP4 on top of `RTR3`/`RTR4` trellis weights degrades accuracy without improving GDDR7/PCIe bandwidth-bound `T=1..8` decode.
- **Ceilings:** Synthetic periodic lookup hits `891.21–998.84 tok/s` (`DEF32768`, 256K/131K). Practical non-repetitive decode under `<= 70%` VRAM (`~40%` experts in UVA) reaches `78.5–173.1 tok/s` (`108.96` 8-workload mean in Wave 10).
