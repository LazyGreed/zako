# Benchmarks and reproduction

Measurements are pinned to the stated commits, hardware, model formats and workloads. Configured context/output budgets are not equivalent to processing a full context or generating the entire output budget. Compare like-for-like; historical results are not fresh measurements of the current cluster.

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#benchmarks) explains practical workload measurements, benchmark interpretation and evidence limits. The historical certification and newer live receipts are reported separately.

## v0.1.1 Pinned Matrix — 256K Context (`262,144`) / 32K Max Tokens (`32,768`)

All four hardware profiles were re-benchmarked at `--max-seq 262144` (256K context window) with `max_tokens=32768` (32K output budget) on the identical architecture+coding prompt (`docs/01-architecture.md` slice, 1,588 Qwen tokens / 1,649 Gemma tokens) terminating naturally at EOS.

| Hardware / Arch | Backend / Model | Context / Max Tokens | KV Cache | Prefill (tok/s) | Decode (tok/s) | TTFT | Memory Ledger |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| **RTX 3050 6 GB** (`sm_86`) | `zako-core` · Cyber Q4_K_M + DFlash2 | `262,144` / `32,768` | `int4` (UVA) | **229.5** | **43.2** hybrid (`acc=4.31`, 664 tok) · 24.6 nospec | 6.92s | 4,743 / 5,050 MiB VRAM · 8,417 MiB pinned (8.93 GiB RSS) |
| **RTX 5070 Ti 16 GB** (`sm_120a`) | `zako-lamq14` · LAMQ 14.7 GB + DFlash2 | `262,144` / `32,768` | `fp8` | **695.9** (`732.7` wall) | **112.7** hybrid (`acc=4.38`, 483 tok) · 79.2 nospec | 2.28s | 9,597 MiB tracked / 11,064 MiB CUDA VRAM · 9,068 MiB RSS |
| **DGX Spark GB10** (`sm_121a`) | `zako-core` · Swift Q4_K_XL + DFlash2 | `262,144` / `32,768` | `int8` | **3,495.5** (`3,754.9` @ 2K) | **96.1** hybrid (`acc=3.05`, 572 tok) · 54.8 nospec | 0.46s | 26,591 MiB VRAM · 1,246 MiB pinned (27,837 MiB combined) |
| **DGX Spark GB10** (`sm_121a`) | `zako-gemma4` · Gemma 4 26B-A4B NVFP4 + APX | `262,144` / `32,768` | `fp8` | **1,990.0** cold · **2,526.0** warm · **2,626.3** APX 2K | **83.3** auto MTP (`acc=2.99`, 373 tok) · 65.8 nospec · 69.3 sampled | 0.83s | 14.68 GiB weights + 802 MiB assistant + 2.09 GiB FP8 KV/arena |

### APX v0.1.1 Highlights (DGX Spark GB10 · `sm_121a`)

- **Phase 1 (GPU Top-64 Sampling):** `189/189` `0-DIFF` in `auto` mode (`69.99 tok/s`, `acc=0.579`) and `240/240` `0-DIFF` in `nospec`, cutting decode energy by **-22.6%** (`0.3906 → 0.3022 J/tok`).
- **Phase 2C (Blackwell FP8-E4M3 QKV/O + Padded NVFP4 MoE Prefill):** **+10.2%** 2K prefill speedup (`2,382.55 → 2,626.28 tok/s`).
- **Phase 3 (Sliding-Window KV Fix + Static APX Dispatch):** 16K Khmer+English RAG NIAH **`PASS=True | exact_match=True`** (`2,319.64 tok/s`, TTFT `7.07s`); FP8 KV gives **+11.9%** decode over BF16 KV (`63.70` vs `56.91 tok/s`). Full details in [APX v0.1.1 Spec](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/08-apx-v011-spec.md).

### v0.1.2 Verified Feature Receipts

- **Gemma 4 Prefix KV Caching (`zako-gemma4`, DGX GB10 `sm_121a`):** Multi-turn KV reuse with sliding-window ring-buffer overwrite guard (`ZAKO_GEMMA4_PREFIX_CACHE=0` toggle) and OpenAI `usage.prompt_tokens_details.cached_tokens` reporting: **4.53x–6.54x faster Turn-2 TTFT** (`10,297 tok/s` cached prefill, `cached_tokens=1386`), **32/32 0-DIFF**.
- **Gemma 4 Long-Context FlashDecoding Split-KV (`gemma4_flash_decode.cuh`, DGX GB10 `sm_121a` @ 250K ctx):** GQA-8 grouped CTA + vectorized `uint4` FP8/BF16 loads + CUDA-graph-safe split-KV online softmax: **2.06x faster** exact single-layer FP8 decode (`4.702 ms -> 2.280 ms`, **224.6 GB/s** = 82% of GB10 raw DRAM roof), plus optional `ZAKO_GEMMA4_SPARSE_TOPK=64` block-max sparse mode (`0.159 ms`, **29.51x**).
- **Gemma 4 on RTX 5070 Ti `sm_120a` via UVA Cold-Expert Spill (`gemma4_uva_spill.cuh`):** Fits `14.68 GiB` NVFP4 weights inside RTX 5070 Ti's `11,412 MiB` VRAM cap (`11,408.96 MiB` planned: 59–66% hot experts in GDDR7 VRAM, 34–41% cold experts in mapped UVA pinned host RAM), **0-DIFF bit-exact** on production NVFP4 MoE kernels.
- **GPU-Side JSON/Grammar Constrained Decoding + 2–4 Slot Continuous Batching (`gpu_grammar_mask.cuh`, `zako_serving`):** Fused bitmask masking inside Phase 1 GPU Top-64 (zero full-vocab D2H transfer), OpenAI `response_format` (`json_object` / `json_schema`), and `--serve-batch --max-slots 2..4` continuous batching.
- **Qwen4 (`zako-lamq14`, RTX 5070 Ti `sm_120a`) GPU Top-64 + `select_apx_precision()`:** Ported Phase 1 GPU Top-64 (`+0.00 MiB` VRAM, **64/64 0-DIFF**, **+17.7%** sampled decode `70.88 -> 83.45 tok/s`) and Phase 3/4 static APX precision dispatch with `ZAKO_APX_FORCE`.

## Live receipts — 2026-12-14 (post-release)

These checked-in live-run artifacts supplement, not replace, the historical v0.1.0 certificates below. The cross-engine harness used 16,384 maximum sequence length, single-stream serving, and 256 maximum new tokens (128 on GB10). No new 256K certification or independent engine comparison is implied.

### Cross-engine harness: Zako-only measured results

| Architecture / model | Trials per workload | NOSPEC / HYBRID practical median tok/s | HYBRID median TTFT (ms) | HYBRID task success | HYBRID budget | Paired HYBRID speedup (95% bootstrap CI; pairs) |
|---|---:|---:|---:|---:|---|---|
| `sm_86` / Cyber Q4_K_M | 1 | 24.90 / 50.40 | 598.72 | 75.0% | PASS | 1.905x (1.709–2.120; 10) |
| `sm_120a` / LookAtMyQuant 14.7GB Q4_K_M | 3 | 78.90 / 110.36 | 173.71 | 50.0% | FAIL | 1.421x (1.359–1.490; 30) |
| `sm_121a` / Swift Q5_K_M | 2 | 54.45 / 105.25 | 129.10 | 37.5% | PASS | 1.978x (1.880–2.101; 20) |

All three receipts contain four Zako policies (NOSPEC, LOOKUP, DFLASH2, HYBRID); llama.cpp, vLLM, Tintero, Basalt and Strata are N/A (not installed). No concurrent runs or third-party ranking. Paired bootstrap estimates pool ten workload types, including sampled coding and repeated turns; synthetic lookup is separate. The one-trial Ampere result has no independent repeat per workload. Different quantizations and output limits prevent a controlled cross-GPU comparison. The Blackwell HYBRID budget failure is retained, not treated as a compliant performance result.

Cross-engine run provenance (commit `1904e28b`; dirty checkouts on Ampere and GB10, clean on RTX 5070 Ti):
- [results_cross_engine_sm86.json](../benchmarks/results_cross_engine_sm86.json) — 2026-12-14T06:46:34Z; model SHA-256 prefix `718f8cb81e5d9b8a`.
- [results_cross_engine_sm120.json](../benchmarks/results_cross_engine_sm120.json) — 2026-12-14T06:43:47Z; model SHA-256 prefix `88ee40b1ba88c297`.
- [results_cross_engine_sm121.json](../benchmarks/results_cross_engine_sm121.json) — 2026-12-14T06:46:25Z; model SHA-256 prefix `76c92ed93b367569`.

### Energy and thermal telemetry

Mean decode energy per output token (gross / idle-subtracted net), not energy per successful task. Separate workload from the cross-engine matrix.

| Architecture | Sensor scope | NOSPEC J/tok | HYBRID J/tok | NOSPEC / HYBRID tok/s | Task success N / H | Stabilized N / H | Throttled N / H |
|---|---|---:|---:|---:|---:|---|---|
| [energy_thermal_sm86.json](energy_thermal_sm86.json) | whole system | 5.7872 / 3.5560 | 3.4857 / 2.1984 | 26.21 / 46.34 | 75% / 75% | no / no | no / yes |
| [energy_thermal_sm120.json](energy_thermal_sm120.json) | gpu only | 2.2107 / 1.3277 | 1.6716 / 0.9996 | 58.80 / 76.97 | 100% / 100% | yes / no | no / no |
| [energy_thermal_sm121.json](energy_thermal_sm121.json) | gpu only | 0.6222 / 0.3569 | 0.3528 / 0.2145 | 50.60 / 97.18 | 100% / 100% | yes / no | no / no |

Ampere reports platform DC telemetry (RAPL psys; adapter conversion loss excluded); RTX 5070 Ti and GB10 report GPU-only telemetry, not wall or whole-system energy. Do not rank architectures by these mixed sensor scopes. HYBRID failed initial thermal stabilization on all three; Ampere also throttled and both policies scored 75% task success, below the 90% recommendation gate. Although the receipt recommends HYBRID, the Ampere recommendation is not quality/thermal-qualified. Repeat with matched stable temperatures before claiming causal energy gains.

### Equivalence and resource gates

| Architecture | Greedy parity | Statistical equivalence | Rollback | Task quality | Resource/fallback | Overall |
|---|---|---|---|---|---|---|
| [equivalence_gates_sm86.json](equivalence_gates_sm86.json) | PASS | PASS | PASS | PASS | PASS | PASS |
| [equivalence_gates_sm120.json](equivalence_gates_sm120.json) | PASS | PASS | PASS | PASS | PASS | PASS |
| [equivalence_gates_sm121.json](equivalence_gates_sm121.json) | PASS | PASS | PASS | PASS | PASS | PASS |

- Ampere (`sm_86`, `n_draws=256`, `4,096` tok/group, power `0.999929`): Top-K-binned TVD 95% upper bounds are `0.0464` (`lookup`), `0.0527` (`dflash2`), and `0.0454` (`hybrid`), all `<= 0.10`; peak VRAM `4,988.0 / 5,050.0 MiB` (`process_compute_apps`, `1,101` samples), RAM `9,622.2 / 10,000.0 MiB`.
- RTX 5070 Ti (`sm_120a`, `589` samples): WSL2 WDDM `--query-compute-apps` returns `[N/A]`, so process VRAM is accounted via `zako-lamq14` `AllocLedger` (`10,122.0 / 11,412.0 MiB`, `62.09% <= 70%`) with whole-GPU observed VRAM (`14,325.0 MiB`, including Windows desktop compositor) recorded alongside; RAM `6,071.3 / 10,000.0 MiB`.
- GB10 (`sm_121a`): all five gates pass (`25,848.3 / 30,720 MiB` unified); finite tests do not prove universal equivalence across every sampling configuration.

### Long-context evaluation (live receipts)

| Receipt | Scope | Grading | Mean decode (tok/s) | Memory / Contract |
|---|---|---|---|---|
| [long_context_eval_sm121.json](long_context_eval_sm121.json) | `8k` / `32k` / `64k` / `128k` (`hybrid`) | **16/16 PASS** | `91.6` / `76.6` / `80.9` / `90.5` | `29,956.3 / 30,720 MiB` unified (16/16 PASS; `250k`, `gen32k` skipped & disclosed) |
| [long_context_eval_sm120.json](long_context_eval_sm120.json) | `8k` / `32k` / `64k` (`hybrid`) | **12/12 PASS** (11× `1.0`, 1× `0.9`) | — | RAM `9,291.7–9,989.4 MiB` (12/12 PASS); whole-GPU WSL2 VRAM fallback `13,680–13,696 MiB` flagged prior to `DONE` ledger wiring |

#### Live 256K Prefill & 32K Continuous Decode (`42b31ed`, `HYBRID`, `T=0`, `--ignore-eos`)

Cold `256,000`-token repo-corpus prefill (`ZAKO_PREFIX_CACHE=0`, `max_new=64`) followed by a `32,768`-token continuous decode (`max_seq=262,144`) on live silicon:

| Hardware / Profile | 256K Cold Prefill | Decode @ 256K (`64` tok) | 32K Continuous Decode (`32,768` tok) | Peak Memory / Contract |
|---|---|---|---|---|
| **DGX Spark GB10** (`sm_121a`, `zako-core`, `Swift-Q4_K_XL` **default**, `int8` KV) | **`3,597.3 tok/s`** (`71.25s` TTFT, `72.92s` wall, NIAH PASS) | **`76.0 tok/s`** (`2.822×` acc, `128` tok) | **`129.4 tok/s`** (`253.24s`, `4.481×` acc, `0` bad IDs) | **`27,837.2 / 30,720.0 MiB`** unified (`26,591.3` VRAM + `1,245.9` pinned, `100%` VRAM experts) — **PASS** |
| **DGX Spark GB10** (`sm_121a`, `zako-core`, `Swift-Q5_K_M`, `int8` KV) | **`3,577.6 tok/s`** (`72.44s` wall) | **`79.2 tok/s`** (`2.739×` acc) | **`153.8 tok/s`** (`213.12s`, `4.220×` acc) | **`29,873.1 / 30,720.0 MiB`** unified (`28,192.5` VRAM + `1,680.6` pinned) — **PASS** |
| **RTX 5070 Ti 16 GB** (`sm_120a`, `zako-lamq14`, `LAMQ-14.7GB` + M4 `v4`, `q8_0` KV) | **`743.25 tok/s`** (`336.37s` wall) | **`47.77 tok/s`** (`2.333×` acc) | **`115.26 tok/s`** (`268.71s`, `5.158×` acc) | **`9,596.7` tracked / `11,064.4 cuda_used <= 11,412 MiB`**, RSS **`9,069.3 <= 10,000 MiB`** — **PASS** |

### Expert residency A/B

Phase-shift workload; static versus adaptive LRU, LFU and prefetch. Promotion requires at least 1.03x speedup, at most 2% p95 regression and safety gates.

| Receipt | Adaptive speedup vs static (LRU / LFU / prefetch) | Decision |
|---|---|---|
| [residency_ab_sm86.json](residency_ab_sm86.json) | 0.998x / 0.998x / 0.998x | KEEP_STATIC |
| [residency_ab_sm120.json](residency_ab_sm120.json) | 1.000x / 1.000x / 1.000x | KEEP_STATIC |
| [residency_ab_sm121.json](residency_ab_sm121.json) | 1.000x / 1.000x / 1.000x | KEEP_STATIC |

GB10 resolves all requested policies to the same unified pool; this is not evidence of distinct adaptive implementations improving GB10 performance. Retain static on all profiles.

### Source provenance audit

See [provenance_audit.md](provenance_audit.md) and [provenance_audit.json](provenance_audit.json) (audited commit `4a75089a`, 81 files, six pinned upstreams). The 4,419 raw overlapping automated hits comprise 973 exact, 3,316 normalized-identifier and 130 structural matches; 3,930 are categorized as public algorithm/format compatibility, 262 as shared third-party constants, and 227 as unresolved or needing review. Hits are not unique copied lines or proof of ancestry. The audit records pre-import Ampere and Blackwell repositories and no GitHub fork parent; neither establishes independent implementation. Shallow upstream history and lexical C/C++/CUDA structural analysis (not a full AST) limit conclusions. Consult the curated findings and attribution dispositions in the audit before making provenance claims.

---

## Historical v0.1.0 certification

All historical `v0.1.0` measured results below are captured under `262,144` context and `32,768` max output with hardware contracts enforced (`gb10-30gb`: `<= 30,720 MiB` unified, `<= 8` threads; `rtx5070ti`: `<= 11,412 MiB` VRAM, `<= 10,000 MiB` RAM, `<= 12` threads; `rtx3050`: `<= 5.69 GiB` / `<= 5,050 MiB` cert VRAM, `<= 10,000 MiB` RAM, `<= 8` threads).

Source certificates & live verification logs:
- [`07-gb10-sm121a-dgx.md`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/07-gb10-sm121a-dgx.md) — DGX Spark GB10 (`sm_121a`, `aarch64`, `8864719`, `Swift-Qwen4-35B-A3B-Q5_K_M` + `DFlash2`)
- [`03-blackwell-sm120-research.md`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/03-blackwell-sm120-research.md), [`release_cert_256k_sm120.json`](release_cert_256k_sm120.json) & [`eval_v010_sm120.json`](eval_v010_sm120.json) — RTX 5070 Ti 16 GB (`sm_120a`, `8864719` Wave 18, `zako-lamq14` + M4 `v4`, 6/6 gates PASS)
- [`02-ampere-sm86-research.md`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/02-ampere-sm86-research.md), [`release_cert_256k_sm86.json`](release_cert_256k_sm86.json) & [`eval_v010_sm86.json`](eval_v010_sm86.json) — RTX 3050 Laptop 6 GB (`sm_86`, `8864719` / `930b98a`, `zako-core` + `DFlash2`, 6/6 gates PASS)

**Interpretation and provenance.** Configured 256K capacity and 32K output limits do not imply a simultaneous 256K prompt plus 32K completion. Prefill comparisons mix lengths, quantizations, cache states and decoding modes. Prefer same-profile NOSPEC/HYBRID comparisons; the eight-workload mean excludes the synthetic lookup ceiling. Cached prefix throughput is state reuse, not fresh-token computation. The historical RTX 5070 Ti certificate identifies a dirty checkout at e48e95e; both discrete-profile certificates predate the current website snapshot. Finite distribution tests do not prove equivalence across every sampling configuration. No independent matched-engine baseline has been established; see the live cross-engine harness receipts above.

## 0. Current `v0.1.0` (`8864719`) Cross-GPU Summary

| Metric | DGX Spark GB10 (`sm_121a`, `Swift-Q5_K_M`) | RTX 5070 Ti 16 GB (`sm_120a`, `LAMQ-14.7GB` Wave 18) | RTX 3050 6 GB (`sm_86`, `Cyber-Q4_K_M`, `--kv int8`) |
| :--- | :--- | :--- | :--- |
| **Memory Peak / Cap** | `29,137.0` (`nospec`/`lookup`) / `29,873.1 MiB` (`hybrid`) `<= 30,720 MiB` (`10,240/10,240` 100% VRAM experts) | `11,082.4 / 11,412 MiB` VRAM (`+0.0 MiB` Wave 18) · `7,896.1 / 10,000 MiB` RSS | `4.60 GiB` ledger / `4.90 GiB` `nvidia-smi` (`<= 5.69 GiB`) · `159 MiB` DFlash2 VRAM |
| **Prefill (No DFlash2)** | 2K (`B=2044`): **4,149.8** cold PLE (`+17.6%`) / **4,248.4** warm (`+7.8%`), `lookup` **3,935.3** (`+20.2%`) | 16K (`T=4096`): **3,056.8–3,084.5** diverse / **3,544.0** homo | 250K cert (`int4`): `582.95` · 24K NIAH (`int8`): `228` |
| **Prefill (`+DFlash2`)** | 2K (`B=2044`): **3,697.3** (`+21.4%`, `79.8` dec) · 256K cold: **3,577.6 tok/s** (`72.44s`, `79.2` dec) | 1K **1,503.2** · 4K **2,316.5** · 16K **2,536.5** (**3,303.6** @ `pf_chunk=4096`) · 64K **1,884.3** cold / **409,453.9** cached · 256K cold **743.25 tok/s** (`336.4s`, `47.8` dec) | 24K NIAH (`int8`): `228 tok/s` |
| **Decode `NOSPEC` (`T=0`)** | `53.6 tok/s` | `83.6 tok/s` | `23.8 tok/s` (`24.6–29.6` `lookup`) |
| **Decode `HYBRID` (`T=0`)** | **98.1–160.4 tok/s** (`128/128 0-DIFF`) | **153.5–337.1 tok/s** (`0-DIFF`) | **40.5** `dflash` (`1.70×`) · **40.0** `hybrid` (`3.256×` acc, `128/128 0-DIFF`) |
| **Decode `HYBRID` (`T>0`, `1.0/0.95/20`)** | **75.5–103.9 tok/s** · `think_temp=1.0 -> 0.7` **105.9 tok/s** (`acc 3.948`) | **81.9–234.5 tok/s** · `think_temp=1.0 -> 0.7` **79.4–83.3 tok/s** | **46.0 tok/s** (coherent) |
| **Long-Context NIAH** | 64K PASS (`3,573.1` pf / `91.0` dec) · 128K PASS (`3,513.7` pf / `76.3` dec) | 64K PASS (`1,884.3` pf / `98.35` dec cold; `107.09` dec cached) · 250K cert PASS | 24K PASS (`228` pf / `29.9` dec, `4.89 GiB`) · 250K cert PASS |
| **Gates & Parity** | `4/4` CPU tests · `128/128 0-DIFF` · `io_uring` QD=32 PLE (`37.3×`) | `STACK:0 LOCAL:0` · `4/4 test-gpu` · `0-DIFF` · 6/6 cert | `4/4` CPU tests · `128/128 0-DIFF` · 6/6 cert |

## 1. Measured Results: 9-Workload Matrix (`max_seq = 262,144`)

| Workload | In / Out | RTX 5070 Ti `NOSPEC` | RTX 5070 Ti `HYBRID` | 5070 Ti Gain | RTX 3050 `NOSPEC` | RTX 3050 `HYBRID` | 3050 Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `novel_code` | `73` / `96` | `82.7` | **91.7** | `1.11×` | `22.3` | **26.7** | `1.20×` |
| `code_edit` | `219` / `96` | `83.0` | **104.3** | `1.26×` | `22.6` | **42.6** | `1.89×` |
| `tool_call` | `65` / `26` | `85.8` | **173.1** | `2.02×` | `24.3` | **36.5** | `1.50×` |
| `reasoning` | `101` / `96` | `76.7` | **101.6** | `1.32×` | `26.1` | **46.3** | `1.77×` |
| `long_needle` | `11,966` / `15` | `67.9` | **96.9** | `1.43×` | `24.4` | **36.3** | `1.49×` |
| `bug_fix` | `164` / `96` | `74.8` | **78.5** | `1.05×` | `25.2` | **48.7** | `1.93×` |
| `multi_tool_json` | `82` / `63` or `36` | `83.5` | **102.0** | `1.22×` | `26.0` | **31.7** | `1.22×` |
| `sql_analytics` | `67` / `96` | `79.2` | **123.6** | `1.56×` | `24.8` | **44.6** | `1.80×` |
| **Practical 8-Mean** | — | **`79.20`** | **`108.96`** | **`1.38×`** | **`24.46`** | **`39.17`** | **`1.60×`** |
| `synthetic_lookup_ceiling` | `134` / `92` | `84.7` | **234.8** | `2.77×` | `27.5` | **81.4** | `2.96×` |
| **All-9 Mean** | — | **`79.81`** | **`122.94`** | **`1.54×`** | **`24.80`** | **`43.87`** | **`1.77×`** |

Units: decode `tok/s`. Both GPUs report `0` regressions vs `NOSPEC` and `all_task_ok = true`.

## 2. 256K OpenAI Coding-Harness Suite (`6 / 6` Pass on Both GPUs)

| Scenario | RTX 5070 Ti (`sm_120a`, `q8_0`) | RTX 3050 (`sm_86`, `int4`) |
| :--- | :--- | :--- |
| 1. Multi-turn prefix cache (`1,062` tok) | `2.706s -> 0.036s` TTFT · `139.86 tok/s` (`0` diffs) | `2.187s -> 0.105s` TTFT · `18.42 tok/s` (`0` diffs) |
| 2. Tool JSON + stop + usage | `edit_file` parsed (`34` tok, `0.639s`) | `edit_file` parsed (`32` tok, `2.017s`) |
| 3. Mid-stream disconnect recovery | `RECOVERED_OK` | `RECOVERED_OK` |
| 4. `max_queue=2` backpressure | `3× HTTP 200`, `1× HTTP 429` | `3× HTTP 200`, `1× HTTP 429` |
| 5. Overflow `400` + `32,768` accept | `HTTP 400 context_length_exceeded` + `32K` OK | `HTTP 400 context_length_exceeded` + `32K` OK |
| 6. `61,203`-tok needle + `2,250`-tok decode | `1,229.1 tok/s` prefill (`49.8s`) · `127.06 tok/s` decode | `570.8 tok/s` prefill (`107.2s`) · `48.98 tok/s` decode |
| Peak VRAM / Peak Service RSS / Orphans | `10,040 MiB` (`61.58%`) / `9,423.4 MiB` / `0` | `5,024 MiB` (`81.77%`) / `3,605.9 MiB` (`9,144.7` HWM) / `0` |

## 3. Parity & Speculative Distribution Equivalence

Both tracks are tested at `temperature=0.9, top_p=0.95, top_k=40` (`48` independent draws, `max_new=8`, permutation `α=0.01`), alongside `T>0` exact Leviathan rejection sampling (`min(1, p/q)` + residual) at `1.0/0.95/20/0.0` and `think_temp=1.0 -> 0.7`:

| Check | RTX 5070 Ti (`sm_120a`) | RTX 3050 (`sm_86`) | DGX Spark (`sm_121a`) |
| :--- | :--- | :--- | :--- |
| Greedy parity (`DFlash2` & `HYBRID` vs `NOSPEC`) | `0 / 32` diffs (`256/256` Wave 18) | `128 / 128 0-DIFF` (`930b98a`) | `128 / 128 0-DIFF` |
| Rollback self-test (GDN/PLE/KV/QSA) | `0` state diffs · `0 / 18` tok diffs | `0 / 32` tok diffs (`avg_accept=4.429`) | Verified (`4/4` CPU tests) |
| `DFlash2` pooled permutation test (`336` steps) | `TVD=0.0774`, `p_tvd=0.9905`, `p_chi2=0.9465` | `TVD=0.0923`, `p_tvd=1.00`, `p_chi2=1.00` | Exact `T>0` rejection verified live |
| `HYBRID` pooled permutation test (`336` steps) | `TVD=0.0506`, `p_tvd=1.00`, `p_chi2=0.9855` | `TVD=0.0625`, `p_tvd=1.00`, `p_chi2=1.00` | Exact `T>0` rejection verified live |

## 3.5. Wave 13B Live `v0.1.0` Certification Suite (`eval_v010_*.json`)

| Gate / Benchmark | RTX 5070 Ti (`sm_120a`, `zako-lamq14` + M4 `v4`) | RTX 3050 6 GB (`sm_86`, `zako-core`) |
| :--- | :--- | :--- |
| Fail-closed 6-gate cert | **PASS** (`full_256k`, `heldout`, `quality`, `soak`, `spec_distribution`, `manifest`) | **PASS** (`full_256k`, `heldout`, `quality`, `soak`, `spec_distribution`, `manifest`) |
| Unified `--track auto` smoke | **PASS** (`lamq14`, `dflash2_m4_coding_v4.q4iq`, `0` orphans) | **PASS** (`core`, `qwen4-35b-a3b-cyber-q4km`, `5,014 MiB` VRAM, `0` orphans) |
| 250K needle (`prompt_len=250,000`) | **PASS** (`full_256k` cert gate green) | **PASS** (`582.95` prefill, `30.21` decode, `3.75×` acc, `9,712.5 MiB` RAM, `5,022 MiB` VRAM) |
| 32K continuous decode (`32,768` tok) | **118.67 tok/s** (`276.1s`, `0` invalid, `5.58×` acc; quartiles `98.1 / 127.0 / 130.3 / 125.5`) | **29.78 tok/s** (`1,100.2s`, `0` invalid, `2.39×` acc; quartiles `27.5 / 30.1 / 30.5 / 31.3`) |
| Held-out 12-task coding (`HYBRID` vs `NOSPEC`) | **11/12 (`91.7%`)** · **136.39** vs `80.71 tok/s` (`4.67×` acc, `11,322 MiB` VRAM) | **9/12 (`75.0%`)** · **47.81** vs `24.93 tok/s` (`5.00×` acc, `5,024 MiB` VRAM) |
| 20-problem Python quality (`pass@1`) | **19/20 (`95.0%`, `0.0` delta)** · **144.51** vs `78.41 tok/s` | **18/20 (`90.0%`)** · **57.08 tok/s** (`HYBRID`) |
| HTTP soak + cancel | **PASS** (`36` reqs, `27` OK, `9/9` cancels, `+0.28 MiB` RSS drift, `0` restarts) | **PASS** (`28` reqs, `16` OK, `12/12` cancels, `+0.31 MiB` RSS drift, `0` restarts) |

### Offline release-gate replay (`tests/test_release_gate.py`)

Stored GPU receipts are replayed offline against the release-gate contract. Every required profile must carry a complete passing certificate; a missing profile, missing gate or failed gate rejects. Replay reads checked-in JSON only, never samples a GPU, and stamps its result `gpu_run: false` / `evidence_kind: offline_replay`: a passing replay is validator evidence, not a GPU run. The stored `sm_120a` raw full-256K block keeps an empty `needle_250k`, so raw-input replay is exercised on the complete `sm_86` receipt.

| Replayed input | Re-checked by the gate | Result |
| :--- | :--- | :--- |
| `release_cert_256k_sm120.json` (`rtx5070ti`) | 6/6 required gates, passing certificate, manifest `git_sha` | **PASS** (offline; not a GPU run) |
| `release_cert_256k_sm86.json` (`rtx3050`) | 6/6 required gates, passing certificate, manifest `git_sha` | **PASS** (offline; not a GPU run) |
| `eval_v010_sm86.json` raw inputs | `full_256k`, `heldout`, `quality`, `soak` through the gate checkers | **PASS** (offline; not a GPU run) |

## 4. Verified Model & Profile SHA-256 Hashes

- `models/DFlash2/dflash2_m4_coding_v3.q4iq`: `cf1938ccf5beae0afb35ef5c05c67d1e2a80383951cbce53234c9d551727bbc0`
- `models/DFlash2/dflash2_q4.q4iq`: `315ed661c82d1be9ca05885bb631689ac075f2e732137939a26d355168d4d208`
- `models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB/config.json`: `14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`
- `profiles/lamq14_routing.bin`: `6d5543b3ede7594a4947b7aabb4415fbaebfe71e5ccf1248b005ee60c6cb9873`
- `models/Cyber-Q4_K_M/cyber_q4km.q4iq`: `f84a361e0ca1dff298a06d92f00a2bf9c788f080e8cd80945ecb3afc58293c6b`
- `models/Cyber-Q4_K_M/dflash2_q4.q4iq`: `cdb3a9fd8812c36ec9f62c382033076ae07368313aac2a0014b280fbd0f28760`
- `models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin`: `2ca9bf6e2ad380e663ec42650bcd893a5cd48f394b7e260e36256ba465f838c4`

## 5. Reproduction Commands

### Build & CPU/Unit Tests (`100 passed` pytest + `4/4` C++ CPU tests)

```bash
export PATH="/usr/lib/wsl/lib:/usr/local/cuda/bin:$PATH"   # WSL2 only
make -C engines/zako -j$(nproc)
make -C engines/zako test
uv run python -m pytest -q tests/test_model_registry.py tests/test_chat_ui.py \
  tests/test_build_manifest.py tests/test_release_gate.py tests/test_spec_distribution.py
```

### DGX Spark `sm_121a` (`zako-core` + `Swift-Qwen4-35B-A3B-Q4_K_XL` + `DFlash2`)

```bash
# Always pass --dflash models/DFlash2/dflash2_q4.q4iq for --mode hybrid or --mode dflash
ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 ./engines/zako/zako-core \
  --model models/Swift-Qwen4-35B-A3B-Q4_K_XL/swift_q4kxl.q4iq \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --kv int8 --max-seq 262144 --max-new 128 --mode hybrid --temp 0.0
```

### Blackwell `sm_120a` (`zako-lamq14` + M4 `v4`)

```bash
# GPU regression (4/4: overflow, rollback, sampled spec, <10 GiB RSS)
DFLASH=models/DFlash2/dflash2_m4_coding_v4.q4iq make -C engines/zako test-gpu

# 9-workload 256K matrix
uv run python -u scripts/bench_p2_matrix.py \
  --track lamq14 --profile 256k --modes nospec,hybrid --regimes greedy \
  --dflash models/DFlash2/dflash2_m4_coding_v4.q4iq --out /tmp/matrix_sm120.json

# Distribution equivalence & 256K coding-harness suite
uv run python -u tests/test_spec_distribution.py \
  --track lamq14 --dflash models/DFlash2/dflash2_m4_coding_v4.q4iq --draws 48
uv run python -u tests/test_256k_harness.py \
  --live-gpu --profile rtx5070ti --max-seq 262144 --kv q8_0 --mode hybrid
```

### Ampere `sm_86` (`zako-core` + `Cyber-Q4_K_M` + `DFlash2`)

```bash
# CLI hybrid smoke inside 6 GB VRAM (--kv int8, --dflash required for hybrid/dflash)
./engines/zako/zako-core \
  --model models/Cyber-Q4_K_M/cyber_q4km.q4iq \
  --ple-gguf models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --kv int8 --max-seq 262144 --max-new 128 --mode hybrid --temp 0.0

# GPU regression (6/6: unsupported HW, overflow, rollback, sampled spec, prefix cache, caps)
uv run python -u tests/test_gpu_regression.py

# 9-workload 256K matrix & 256K coding-harness suite
uv run python -u scripts/bench_p2_matrix.py \
  --track core --profile 256k --modes nospec,hybrid --regimes greedy \
  --out /tmp/matrix_sm86.json
uv run python -u tests/test_spec_distribution.py --track core --draws 48
uv run python -u tests/test_256k_harness.py \
  --live-gpu --profile rtx3050 --max-seq 262144 --kv int4 --mode hybrid
```

### Code Quality Gates (OpenAI Endpoint)

```bash
uv run --locked --extra eval python scripts/eval_humaneval_plus.py --base-url http://127.0.0.1:8989 --output /tmp/he_zako.jsonl
uv run --locked --extra eval python scripts/eval_lcb_v6.py --base-url http://127.0.0.1:8989
```

### DGX Spark GB10 `sm_121a` (`zako-gemma4` + `Gemma-4-26B-A4B-IT-NVFP4`)

| Workload | Mode | Prefill | Decode (`T=0`) | Parity |
| :--- | :--- | ---: | ---: | :--- |
| English (`64` tok) | `nospec` | `172.3 tok/s` | **`70.4 tok/s`** | baseline |
| English (`64` tok) | `hybrid` (`gamma=4`) | `166.0 tok/s` | **`87.5 tok/s`** | **`0/64 DIFF`** (`avg_accept=2.87`) |
| Bilingual KH/EN (`64` tok) | `hybrid` (`gamma=4`) | `98.1 tok/s` | **`101.3 tok/s`** | **`0/64 DIFF`** (`avg_accept=3.57`) |
| Long Context (`6.5K` / `16K`) | `nospec` | **`2,890 / 2,720 tok/s`** | **`66.7 / 62.5 tok/s`** | `18.8 GiB` @ 256K FP8 KV |

```bash
# Build & regression tests
make -C engines/zako zako-gemma4 ARCH=sm_121a -j8
uv run --locked pytest -q tests/test_gemma4.py

# Dual-model router (zako-gemma4 pinned + zako-core lazy-loaded)
HOST=0.0.0.0 PORT=8989 TRACK=dgx-dual ./scripts/launch.sh
```

## 6. Theoretical Ceilings vs. Out-of-Scope for `v0.1.0`

- **Theoretical Ceilings / Aspirational Targets:** `200 tok/s` practical non-repetitive decode target (currently `136–155.9 tok/s` on `sm_120a` held-out/quality and `153.5–337.1 tok/s` Wave 18 `HYBRID` `T=0`; `98.1–160.4 tok/s` on GB10 `sm_121a`; `40.0–57.1 tok/s` on `sm_86`), PCIe UVA / NVMe expert fetch bandwidth ceiling, and synthetic lookup ceiling (`81.4–234.8 tok/s` in matrix, up to `998.84 tok/s` on periodic `DEF32768`).
- **Out-of-Scope for `v0.1.0`:**
  - Independent third-party LLM engine baseline on identical hardware (no equivalent third-party LLM model preloaded on the test host).

## Historical hardware investigations

Detailed research snapshots are retained in Git history rather than duplicated in the active documentation.

- [02-ampere-sm86-research](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/02-ampere-sm86-research.md) — historical snapshot.
- [03-blackwell-sm120-research](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/03-blackwell-sm120-research.md) — historical snapshot.
- [07-gb10-sm121a-dgx](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/07-gb10-sm121a-dgx.md) — historical snapshot.
- [LAMQ14_P0_P1_P2_REPORT](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/LAMQ14_P0_P1_P2_REPORT.md) — historical snapshot.
