# Benchmarks & Reproduction (`v0.1.0` · `8864719`)

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#benchmarks) explains practical workload measurements, benchmark interpretation and evidence limits. This technical document retains its original measurement scope.

All `v0.1.0` measured results below are captured under `262,144` context and `32,768` max output with hardware contracts enforced (`gb10-30gb`: `<= 30,720 MiB` unified, `<= 8` threads; `rtx5070ti`: `<= 11,412 MiB` VRAM, `<= 10,000 MiB` RAM, `<= 12` threads; `rtx3050`: `<= 5.69 GiB` / `<= 5,050 MiB` cert VRAM, `<= 10,000 MiB` RAM, `<= 8` threads).

Source certificates & live verification logs:
- [`07-gb10-sm121a-dgx.md`](07-gb10-sm121a-dgx.md) — DGX Spark GB10 (`sm_121a`, `aarch64`, `8864719`, `Swift-Qwen4-35B-A3B-Q5_K_M` + `DFlash2`)
- [`03-blackwell-sm120-research.md`](03-blackwell-sm120-research.md), [`release_cert_256k_sm120.json`](release_cert_256k_sm120.json) & [`eval_v010_sm120.json`](eval_v010_sm120.json) — RTX 5070 Ti 16 GB (`sm_120a`, `8864719` Wave 18, `zako-lamq14` + M4 `v4`, 6/6 gates PASS)
- [`02-ampere-sm86-research.md`](02-ampere-sm86-research.md), [`release_cert_256k_sm86.json`](release_cert_256k_sm86.json) & [`eval_v010_sm86.json`](eval_v010_sm86.json) — RTX 3050 Laptop 6 GB (`sm_86`, `8864719` / `930b98a`, `zako-core` + `DFlash2`, 6/6 gates PASS)

**Interpretation and provenance.** Configured 256K capacity and 32K output limits do not imply a simultaneous 256K prompt plus 32K completion. Prefill comparisons mix lengths, quantizations, cache states and decoding modes. Prefer same-profile NOSPEC/HYBRID comparisons; the eight-workload mean excludes the synthetic lookup ceiling. Cached prefix throughput is state reuse, not fresh-token computation. The historical RTX 5070 Ti certificate identifies a dirty checkout at e48e95e; both discrete-profile certificates predate the current website snapshot. Finite distribution tests do not prove equivalence across every sampling configuration. No independent matched-engine baseline has been established.

## 0. Current `v0.1.0` (`8864719`) Cross-GPU Summary

| Metric | DGX Spark GB10 (`sm_121a`, `Swift-Q5_K_M`) | RTX 5070 Ti 16 GB (`sm_120a`, `LAMQ-14.7GB` Wave 18) | RTX 3050 6 GB (`sm_86`, `Cyber-Q4_K_M`, `--kv int8`) |
| :--- | :--- | :--- | :--- |
| **Memory Peak / Cap** | `29,137.0` (`nospec`/`lookup`) / `29,873.1 MiB` (`hybrid`) `<= 30,720 MiB` (`10,240/10,240` 100% VRAM experts) | `11,082.4 / 11,412 MiB` VRAM (`+0.0 MiB` Wave 18) · `7,896.1 / 10,000 MiB` RSS | `4.60 GiB` ledger / `4.90 GiB` `nvidia-smi` (`<= 5.69 GiB`) · `159 MiB` DFlash2 VRAM |
| **Prefill (No DFlash2)** | 2K (`B=2044`): **4,149.8** cold PLE (`+17.6%`) / **4,248.4** warm (`+7.8%`), `lookup` **3,935.3** (`+20.2%`) | 16K (`T=4096`): **3,056.8–3,084.5** diverse / **3,544.0** homo | 250K cert (`int4`): `582.95` · 24K NIAH (`int8`): `228` |
| **Prefill (`+DFlash2`)** | 2K (`B=2044`): **3,697.3 tok/s** (`+21.4%`, `79.8` dec) | 1K **1,503.2** (`+103.0%`) · 4K **2,316.5** (`+67.8%`) · 16K **2,536.5** (`+17.2%`; **3,303.6** @ `ZAKO_PF_CHUNK=4096`) · 64K **1,884.3** cold (`34.2s`) / **409,453.9** cached (`0.157s`) | 24K NIAH (`int8`): `228 tok/s` |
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
.venv/bin/python -m pytest -q tests/test_model_registry.py tests/test_serve_zako.py \
  tests/test_build_manifest.py tests/test_release_gate.py tests/test_spec_distribution.py
```

### DGX Spark `sm_121a` (`zako-core` + `Swift-Qwen4-35B-A3B-Q5_K_M` + `DFlash2`)

```bash
# Always pass --dflash models/DFlash2/dflash2_q4.q4iq for --mode hybrid or --mode dflash
ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 ./engines/zako/zako-core \
  --model models/Swift-Qwen4-35B-A3B-Q5_K_M/swift_q5km.q4iq \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --kv int8 --max-seq 262144 --max-new 128 --mode hybrid --temp 0.0
```

### Blackwell `sm_120a` (`zako-lamq14` + M4 `v4`)

```bash
# GPU regression (4/4: overflow, rollback, sampled spec, <10 GiB RSS)
DFLASH=models/DFlash2/dflash2_m4_coding_v4.q4iq make -C engines/zako test-gpu

# 9-workload 256K matrix
.venv/bin/python -u scripts/bench_p2_matrix.py \
  --track lamq14 --profile 256k --modes nospec,hybrid --regimes greedy \
  --dflash models/DFlash2/dflash2_m4_coding_v4.q4iq --out /tmp/matrix_sm120.json

# Distribution equivalence & 256K coding-harness suite
.venv/bin/python -u tests/test_spec_distribution.py \
  --track lamq14 --dflash models/DFlash2/dflash2_m4_coding_v4.q4iq --draws 48
.venv/bin/python -u tests/test_256k_harness.py \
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
.venv/bin/python -u tests/test_gpu_regression.py

# 9-workload 256K matrix & 256K coding-harness suite
.venv/bin/python -u scripts/bench_p2_matrix.py \
  --track core --profile 256k --modes nospec,hybrid --regimes greedy \
  --out /tmp/matrix_sm86.json
.venv/bin/python -u tests/test_spec_distribution.py --track core --draws 48
.venv/bin/python -u tests/test_256k_harness.py \
  --live-gpu --profile rtx3050 --max-seq 262144 --kv int4 --mode hybrid
```

### Code Quality Gates (OpenAI Endpoint)

```bash
.venv/bin/python scripts/eval_humaneval_plus.py --base-url http://127.0.0.1:8080/v1 --output /tmp/he_zako.jsonl
.venv/bin/python scripts/eval_lcb_v6.py --base-url http://127.0.0.1:8080/v1
```

## 6. Theoretical Ceilings vs. Out-of-Scope for `v0.1.0`

- **Theoretical Ceilings / Aspirational Targets:** `200 tok/s` practical non-repetitive decode target (currently `136–155.9 tok/s` on `sm_120a` held-out/quality and `153.5–337.1 tok/s` Wave 18 `HYBRID` `T=0`; `98.1–160.4 tok/s` on GB10 `sm_121a`; `40.0–57.1 tok/s` on `sm_86`), PCIe UVA / NVMe expert fetch bandwidth ceiling, and synthetic lookup ceiling (`81.4–234.8 tok/s` in matrix, up to `998.84 tok/s` on periodic `DEF32768`).
- **Out-of-Scope for `v0.1.0`:**
  - Independent third-party LLM engine baseline on identical hardware (`ollama` on FTC only has `embeddinggemma-2:270m-q8_0-text`).
