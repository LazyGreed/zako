# Benchmarks & Reproduction (`v0.1.0`)

All `v0.1.0` measured results below are captured under `262,144` context and `32,768` max output with hardware contracts enforced (`rtx5070ti`: `<= 11,412 MiB` VRAM, `<= 10,000 MiB` RAM, `<= 12` threads; `rtx3050`: `<= 5,050 MiB` VRAM, `<= 10,000 MiB` RAM, `<= 8` threads).

Source certificates:
- [`release_cert_256k_sm120.json`](release_cert_256k_sm120.json) & [`eval_v010_sm120.json`](eval_v010_sm120.json) — RTX 5070 Ti 16 GB (`sm_120a`, `e48e95e`, `zako-lamq14` + M4 `v4`, 6/6 gates PASS)
- [`release_cert_256k_sm86.json`](release_cert_256k_sm86.json) & [`eval_v010_sm86.json`](eval_v010_sm86.json) — RTX 3050 Laptop 6 GB (`sm_86`, `e48e95e`, `zako-core`, 6/6 gates PASS)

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

Both tracks are tested at `temperature=0.9, top_p=0.95, top_k=40` (`48` independent draws, `max_new=8`, permutation `α=0.01`):

| Check | RTX 5070 Ti (`sm_120a`) | RTX 3050 (`sm_86`) |
| :--- | :--- | :--- |
| Greedy parity (`DFlash2` & `HYBRID` vs `NOSPEC`) | `0 / 32` diffs | `0 / 32` diffs |
| Rollback self-test (GDN/PLE/KV/QSA) | `0` state diffs · `0 / 18` tok diffs | `0 / 32` tok diffs (`avg_accept=4.429`) |
| `DFlash2` pooled permutation test (`336` steps) | `TVD=0.0774`, `p_tvd=0.9905`, `p_chi2=0.9465` | `TVD=0.0923`, `p_tvd=1.00`, `p_chi2=1.00` |
| `HYBRID` pooled permutation test (`336` steps) | `TVD=0.0506`, `p_tvd=1.00`, `p_chi2=0.9855` | `TVD=0.0625`, `p_tvd=1.00`, `p_chi2=1.00` |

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

### Build & CPU/Unit Tests

```bash
export PATH="/usr/lib/wsl/lib:/usr/local/cuda/bin:$PATH"   # WSL2 only
make -C engines/zako -j$(nproc)
make -C engines/zako test
python3 -m unittest discover -s tests -p "test_*.py"
```

### Blackwell `sm_120a` (`zako-lamq14` + M4 `v3`)

```bash
# GPU regression (4/4: overflow, rollback, sampled spec, <10 GiB RSS)
DFLASH=models/DFlash2/dflash2_m4_coding_v3.q4iq make -C engines/zako test-gpu

# 9-workload 256K matrix
python3 -u scripts/bench_p2_matrix.py \
  --track lamq14 --profile 256k --modes nospec,hybrid --regimes greedy \
  --dflash models/DFlash2/dflash2_m4_coding_v3.q4iq --out /tmp/matrix_sm120.json

# Distribution equivalence & 256K coding-harness suite
python3 -u tests/test_spec_distribution.py \
  --track lamq14 --dflash models/DFlash2/dflash2_m4_coding_v3.q4iq --draws 48
python3 -u tests/test_256k_harness.py \
  --live-gpu --profile rtx5070ti --max-seq 262144 --kv q8_0 --mode hybrid
```

### Ampere `sm_86` (`zako-core`)

```bash
# GPU regression (6/6: unsupported HW, overflow, rollback, sampled spec, prefix cache, caps)
python3 -u tests/test_gpu_regression.py

# 9-workload 256K matrix
python3 -u scripts/bench_p2_matrix.py \
  --track core --profile 256k --modes nospec,hybrid --regimes greedy \
  --out /tmp/matrix_sm86.json

# Distribution equivalence & 256K coding-harness suite
python3 -u tests/test_spec_distribution.py --track core --draws 48
python3 -u tests/test_256k_harness.py \
  --live-gpu --profile rtx3050 --max-seq 262144 --kv int4 --mode hybrid
```

### Code Quality Gates (OpenAI Endpoint)

```bash
python3 scripts/eval_humaneval_plus.py --base-url http://127.0.0.1:8080/v1 --output /tmp/he_zako.jsonl
python3 scripts/eval_lcb_v6.py --base-url http://127.0.0.1:8080/v1
```

## 6. Theoretical Ceilings vs. Unverified / Out-of-Scope for `v0.1.0`

- **Theoretical Ceilings / Aspirational Targets:** `200 tok/s` practical decode target (not yet reached on PCIe-offloaded 14.7 GB / 6 GB hardware; `136–145 tok/s` achieved on `sm_120a` held-out/quality and `107–110 tok/s` on 256K 8-workload greedy; `47.8–57.1 tok/s` on `sm_86` held-out/quality and `39.17 tok/s` on 256K 8-workload greedy), PCIe UVA / NVMe expert fetch bandwidth ceiling, and synthetic lookup ceiling (`81.4–234.8 tok/s` in matrix, up to `998.84 tok/s` on periodic `DEF32768`).
- **Unverified / Out-of-Scope for `v0.1.0`:**
  - Physical GB10 (`sm_121`) silicon execution (contract + host tests only).
  - Independent third-party LLM engine baseline on identical hardware (`ollama` on FTC only has `embeddinggemma-2:270m-q8_0-text`).
  - Live `Swift-Qwen4-35B-A3B` weight benchmark (registry + `xhigh` default ready; weights not yet downloaded).
