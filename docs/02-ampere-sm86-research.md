# Ampere `sm_86` Research Notes (RTX 3050 6 GB · `v0.1.0`)

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#hardware) explains constrained Ampere execution and why selected peaks differ from practical means. This technical document retains its original measurement scope.

Empirical notes on running Qwen4-35B-A3B (`Cyber Q4_K_M` + `DFlash2` and `LookAtMyQuant-5.3-13.5GB`) at `262,144` context and `32,768` max output on an NVIDIA RTX 3050 Laptop 6 GB (`sm_86`, 20 SMs, `5.69 GiB` usable VRAM, `168 GB/s` GDDR6, `~12.5 GB/s` PCIe Gen4 x8) under hard caps (`<= 5.69 GiB` / `<= 5,050 MiB` cert VRAM, `<= 10,000 MiB` host RSS, `<= 8` CPU threads).

## 1. The Bandwidth Roofline

Each routed LAMQ expert (`rtr3`/`rtr4` rotated trellis) is `~1.35 MiB`. At `B = 1` autoregressive decode (`top-8` experts across 40 layers), one token touches `~320` experts (`~432 MiB`):
- **PCIe Gen4 x8 ceiling (`B = 1`):** `~432 MiB` over `~12.5 GB/s` caps single-token decode around `22–27 tok/s`.
- **Batching via speculative verification:** Verifying `B` candidate tokens together reads each active expert once from PCIe UVA or NVMe, amortizing weight transport across all accepted tokens.

## 2. Optimization Progression (`sm_86`)

| Stage | Commit | Mechanism | Measured Result |
| :---: | :---: | :--- | :--- |
| Base | `ba5df59` | Register-shuffle FWHT, 3-stage LAMQ layer graphs, NVMe overlap | `41.1 tok/s` short-ctx wall |
| Wave 2–4 | `0e35a2a`..`fb08187` | Chunked LAMQ VRAM residency, graphed `T=16/32/64` verify, periodic n-gram wrap | `168.7 tok/s` short-ctx wall |
| Wave 5–6 | `b64ff03`..`e58b8a7` | Coalesced TF32 Tensor Core LAMQ MoE (1-pass `B<=64`), `k_tile=16` grouped MoE | `243.0 tok/s` wall (`312.2` `B=64`) |
| Wave 7+8 | `c95756d` | 1-pass `B=128`, zero-stack TF32 `s_lut[4096]` + `#pragma unroll` epilogue (`-98 ms/step`) | `338.9 tok/s` wall (`363.9` `B=128`) |
| Wave 9 | `da535e3` | Fix QSA `<16>` & Tier-4 NVMe prefill parity bugs, 64-tok 1-pass scorer, `LAMQ_CHUNK_B=512` | `634.5 tok/s` 131K prefill (`0-DIFF`) |
| Wave 10 | `826f059` | `LAMQ_CHUNK_B=1024`, in-place `d_lamq_dn_y` (`-64 MiB`), FP16-TC + Chunk-64 WY GDN prefill | `777.8 tok/s` 131K prefill · `147.2` 131K decode |
| Wave 11 | `826f059`+ | `163,840` context, `LAMQ_CHUNK_B=2048` (`uint8_t s_ids[16384]`), `T=256` sustained | `794.4 tok/s` 128K prefill · `322.8` 32K out |
| 256K Core | `99d4956`..`45e90d0` | Zero-copy UVA `int4` KV (`262,144` ctx), `32,768` output, frequency-guided placement, zero-VRAM union-KV staging | Full 256K/32K inside `5,024 MiB` VRAM |
| Wave 6–8 (cert) | `173b73a`..`3bbded8` | Two-pass async NVMe-GPU overlap (`+18.4%` practical), 128B `uint4` SMEM-pipelined MoE, dual-stream shared expert overlap, `AdaptiveSpecCostModel` | **39.17 tok/s** prac-8 mean (`1.60×`), **6/6** 256K harness |
| **Current `v0.1.0`** | **`930b98a`..`8864719`** | **Fixed 3 `B=1` vs `B>1` parity splits (`+10–18%` faster), DFlash2 inside 6 GB (`159 MiB` VRAM + 0-VRAM UVA codebooks), exact `T>0` rejection sampling, `io_uring` PLE** | **`128/128 0-DIFF` · `40.5 tok/s` `dflash` · `40.0` `hybrid` (`3.256×` acc) · `46.0` `T>0` · 24K NIAH PASS (`4.60 GiB` ledger / `4.90 GiB` `nvidia-smi`)** |

## 3. Key Kernel Fixes & Systems Wins

### Exact `128/128 0-DIFF` Parity & DFlash2 Inside 6 GB (`930b98a`..`8864719`)
- **3 `B=1` vs `B>1` Parity Splits Fixed (`930b98a`):** Eliminated greedy divergence between `B=1` `nospec` and `B>1` speculative verify on `sm_86`, achieving **`128/128 0-DIFF`** at `T=0` while also speeding up `sm_86` execution by `+10–18%`.
- **DFlash2 Inside 6 GB (`Cyber-Q4_K_M`, `--kv int8`):** `models/DFlash2/dflash2_q4.q4iq` (`402 MiB` file) uses only **`159 MiB` VRAM** plus 0-VRAM UVA codebooks, fitting comfortably under the `5.69 GiB` cap at **`4.60 GiB` ledger / `4.90 GiB` `nvidia-smi`** peak:
  - `nospec`: `23.8 tok/s`
  - `lookup`: `24.6–29.6 tok/s`
  - `dflash`: **`40.5 tok/s`** (`1.70×` vs `nospec`)
  - `hybrid` (`T=0`): **`40.0 tok/s`** (`3.256×` avg accept, **`128/128 0-DIFF`**)
  - `hybrid` (`T>0`, `1.0/0.95/20`): **`46.0 tok/s`** (coherent distribution-exact rejection sampling)
- **Long-Context 24K NIAH (`--kv int8`):** **PASS** (`228 tok/s` prefill / `29.9 tok/s` decode, `4.89 GiB` peak).
- **CPU Tests (`make -C engines/zako test`):** **4/4 PASS**.

### Zero-Stack TF32 Trellis MoE (`c95756d`)
Unrolling the TF32 MMA epilogue and holding the 4,096-entry rotated trellis LUT in shared memory (`s_lut[4096]`) eliminated local-memory register spills. `B = 128` step time fell from `~450 ms` to `351.76 ms` (`363.9 tok/s` steady-state).

### Two Latent 131K Parity Bugs Caught (`da535e3`)
1. **`k_qsa_idx_score_s8tc<16>` skipped tokens `8..15`:** The `T=16` indexer tile only scored the first 8 query tokens; fixing the tile loop restored `64/64` `0-DIFF` parity at 8K–131K.
2. **6 GB LAMQ prefill dropped 28.4% of experts:** Cold NVMe experts routed during prefill chunks were skipped when not resident in Tier 1/2; wiring the Tier-4 `O_DIRECT` path into prefill restored exact parity.

### 256K UVA INT4 KV & Two-Pass NVMe Overlap (`99d4956`, `173b73a`, `7ab96a7`)
- **Zero-Copy UVA `int4` KV + Union-KV Staging:** Extends context to `262,144` tokens without exceeding the `5,050 MiB` VRAM cap (`5,024 MiB` peak measured across the entire release suite).
- **Two-Pass Async NVMe-GPU Overlap:** Issues `O_DIRECT` cold-expert reads directly into destination staging buffers overlapped with GPU shared-expert and hot-expert compute (`+18.4%` practical decode).

## 4. Measured `v0.1.0` 256K/32K Release Cert Results (`docs/release_cert_256k_sm86.json` · `docs/eval_v010_sm86.json`)

Measured at `max_seq = 262,144`, `kv = int4`, `Peak VRAM = 5,024.0 MiB` (`<= 5,050 MiB`), `Peak Matrix RSS = 9,727.4 MiB` (`<= 10,000 MiB`), `0` regressions vs `NOSPEC`:

| Workload | Prompt / Out | `NOSPEC` | `HYBRID` | Speedup | Avg Accept |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `novel_code` | `73` / `96` | `22.3` | **26.7 tok/s** | `1.20×` | `1.98` |
| `code_edit` | `219` / `96` | `22.6` | **42.6 tok/s** | `1.89×` | `5.00` |
| `tool_call` | `65` / `26` | `24.3` | **36.5 tok/s** | `1.50×` | `5.00` |
| `reasoning` | `101` / `96` | `26.1` | **46.3 tok/s** | `1.77×` | `4.32` |
| `long_needle` | `11,966` / `15` | `24.4` | **36.3 tok/s** | `1.49×` | `4.67` |
| `bug_fix` | `164` / `96` | `25.2` | **48.7 tok/s** | `1.93×` | `5.94` |
| `multi_tool_json` | `82` / `36` | `26.0` | **31.7 tok/s** | `1.22×` | `3.89` |
| `sql_analytics` | `67` / `96` | `24.8` | **44.6 tok/s** | `1.80×` | `4.32` |
| **Practical 8-Mean** | — | **`24.46`** | **`39.17 tok/s`** | **`1.60×`** | — |
| `synthetic_lookup_ceiling` | `134` / `92` | `27.5` | **81.4 tok/s** | `2.96×` | `15.17` |

- **256K Harness (`6/6` pass):** `61,203`-tok prefill at `570.8 tok/s` (`107.22s` TTFT, needle pass), `2,250`-tok sustained decode at `48.98 tok/s` (`47.95` e2e), prefix-cache repeat `2.187s -> 0.105s` TTFT (`0` diffs).
- **Parity & Dist-Eq:** `0/32` greedy diffs (`128/128 0-DIFF` at `930b98a`..`8864719`), `0/32` rollback diffs (`avg_accept=4.429`), sampled dist-eq PASS (`HYBRID` pooled `TVD=0.0625`, `p=1.00`).

## 5. Theoretical Ceilings, Negative Findings & `v0.1.0` Scope

- **Practical vs. Synthetic Ceiling:** With `~11%` of routed experts in VRAM and `12.5 GB/s` PCIe Gen4 x8, practical non-repetitive decode is `26.7–48.7 tok/s` (`39.17` mean on LAMQ-5.3; `40.0–40.5 tok/s` on `Cyber-Q4_K_M` + `DFlash2`). Synthetic `81.4–338.9 tok/s` numbers require repetitive spans that sustain large n-gram verify widths (`B=64..256`).
- **Naive lookup gating on short JSON (`tool_call`):** Before `AdaptiveSpecCostModel` cold-MoE lookup gating (`4c0bfca`), a 6-token JSON schema match triggered a lookup verify that read `~700 MiB` of cold experts and regressed `tool_call` (`18.5` vs `20.1 tok/s`). Gating lookup by cold-MoE cost fixed this (`36.5` vs `24.3 tok/s`, `1.50×`).
- **Insufficient RAM headroom (`ram_pad = 576 MiB`):** Allowed `10,082.9 MiB` RSS under `verify-rollback`; rejected and replaced with `832 MiB` (`<= 9,962.1 MiB` peak verified across the full suite).
- **Theoretical Ceiling vs. Target:** The `200 tok/s` practical target is an unreached engineering goal; RTX 3050 6 GB is physically bounded by `12.5 GB/s` PCIe Gen4 x8 and NVMe cold-expert bandwidth unless dynamic expert residency eliminates off-GPU misses.
- **Verified (`v0.1.0` at `8864719`):** `Cyber-Q4_K_M` + `DFlash2` (`40.5 tok/s` `dflash`, `40.0 tok/s` `hybrid`, `128/128 0-DIFF`, `46.0 tok/s` `T>0`, `4.60 GiB` ledger / `4.90 GiB` `nvidia-smi`, 24K NIAH PASS), 250K needle (`582.95` prefill, `30.21` decode, exact match), 32K continuous decode (`29.78 tok/s`, `0` invalid), 12-task held-out coding (`9/12`, `47.81 tok/s`), 20-problem Python quality (`18/20`, `57.08 tok/s`), and HTTP soak+cancel (`28` reqs, `12/12` cancels, `+0.31 MiB` RSS drift) all pass under hard caps (`docs/eval_v010_sm86.json`).
- **Out-of-Scope for `v0.1.0`:** Independent third-party LLM engine baseline on identical 6 GB hardware.
