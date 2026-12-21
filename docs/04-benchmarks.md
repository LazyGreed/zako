# Benchmarks and Certification

All live cluster measurements below were collected on commit `9df1466` (`v0.2.0`) through the production Rust serving stack (`zako-worker` -> native CUDA engine) using a standardized, apples-to-apples `/v1/chat/completions` harness.

## Methodology

- **Decode sweep**: Greedy (`temperature=0.0`), `max_tokens=128`, concurrent unique prompts per batch size `B`, measured end-to-end wall time (`comp_tok / wall_s`). Tested across both reasoning-disabled (`effort=off`) and reasoning-enabled (`effort=xhigh` for Qwen 4, `effort=high` for Gemma 4).
- **Prefill sweep**: Cold `~4,050`-token prompt with `max_tokens=1` (`prompt_tok / wall_s`).
- **Prefix cache check**: Turn 1 cold `4,048`-token prefill followed by Turn 2 sharing `4,037` cached prefix tokens (`t1_wall / t2_wall`).
- **Long-context concurrency stress**: `128K` context window + `32,768` `max_tokens` at `B=32` concurrent requests (`94,089`-token shared prefix + unique suffixes).
- **Correctness**: `0-DIFF` equivalence gates against reference weights (`docs/equivalence_gates_*.json`) and `256K` release certification (`docs/release_cert_*.json`).

## Hardware Profiles

| Node | GPU | Arch | Memory | Active Backend(s) |
| --- | --- | --- | --- | --- |
| High-memory UMA | NVIDIA GB10 | `sm_121a` | `121.69 GiB` unified | `zako-core`, `zako-gemma4` |
| Consumer discrete (Profile A) | RTX 5070 Ti | `sm_120a` | `16,303 MiB` VRAM (`<= 10 GiB` Qwen cap) | `zako-lamq14`, `zako-gemma4` |
| Legacy constrained (Profile A) | RTX 3050 | `sm_86` | `6,144 MiB` VRAM + pinned RAM | `zako-core` |

## 1. NVIDIA GB10 (`sm_121a`, 121.69 GiB UMA)

### `qwen4-35b-a3b` (`zako-core`, Q4_K_M + DFlash2, 32 slots, ~51.8 GiB UMA)

| Concurrency (`B`) | Effort `off` Agg (tok/s) | Effort `off` / Slot (tok/s) | Effort `xhigh` Agg (tok/s) | Effort `xhigh` / Slot (tok/s) | Pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 62.1 | 62.1 | 77.2 | 77.2 | 1/1 |
| 4 | 153.7 | 38.4 | 169.2 | 42.3 | 4/4 |
| 8 | 205.9 | 25.7 | 242.5 | 30.3 | 8/8 |
| 16 | 275.0 | 17.2 | 335.2 | 20.9 | 16/16 |
| 32 | 310.6 | 9.7 | **376.4** | **11.8** | 32/32 |

- **Cold 4K prefill** (`4,057` tok): `0.995 s` -> **4,078 tok/s**.
- **Cold 94K prefill** (`94,078` tok): `69.64 s` -> **1,351 tok/s**.
- **128K context + 32K `max_tokens` @ `B=32`**: **32/32 PASS** (`94,089` shared prefix, `wall=40.11 s`, `ttft_p50=8.65 s`, `62.1 agg tok/s`, peak `51.22 / 121.69 GiB`). Unique `3,947t` prompts @ `B=32`: **32/32 PASS** (`wall=46.50 s`, `~250–320 agg tok/s`).

### `gemma-4-26b-a4b-it` (`zako-gemma4`, NVFP4 MoE, 16 slots, ~48.5 GiB UMA)

| Concurrency (`B`) | Effort `off` Agg (tok/s) | Effort `off` / Slot (tok/s) | Effort `high` Agg (tok/s) | Effort `high` / Slot (tok/s) | Pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 59.8 | 59.8 | 75.2 | 75.2 | 1/1 |
| 4 | 105.3 | 26.3 | 106.9 | 26.7 | 4/4 |
| 8 | 124.9 | 15.6 | 124.4 | 15.5 | 8/8 |
| 16 | 143.3 | 9.0 | **145.0** | **9.1** | 16/16 |

- **Cold 4K prefill** (`4,048` tok): `1.448 s` -> **2,796 tok/s**.
- **Prefix cache Turn-2 hit** (`4,037` cached tok): `0.075 s` -> **19.26× speedup**.
- **Graph warmup**: 4 batch decode graphs pre-captured in `51.7 ms` prior to `READY`.

## 2. RTX 5070 Ti (`sm_120a`, Profile A Constrained)

### `qwen4-35b-a3b` (`zako-lamq14`, hybrid VRAM/RAM, 8 slots, 9,958 MiB VRAM)

| Concurrency (`B`) | Effort `off` Agg (tok/s) | Effort `off` / Slot (tok/s) | Effort `xhigh` Agg (tok/s) | Effort `xhigh` / Slot (tok/s) | Pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32.1 | 32.1 | 30.5 | 30.5 | 1/1 |
| 4 | 57.1 | 14.3 | 48.0 | 12.0 | 4/4 |
| 8 | **75.3** | **9.4** | 65.2 | 8.2 | 8/8 |

- **Cold 4K prefill** (`4,059` tok): `1.713 s` -> **2,370 tok/s**.
- **VRAM**: `9,958 MiB` (`< 10 GiB` Profile A cap); `0/8` cross-slot PLE stutters on `effort=off` (per-slot PLE n-gram history).

### `gemma-4-12b-it` (`zako-gemma4`, NVFP4 dense, 4 slots, 12,876 MiB VRAM)

| Concurrency (`B`) | Effort `off` Agg (tok/s) | Effort `off` / Slot (tok/s) | Effort `high` Agg (tok/s) | Effort `high` / Slot (tok/s) | Pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 49.4 | 49.4 | 54.8 | 54.8 | 1/1 |
| 2 | 60.5 | 30.3 | 60.5 | 30.3 | 2/2 |
| 4 | **63.7** | **15.9** | 63.2 | 15.8 | 4/4 |

- **Cold 4K prefill** (`4,052` tok): `1.409 s` -> **2,876 tok/s**.
- **Graph warmup**: 2 batch decode graphs pre-captured in `9.0 ms` prior to `READY`.

## 3. RTX 3050 6 GB Laptop (`sm_86`, Profile A Constrained)

### `qwen4-35b-a3b` (`zako-core`, Cyber Q4_K_M + DFlash2, 128K INT4 KV-UVA, 4,717–4,720 MiB VRAM + 8,400–8,419 MiB pinned RAM)

| Mode / Concurrency | Decode Agg (tok/s) | Decode / Slot (tok/s) | Notes |
| --- | ---: | ---: | --- |
| `B=1` `nospec` (`128t`, `T=0.0`) | 22.9 | 22.9 | `4,720 MiB` VRAM, `8,419 MiB` pinned RAM |
| `B=1` `hybrid` (`DFlash2`, `128t`, `T=0.0`) | **28.5** | **28.5** | `avg_accept=2.117`, `0-DIFF` vs `nospec` |
| `B=4` `nospec` (`paged_kv=1`, `128t`) | **32.1** | 8.0 | `step_ms=124.74`, `4,719 MiB` VRAM |

- **Cold 4K prefill** (`4,050` tok, `max_seq=131072`, INT4 KV-UVA): `8.592 s` -> **471.3 tok/s**.

## Certification Artifacts

Raw JSON receipts checked into `docs/`:
- Equivalence gates: `equivalence_gates_sm121.json`, `equivalence_gates_sm120.json`, `equivalence_gates_sm86.json`
- 256K release certification: `release_cert_gemma4_256k_sm121.json`, `release_cert_256k_sm120.json`, `release_cert_256k_sm86.json`
- Long-context & soak receipts: `long_context_eval_sm121.json`, `long_context_eval_sm120.json`, `soak_cert_sm121.json`, `soak_cert_sm120.json`

### A–B–A Kernel & Multi-Turn KV Append-Distortion Harness

- `benchmarks/bench_aba_kv_drift.py`: Automated `stock -> candidate -> stock` A–B–A timing protocol with thermal/clock drift gating (default `3%`), turn-0 static parity checks (greedy match, logprob max abs diff, cosine similarity), and multi-turn Append-Observational Distortion (AOD, arXiv:2612.27765) continuation-fidelity checks for `fp4`, `turbo4`, and `nvfp4` KV modes against `fp8`/`bf16` reference (`--dry-run`, `--fixture`, or live `--ref-url`/`--cand-url`).
