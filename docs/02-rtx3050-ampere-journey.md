# The 180-Commit Journey: From 5.7 tok/s to `zako`

> *A systems research chronicle of how a 35-billion-parameter Mixture-of-Experts model was beaten into running at **41.06 tok/s** with **131K context** inside **< 5 GiB VRAM** and **< 10 GiB combined host RAM** on a single RTX 3050 6 GB laptop.*

<p align="center">
  <img src="assets/journey-timeline.svg" alt="180-commit throughput evolution from 5.7 tok/s to 41.1 tok/s" width="100%" />
</p>

---

## Prologue: The Physics of the Box

Every number in this repository was measured on one unremarkable consumer laptop:

- **GPU:** NVIDIA GeForce RTX 3050 6 GB Laptop (`sm_86`, 20 SMs, `5.69 GiB` usable VRAM, `~192 GB/s` GDDR6)
- **CPU:** 12th Gen Intel Core i5-12450HX (`4P + 4E` physical cores, `AVX2` + `AVX-VNNI`, `19.2 GiB` DDR5)
- **Storage:** Samsung PM9A1 NVMe SSD

The target model—**Qwen4-35B-A3B**—packs **10,240 routed MoE experts** (`256` experts × `40` layers, top-8 active per token), a `10.73 GiB` Per-Layer Embedding (PLE) table, `248,320`-vocab embeddings, and a `131,072`-token hybrid GDN + QSA attention stack. Naively, the model is **4×–6× larger than the GPU's entire VRAM**.

Over seven days and **180 commits** (December 5–11, 2026), we traversed five distinct architectural eras—throwing away two entire engines when profiling proved they had hit structural ceilings.

---

## Era I — First Light & The Memory Wall (Dec 5–6 · Commits `45501cc`–`0274798`)

We began at commit `45501cc` (*"Qwen4-35B-A3B local inference on RTX 3050 Laptop"*) with a pinned `llama.cpp` build (`304e8a5`, `fc1bd1d`) and a parallel port of the **Kinetic** runtime (`9120b5d`). Those first 49 commits established the ground truth of the problem:

1. **KV cache quantization buys capacity, not speed (`9b5d91f`):** Dropping KV from FP16 to 4-bit (`q4_0` in `37f524e`, `67f6dc0`) unlocked long context without touching decode latency, because decode was completely dominated by MoE weight movement.
2. **OS page cache is the silent killer (`a898973`, `0274798`):** Profiling 32K prefill revealed that `mmap()`-backed reads of the `10.73 GiB` engram/PLE table polluted Linux's page cache, starving host RAM and triggering swap storms. Switching to `O_DIRECT` bypassed the OS page cache entirely.
3. **First LookAtMyQuant inventory (`d71e7b6`):** On Day 1 we catalogued `LookAtMyQuant-5.3-13.5GB`—a Rotated Trellis (`rtr3`/`rtr4`) quantization with 4 switchable calibrated routers—but had no native CUDA path to execute it yet.

---

## Era II — Project Centurion & The `llama.cpp` Speculative Era (Dec 6–8 · Commits `de0c40b`–`a487e22`)

With baseline autoregressive decode crawling along the PCIe/DDR5 wall, we pivoted hard into **speculative decoding** via **DFlash2** (`de0c40b`, `c58d5f2`):

- **Shrinking the drafter to fit 6 GB (`c107f64`, `04d0265`, `34dc31a`):** Quantizing DFlash2 to `Q4_0` (`-188 MiB` VRAM), offloading its selector tables (`-66 MiB`), and skipping anchor position 0 before the `248K` LM head (`-25%` draft head work) pushed ultra-aggressive `IQ2_S` builds past `52 tok/s` on synthetic benchmarks.
- **Online EcoSpec & Prefix LM-Head (`71c7c5b`, `06555e7`):** Zero-copy prefix views of the `248K` LM head cut DFlash2 draft latency by **41.5%**.
- **CUDA Graph Surgery — Waves 7–14 (`c0b1239` → `e918c9f`):** Fusing `ADD+SOFTPLUS+MUL`, killing `40×` MoE `CONT+GET_ROWS` launches per cycle, fixing multi-key CUDA graph hash collisions (`960b5e5`), and introducing `ClassLRU` + `S3-FIFO` MoE eviction (`e918c9f`).
- **Tiered QSA KV Residency (`9f3532c`, `a233df2`):** Proved 100% needle recall on genuinely occupied contexts up to `192K` tokens (`aa34796`).

> **Why Era II Ended:** `llama.cpp`'s generic graph scheduler was never designed for 4-tier VRAM/DDR5/NVMe MoE orchestration under hard memory budgets. Every new fusion fought `ggml`'s tensor abstraction, and the binary carried hundreds of thousands of lines of unrelated backends.

---

## Era III — The `tintero` Stripped `sm_86` Pivot (Dec 8–10 · Commits `fd5f46d`–`ed8f0a9`)

At commit `fd5f46d`, we dropped `llama.cpp` and `Kinetic` (`ebade1c`) and forked a stripped `sm_86` CUDA + AVX-VNNI engine (`tintero`) targeting **Cyber-Q4_K_M** (`131K` context, lossless 4-bit weights):

- **Breaking the 64K VRAM ceiling (`2eaa450`, `95a9d24`):** Moving embeddings to host (`HOST_EMBD=1`) and mapping KV via `cudaHostAllocMapped` unlocked `131K` context on 6 GB VRAM.
- **Parallel NVMe + Async CPU/GPU Overlap (`edfcaf2` → `457a677`):** Between P15 and P22b we built per-tensor parallel PM9A1 NVMe `O_DIRECT` dispatch, a persistent `4P+4E` `ColdMoeWorkerPool` (`4377506`), grouped `Q4_K × Q8_1` `dp4a` kernels (`b99e40d`), and cumulative survival-probability draft truncation (`ed8f0a9`).

> **Why Era III Ended:** Real-world combined serving (`tintero` + Python server) routinely blew past `10 GiB` host RAM and `5 GiB` VRAM, cold-start latency dragged, and `tintero`'s rigid GGUF-only pipeline still couldn't execute `LookAtMyQuant`'s Rotated Trellis experts. We needed a clean-sheet architecture governed by **hard, testable hardware contracts**.

---

## Era IV — Ground-Up Refactor Under Hard Hardware Contracts (Dec 11 · Commits `a46f7ee`–`11631dc`)

At commit `a46f7ee`, we threw out the sprawling runtime and built a lean, single-target `sm_86` engine from scratch under **three non-negotiable invariants** enforced in code (`engine_contracts.hpp`) and verified by unit tests (`tests/test_contracts.cpp`):

$$\text{CPU Cores} \le 8 \qquad \text{Combined Host RSS} < 10\text{ GiB} \qquad \text{Peak VRAM} < 5\text{ GiB}$$

Commit `11631dc` tightened every subsystem on **Cyber-Q4_K_M**:
- **2-pass batch-pinned 8-way Clock NVMe cache** (`64 sets × 8 ways`) with reference-bit eviction protection and QD8 `O_DIRECT` `pread()`.
- **Calibrated `ConfidenceVerifyPolicy` (`T ∈ {2, 4, 6, 8}`):** Adaptively shrinks draft verify width when confidence collapses and widens to `T = 8` on high-confidence spans (`2.0×` faster on hard Rust generation).
- **Lightweight Rust `tokenizers` HTTP server:** Stripped `torch` and `transformers` out of the serving process, slashing server RSS from **`929 MiB → 139 MiB`** (`-790 MiB` immediately reclaimed for DDR5 UVA experts!).

---

## Era V — `zako`: Native `sm_86` LookAtMyQuant & Dual-Model Convergence (Dec 11 · Commits `c24ea70`–`3735a0e`)

The final question changed everything: *"Why aren't we writing a native C++/CUDA backend for LookAtMyQuant directly inside the engine?"*

1. **Bit-Exact `rtr3`/`rtr4` + FWHT Kernels (`c24ea70`):** We packed `LookAtMyQuant-5.3-13.5GB` into 4K-aligned `lamq_experts.bin` (`11.852 GiB`) + `lamq_meta.bin` (`320.90 MiB`, carrying all 4 calibrated routers: `stock`, `balanced`, `sweetspot`, `turbo`) and wrote native `sm_86` CUDA + AVX2 Rotated Trellis kernels from scratch. Verified against the official Python reference: **`max_abs_diff = 2.794e-08`**.
2. **The `103.45 ms` Discovery (The Biggest Single Win of the Entire Project):** Our first layer profile (`BW_PROFILE_LAYERS=1`) exposed a jaw-dropping asymmetry:
   - `290` GPU experts (`91%` of activations): **`11.47 ms`**
   - `29.8` NVMe experts on CPU AVX2 `_mm256_i32gather_ps`: **`103.45 ms`** (`90%` of total MoE time!)
   
   Registering the `772 MiB` NVMe Clock cache with `cudaHostAllocMapped` (`BW_GPU_COLD_PCT=100`) moved **100% of LAMQ experts onto the GPU**—triggering an instant **`3.5×` speedup** (`NOSPEC 5.7 → 22.4 tok/s`, `DFLASH2 10.7 → 38.3 tok/s`)!
3. **Expert-Grouped `B > 1` Kernels (`c24ea70`):** Added on-device `k_lamq_group_slots` + `k_moe_{gu,dn}_lamq_grouped_sm86` so `DFlash2` verify blocks (`B = 2..8`) and prefill chunks (`B = 32`) stream each shared UVA/VRAM expert over PCIe **once** instead of once per token (`+39%–40%` faster prefill).
4. **Reclaimed VRAM + Shared-Memory `s_x` + GPU Verify Priors (`2fed615`):** Reclaimed `304 MiB` of idle LAMQ staging VRAM into `+105` permanent Tier-1 GDDR6 experts (`1,321 → 1,426`), cached `xrev` in shared memory, and calibrated `ConfidenceVerifyPolicy` for flat GPU verify latency—pushing **`VERBATIM_EDIT` to `41.06 tok/s`** (`3.25×` Cyber) and slashing `RUST_1K` TTFT from `1.26s → 0.62s`.
5. **Dual-Model Convergence & The Name (`2fed615`, `3735a0e`):** Verified `0-DIFF PASS` parity on **both** `Cyber-Q4_K_M` (`64/64`) and `LookAtMyQuant` (`128/128`), renamed the unified engine **`zako`**, and deleted `engines/tintero/` along with every legacy script.

---

*Next: [02 — Inside `zako`: Memory, Math, and Contracts](02-architecture.md)*
