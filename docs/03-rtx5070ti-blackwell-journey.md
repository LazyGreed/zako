# Fitting 35 Billion Parameters Inside 11.1 GiB VRAM

*A 135-commit systems engineering essay on building **`zako`**—a unified, zero-PyTorch Blackwell `sm_120a` + Intel AVX-VNNI inference engine for Qwen4-35B-A3B (`Cyber Q4_K_M` at 131K and `LookAtMyQuant-14.7GB` at 262K) under hard workstation resource caps.*

---

> **TL;DR.** Running a 35B-parameter Mixture-of-Experts model (40 layers, 256 routed experts/layer, top-8 active) on a single 16 GB consumer GPU while keeping the workstation usable imposes three simultaneous hard walls: **≤ 70% global VRAM (`11,412 MiB`)**, **≤ 15.0 GiB host RAM (`15,360 MiB`)**, and **≤ 12 CPU cores** (`8P + 4E`). Across 135 commits and four distinct architectural eras—from our first `llama.cpp` SM 12.0 build (`6e4b096`) to ditching every external runtime for our own standalone C++/CUDA engine **`zako`** (`a39be93`)—we pushed **Cyber Q4_K_M (`30.62 GiB`, 131K)** to **252.3 tok/s peak** (`132.7` RUST_1K, `115.3` at `112K→128K`, `228 tok/s` B=8), and **LookAtMyQuant-14.7GB (`262,144` ctx)** to **87.77 tok/s pure** (`91.02` peak bucket) at **4.34 GiB RSS** and **100% 256K NIAH recall**—every result verified at **0-DIFF greedy parity**.

![The 135-commit performance frontier across Cyber Q4_K_M and LookAtMyQuant-14.7GB](../assets/hero-journey.svg)

---

## 1. The Physical Problem

`Qwen4-35B-A3B` is a hybrid architecture combining **30 Gated DeltaNet (GDN)** recurrent layers, **10 Full Attention (QSA Top-K)** layers, **Hyper-Connection (4× residual stream)** mixers, a **10.73 GiB Per-Layer Embedding (PLE) N-gram table**, and **40 × 256 = 10,240 routed MoE experts** (8 active per token).

On a single **NVIDIA RTX 5070 Ti** (`16,303 MiB` GDDR7, `SM 12.0` Blackwell, `70 SMs`, `~896 GB/s` peak) paired with an **Intel Core i7-14700F** (`8P + 12E`, DDR5 measured roofline `79.76 GB/s`) under Windows/WSL2, two truths dominate everything:

1. **You cannot fit the model in VRAM.** `Cyber Q4_K_M` is `30.62 GiB` on disk (`16.88 GiB` routed experts + `10.73 GiB` PLE + `2.50 GiB` dense + `0.95 GiB` embed). Even `LookAtMyQuant-14.7GB` (`RTR3/RTR4` 3–4 bit trellis MoE + `LM5/LM8/NVFP4R` dense) exceeds our `11.14 GiB` (`70%`) global VRAM ceiling once KV caches, scratchpad, and WDDM desktop overhead are accounted for.
2. **You cannot naively offload to CPU or PCIe.** At `~20 GB/s` effective PCIe Gen4 UVA and `79.76 GB/s` DDR5, streaming cold experts naively collapses decode to `12–25 tok/s`, while touching the `10.73 GiB` PLE table via `mmap` silently blows past the `15.0 GiB` host RAM cap through Linux page-cache inflation.

Every optimization in this repository exists to defeat one of four physical bottlenecks: **memory placement**, **PCIe/DDR5 transfer hiding**, **WDDM kernel-launch latency**, and **compute-bound microkernel efficiency**.

---

## 2. Four Eras of the Journey (Commits #1 → #135)

### Era I — Pushing `llama.cpp` on Blackwell SM 12.0 (Commits 1–37, Waves 1–37)
*Commits `6e4b096` → `54998c4` (2026-12-08)*

We began by porting our RTX 3050 SM 8.6 work (`6e4b096`) to Blackwell `sm_120a` and asking how fast a heavily patched `llama.cpp` could run aggressive sub-10 GB quantizations (`L4-Fast-NVFP4`, `GSQ-RCO-IQ2_S`, `Sub10G-MTP`):

- **Self-contained NVFP4 & SM 12.0 MMQ dispatch (`b3189e0`, `b54bb8b`, `d6713b1`)**: Tuned `MMQ` vs `MMVF` crossovers for 70-SM Blackwell and enabled `mmq-few` Tensor Cores for `IQ1/IQ2` `MUL_MAT_ID` (`+26.2%` on `RUST_1K` → `198.82 tok/s`).
- **Draft-vocab & speculative fixes (`a762bac`, `f733568`, `3f04017`)**: Built a 40K frequency-ranked `d2t` draft vocabulary for DFlash2, added Native MTP + FlashHead + backend sampling (`270.62 tok/s`), and fixed a silent DFlash2 feature-routing bug (`hc_stream_mean` → `attn_mix.cur`, **+73 tok/s** overnight to `315.3 tok/s` `EDIT_1K`, mean accept `5.04`).
- **Single CUDA Graph & MoE microkernels (`7badeb2`, `8ed1c60`, `7cdee67`, `54998c4`)**: Host-gathered PLE for `splits=1` (`-690 MiB` VRAM), replaced per-token syncs with a zero-sync pinned H2D ring, wrote a 16-lane half-warp short-K `ffn_down_exps` kernel, and hoisted `y_q8_1` into registers across `gate+up` (`rpb=4`) — hitting **360.9 tok/s `CODE_EDIT_1K`** and **555.5 tok/s verbatim edit**.

**Why Era I ended:** `llama.cpp`'s generic scheduler, multi-backend abstraction, and graph-splitting heuristics still burned `~4 ms/cycle` of overhead that no flag could erase.

---

### Era II — Breaking Free with `qwen4_fast` & Controlled Falsification (Commits 38–57, Waves 38–54)
*Commits `9f8fd46` → `f514c56` (2026-12-08)*

To isolate pure hardware speed on `Sub10G-MTP`, we moved to a stripped CUDA runtime (`qwen4_fast`) and enforced strict **5-trial median** and **0-DIFF parity** methodology:

- **IQ1_S parity & 9.72 ms mega-graph (`9f8fd46`, `94e7d84`, `8628e72`)**: Added the missing `IQ1_S` kernel for `100%` 0-diff parity and tuned SM 12.0 MoE + UVA overlap to **424.5 tok/s `CODE_EDIT_1K`** (`380.4` `RUST_1K`, `359.9` sustained 2K) and **657.4 tok/s** with adaptive hybrid-copy (`a66d4d4`).
- **248K occupied-context NIAH (`359306c`, `8539a33`)**: Verified `5/5` needle recall across `8K–120K` and **248K NIAH PASS** (`4,412.9 tok/s` prefill, `186.9 tok/s` decode at `11.44 GiB`).
- **Rigorous falsifications (`8111f03`, `b4d089c`, `6ff6183`)**: Three plausible ideas *failed* and were reverted with receipts: hoisting `q8_1` registers in 8-warp SMEM MoE (`-2.7 tok/s`), L2 persistence arena + streaming bypass (`-0.8 tok/s`), and persistent-CTA MoE (`-10 tok/s`).

**Why Era II ended:** Sub-10 GB `IQ1_S`/`IQ2_S` quants proved the silicon ceiling, but real coding/agentic work demanded **full-fidelity `Q4_K_M` (`30.62 GiB`)** and **262K-context `LookAtMyQuant-14.7GB`**—both strictly inside `≤ 70%` VRAM and `≤ 15 GiB` RAM.

---

### Era III — Standalone Blackwell `sm_120a` + AVX-VNNI Hybrid for Cyber `Q4_K_M` (Commits 58–119, Waves 55–118)
*Commits `b40f370` → `bf12923` (2026-12-09 – 2026-12-10)*

This 62-commit campaign engineered a bespoke heterogeneous engine (`Q4_K_M`, `131,072` ctx / `16,384` max gen) where GPU and CPU execute the same MoE layer simultaneously without violating any cap:

1. **Zero-Page-Cache `O_DIRECT` I/O (`4480895`, `aea7914`)**: Moved the `10.73 GiB` IQ4_NL PLE table and `0.95 GiB` BF16 embeddings to `O_DIRECT` NVMe reads backed by tiny lock-free hot-row caches (`160 MiB` + `128 MiB`), permanently eliminating OS page-cache bloat and locking total process-tree + page-cache RAM under `15.0 GiB`.
2. **DDR5 Roofline & Residency Economics (`8112739`, `c776a66`, `58952a3`, `aabe0d1`, `6b7aca3`)**: Measured the i7-14700F DDR5 roofline at **`79.76 GB/s`**, proved Tier-4 NVMe cold-expert offload worked (`Wave 73–74`), then discovered that tightening VRAM placement to `10,850 MiB` (`69.5%` global) eliminated Tier-4 NVMe expert reads entirely (`Wave 85–86`).
3. **Zero-Copy PCIe + Fused Reduction (`3083f79`, `050293c`, `2be8f38`)**: Replaced host-bounce copies with `cudaHostAllocMapped` cold buffers (`h_cold_packed`) and fused AVX2 per-token cold reduction directly into `k_hc_combine_cvec_norm_q8` (**4.4× less PCIe traffic**).
4. **Per-Layer CUDA Graphs + Dynamic `8P+4E` Work-Stealing AVX-VNNI (`2c6a31a`, `9d9ba92`, `89dfd99`, `7d2bac5`, `b588691`, `349b962`, `c5de07c`)**:
   - Eliminated **920 WDDM kernel launches/step** via per-layer CUDA graphs (`g_l_pre` + `g_l_moe`) for all batch sizes `B ∈ {1, 4, 6, 8}`.
   - Built a persistent, grow-only 12-thread (`8P+4E`) AVX-VNNI worker pool with **4-row zero-spill `MT=1..4` Q4_K microkernels**, zero-barrier Phase 1→2 pipelining, and **LPT (Longest-Processing-Time-first)** scheduling overlapped with Layer-0 PLE prefetch.
   - Result at **Wave 109 (`c5de07c`)**: **252.3 tok/s peak** (`224.8` median) on `VERBATIM_EDIT`, **132.7–155.7 tok/s** median (`183.0` peak) on 1K coding/editing, **112.6 tok/s** `TOOL_CALLING` (`5/5 PASS`), and **87.9–115.3 tok/s** across `8K–128K` occupied context (`6/6` needle recall).
5. **DDD & Pragmatic Refactor + Fail-Closed Science (`d05c466`, `270cc0f`)**: Wave 102 hardened fail-closed release gates, sysfs CPU topology discovery, and state/budget contracts. Wave 112 collected a **2M-token** on-policy + Magicoder TRC2 dataset for DFlash2 soft-KL distillation—and **rejected it fail-closed** when it regressed live coding acceptance (`techniques/rejected-dflash2-soft-kl-distillation.md`).
6. **Multi-User Paged KV & Continuous Batching (`8682ba9`, `8502de7`, `d17537e`, `bf12923`)**: Dynamic 256-tok paged KV pool + multi-B LRU CUDA graph cache + multi-slot prefill hit **228 tok/s aggregate (`B=8`) at `59.5%` VRAM** and **839–853 tok/s prefill** (`2.19×` speedup), guaranteeing uniform `131K` ctx + `16K` gen per user.

---

### Era IV — LookAtMyQuant-14.7GB (`262K`) & The Unified `zako` Engine (Commits 120–135, Waves 0–22)
*Commits `259b4bc` → `a39be93` (2026-12-10 – 2026-12-11)*

With Cyber Q4_K_M dialed in at `131K`, we tackled **`Qwen4-35B-A3B-LookAtMyQuant-14.7GB`** (trellis-quantized `RTR3/RTR4` MoE + `LM5/LM8/NVFP4R` dense + Flash PLE) targeting a full **262,144-token context / 32,768-token generation** window inside the exact same `≤ 70%` VRAM, `≤ 70%` GPU util, and `≤ 15 GiB` RAM caps:

1. **Python/Triton Hybrid Ladder (`259b4bc` → `481c30d`, Waves 0–20)**:
   - Climbed from `44.78 tok/s` decode (`Wave 0–2`) → `51.81` (`70-SM` tuned) → `57.49` uncapped / `50.86` strict-cap (`Wave 20` zero-VRAM adaptive hot-expert swapper).
   - Crushed prefill from `93 tok/s` → **`1,109.5 tok/s` @ 2K** and **`1,073.6 tok/s` @ 32K** via grouped BF16 Tensor-Core `packed_matmul`, per-head `host_q8` KV bulk-DMA staging, and 1-sync shared grouping (`Waves 7–16`).
   - Survived the **Full 256K (`262,144`) NIAH Torture Suite (`Waves 17–19`)**:
     - **64K**: `1,034.8 tok/s` prefill (`63.3s`), `100%` passkey recall @ `32.7K` depth, `25.39 tok/s` post-64K decode (`69.3%` VRAM).
     - **128K**: `981.0 tok/s` prefill (`133.6s`), `100%` passkey recall @ `65.5K` depth, `24.74 tok/s` post-128K decode (`69.75%` VRAM).
     - **256K (`262,144`)**: **`905.7 tok/s` prefill (`289.3s`)**, **`100%` passkey recall @ `131K` depth**, `21.81 tok/s` post-256K decode (`69.11%` VRAM, `13.30 GiB` RSS, `ALL_PASS`).
2. **Ditching PyTorch Completely — Native `zako` (`3a108c6` → `a39be93`, Waves 21–22)**:
   - Python/Triton launch overhead capped decode at `57.5 tok/s` and burned `13.30 GiB` RSS. We threw it all away and wrote a **zero-PyTorch, zero-dependency C++/CUDA `sm_120a` engine from scratch**:
     - Custom `safetensors` `mmap` loader, native CPU Flash PLE + token embedder, coalesced `uint4`-staged hybrid GDDR7/UVA `RTR3/RTR4` MoE kernels, fused `HC`/`GDN`/`QSA Split-K` kernels, and full `T=1` CUDA Graph capture.
     - **Wave 21 (`3a108c6`)**: Instant **+48.6% decode jump** (`57.49` → `85.43 tok/s` pure), **-62% RSS** (`13.30` → `5.09 GiB`), `3.85s` cold load.
     - **Wave 22 (`a39be93`) — Unified **`zako`** Engine**: Unified BOTH backends (`zako-lamq` + `zako-cyber`) behind a single auto-detecting CLI (`engines/zako/zako`) and HTTP server (`serve_zako.py`), added **dual-stream GDN & FA overlap**, **batched per-side `adapt_hot_experts`** (`300 ms → 202 ms`), **1-launch emb replicator**, **zero-extra-VRAM BF16 Tensor-Core `cublasGemmEx` MoE prefill** (`197.4 → 352.4 tok/s` @ 2K, `1.79×`), raised `--vram-target-mib 12000` (`10,960 MiB` = `67.23%` real NVML VRAM), and removed `--use_fast_math` on `zako-lamq` for exact IEEE math.
     - Result: **`87.77 tok/s` pure (`91.02` peak bucket) / `82.06` e2e** at **`4.34 GiB` RSS**, **`67.23%` NVML VRAM**, **`51.39%` GPU util** (`ALL_PASS=True`), while `zako` on **Cyber Q4_K_M** delivers **`65.4` nospec / `130.6` DFlash2 (`64/64 0-DIFF PASS`)** at **`62.76%` NVML VRAM**.

![Long-context scaling and 100% NIAH recall across Cyber 8K–128K and LAMQ 2K–256K](../assets/occupied-context.svg)

---

## 3. Lessons That Generalized

1. **Measure the real OS/NVML ceiling, not `cudaMemGetInfo`.** On WSL2 WDDM, `cudaMemGetInfo` over-reports allocation by `~1,040 MiB` vs global `nvidia-smi` (`12,000 MiB` target = `10,960 MiB` real NVML). Discovering this unlocked `+850 MiB` of legal GDDR7 residency (`91.3% → 92.8–98.0%` MoE hit rate).
2. **Never trust a heuristic without a fail-closed falsification.** Across 135 commits, we falsified and reverted `q8_1_reg` hoisting, L2 persistence arenas, persistent-CTA MoE, inter-layer prefetch (`Wave 87–89`), tree speculation, and a 2M-token DFlash2 soft-KL distillation run (`Wave 112`). Every rejected hypothesis is preserved in [`techniques/`](../techniques/README.md) so nobody wastes time rediscovering it.
3. **Own the entire critical path.** Eliminating PyTorch/Triton (`Wave 21–22`) cut host RAM by `67%`, cut load time by `>5×`, and added `+30 tok/s` of pure decode speed on the exact same GPU and weights.

---

*Next: [System Architecture & DDD Boundaries](architecture.md) · [Receipt-Backed Evidence Ledger](evidence.md) · [Reproduction Guide](reproduce.md)*
