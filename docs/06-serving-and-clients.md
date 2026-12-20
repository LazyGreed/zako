# Serving, Production Tuning, and Clients

Zako runs as a decoupled two-tier Rust serving plane: one or more `zako-worker` daemons (owning GPU engine processes) behind a single `zako-fe` gateway (routing, auth, web console).

## Quickstart

```bash
# 1. Build CUDA engines (set ARCH=sm_121a for GB10, sm_120a for RTX 50-series, sm_86 for Ampere)
make -C engines/zako core gemma4 ARCH=sm_121a -j4

# 2. Build Rust gateway & worker (cap jobs on shared hosts)
CARGO_BUILD_JOBS=2 cargo build --manifest-path services/Cargo.toml --release -p zako-fe -p zako-worker

# 3. Start worker + gateway (local dev only: pass --allow-unauthenticated to omit ZAKO_WORKER_SECRET)
export ZAKO_WORKER_SECRET="$(openssl rand -hex 24)"
./services/target/release/zako-worker --pool-config pool.json --listen 127.0.0.1:8989
./services/target/release/zako-fe --listen 127.0.0.1:8990 --workers http://127.0.0.1:8989
```

## Production Profiles & Tuning

| Profile | Target Hardware | `max_slots` | `max_seq` | Key Env Flags |
| --- | --- | ---: | ---: | --- |
| High-Memory UMA | NVIDIA GB10 (`121.7 GiB`) | `32` (Qwen4) / `16` (Gemma4) | `131072`–`262144` | `ZAKO_NO_NVME_WRITES=1`, `CUDA_CACHE_DISABLE=1`, `ZAKO_GEMMA4_WARMUP_BATCHES=1,4,8,16` |
| Profile A (Discrete `<= 10 GiB` Qwen) | RTX 5070 Ti (`16 GiB`) | `8` (Qwen4) / `4` (Gemma4) | `131072` | `ZAKO_NO_NVME_WRITES=1`, `CUDA_CACHE_DISABLE=1`, `ZAKO_GEMMA4_WARMUP_BATCHES=1,4` |

### Key Environment Variables

- `ZAKO_NO_NVME_WRITES=1` & `CUDA_CACHE_DISABLE=1`: Zero disk writes during inference or JIT compilation.
- `ZAKO_GEMMA4_WARMUP_BATCHES=1,4,8,16`: Pre-captures CUDA Graph decode batches before reporting `READY` (`9–52 ms`).
- `ZAKO_GEMMA4_MOE_TC=0|1|2`: Grouped NVFP4 MoE mode (`0`=scalar `cp.async`, `1`=auto TC at `B >= 32` [default], `2`=force TC).
- `ZAKO_DYNAMIC_KV=0|1` (default `0`): Opt-in dynamic KV slab allocation & idle reclamation (`cudaMallocAsync` + `cudaMemPoolTrimTo` with `cudaHostAllocMapped` fallback). Recommended on unified-memory / co-hosted nodes (e.g. GB10 UMA); leave `0` (eager) on dedicated discrete GPUs for lowest tail latency.
- `ZAKO_EXPERT_BACKUP_MIB=1024`: Pinned host backup ring (default `1024 MiB`, `0` = legacy sync bounce) for async idle-PCIe cold-expert backup and zero-stall VRAM eviction in `zako-core`.
- `ZAKO_DFLASH_PRUNED_VOCAB=40000` & `ZAKO_DFLASH_PROMPT_TOKENS=1024` & `ZAKO_DFLASH_SELECTOR_CACHE_MIB=16`: Opt-in zero-copy pruned LM-head Top-16 table with dynamic active-prompt token injection (`0` = full vocab) in `zako-lamq14` DFlash2.
- `ZAKO_KV_PREFETCH_LOOKAHEAD=1`: Opt-in 1-layer-early async host-KV prefetch on `uva_pf_stream` for host-tiered full-attention layers (bit-identical attention math, default `0`).
- `ZAKO_KV_MIN_WARM_SLABS` (default `2`) & `ZAKO_KV_SHRINK_IDLE_SEC` (default `60`): Minimum warm 16-page slabs retained and idle hysteresis window (seconds) before reclaiming unused dynamic KV slabs.
- `ZAKO_HOST_KV_CAP_MIB` / `ZAKO_HOST_KV_HEADROOM_MIB`: Caps Tier-1 host spill KV slabs while keeping OS memory headroom.
- `ZAKO_BATCH_INVARIANT=1`: Deterministic debug mode for cross-batch parity audits.

### Idle Timeout & Rolling Restart

Configure `lazy_load: true` and `idle_timeout_sec` (e.g. `1800`s) per model in `pool.json` so idle weights unload cleanly without manual intervention. Before restarting a worker:
1. Hold routing to the target node in `/admin` (or verify another healthy worker serves the model).
2. Wait for `active_requests == 0` via `GET /health` (non-waking).
3. Restart `zako-worker.service` (`systemctl --user restart zako-worker.service`) and confirm `/health` reports `status=ok`.

## Client Configuration

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8990/v1", api_key="zako_...")
resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Summarize paged KV caching."}],
    temperature=0.0,
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

### Routing & Prefix Affinity

`zako-fe` routes requests across healthy workers using warm-prefix KV-holding tie-breaks (`cluster/serial.rs`), keeping multi-turn conversations and shared system prompts pinned to the worker whose radix/prefix cache already holds the KV pages.

### Multimodal & Vision Contract

Frontend and SDK clients should discover multimodal support dynamically from `GET /v1/models` rather than hardcoding model IDs:

- **Capability discovery**: Each model entry exposes `supports_vision: boolean` and `supports_audio: boolean`. Only show image attachment controls when `supports_vision` is `true` (`qwen4-35b-a3b` on DGX GB10 and `gemma-4-26b-a4b-it`).
- **Wire format**: Send inline base64 data URLs via standard OpenAI `POST /v1/chat/completions` (`{"type": "image_url", "image_url": {"url": "data:<mime>;base64,..."}}`), Anthropic `POST /v1/messages` (`image` base64 source), Gemini `POST /v1beta/models/...:generateContent` (`inlineData`), or OpenAI Responses `POST /v1/responses` (`input_image`).
- **Limits & security**: Max `20 MiB` decoded per image, max `16` images per request (`PNG`, `JPEG`, `WebP`, `GIF`). Remote `http://`/`https://` image URLs are rejected by default (SSRF protection).
- **Vision routing & errors**: `zako-fe` automatically filters image-bearing requests onto vision-capable workers (skipping text-only fast-tier workers) and counts image payloads at a bounded token budget instead of raw base64 byte length. Sending images to a text-only model returns `400` (`vision_not_supported`); sending oversized or malformed payloads returns `400`/`413`.
