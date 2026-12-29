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
- `ZAKO_DYNAMIC_KV=0|1` (default `0`): Opt-in dynamic KV slab allocation & idle reclamation (`cudaMallocAsync` + `cudaMemPoolTrimTo` with `cudaHostAllocMapped` fallback). Recommended on unified-memory / co-hosted nodes (e.g. GB10 UMA); leave `0` (eager) on dedicated discrete GPUs for lowest tail latency. In `zako-lamq14` multi-slot mode (`max_slots > 1`), `ZAKO_DYNAMIC_KV=1` replaces the static `total_vram_tok / max_slots` per-slot split with a shared 1024-token paged GDDR7 pool (`lamq_shared_kv_pool.hpp`) backed by per-slot pinned UVA spill, letting 1-2 active sessions use up to the full `pool_vram_tok` (128K tok on FTC) before spilling.
- `ZAKO_EXPERT_BACKUP_MIB=1024`: Pinned host backup ring (default `1024 MiB`, `0` = legacy sync bounce) for async idle-PCIe cold-expert backup and zero-stall VRAM eviction in `zako-core`.
- `ZAKO_DFLASH_PRUNED_VOCAB=40000` & `ZAKO_DFLASH_PROMPT_TOKENS=1024` & `ZAKO_DFLASH_SELECTOR_CACHE_MIB=16`: Opt-in zero-copy pruned LM-head Top-16 table with dynamic active-prompt token injection (`0` = full vocab) in `zako-lamq14` DFlash2.
- `ZAKO_SPEC_MAX_BATCH` (default `8`, bounds `0..=4096`, `0` = unlimited/always-on), `ZAKO_SPEC_MIN_ACCEPT` (default `0.50`, bounds `0.0..=16.0` finite, `0.0` = disable low-accept bypass), `ZAKO_SPEC_ACCEPT_WINDOW` (default `8`, bounds `1..=32`, no disable sentinel; `reset()` clamps `[1, 32]`), `ZAKO_SPEC_PROBE_INTERVAL` (default `16`, bounds `0..=4096`, `0` = disable periodic recovery probes): Dynamic DFlash-2 batch-size cutoff and rolling low-acceptance auto-bypass (`DynamicSpecCutoff`). Empty, non-numeric, or out-of-range env values fall back to defaults. Tracks rolling mean accepted *draft* tokens (`total_accepted - 1`); bypass triggers only after the `accept_window` ring fills. Dropping from a bypassed multi-slot batch (`B > 1`) to `B == 1` immediately restores spec decode; otherwise AR bypass probes every `probe_interval` AR steps.
- `ZAKO_KV_PREFETCH_LOOKAHEAD=1`: Opt-in 1-layer-early async host-KV prefetch on `uva_pf_stream` for host-tiered full-attention layers (bit-identical attention math, default `0`).
- `ZAKO_KV_MIN_WARM_SLABS` (default `2`) & `ZAKO_KV_SHRINK_IDLE_SEC` (default `60`): Minimum warm 16-page slabs retained and idle hysteresis window (seconds) before reclaiming unused dynamic KV slabs.
- `ZAKO_HOST_KV_CAP_MIB` / `ZAKO_HOST_KV_HEADROOM_MIB`: Caps Tier-1 host spill KV slabs while keeping OS memory headroom.
- `ZAKO_KV_VRAM_CAP`: Overrides per-slot VRAM KV token cap in `zako-lamq14` (remaining context spills to pinned host UVA up to `ZAKO_HOST_KV_CAP_MIB`).
- `ZAKO_RAM_CAP_MIB`: Overrides the `zako-lamq14` startup host RAM RSS safety cap (default `10240` MiB / 10.0 GiB; raise e.g. to `16384` when running multi-slot 131K UVA KV spill).
- `ZAKO_VRAM_CAP_MIB`: Overrides the `zako-lamq14` startup VRAM target ceiling (default `min(12350, 76% GPU VRAM)`; when set, allows up to `total_vram_mib - 1536` MiB to maximize MoE VRAM residency).
- `ZAKO_WARM_RECONCILE_INTERVAL_SECS`: Interval in seconds for `zako-fe`'s background `warm_schedules` reconciler loop (default `60`; `0` disables).
- `ZAKO_FE_MAX_BODY_BYTES` / `ZAKO_MAX_BODY_BYTES` (CLI `--max-body-bytes`, default `64 MiB`, bounds `1 MiB..=512 MiB`): Maximum HTTP request body size on `zako-fe` and `zako-worker` for large multimodal payloads.
- `ZAKO_VIT_CACHE_MB` (default `128` MiB, `0` disables): `zako-core` host-RAM LRU cache for Qwen4 ViT image embeddings keyed by 128-bit image content hash to skip redundant vision encoding on repeated or straddling images.
- `ZAKO_FFMPEG_TIMEOUT_SECS` (default `45`), `ZAKO_VIDEO_MAX_PNG_BYTES` (default `256 MiB`), `ZAKO_MM_SCRATCH_DIR` (falls back to `TMPDIR`, `/dev/shm`, or system temp dir): `zako-mm` video frame extraction timeout, total extracted PNG byte cap, and scratch directory.
- `ZAKO_FE_SESSION_TTL_SECS` (`--session-ttl-secs`, default `300`), `ZAKO_FE_MAX_ACTIVE_SESSIONS` (`--max-active-sessions`, default `0` = auto `max_slots`), `ZAKO_FE_SESSION_QUEUE_TIMEOUT_MS` (`--session-queue-timeout-ms`, default `30000`), `ZAKO_FE_PREFIX_HIT_RATE_MIN` (`--prefix-hit-rate-min`, default `0.30`), `ZAKO_FE_PREFIX_HIT_MIN_SAMPLES` (default `4`): `zako-fe` multi-turn session admission cap, strict sticky routing, and prefix-cache hit-rate collapse guard.
- `ZAKO_BATCH_INVARIANT=1`: Deterministic debug mode for cross-batch parity audits.

### Idle Timeout & Rolling Restart

Configure `lazy_load: true`, `idle_timeout_sec` (e.g. `1800`s), and optional `kv_pool_gib` / `kv_pool_utilization` (for paged/shared KV pool accounting) per model in `pool.json` so idle weights unload cleanly and memory estimates match paged allocation. Before restarting a worker:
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

`zako-fe` routes requests across healthy workers by preferring already-loaded (warm) workers over cold/unloaded nodes, combined with warm-prefix KV-holding tie-breaks and strict sticky session routing (`cluster/serial.rs`, `cluster/session.rs`), keeping multi-turn conversations and shared system prompts pinned to the worker whose radix/prefix cache already holds the KV pages. Concurrent keyed sessions per node/model are bounded by `ZAKO_FE_MAX_ACTIVE_SESSIONS` (`0` = auto `max_slots`, TTL `ZAKO_FE_SESSION_TTL_SECS`, queue wait `ZAKO_FE_SESSION_QUEUE_TIMEOUT_MS`); if the rolling follow-up prefix hit ratio drops below `ZAKO_FE_PREFIX_HIT_RATE_MIN` (after `ZAKO_FE_PREFIX_HIT_MIN_SAMPLES` samples), new session admission pauses until cache pressure recovers (exposed via `zako_fe_active_sessions`, `zako_fe_session_gate_paused`, and `zako_fe_prefix_hit_ratio` on `GET /metrics`).

### Multimodal & Vision Contract

Frontend and SDK clients should discover multimodal support dynamically from `GET /v1/models` rather than hardcoding model IDs:

- **Capability discovery**: Each model entry exposes `supports_vision: boolean` and `supports_audio: boolean`. Only show image attachment controls when `supports_vision` is `true` (`qwen4-35b-a3b` on DGX GB10 and `gemma-4-26b-a4b-it`).
- **Wire format**: Send inline base64 data URLs via standard OpenAI `POST /v1/chat/completions` (`{"type": "image_url", "image_url": {"url": "data:<mime>;base64,..."}}`), Anthropic `POST /v1/messages` (`image` base64 source), Gemini `POST /v1beta/models/...:generateContent` (`inlineData`), or OpenAI Responses `POST /v1/responses` (`input_image`).
- **Limits & security**: Default HTTP request body cap is `64 MiB` (`ZAKO_FE_MAX_BODY_BYTES` / `ZAKO_MAX_BODY_BYTES` / `--max-body-bytes`, configurable `1 MiB..=512 MiB`). Max `20 MiB` decoded per image, max `16` images per request (`PNG`, `JPEG`, `WebP`, `GIF`). Video frame extraction (`zako-mm`) is bounded by `ZAKO_FFMPEG_TIMEOUT_SECS` (`45s`), `ZAKO_VIDEO_MAX_PNG_BYTES` (`256 MiB`), and `ZAKO_MM_SCRATCH_DIR`. Repeated images in `zako-core` reuse the host-RAM ViT embedding LRU cache (`ZAKO_VIT_CACHE_MB`, default `128 MiB`). Remote `http://`/`https://` image URLs are rejected by default (SSRF protection).
- **Vision routing & errors**: `zako-fe` automatically filters image-bearing requests onto vision-capable workers (skipping text-only fast-tier workers) and counts image payloads at a bounded token budget instead of raw base64 byte length. Sending images to a text-only model returns `400` (`vision_not_supported`); sending oversized or malformed payloads returns `400`/`413`.

- `logprobs` / `top_logprobs` (`0..=20`): Supported end-to-end on `/v1/chat/completions` (both non-streaming `choices[0].logprobs` and streaming SSE `choices[0].logprobs`, including terminal `Done` flushes) via zero-overhead `FLAG_LOGPROBS` IPC framing (`AddHeader._pad0` low byte + optional `Opcode::Tok` tail) with stateful FIFO `VisibleLogprobsTracker` filtering (preserves buffered `<` and split UTF-8 tokens while stripping control/reasoning tags such as `</think>Hello`). Returns `400` when `top_logprobs > 20` or `top_logprobs` is passed without `logprobs: true`; omitted entirely when disabled.
- **Admission & Request Logging**: `RampMeter` tracks returning-session net KV growth (`prompt_tokens.saturating_sub(existing.est_kv_tokens)`) and hashes text parts extracted from multimodal array-form user content (`rm_first_user_salt`). `zako-fe` coalesces streamed `delta.tool_calls` fragments via `StreamedToolCallAcc` into a single `[tool_calls]` request-log entry at stream end.

## Prefix-Sticky Sessions, Embeddings & Opt-In Memory (`v0.2.4`–`v0.2.5`)

- Pass `X-Zako-Session-Id: <id>` on multi-turn agent or IDE requests to pin follow-up turns to the warm worker holding your KV prefix cache (scoped per `model_key` so multi-model sessions never cross-pin).
- Call `POST /v1/embeddings` and `POST /v1/rerank` directly against `zako-fe` (`:8990`) using the same Bearer API key and RBAC policies as `/v1/chat/completions` (supports Khmer, Thai, and CJK scripts via overlapping character n-grams).
- Pass `X-Zako-Memory-Id: <namespace>` (when `ZAKO_MEM_DIR` is configured) for bounded, KV-prefix-safe cross-turn memory recall (`x-zako-memory-status: active|disabled`), and manage namespaces via `GET`/`POST`/`DELETE /v1/memory/{id}`.
- **Concurrent Dual-Model Profile (GB10 128 GB UMA)**: Pin both `qwen4-35b-a3b` (`max_slots: 8`, `kv_pool_gib: 10.0`, `max_memory_gib: 48`) and `gemma-4-26b-a4b-it` (`max_slots: 8`, `max_seq: 65536`, `kv: "turbo4"`, `max_memory_gib: 44`) with worker `--max-memory-gib 92` to keep both models permanently resident under a `96 GiB` cgroup `MemoryHigh`.
