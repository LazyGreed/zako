# Serving and deployment

Read the [administrator handbook](07-administrator.md) for current operator controls, sessions, security, recovery and persistent maintenance holds. The built-in documentation is served at /docs on the gateway and standalone service.

## Choose a topology

| Mode | Entry point | Default port |
| --- | --- | --- |
| Standalone / worker | `engines/zako/tools/serve_zako.py` | 8989 |
| Cluster gateway | `engines/zako/tools/serve_gateway.py` | 8990 |

Use standalone for one host; use a gateway for shared accounts and independent GPU workers. Both expose OpenAI-compatible serving; deploy behind a trusted network or TLS reverse proxy. Do not expose an unauthenticated worker publicly.

## Cluster quickstart

Prepare weights and build the backend on each worker using the [model guide](05-models-and-formats.md). Set a shared, randomly generated worker secret on every host. Set the gateway admin bootstrap key privately and enable authentication.

```sh
uv run --locked --no-dev python engines/zako/tools/serve_gateway.py \
  --host 0.0.0.0 --port 8990 --require-auth
```

On each worker, with the same ZAKO_WORKER_SECRET in its environment:

```sh
uv run --locked --no-dev python engines/zako/tools/serve_zako.py \
  --host 0.0.0.0 --port 8989 --track auto \
  --gateway-url http://GATEWAY:8990 --node-tier auto
```

Replace GATEWAY with a reachable hostname. Configure a unique node name and reachable advertised URL per host; inspect each entry point with --help. Keep direct worker endpoints on a private network. The gateway is the account and usage authority.

## Standalone and API reference

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#service) explains the difference between kernel speed and reliable serving. This technical document retains its original measurement scope.

[`engines/zako/tools/serve_zako.py`](../engines/zako/tools/serve_zako.py) exposes a production OpenAI-compatible HTTP/SSE server (`e7bb2f0`, `100 passed` pytest) with tool calling, Qwen4 `<think>` -> `reasoning_content` streaming, distribution-exact `T>0` rejection-sampled speculative decode (`min(1, p/q)` + Leviathan residual), multi-session `PrefixCacheTracker` LRU + `cached_tokens` usage telemetry, cooperative mid-stream `CANCEL` (`engine_restarts=0`), HTTP `429` queue backpressure, optional scale-to-zero idle unloading, and a systemd user unit template ([`deploy/zako-serve.service`](../deploy/zako-serve.service)).

## Built-in chat interface

Start the usual server and open `http://127.0.0.1:8989/` (or the configured host and port). The same server hosts the browser client and OpenAI-compatible API; no Node.js, CDN, or separate frontend build is needed. Use `--open` to open a browser when launching locally.

- Model selector works with both a single worker and a multi-model pool. Merely opening chat or refreshing models does not load a lazy worker.
- System / Light / Dark preferences persist locally; conversations are stored in browser session storage, not server-side. Clear them from the sidebar. Prompts still go to the selected inference server.
- Responses stream incrementally, with Stop, Retry, Copy, basic Markdown and a collapsed reasoning section. Settings can override the default output budget.
- The context indicator uses server-counted tokens. Expand **Response details** to inspect prefill/decode tok/s, time to first generated token (TTFT), input/output tokens, context used/window, effective output limit, elapsed time, cache read and token hit rate, plus backend-reported speculative acceptance and memory when available.

### Opt-in streaming telemetry

The browser sends `stream_options: {"include_usage": true, "include_zako_metrics": true}` to `POST /v1/chat/completions`. Ordinary clients that omit the second flag keep their existing SSE shape.

The `zako_metrics` extension reports a `phase` of `prefill` (prompt size and limits), `generating` (throttled worker-emitted token counts and TTFT), or `complete` (final receipt). Throughput is reported only when supplied by the engine DONE record; TTFT includes server request processing, queue and model-load time, but excludes client network latency. Cache hit rate is the fraction of the current prompt reused, not a request-level historical average. When the engine does not report cache reads, prefix-tracker matches are explicitly labeled estimates; unavailable values are null, not invented zeroes.

For remote access, put the existing API and chat behind your authenticated reverse proxy or private tunnel. The browser client does not introduce authentication or change the server's bind address.

## Endpoints

The engine and context-inspection control routes are standalone/local interfaces. Cluster workers expose only their explicit worker allowlist; on the cluster gateway, admins can trigger per-worker model warm/unload via `/admin` -> **Workers** (`POST /admin/api/cluster/nodes/<name>/models/<model>/warm` and `/unload`), authenticated to workers with `X-Zako-Worker-Secret`. Use the administrator handbook's held-node procedure for maintenance.

| Method & Path | Behavior |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI chat completions (`stream: true/false`, tool calls, `reasoning_content`, `usage.prompt_tokens_details.cached_tokens` on sync & SSE `stream_options.include_usage`). Triggers cold-start if `--lazy-load` / unloaded. |
| `POST /v1/completions` | Raw text completions (includes `usage.prompt_tokens_details.cached_tokens`). Triggers cold-start if unloaded. |
| `GET /v1/models` | Lists served model ID. **Non-waking** (does not spawn the engine). |
| `GET /health` | Server + engine lifecycle status (`loaded`, `idle_seconds`, `active_requests`, `engine_restarts`, and `prefix_cache` LRU hit/cached-token metrics). **Non-waking**. |
| `POST /v1/engine/load` | Explicitly warms/spawns the engine subprocess (single-flight). |
| `POST /v1/engine/unload` | Gracefully stops the engine (`QUIT -> SIGTERM -> SIGKILL`) to free VRAM/RAM. Returns `409 Conflict` if a request is active. |

## Production Features (`e7bb2f0` / `8864719`)

- **Qwen4 Sampling Defaults (`--sampling-preset qwen4`) & `</think>` Phase-Split:**
  - **Thinking ON:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`.
  - **Thinking OFF (`enable_thinking=false` / `reasoning_effort=off`):** `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5` (explicit `temperature=0` preserves exact `0-DIFF` greedy).
  - **`think_temperature` Phase-Split:** Set `think_temperature` (or `--think-temp 1.0 --default-temperature 0.7`) to sample inside `<think>...</think>` at `1.0` and automatically switch to `temperature=0.7` after `</think>` (`248069`), backed by distribution-exact `T>0` rejection sampling (`min(1, p/q)` + Leviathan residual) in both `zako-core` (`105.9 tok/s` on GB10) and `zako-lamq14` (`79.4–83.3 tok/s` on RTX 5070 Ti).
- **OpenAI `cached_tokens` & Multi-Session `PrefixCacheTracker` LRU:**
  - Every sync response and SSE stream with `"stream_options": {"include_usage": true}` reports `usage.prompt_tokens_details.cached_tokens`.
  - `PrefixCacheTracker` tracks multi-session LRU prefix reuse (`ZAKO_PREFIX_CACHE=1`, `ZAKO_PREFIX_CACHE_SESSIONS=8`) and surfaces live hit/miss and `cached_tokens_total` / `last_cached_tokens` counters in `GET /health` under `prefix_cache`.
- **Cooperative Stdin `CANCEL` (`engine_restarts=0`):** Mid-stream SSE client disconnect sends cooperative `CANCEL` over stdin to both `zako-core` and `zako-lamq14`, aborting active generation cleanly while preserving the warm KV prefix cache with `0` worker restarts.

## v0.1.2 Serving Upgrades (Grammar Masking, Continuous Batching & Gemma 4 Prefix Cache)

- **Gemma 4 Multi-Turn Prefix KV Caching (`zako-gemma4`):** Reuses multi-turn KV state with a sliding-window ring-buffer overwrite guard and reports `cached_tokens` directly into OpenAI `usage.prompt_tokens_details.cached_tokens`. Set `ZAKO_GEMMA4_PREFIX_CACHE=0` to disable. Verified on DGX GB10: **4.53x–6.54x faster Turn-2 TTFT** (`10,297 tok/s` cached prefill, `cached_tokens=1386`), **32/32 0-DIFF**.
- **GPU-Side JSON/Grammar Constrained Decoding (`gpu_grammar_mask.cuh`, `zako_serving`):** Accepts OpenAI `response_format` (`{"type": "json_object"}` and `{"type": "json_schema", ...}`) and applies fused bitmask masking directly inside Phase 1's GPU Top-64 kernel with zero full-vocab D2H transfer.
- **2–4 Slot Continuous Batching (`--serve-batch --max-slots 2..4`):** Enables concurrent multi-slot request scheduling in `zako_serving` for multi-agent coding harnesses without spinning up duplicate model copies.

## Systemd User Service (`deploy/zako-serve.service`)

Install and run `zako serve` as a managed Linux user service using [`deploy/zako-serve.service`](../deploy/zako-serve.service):

```bash
mkdir -p ~/.config/systemd/user ~/.config/zako
cp deploy/zako-serve.service ~/.config/systemd/user/zako-serve.service

# Optional per-host overrides (ZAKO_PROFILE, OMP_NUM_THREADS, ZAKO_PORT, ZAKO_EXTRA_ARGS)
cat <<'EOF' > ~/.config/zako/serve.env
ZAKO_PROFILE=rtx3050-6gb
OMP_NUM_THREADS=8
ZAKO_PORT=8989
ZAKO_EXTRA_ARGS=--mode hybrid --dflash models/DFlash2/dflash2_q4.q4iq --kv int8 --idle-timeout 600 --lazy-load
EOF

systemctl --user daemon-reload
systemctl --user enable --now zako-serve.service
journalctl --user -u zako-serve.service -f
```

## DGX Spark (`gb10-30gb` / `sm_121a`) Quickstart

On a GB10 host (NVIDIA GB10 `sm_121a`, `aarch64` Grace CPU), `--track auto` or `--track gb10` launches `zako-core` with `ZAKO_PROFILE=gb10` (`<= 30 GiB` / `30,720 MiB` unified cap, `OMP_NUM_THREADS=8`, `128K` default / `256K` max context, `32K` max output `32,768`, `int8` KV `2.66 GiB`, `10,240/10,240` 100% VRAM experts, zero discrete PCIe staging). Serving `Swift-Qwen4-35B-A3B-Q5_K_M` (`swift_q5km.q4iq` + `io_uring` `O_DIRECT` `Q5_1` PLE + `dflash2_q4.q4iq` `403 MiB`) auto-defaults to `reasoning_effort=xhigh` with full `off`/`low`/`high`/`xhigh` per-request override support:

```bash
ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 uv run python engines/zako/tools/serve_zako.py \
  --track gb10 \
  --model Swift-Qwen4-35B-A3B-Q4_K_XL \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --kv int8 --mode hybrid --sampling-preset qwen4 \
  --host 127.0.0.1 --port 8989 \
  --lazy-load --idle-timeout 300
```

> **Live-verified on DGX Spark (`8864719`):** `29,873.1 MiB <= 30,720 MiB` unified peak, `4,149.8–4,248.4 tok/s` 2K prefill (`nospec`) / `3,697.3 tok/s` (`hybrid`), `98.1–160.4 tok/s` `hybrid` `T=0` (`128/128 0-DIFF`), `75.5–103.9 tok/s` `T>0` `hybrid`, `105.9 tok/s` `think_temp=1.0 -> 0.7`, 64K & 128K NIAH PASS, plus live SSE `reasoning_content`, tool calls, and mid-stream `CANCEL` (`engine_restarts=0`). See [`07-gb10-sm121a-dgx.md`](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/07-gb10-sm121a-dgx.md).

## Dynamic Scale-to-Zero (`--lazy-load` & `--idle-timeout`)

To keep GPU VRAM and host RAM completely free when idle and only load the engine on demand:

```bash
uv run python engines/zako/tools/serve_zako.py \
  --track auto \
  --host 0.0.0.0 --port 8989 \
  --lazy-load \
  --idle-timeout 300
```

- `--lazy-load` (env `ZAKO_LAZY_LOAD=1`): starts the HTTP server immediately with **0 MiB GPU VRAM** used; spawns the engine on the first inference request (concurrent arrivals share a single-flight load).
- `--idle-timeout <seconds>` (env `ZAKO_IDLE_TIMEOUT`, default `0.0` = disabled): watchdog automatically unloads the engine after `<seconds>` with `0` active requests.
- `GET /health` and `GET /v1/models` never reset or wake an unloaded engine, so health checks and model pickers won't keep VRAM pinned.

## Reasoning Effort Control

### Server Default vs. Per-Request Override

- **Server default (`--reasoning-effort`):** Choices are `xhigh`, `high`, `low`, `off`. When omitted (`default=None`), `serve_zako.py` uses the model registry's `recommended_reasoning_effort`:
  - Stock Qwen4 models (`lamq14`, `Cyber-Q4_K_M`, `LookAtMyQuant-5.3-13.5GB`): **`high`**
  - `Swift-Qwen4-35B-A3B*`: **`xhigh`**
- **Per-request override (always takes precedence):** `serve_zako.py` checks `reasoning_effort`, `reasoning.effort`, `chat_template_kwargs.reasoning_effort`, `enable_thinking`, and `thinking.type` (`enabled`/`adaptive`/`disabled`).

### Effort Alias Mapping

| Client Value | Mapped Qwen4 Effort |
| :--- | :--- |
| `xhigh`, `max` | `xhigh` |
| `high`, `medium` | `high` |
| `low`, `minimal` | `low` |
| `off`, `none`, `disabled` | `off` (`enable_thinking=false`) |

## Key CLI Flags (`serve_zako.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--track` | `auto` | `auto`, `core`, `lamq14`, `gb10` (`zako-core` + `ZAKO_PROFILE=gb10`), `nvfp4`, `iq3_xxs` |
| `--model` | `None` | Registered model ID/alias or direct weight path |
| `--models-dir` | `<repo_root>/models` | Root directory for weights and tokenizer |
| `--max-seq` | Track default (`131072` Qwen 4, `65536` Gemma 4, `32768` 16 GB `lamq14`) | Context window limit |
| `--max-tokens` | `32768` (`8192` Gemma 4 default) | Default `max_tokens` when omitted (auto-clamped with 16-tok safety margin) |
| `--kv` | `int8` | KV cache precision (`bf16`, `fp8`, `int8` [`2.66 GiB` at `256K` on `gb10-30gb`], `int4`) |
| `--mode` | `hybrid` | Speculative mode (`hybrid`, `hybrid-copy`, `dflash2`, `lookup`, `nospec`) |
| `--dflash` | Auto-matched | Path to packed DFlash2 `.q4iq` drafter (pass explicitly for CLI `--mode hybrid` / `--mode dflash`) |
| `--reasoning-effort` | Auto (`high` / `xhigh`) | Server fallback reasoning effort |
| `--sampling-preset` | `qwen4` | `qwen4` (Thinking ON `1.0/0.95/20/0.0`, OFF `0.0`) or `greedy` (`0-DIFF`) |
| `--think-temp` | `None` | Optional phase-split temperature inside `<think>...</think>` (switches after `</think>` `248069`) |
| `--vram-target-mib` | `12350.0` | `lamq14` VRAM allocator target (use `11000` for `<= 11,412 MiB` / `70%` NVML cap on 16 GB) |
| `--lazy-load` | `false` | Defer engine spawn until first inference request |
| `--idle-timeout` | `0.0` | Auto-unload engine after N idle seconds (`0` = disabled) |

## Client Setup: `pi` (`~/.pi/agent/models.json`)

By default, `pi` hides `xhigh` and clamps it down to `high` unless `thinkingLevelMap.xhigh` is explicitly configured on the model entry. On a cluster gateway, `/account` displays an **Available models** table with one-click copyable model IDs and auto-fills the **Pi setup** quickstart JSON under **API keys** directly from your allowed models (no manual `REPLACE_WITH_MODEL_ID` placeholder needed). Use `contextWindow: 131072` / `maxTokens: 32768` for Qwen 4 (`32768` ctx on 16 GB `lamq14`, `65536` ctx / `8192` maxTokens for Gemma 4) and `thinkingLevelMap` to unlock `low`/`high`/`xhigh` (alongside built-in `off`) per request on both `sm_120a` (`lamq14`) and GB10 (`Swift-Qwen4-35B-A3B`):

```json
{
  "providers": {
    "zako": {
      "baseUrl": "http://127.0.0.1:8989/v1",
      "apiKey": "local",
      "api": "openai-completions",
      "models": [
        {
          "id": "swift-qwen4-35b-a3b-q4kxl",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 131072,
          "maxTokens": 32768,
          "thinkingLevelMap": {
            "off": "off",
            "low": "low",
            "high": "high",
            "xhigh": "xhigh"
          }
        },
        {
          "id": "qwen4-35b-a3b-lamq-14",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 32768,
          "maxTokens": 32768,
          "thinkingLevelMap": {
            "off": "off",
            "low": "low",
            "high": "high",
            "xhigh": "xhigh"
          }
        }
      ]
    }
  }
}
```

## Quick `curl` Check

```bash
curl -N http://127.0.0.1:8989/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-lamq-14",
    "reasoning_effort": "xhigh",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++17."}],
    "max_tokens": 512,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

### Dual-Model Production Router on DGX (`TRACK=dgx-dual`)

A single `serve_zako.py` instance routes `/v1/chat/completions` and `/v1/models` across multiple workers (`MultiModelRouter`) with per-model `pin`, `lazy_load`, `idle_timeout_sec`, single-flight cold-start locking, and `posix_fadvise(POSIX_FADV_DONTNEED)` page-cache eviction on unload:

```bash
# Pin Gemma-4-26B-A4B-IT-NVFP4 warm for Khmer/English RAG + lazy-load Swift-Q4_K_XL (300s idle unload)
TRACK=dgx-dual ./scripts/launch.sh
```

### Worker Pool Configuration (`worker-pool.json` & `worker.env`)

For managed `systemd --user` workers serving multiple models on one host, define the pool in `~/.config/zako/worker-pool.json` and pass `--pool-config` in `~/.config/zako/worker.env` via `ZAKO_WORKER_EXTRA_ARGS`:

```json
[
  {
    "model_id": "swift-qwen4-35b-a3b-q4_k_xl",
    "aliases": ["Swift-Qwen4-35B-A3B-Q4_K_XL", "qwen4"],
    "engine": "/path/to/zako/engines/zako/zako-core",
    "model": "/path/to/zako/models/Swift-Qwen4-35B-A3B-Q4_K_XL/swift_q4kxl.q4iq",
    "ple_gguf": "/path/to/zako/models/Swift-Qwen4-35B-A3B-Q4_K_XL/Swift-Qwen4-35B-A3B-Q4_K_XL-00002-of-00002.gguf",
    "dflash": "/path/to/zako/models/DFlash2/dflash2_q4.q4iq",
    "tokenizer": "/path/to/zako/models/Swift-Qwen4-35B-A3B-Q4_K_XL",
    "track": "core",
    "kv": "int8",
    "max_seq": 131072,
    "max_tokens": 32768,
    "max_slots": 2,
    "max_queue": 16,
    "mode": "hybrid",
    "sampling_preset": "qwen4",
    "reasoning_effort": "xhigh",
    "pin": true,
    "lazy_load": false,
    "idle_timeout_sec": 0
  },
  {
    "model_id": "gemma-4-26b-a4b-it",
    "aliases": ["Gemma-4-26B-A4B-IT", "gemma4"],
    "engine": "/path/to/zako/engines/zako/zako-gemma4",
    "model": "/path/to/zako/models/Gemma-4-26B-A4B-IT-NVFP4/gemma4_nvfp4.g4fp4",
    "assistant": "/path/to/zako/models/Gemma-4-26B-A4B-IT-Assistant/gemma4_assistant.g4as",
    "tokenizer": "/path/to/zako/models/Gemma-4-26B-A4B-IT-NVFP4",
    "track": "gemma4",
    "kv": "fp8",
    "max_seq": 65536,
    "max_tokens": 8192,
    "max_slots": 1,
    "max_queue": 16,
    "mode": "hybrid",
    "sampling_preset": "gemma4",
    "reasoning_effort": "off",
    "pin": false,
    "lazy_load": true,
    "idle_timeout_sec": 300
  }
]
```

- **Default budgets & concurrency scaling:** Qwen 4 defaults to `131072` context / `32768` `max_tokens` (`32768` context on 16 GB `lamq14`), while Gemma 4 defaults to `65536` context / `8192` `max_tokens`. On DGX unified-memory hosts, concurrency scales against the configured memory budget (`max_memory_gib`); on 16 GB FTC (`RTX 5070 Ti`) workers, concurrency defaults to **`1` slot** (`max_slots: 1`).

Point `~/.config/zako/worker.env` at the pool file (always snapshot the previous `worker.env` first so rollback is one command):

```bash
cp -p ~/.config/zako/worker.env ~/.config/zako/worker.env.pre-pool-$(date +%Y%m%d-%H%M%S)
chmod 0600 ~/.config/zako/worker-pool.json ~/.config/zako/worker.env
# Inside ~/.config/zako/worker.env:
# ZAKO_WORKER_EXTRA_ARGS=--pool-config $HOME/.config/zako/worker-pool.json --default-model swift-qwen4-35b-a3b-q4_k_xl
```

### Multi-Model Lazy Loading, Cold Starts & `/health` Verification

When a pool entry sets `pin: false`, `lazy_load: true`, and `idle_timeout_sec: 300` (for example Gemma 4 on a shared host), the worker starts without spawning that engine subprocess (`0 MiB` allocated). The first inference request acquires a single-flight lock and spawns the engine; concurrent requests wait on the same load instead of spawning duplicate processes. After 300 idle seconds with `active_requests == 0`, the watchdog unloads the engine and calls `posix_fadvise(POSIX_FADV_DONTNEED)` to evict weight pages from OS cache.

- **Cold-start latency:** First-request TTFT includes engine spawn, weight mapping, and KV allocation (typically tens of seconds depending on model size and storage bandwidth). Subsequent warm requests run at normal prefill/decode speeds.
- **Non-waking verification:** `GET /health` and `GET /v1/models` never wake an unloaded model or reset `idle_seconds`. In multi-model mode, `GET /health` returns `"mode": "multi-model"` and a per-model `models` map:

```bash
curl -s http://127.0.0.1:8989/health | python3 -m json.tool
# Inspect per-model fields:
#   models["gemma-4-26b-a4b-it"].engine_state       -> "unloaded" | "loading" | "loaded"
#   models["gemma-4-26b-a4b-it"].idle_timeout_sec   -> 300.0
#   models["gemma-4-26b-a4b-it"].idle_seconds       -> elapsed idle time
#   models["gemma-4-26b-a4b-it"].load_count / unload_count / page_cache_evictions
```

HTTP `200` with `engine_state: "unloaded"` is normal and healthy whenever `lazy_load` is enabled or `idle_timeout_sec > 0`.

### OpenAI SDK & Agent Harness Troubleshooting

Clients using the OpenAI Python SDK, `pi`, or other agent harnesses should connect to the gateway's `/v1` base URL using a personal bearer API key created in `/account`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://GATEWAY:8990/v1", api_key="zako-...")
models = client.models.list()  # non-waking; returns account-filtered models + effective limits
```

- **Stateless inference:** Neither the gateway nor workers persist chat transcripts. Always send the complete `messages[]` history and preserve `tool_call_id` plus `tool` role outputs across turns. After a worker restart or pre-stream failover, the surviving worker reconstructs KV state from `messages[]` transparently. Never blindly retry a partially delivered SSE stream.
- **Effective quotas via `/v1/models`:** Inspect `GET /v1/models` with your bearer key to see exact served model IDs, `context_window`, `max_output_tokens`, `max_concurrent`, `available_slots`, and your account's effective `limits` object. Do not rely on static catalog estimates.
- **Context-aware routing:** The gateway routes requests whose estimated `required_ctx` (prompt tokens + `max_tokens`) fits within `--fast-ctx-threshold` (`ZAKO_FAST_CTX_THRESHOLD`, default `32768`; set `ZAKO_FAST_CTX_THRESHOLD=131072` in `gateway.env` when routing up to 128K on fast-tier hosts) to `fast`-tier workers (e.g. FTC RTX 5070 Ti, `1` slot default), spilling automatically to `capacity`/`auto`-tier workers (e.g. DGX GB10 `128K` Qwen 4 / `64K` Gemma 4 default, `max_memory_gib`-scaled concurrency) on context overflow or fast-tier saturation. If a request fails with `503` even though workers are healthy, lower `max_tokens` so `prompt_tokens + max_tokens` fits within the model's `context_window`.
- **Common client errors:** `401` means missing/invalid API key; `403` means account disabled, `password_change_required`, or model excluded from `allowed_models`; `429` means RPM, account concurrency, or worker queue saturation (honor `Retry-After` and reduce parallel agent calls); `503` means no eligible un-held worker satisfies the model and context window.

## Cluster operations and storage

## Storage & Durability Policy

| Data / Component | Policy |
| --- | --- |
| **Chat history** | Browser storage (`localStorage` / client-provided `messages[]`) |
| **KV cache** | VRAM + pinned host RAM only (no NVMe spill / no swap) |
| **Model weights** | NVMe reads allowed (read-only) |
| **Usage counters** | RAM accumulation + batched SQLite WAL flush every **10 seconds** (`--usage-flush-interval 10.0`, `ZAKO_USAGE_FLUSH_INTERVAL`) and on graceful shutdown (`--flush-usage-on-shutdown`, enabled by default) |
| **Accounts and API keys** | Immediate SQLite WAL persistence on mutation |
| **CUDA JIT cache** | Disabled (`CUDA_CACHE_DISABLE=1`) or tmpfs (`CUDA_CACHE_PATH=/dev/shm/zako-cuda-cache`) |

**Design rationale (usage counters)**: Stop pursuing absolute zero writes for usage counters—the NVMe endurance cost of a 1-minute batched WAL flush (~28 KiB per active window, `0 B` when idle) is trivial compared with losing usage records after a crash.

## 1. Account Model & RBAC (Centralized in `zako-gateway`)

- **Database**: SQLite in WAL mode (`PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, `PRAGMA temp_store = MEMORY`). No external database (no PostgreSQL).
- **Roles**: super_admin, admin and user (`users.role`). Public self-registration is disabled; admins provision accounts.
- **User Provisioning & Forced First-Login Password Change**:
  - Admins create users via `/admin` (`POST /admin/api/users`) with `username` and `email`.
  - Default initial password is **`zako666`** (stored as per-user salted `hashlib.scrypt` hash; never plaintext), with `must_change_password = 1`.
  - On first login (`POST /auth/login` -> `HttpOnly; SameSite=Strict` HMAC-SHA256 signed session cookie), users with `must_change_password = 1` are blocked (`HTTP 403`, `code: "password_change_required"`) from creating API keys (`/api/me/keys`) and running inference (`/v1/*`) until they set a new password (`POST /auth/password`, min 6 chars, cannot reuse `zako666`).
- **Self-Service User Portal (`/account`)**:
  - Users can sign in, change their password, create their own API keys (`POST /api/me/keys`, capped at `max_keys_per_user`, raw secret displayed once), revoke their own keys (`DELETE /api/me/keys/<id>`, ownership-enforced), and inspect their live + persisted usage (`GET /api/me`).
  - `/account` includes an **Available models** table (showing `Model ID`, `Context`, `Max output`, and `Residency` with one-click copyable IDs) and an auto-filled **Pi setup** quickstart JSON under **API keys** populated from the user's allowed models (no manual `REPLACE_WITH_MODEL_ID` placeholder).
  - Users can never modify their own `role`, `enabled`, or quota limits (`max_ctx`, `max_tokens`, `max_rpm`, `max_concurrent`, `allowed_models`).

## 2. Usage Accounting & 10-Second Batched SQLite WAL Persistence

- **RAM Accumulation**: During request handling, `AccessController` accumulates deltas exclusively in RAM (`_user_usage_ram`, `_key_usage_ram`, `_model_usage_ram`) with zero per-request disk I/O.
- **Tracked Dimensions & Metrics**:
  - **Per-user** (`users`), **per-API-key** (`api_keys`), and **per-user-per-model** (`usage_by_model`).
  - Persists `total_requests`, `total_prompt_tokens`, `total_completion_tokens`, `total_errors`, `total_latency_ms`, `avg_latency_ms`, `max_latency_ms`, and `last_seen_at` / `last_used_at`.
- **Batched Flush Policy**:
  - Both `zako-gateway` and standalone `serve_zako.py` default to a background daemon flusher every **10 seconds** (`flush_interval_s=10.0`, `--usage-flush-interval 10.0`, env `ZAKO_USAGE_FLUSH_INTERVAL`), committing all pending user, key, and model deltas in a **single SQLite WAL transaction** (no-op / `0 B` written when idle).
  - **Graceful shutdown flushing is enabled by default** (`flush_on_close=True`, `--flush-usage-on-shutdown`, opt-out via `--no-flush-usage-on-shutdown` or `ZAKO_FLUSH_USAGE_ON_SHUTDOWN=0`), and `AccessController.close()` flushes pending RAM deltas before closing SQLite.
  - **Rationale**: Absolute zero writes is not pursued for usage counters; the endurance cost of a 1-minute batched WAL flush is trivial compared with losing usage records after a crash.

## 3. Reduced-NVMe-Write Inference Workers & Memory Ceilings

- **Inference Workers (`serve_zako.py`, `zako-core`, `zako-gemma4`)**:
  - **Cluster worker mode (`--gateway-url`)**: `zako-gateway` owns usage accounting, so stateless `serve_zako.py` workers accumulate zero usage deltas and the periodic flusher is a **`0 B` no-op** during inference.
  - **Standalone mode (`serve_zako.py` without `--gateway-url`)**: Defaults to 10-second batched SQLite WAL usage flush + shutdown flush.
  - `CUDA_CACHE_DISABLE=1` (or tmpfs via `CUDA_CACHE_PATH=/dev/shm/zako-cuda-cache`), `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/dev/shm`, `ZAKO_NO_NVME_WRITES=1`.
  - Model weights use read-only NVMe reads; autotuning persistence (`autotune.hpp`) is restricted to initialization and guarded against runtime disk writes.
- **KV Cache & Prefix Cache (VRAM + RAM Only)**:
  - Dynamic paged KV (`kv_page_pool.hpp`) with lazy `cudaHostAllocMapped` host-RAM overflow and CoW refcounted prefix pages stays strictly in VRAM + pinned host RAM.
  - Backpressure enforces `/proc/meminfo` `MemAvailable` reserve ceilings (no swap, no NVMe KV spilling).
- **Client-Side Conversation History**:
  - Conversation history is stored exclusively client-side (`chat_ui.js` / OpenAI API client). After any backend restart, KV cache is transparently reconstructed from client-provided `messages[]`.

## 4. Verified NVMe Write Volume & Host Ceilings (DGX `sm_121a`)

| Measurement | Result |
| --- | --- |
| Inference worker (`100` requests, stateless `--gateway-url` 0-delta no-op / `flush_interval_s=0.0` baseline) | **`0 B`** kernel `write_bytes` (`0 B` WAL delta) |
| Gateway 60s (1-minute) batched WAL flush (`100` requests in 1 txn; per batched flush window) | **`28,672 B`** (`28 KiB`) `write_bytes`, `20,632 B` WAL delta, **`3.26 ms`** |
| Idle gateway (no requests in 60s window) | **`0 B`** (flusher skips empty deltas) |
| DGX GB10 (`sm_121a`) memory ceiling | `124,610 MiB` unified RAM (`105,091 MiB` available at idle); `zako-core` 4x256K paged KV = `26,034.8 MiB`, `zako-gemma4` = `17,589.88 MiB` |
| FTC RTX 5070 Ti (`sm_120a`) memory ceiling | `16,303 MiB` VRAM + `47 GiB` host RAM |

## 5. Durability Guarantees & Recovery Limitations

- **Durable Immediately on Mutation**:
  - User accounts, emails, `scrypt` password hashes, `must_change_password` flags, API key hashes/revocations, global settings, and quota edits are committed immediately to SQLite WAL.
- **Durable Within <= 60 Seconds (1 minute) (and on Graceful Shutdown)**:
  - Per-user, per-model, and per-API-key request counts, input/output tokens, error counts, and latency statistics.
- **Recovery Limitations (Explicit Trade-Offs)**:
  - **Hard crash / `SIGKILL` / power loss**: Up to **60 seconds** of in-RAM usage counters since the last batched WAL flush may be lost.
  - **Ephemeral Runtime State**: KV/prefix caches (VRAM+RAM), active concurrency slots, 60s RPM sliding windows, and login brute-force windows reset on restart; clients reconstruct conversation context by resending client-side history.
  - **Single-Writer Gateway**: SQLite WAL assumes a single `zako-gateway` writer process per DB file; do not share one SQLite file across multiple concurrent writers over NFS/SMB.

## 6. Distributed Cluster Architecture, Rolling Upgrades & Failover

- **Control Plane vs. Stateless Workers**:
  - **`zako-gateway`** is the centralized control plane owning RBAC, API key verification, quota/RPM enforcement, and 10-second batched SQLite WAL usage accounting (`AccessController`, single writer, `flush_interval_s=10.0`, `flush_on_close=True`).
  - **Inference workers (`serve_zako.py`, `zako-core`, `zako-gemma4`)** are stateless and independently restartable with zero NVMe writes during inference: under `--gateway-url`, `zako-gateway` owns usage accounting so the worker accumulates zero usage deltas and its periodic flusher is a `0 B` no-op (standalone `serve_zako.py` defaults to `flush_interval_s=60.0` + `flush_on_close=True`), retaining only ephemeral KV/prefix caches in VRAM + pinned host RAM.
- **Dynamic Worker Lifecycle & Zero-Downtime Rolling Upgrades**:
  - **Registration (`POST /internal/cluster/register`)**: Workers self-register their endpoint, tier, `max_ctx`, `max_concurrent`, and served models on startup.
  - **Periodic Heartbeat (`POST /internal/cluster/heartbeat`)**: Workers emit periodic heartbeats with live telemetry. On a gateway restart returning `HTTP 404` for an unknown node, workers automatically re-register; nodes that stop heartbeating past the heartbeat TTL are expired and removed from active routing.
  - **Graceful Draining**: Rolling worker upgrades execute `POST /internal/cluster/drain` (sets `draining = true` so no new requests are admitted) -> wait for all in-flight requests/streams to complete -> `POST /internal/cluster/deregister` before shutdown/restart, achieving zero dropped requests.
- **Gateway-to-Worker Authentication**:
  - Internal cluster control routes and gateway-to-worker requests require a shared secret in the `X-Zako-Worker-Secret` header, configured identically on gateway and workers via `--worker-secret` or environment variable `ZAKO_WORKER_SECRET`.
- **Context, Queue-Depth & Prefix-Affinity HRW Routing with Atomic Admission**:
  - `ClusterRouter.select_and_acquire_node` selects a backend and increments its active slot count atomically under one lock, preventing concurrent oversubscription against `max_concurrent`.
  - Routing filters enabled, healthy, non-draining, model- and context-capable nodes (`required_ctx <= max_ctx`), applies Tier-A context/saturation placement (`fast` tier within the short-context threshold, spilling to `capacity`/`auto` on context overflow or saturation), and uses Tier-B queue-depth-aware Highest Random Weight (HRW) rendezvous hashing (`prefix_key:node.name`) to maximize CoW prefix KV cache reuse while balancing live queue depth.
- **Pre-Stream Failover, Single-Lease Accounting & KV Reconstruction**:
  - `AccessController.check_and_acquire` issues a single `RequestLease` per incoming client request and releases it once on completion (`lease.release`), guaranteeing **zero duplicate token/request accounting** across retries.
  - If a worker fails or disconnects before response streaming begins, the gateway releases that node slot, excludes the failed node, and automatically retries on the next eligible healthy worker.
  - Because conversation history is held client-side (`messages[]`), any node failure or restart is followed by transparent KV cache reconstruction on the surviving worker from client-provided history.
- **Per-Node Observability Metrics**:
  - Workers report live per-node metrics surfaced in cluster status and admin telemetry: `avg_tps`, `avg_ttft_ms`, `utilization`, `cache_hit_rate`, `queue_depth`, `vram_free_mib`, `ram_available_mib`, and `draining`.
- **Heterogeneous Production Topology (Tailscale IPv4 Mesh)**:

| Node | Tailscale IPv4 | Role & Tier | Context / Hardware Profile |
| --- | --- | --- | --- |
| **DGX** | `100.64.0.10` | Main `zako-gateway` (RBAC + SQLite WAL) + `capacity` worker | `131072` Qwen 4 / `65536` Gemma 4 default ctx, `max_memory_gib`-scaled concurrency (`sm_121a` GB10 unified RAM) |
| **FTC** | `100.64.0.11` | Extended `fast` worker | `32768` max context, `1` slot default (`sm_120a` RTX 5070 Ti) |

## 7. Production `systemd` User Unit Templates

Production `systemd --user` unit templates live under `deploy/` and load per-host overrides from `~/.config/zako/*.env`:

| Unit Template | Entrypoint & Role | Target Host(s) | Environment File |
| --- | --- | --- | --- |
| `deploy/zako-gateway.service` | `serve_gateway.py` centralized RBAC, router & SQLite WAL (`ZAKO_USAGE_FLUSH_INTERVAL=10.0`, CUDA JIT cache disabled / `/dev/shm/zako-cuda-cache`) | **DGX** | `~/.config/zako/gateway.env` |
| `deploy/zako-worker.service` | `serve_zako.py --gateway-url ...` stateless inference worker (`CUDA_CACHE_DISABLE=1`, `/dev/shm/zako-cuda-cache`) | **DGX**, **FTC** | `~/.config/zako/worker.env` |
| `deploy/zako-serve.service` | Standalone single-node `serve_zako.py` OpenAI-compatible HTTP/SSE server | Single-node hosts | `~/.config/zako/serve.env` |

Install and activate a unit on a target host:

```bash
mkdir -p ~/.config/systemd/user ~/.config/zako
chmod 0700 ~/.config/zako
cp deploy/zako-gateway.service ~/.config/systemd/user/   # or zako-worker.service / zako-serve.service
systemctl --user daemon-reload
systemctl --user enable --now zako-gateway.service
```

### Systemd Service Recovery, `UMask=0077` & Disabling Standalone on Gateway Hosts

- **Disable standalone on gateway/worker hosts:** `zako-serve.service` and `zako-worker.service` both bind port `8989` by default. On any host running `zako-worker.service` (including a combined gateway + worker host like DGX), explicitly stop and disable `zako-serve.service` first to prevent port `8989` conflicts or unmanaged standalone traffic:

```bash
systemctl --user disable --now zako-serve.service
systemctl --user enable --now zako-gateway.service zako-worker.service
```

- **Permissions & `UMask=0077`:** All three unit templates set `UMask=0077` so newly created SQLite files (`access.db`, `-wal`, `-shm`) and runtime state stay `0600` owner-only. Keep `~/.config/zako` at `0700` and all `*.env` / `worker-pool.json` / `access.db*` files at `0600`.
- **Inspecting failures & crash-loop recovery:** All units enforce `StartLimitIntervalSec=120` and `StartLimitBurst=5`. If a bad env var or missing weight path trips the start limit, inspect logs, fix the config, reset the failure counter, and restart:

```bash
systemctl --user status zako-gateway.service zako-worker.service
journalctl --user -u zako-gateway.service -n 100 --no-pager
journalctl --user -u zako-worker.service -n 100 --no-pager
systemctl --user reset-failed zako-worker.service
systemctl --user restart zako-worker.service
```

The write figures above are recorded workload observations, not a guarantee of physical NAND writes. System logs, filesystem metadata, swap and other services can still write. A sudden crash can lose unflushed usage; graceful shutdown is distinct from power loss. The gateway database is a single persistence dependency, not replicated consensus storage.

## 8. Authentication, RBAC, 2FA, Model Config & Hardening

- **Bootstrap Admin (`super_admin`)**: On a fresh database, `zako-gateway` creates the default `admin` account with role `super_admin` and password `admin` (`ZAKO_ADMIN_PASSWORD` overrides). When using the default password without an explicit `ZAKO_ADMIN_PASSWORD` or `ZAKO_ADMIN_KEY`, `must_change_password=1` is enforced on first interactive login and **no** bootstrap API key is auto-minted.
- **Role Hierarchy**: `super_admin` > `admin` > `user`. Only `super_admin` can create, promote, demote, or delete `admin`/`super_admin` accounts or link/promote an account via `POST /admin/api/super-admin/link`. Admins change their own password via `POST /admin/api/password` (or `/auth/password`).
- **Password + TOTP 2FA Login (`/admin`, `/account`)**: Both web dashboards use the Living Notebook design system (left sidebar navigation, vertical reading order, System/Light/Dark 3-state theme preference) and authenticate strictly via username/email + password session cookies (`POST /auth/login`). When RFC 6238 TOTP 2FA is enabled (`POST /api/me/2fa/{setup,enable,disable}` with pure-stdlib QR SVG enrollment), the 6-digit TOTP input appears only after username/password verification succeeds (`401 totp_required`).
- **Per-Model Gateway Policy (`/admin` -> Models)**: Configure gateway-enforced model policy (`Model ID`, `Display name`, `Max Context`, `Max Output Tokens`, `RPM Limit`, `TPM Limit`, `Idle Timeout (s)`, `Keep hot`, and `Enabled`) via `/admin/api/models*` and LiteLLM-compatible `/model/{info,new,update,delete}` endpoints. Saving `keep_hot` or `idle_timeout_sec` syncs live to registered workers on save and on cluster probe. Per-worker quantization, KV cache mode, and slot counts are configured on each worker (`worker-pool.json` / `worker.env`).
- **Per-Worker Model Controls (`/admin` -> Workers)**: Displays per-worker model status (`Loaded` / `Unloaded`) with one-click **Warm** and **Unload** controls (`POST /admin/api/cluster/nodes/<name>/models/<model>/warm` and `/unload`).
- **Tailscale Funnel & Gateway Environment (`~/.config/zako/gateway.env`)**:
  - Bind the gateway on port `8990` with `ZAKO_GATEWAY_HOST=0.0.0.0` (so Tailscale/LAN workers and local proxies can reach it) and set `ZAKO_FAST_CTX_THRESHOLD=131072` in `~/.config/zako/gateway.env`.
  - Expose only the OpenAI-compatible `/v1` endpoint publicly via Tailscale Funnel while keeping `/admin` and `/account` restricted to your private tailnet:

```bash
tailscale funnel --bg --set-path=/v1 http://127.0.0.1:8990/v1
```

- **Network & Worker Hardening**:
  - `serve_gateway.py` and `deploy/zako-gateway.service` bind to `127.0.0.1` by default (set `ZAKO_GATEWAY_HOST=0.0.0.0` or a specific Tailscale/LAN interface in `~/.config/zako/gateway.env` when serving cluster workers or Funnel).
  - `_require_worker_secret()` fails closed (`503 worker_secret_not_configured`) when `ZAKO_WORKER_SECRET` is unset.
  - All `deploy/zako-*.service` templates place `StartLimitIntervalSec` and `StartLimitBurst` under `[Unit]` and contain no hardcoded host IPs.
