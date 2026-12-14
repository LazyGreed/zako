# Serving, Scale-to-Zero, Reasoning Effort, and Client Setup (`v0.1.0`)

> **Research companion:** [Inference Under Constraint](https://zako.kosal.dev/research/inference-under-constraint#service) explains the difference between kernel speed and reliable serving. This technical document retains its original measurement scope.

[`engines/zako/tools/serve_zako.py`](../engines/zako/tools/serve_zako.py) exposes a production OpenAI-compatible HTTP/SSE server (`e7bb2f0`, `100 passed` pytest) with tool calling, Qwen4 `<think>` -> `reasoning_content` streaming, distribution-exact `T>0` rejection-sampled speculative decode (`min(1, p/q)` + Leviathan residual), multi-session `PrefixCacheTracker` LRU + `cached_tokens` usage telemetry, cooperative mid-stream `CANCEL` (`engine_restarts=0`), HTTP `429` queue backpressure, optional scale-to-zero idle unloading, and a systemd user unit template ([`deploy/zako-serve.service`](../deploy/zako-serve.service)).

## Endpoints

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

## Systemd User Service (`deploy/zako-serve.service`)

Install and run `zako serve` as a managed Linux user service using [`deploy/zako-serve.service`](../deploy/zako-serve.service):

```bash
mkdir -p ~/.config/systemd/user ~/.config/zako
cp deploy/zako-serve.service ~/.config/systemd/user/zako-serve.service

# Optional per-host overrides (ZAKO_PROFILE, OMP_NUM_THREADS, ZAKO_PORT, ZAKO_EXTRA_ARGS)
cat <<'EOF' > ~/.config/zako/serve.env
ZAKO_PROFILE=rtx3050-6gb
OMP_NUM_THREADS=8
ZAKO_PORT=8080
ZAKO_EXTRA_ARGS=--mode hybrid --dflash models/DFlash2/dflash2_q4.q4iq --kv int8 --idle-timeout 600 --lazy-load
EOF

systemctl --user daemon-reload
systemctl --user enable --now zako-serve.service
journalctl --user -u zako-serve.service -f
```

## DGX Spark (`gb10-30gb` / `sm_121a`) Quickstart

On DGX Spark (`gpu-node-1`, NVIDIA GB10 `sm_121a`, `aarch64` Grace CPU), `--track auto` or `--track gb10` launches `zako-core` with `ZAKO_PROFILE=gb10` (`<= 30 GiB` / `30,720 MiB` unified cap, `OMP_NUM_THREADS=8`, `256K` context `262,144`, `32K` max output `32,768`, `int8` KV `2.66 GiB`, `10,240/10,240` 100% VRAM experts, zero discrete PCIe staging). Serving `Swift-Qwen4-35B-A3B-Q5_K_M` (`swift_q5km.q4iq` + `io_uring` `O_DIRECT` `Q5_1` PLE + `dflash2_q4.q4iq` `403 MiB`) auto-defaults to `reasoning_effort=xhigh` with full `off`/`low`/`high`/`xhigh` per-request override support:

```bash
ZAKO_PROFILE=gb10 OMP_NUM_THREADS=8 .venv/bin/python engines/zako/tools/serve_zako.py \
  --track gb10 \
  --model Swift-Qwen4-35B-A3B-Q4_K_XL \
  --dflash models/DFlash2/dflash2_q4.q4iq \
  --kv int8 --mode hybrid --sampling-preset qwen4 \
  --host 127.0.0.1 --port 8989 \
  --lazy-load --idle-timeout 300
```

> **Live-verified on DGX Spark (`8864719`):** `29,873.1 MiB <= 30,720 MiB` unified peak, `4,149.8–4,248.4 tok/s` 2K prefill (`nospec`) / `3,697.3 tok/s` (`hybrid`), `98.1–160.4 tok/s` `hybrid` `T=0` (`128/128 0-DIFF`), `75.5–103.9 tok/s` `T>0` `hybrid`, `105.9 tok/s` `think_temp=1.0 -> 0.7`, 64K & 128K NIAH PASS, plus live SSE `reasoning_content`, tool calls, and mid-stream `CANCEL` (`engine_restarts=0`). See [`07-gb10-sm121a-dgx.md`](07-gb10-sm121a-dgx.md).

## Dynamic Scale-to-Zero (`--lazy-load` & `--idle-timeout`)

To keep GPU VRAM and host RAM completely free when idle and only load the engine on demand:

```bash
.venv/bin/python engines/zako/tools/serve_zako.py \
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
| `--max-seq` | Track default (`262144`) | Context window limit |
| `--max-tokens` | `32768` | Default `max_tokens` when omitted (auto-clamped with 16-tok safety margin) |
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

By default, `pi` hides `xhigh` and clamps it down to `high` unless `thinkingLevelMap.xhigh` is explicitly configured on the model entry. Use `contextWindow: 262144`, `maxTokens: 32768`, and `thinkingLevelMap` to unlock `low`/`high`/`xhigh` (alongside built-in `off`) per request on both `sm_120a` (`lamq14`) and DGX Spark (`Swift-Qwen4-35B-A3B-Q5_K_M`):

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
          "contextWindow": 262144,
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
          "contextWindow": 262144,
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
