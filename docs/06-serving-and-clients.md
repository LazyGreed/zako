# Serving, Scale-to-Zero, Reasoning Effort, and Client Setup

[`engines/zako/tools/serve_zako.py`](../engines/zako/tools/serve_zako.py) exposes an OpenAI-compatible HTTP/SSE server with tool calling, Qwen4 `<think>` -> `reasoning_content` streaming, bounded prefix caching, mid-stream cancellation, HTTP `429` queue backpressure, and optional scale-to-zero idle unloading.

## Endpoints

| Method & Path | Behavior |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI chat completions (`stream: true/false`, tool calls, `reasoning_content`). Triggers cold-start if `--lazy-load` / unloaded. |
| `POST /v1/completions` | Raw text completions. Triggers cold-start if unloaded. |
| `GET /v1/models` | Lists served model ID. **Non-waking** (does not spawn the engine). |
| `GET /health` | Server + engine lifecycle status (`loaded`, `idle_seconds`, `active_requests`). **Non-waking**. |
| `POST /v1/engine/load` | Explicitly warms/spawns the engine subprocess (single-flight). |
| `POST /v1/engine/unload` | Gracefully stops the engine (`QUIT -> SIGTERM -> SIGKILL`) to free VRAM/RAM. Returns `409 Conflict` if a request is active. |

## DGX Spark (`gb10-30gb` / `sm_121`) Quickstart

On DGX Spark (`NVIDIA GB10`, `sm_121`, `aarch64` Grace CPU), `--track auto` or `--track gb10` launches `zako-core` with `ZAKO_PROFILE=gb10` (`<= 30 GiB` / `30,720 MiB` combined unified VRAM+RAM cap, `<= 8` CPU threads, `256K` context, `32K` max output, `int8` KV `2.66 GiB`, zero discrete PCIe staging). Serving `Swift-Qwen4-35B-A3B` `Q5_K_M` (`swift_q5km.q4iq` `~24.2 GiB` GPU-resident + `14.31 GiB` `Q5_1` PLE streamed via `O_DIRECT` NVMe) auto-defaults to `reasoning_effort=xhigh` with full `off`/`low`/`high`/`xhigh` per-request override support:

```bash
python3 engines/zako/tools/serve_zako.py \
  --track auto \
  --model Swift-Qwen4-35B-A3B \
  --host 127.0.0.1 --port 8989 \
  --lazy-load --idle-timeout 300
```

> **Verification status:** ARM64 `aarch64` build, `gb10-30gb` contracts, `Q5_1` PLE codec, and serving/registry unit tests are verified on DGX CPU; live physical GB10 GPU benchmark/certification is pending GPU availability.

## Dynamic Scale-to-Zero (`--lazy-load` & `--idle-timeout`)

To keep GPU VRAM and host RAM completely free when idle and only load the engine on demand:

```bash
python3 engines/zako/tools/serve_zako.py \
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
| `--dflash` | Auto-matched | Path to packed DFlash2 `.q4iq` drafter |
| `--reasoning-effort` | Auto (`high` / `xhigh`) | Server fallback reasoning effort |
| `--sampling-preset` | `qwen4` | `qwen4` (mode-aware) or `greedy` (`0-DIFF`) |
| `--vram-target-mib` | `12350.0` | `lamq14` VRAM allocator target (`<= 70%` NVML on 16 GB) |
| `--lazy-load` | `false` | Defer engine spawn until first inference request |
| `--idle-timeout` | `0.0` | Auto-unload engine after N idle seconds (`0` = disabled) |

## Client Setup: `pi` (`~/.pi/agent/models.json`)

By default, `pi` hides `xhigh` and clamps it down to `high` unless `thinkingLevelMap.xhigh` is explicitly configured on the model entry. Use `contextWindow: 262144`, `maxTokens: 32768`, and `thinkingLevelMap` to unlock `low`/`high`/`xhigh` (alongside built-in `off`) per request on both `sm_120a` (`lamq14`) and DGX Spark (`Swift-Qwen4-35B-A3B` `Q5_K_M`):

```json
{
  "providers": {
    "zako": {
      "baseUrl": "http://127.0.0.1:8989/v1",
      "apiKey": "local",
      "api": "openai-completions",
      "models": [
        {
          "id": "swift-qwen4-35b-a3b-q5km",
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
    "stream": true
  }'
```
