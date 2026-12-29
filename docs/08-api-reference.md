# HTTP API Reference

`zako-fe` (default `:8990`) exposes an OpenAI-compatible HTTP surface plus cluster health and web console routes.

## Authentication

- Inference endpoints (`/v1/*`): `Authorization: Bearer <zako-api-key>` (or session cookie from `/chat`).
- Worker-to-gateway internal endpoints: `x-zako-worker-secret: <secret>`.
- Web UI routes: `/chat`, `/account`, `/admin`, `/docs` (role-gated via session cookie).

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | Chat inference (non-streaming & SSE `stream: true`), tool calls, reasoning effort, JSON/grammar constraints |
| `POST` | `/v1/completions` | Legacy text completions (non-streaming & SSE `stream: true`; raw Gemma 4 IT prompts without `<|turn>`/`<bos>` auto-wrap in `<bos><|turn>model\n<|thought|>\n<thought|>{prompt}`) |
| `POST` | `/v1/messages` | Anthropic Messages-compatible chat inference & SSE streaming (strips Claude Code `x-anthropic-billing-header` for prefix-cache hits; normalizes `max_tokens: 0` → `1`) |
| `POST` | `/v1/messages/count_tokens` | Anthropic token-count preflight (`{"input_tokens": N}`) |
| `POST` | `/v1/responses` | OpenAI Responses-compatible inference & SSE streaming (`prompt_cache_key`, `reasoning.effort`, `text.format` JSON/schema, `reasoning` summary items, and `cached_tokens`/`reasoning_tokens` usage details) |
| `POST` | `/v1beta/models/*` | Gemini `generateContent` / `streamGenerateContent` compatibility endpoint |
| `POST` | `/v1/audio/transcriptions` | Speech-to-text transcription (Whisper) |
| `GET` | `/v1/models` | List active & lazy-loadable models across healthy workers |
| `POST` | `/v1/models/load` | Admin/authenticated explicit model warm/load on target worker(s) |
| `POST` | `/v1/models/unload` | Admin/authenticated explicit model unload on target worker(s) |
| `GET`, `POST` | `/v1/invite/{token}` | Validate (`GET`) or redeem (`POST`) a single-use account invite token |
| `GET` | `/live` | Liveness probe (`200 {"status":"alive"}`) |
| `GET` | `/ready` | Readiness probe (`200` when not draining and `>= 1` healthy worker, else `503`) |
| `GET` | `/health`, `/v1/health`, `/healthz` | Cluster health & worker residency (redacted summary when unauthenticated and auth is configured) |
| `GET` | `/metrics` | Prometheus metrics: gateway exports cluster/node gauges, session/prefix-cache gauges (`zako_fe_active_sessions`, `zako_fe_session_gate_paused`, `zako_fe_prefix_hit_ratio`), proxy counters, and upstream latency histograms (`zako_fe_*`, including `zako_fe_upstream_request_duration_seconds` and `zako_fe_upstream_ttft_seconds`); worker exports `zako_worker_*` plus OTel GenAI latency histograms (`gen_ai_server_time_to_first_token_seconds`, `gen_ai_server_time_per_output_token_seconds`, `gen_ai_server_request_duration_seconds`) |

## `POST /v1/chat/completions`

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [
    {"role": "system", "content": "Answer concisely."},
    {"role": "user", "content": "Explain paged KV caching in two sentences."}
  ],
  "max_tokens": 256,
  "temperature": 0.0,
  "stream": true,
  "reasoning_effort": "off",
  "response_format": {"type": "json_object"}
}
```

### Key Extensions

- **`reasoning_effort`**: `"off"` (direct answer) or `"low" | "medium" | "high" | "xhigh"` (enables thinking/reasoning trace returned in `reasoning_content`).
  - Default `think_budget` caps per tier: Qwen 4 (`low=1024`, `medium=2048`, `high=4096`, `xhigh=8192`) and Gemma 4 (`low=512`, `medium=1024`, `high=2048`, `xhigh` headroom-clamped), enforced across `zako-core`, `zako-lamq14`, and `zako-gemma4`. Caps leave at least 20% (min 256 tokens) answer headroom when `max_tokens > 256`, and can be overridden per request via `think_budget` or `thinking_token_budget`.
- **`response_format`**:
  - `{"type": "json_object"}` — activates native JSON grammar constraint in `zako-worker`.
  - `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}` — passes schema keys to constrained decoding.
- **`tools` / `tool_choice`**: OpenAI function-calling schema supported across Qwen 4, Gemma 4, and Glimmer templates. `tool_choice: "required"` and named-function objects (`{"type":"function","function":{"name":"..."}}`) enforce GPU logit-mask grammar decoding (`gpu_grammar_mask.cuh` modes `TOOL_CALL_GEMMA4 = 3` and `TOOL_CALL_QWEN = 4` with schema parameter-type enforcement `ANY`/`STRING`/`NUMBER`/`BOOL`/`ARRAY`/`OBJECT` via `tool|param=t`) on grammar-enabled engines (`zako-gemma4`, `zako-lamq14`); `tool_choice: "none"` clears effective tools and injects an explicit tool-disabled system hint. Malformed object `tool_choice` values return `400 Bad Request`.
- **`logprobs` / `top_logprobs`**: Supported end-to-end (`0..=20`) in both non-streaming JSON and streaming SSE responses with stateful FIFO `VisibleLogprobsTracker` filtering so reasoning/control tags never leak into `choices[0].logprobs`.
- **`prompt_cache_key` & SSE Keep-Alives**: Top-level `prompt_cache_key` deterministically steers multi-turn requests to the warm prefix-cache node. Streaming SSE responses emit `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`, and periodic `: keep-alive` frames (`ZAKO_FE_SSE_KEEPALIVE_SECS`, default `15`, `0` to disable) to survive intermediate proxy idle timeouts.
- **Multimodal (`qwen4-*`, `gemma-4-*`)**: Accepts OpenAI `image_url` (`data:image/...;base64,...`) content parts routed to the native vision tower. Request body ceiling defaults to `64 MiB` (`ZAKO_FE_MAX_BODY_BYTES` on `zako-fe` and `ZAKO_MAX_BODY_BYTES` on `zako-worker`, CLI `--max-body-bytes`, bounds `1 MiB..=512 MiB`).

## `GET /health`

Non-waking probe (never triggers lazy model loads). When auth is configured on `zako-fe`, unauthenticated requests receive only a redacted summary (`status`, `draining`, `healthy_nodes`, `total_nodes`). Authorized callers receive full cluster status (`ok` / `degraded`), healthy worker count, total free slots, and per-worker model states (`loaded`, `unloaded`, `active_requests`, `max_slots`, `available_slots`, `mem_gib`).

## Status Codes

| Code | Meaning |
| --- | --- |
| `200` | Request completed (or SSE stream established) |
| `400` | Malformed request body, invalid parameter, or bad `tool_choice` schema |
| `401` / `403` | Missing/invalid API key, session cookie, or worker secret; insufficient role |
| `404` | Unknown model or route |
| `409` | Model busy / conflict during unload or concurrent state transition |
| `413` | Request body exceeds `ZAKO_FE_MAX_BODY_BYTES` / `ZAKO_MAX_BODY_BYTES` |
| `429` | Rate limit or session admission backpressure exceeded |
| `502` / `503` / `504` | Upstream worker unreachable, unhealthy/draining, or timed out |
| `507` | Insufficient GPU/host memory (`507 Insufficient Storage`): `zako-fe` automatically fails over to another eligible worker when available, and preserves `507` to the caller if all workers are memory-exhausted |

## Embeddings & Reranking (`v0.2.4`–`v0.2.5`)

- `POST /v1/embeddings` — OpenAI-compatible embeddings endpoint (`input`: string or array of strings, optional `dimensions` in `1..=4096` defaulting to `384`, `encoding_format`: `"float"` or `"base64"`). Served natively in Rust on every `zako-worker` via deterministic feature-hashed subword L2-normalized vectors with Khmer/Thai/CJK overlapping character n-grams and zero vectors for empty inputs, plus ZKIP v1 `Opcode::Embed` (`0x07`) / `EmbedResp` (`0x89`) hooks for dedicated `zako-embed` weight backends.
- `POST /v1/rerank` — Cohere/vLLM-compatible reranker (`query`, `documents` as strings or `{"text": "..."}` objects, optional `top_n`, `return_documents`). Scores via saturating Okapi BM25 (`r / (r + 1)`) blended with subword cosine and character-trigram overlap.

## Session Affinity & Opt-In Gateway Memory (`v0.2.4`–`v0.2.5`)

- `X-Zako-Session-Id` — Optional session routing header (scoped by `model_key`). Takes precedence over `prompt_cache_key` and leading-512B prefix hashing to keep multi-turn chats pinned to a warm worker for higher KV prefix-cache hit rates.
- `X-Zako-Memory-Id` — Optional bounded memory namespace (`[A-Za-z0-9._-]{1,64}`). When `ZAKO_MEM_DIR` is enabled on `zako-fe`, recalls bounded trust-ranked (`U > T > A`) context via `spawn_blocking` and injects it KV-prefix-safely before the final `user` turn. Emits `x-zako-memory-status: active` or `disabled` on responses; stripped before forwarding to workers with zero overhead when omitted.
- `GET / POST / DELETE /v1/memory/{id}` — Inspect snapshot records (`GET`), commit a record (`POST` `{key, text, trust?, zone?, pinned?, entities?}`), or delete a record (`DELETE` `{record_id}`) in a bounded `.zmem` namespace.
