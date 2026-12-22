# zako-fe

Zero-GIL async Rust HTTP/SSE gateway, RBAC control plane, and worker fan-out router for Zako (`hyper` 1 + `tokio`). Runs in **gateway mode** when `--access-db` (`ZAKO_ACCESS_DB`) is configured (SQLite WAL RBAC, `/admin`, `/account`, `/chat`, `/docs`, worker health probing, and 5-second batched usage flushing), or in **proxy mode** directly in front of `zako-worker` instances with `TCP_NODELAY`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`, least-in-flight worker selection, and prefill/decode (PD) disaggregation routing headers.

## Build

```bash
cargo build --manifest-path services/Cargo.toml --release -p zako-fe
```

Binary output: `services/target/release/zako-fe`.

## CLI Flags & Environment Variables

CLI flags override environment variables.

| CLI Flag | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--listen HOST:PORT` | `ZAKO_FE_LISTEN` | `127.0.0.1:8080` | Bind address (`deploy/zako-fe.service` sets `0.0.0.0:8990`). |
| `--workers URL1,URL2` | `ZAKO_FE_WORKERS` | `http://127.0.0.1:8001` | Comma-separated upstream worker URLs (`deploy/zako-fe.service` sets `http://127.0.0.1:8989`). |
| `--prefill-workers URL1,...` | `ZAKO_FE_PREFILL_WORKERS` | *(empty)* | Optional comma-separated prefill worker URLs for PD disaggregation. |
| `--pd-threshold-tokens N` | `ZAKO_FE_PD_THRESHOLD_TOKENS` | `8192` | Estimated prompt token threshold to tag `x-zako-pd-route: prefill-disagg` (`deploy/zako-fe.service` defaults to `ZAKO_FE_PD_THRESHOLD_TOKENS=16384`). |
| `--max-body-bytes N` | `ZAKO_FE_MAX_BODY_BYTES` | `67108864` (`64 MiB`) | Maximum HTTP request body size in bytes (bounds `1 MiB..=512 MiB`, `1048576..=536870912`). |
| `--api-key KEY` | `ZAKO_FE_API_KEY` | *(none)* | Optional edge Bearer token check in proxy mode. Leave unset when using `--access-db` RBAC. |
| `--access-db PATH` | `ZAKO_ACCESS_DB` | *(none)* | SQLite WAL path for centralized RBAC, API keys, and usage accounting (enables gateway mode). |
| `--session-secret SEC` | `ZAKO_SESSION_SECRET` | *(none)* | HMAC secret for signed browser session cookies in gateway mode. |
| `--worker-secret SEC` | `ZAKO_WORKER_SECRET` | *(none)* | Shared secret for `X-Zako-Worker-Secret` gateway-to-worker auth. |
| `--web-dir DIR` | `ZAKO_WEB_DIR` | *(none)* | Directory containing static web UI assets (`/chat`, `/admin`, `/account`, `/docs`). |
| `--probe-interval-secs N` | `ZAKO_PROBE_INTERVAL_SECS` | `15` | Cluster worker health probe cadence in seconds (`0` disables). |
| `--usage-flush-interval-secs N` | `ZAKO_FE_USAGE_FLUSH_INTERVAL_SECS` | `5` | Batched usage flush interval in seconds in gateway mode (must be `> 0`). |
| `--trust-proxy` | `ZAKO_FE_TRUST_PROXY` | `false` | Trust reverse-proxy forwarding headers (also accepts `ZAKO_TRUST_PROXY`). Enable when running behind Tailscale Serve/Funnel or another trusted proxy. |
| `--drain-timeout-secs N` | `ZAKO_FE_DRAIN_TIMEOUT_SECS` | `120` | Graceful shutdown drain timeout in seconds (alias `--drain-timeout`, also accepts `ZAKO_DRAIN_TIMEOUT_SECS`). |
| `--upstream-timeout-secs N` | `ZAKO_FE_UPSTREAM_TIMEOUT_SECS` | `120` | Per-request upstream worker timeout in seconds (must be `> 0`). |
| `--session-ttl-secs N` | `ZAKO_FE_SESSION_TTL_SECS` | `300` | Multi-turn prefix-session idle TTL in seconds (must be `> 0`). |
| `--max-active-sessions N` | `ZAKO_FE_MAX_ACTIVE_SESSIONS` | `0` (auto) | Max concurrent keyed sessions per node and model (`0` auto-derives `max_slots` for that model). |
| `--session-queue-timeout-ms N` | `ZAKO_FE_SESSION_QUEUE_TIMEOUT_MS` | `2000` | Max milliseconds a new session waits for a session slot before admission backpressure rejects it. |
| `--prefix-hit-rate-min RATIO` | `ZAKO_FE_PREFIX_HIT_RATE_MIN` | `0.30` | Rolling follow-up prefix-cache hit-ratio floor (`0.0..=1.0`); falling below pauses new session admission (collapse guard). |
| *(env only)* | `ZAKO_FE_PREFIX_HIT_MIN_SAMPLES` | `4` | Minimum rolling follow-up samples before the prefix hit-rate collapse guard can pause new session admission (must be `> 0`). |
| *(env only)* | `ZAKO_FE_SSE_KEEPALIVE_SECS` | `15` | Periodic SSE `: keep-alive` comment interval in seconds (`0` disables); emitted only at SSE event boundaries. |

## Routes

- `GET /live` — Liveness probe (`200 {"status":"alive"}`).
- `GET /ready` — Readiness probe (`200` when not draining and `>= 1` healthy worker, else `503`).
- `GET /health`, `GET /v1/health` — Gateway cluster health snapshot (unauthenticated callers receive a redacted summary when auth is configured).
- `GET /healthz` — JSON status, `pd_threshold_tokens`, and per-worker pool snapshots (when auth is configured, unauthenticated callers receive only `{status, draining, healthy_nodes, total_nodes}`; pass `X-Zako-Worker-Secret` or valid credentials for full details).
- `GET /metrics` — Prometheus text metrics (`zako_fe_cluster_*`, `zako_fe_node_*`, `zako_fe_active_sessions`, `zako_fe_session_gate_paused`, `zako_fe_prefix_hit_ratio`, `zako_fe_worker_in_flight`, `zako_fe_worker_requests_total`, `zako_fe_sse_chunks_total`, `zako_fe_bytes_streamed_total`, plus upstream latency histograms `zako_fe_upstream_request_duration_seconds` and `zako_fe_upstream_ttft_seconds`). Returns `401` when auth is configured unless authorized with `X-Zako-Worker-Secret` or valid credentials.
- `GET /v1/models` — Lists available models (account-filtered in gateway mode, proxied in proxy mode).
- `POST /v1/models/load`, `POST /v1/models/unload` — Admin/authenticated model warm-load and unload control endpoints.
- `GET /v1/invite/{token}`, `POST /v1/invite/{token}` — Invite token inspection and account redemption.
- `POST /v1/chat/completions`, `POST /v1/completions` — Proxied with zero-copy SSE pass-through and `x-zako-worker` / `x-zako-pd-route` response headers.
- `POST /v1/messages`, `POST /v1/responses`, `POST /v1beta/models/*` — Anthropic Messages, OpenAI Responses, and Gemini compatibility endpoints (SSE streaming supported).
- `POST /v1/audio/transcriptions` — Audio transcription endpoint (Whisper).
- `GET /chat`, `GET /admin`, `GET /account`, `GET /docs` — Browser chat UI, admin console, self-service account portal, and built-in documentation (gateway mode).

## systemd User Service Setup

```bash
mkdir -p ~/.config/systemd/user ~/.config/zako
chmod 0700 ~/.config/zako
cp deploy/zako-fe.service ~/.config/systemd/user/zako-fe.service
# If your checkout is not at ~/zako, update WorkingDirectory in ~/.config/systemd/user/zako-fe.service
# (e.g., WorkingDirectory=%h/src/zako).

cat <<'EOF' > ~/.config/zako/fe.env
ZAKO_FE_LISTEN=127.0.0.1:8990
ZAKO_FE_WORKERS=http://127.0.0.1:8989
ZAKO_FE_PD_THRESHOLD_TOKENS=16384
ZAKO_FE_TRUST_PROXY=1
ZAKO_ACCESS_DB=/path/to/access.db
EOF
chmod 0600 ~/.config/zako/fe.env

systemctl --user daemon-reload
systemctl --user enable --now zako-fe.service
journalctl --user -u zako-fe.service -f
```

Verify locally:

```bash
curl -s http://127.0.0.1:8990/healthz
curl -s http://127.0.0.1:8990/metrics
```

## Tailscale Funnel Exposure

Expose only the OpenAI-compatible `/v1` API publicly via Tailscale Funnel while keeping `/admin` and `/account` restricted to your private tailnet:

```bash
tailscale funnel --bg --set-path=/v1 http://127.0.0.1:8990/v1
tailscale funnel status
```
