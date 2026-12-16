# zako-fe

Zero-GIL async Rust HTTP/SSE frontend proxy and worker fan-out router for Zako (`hyper` 1 + `tokio`). Sits in front of `zako-gateway` (or directly in front of workers) to stream SSE chunks with `TCP_NODELAY`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`, least-in-flight worker selection, and prefill/decode (PD) disaggregation routing headers.

## Build

```bash
cd services/zako-fe
cargo build --release
```

Binary output: `services/zako-fe/target/release/zako-fe`.

## CLI Flags & Environment Variables

CLI flags override environment variables.

| CLI Flag | Env Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--listen HOST:PORT` | `ZAKO_FE_LISTEN` | `127.0.0.1:8080` | Bind address (`deploy/zako-fe.service` sets `127.0.0.1:8991`). |
| `--workers URL1,URL2` | `ZAKO_FE_WORKERS` | `http://127.0.0.1:8001` | Comma-separated upstream decode/gateway URLs (`deploy/zako-fe.service` sets `http://127.0.0.1:8990`). |
| `--prefill-workers URL1,...` | `ZAKO_FE_PREFILL_WORKERS` | *(empty)* | Optional comma-separated prefill worker URLs for PD disaggregation. |
| `--pd-threshold-tokens N` | `ZAKO_FE_PD_THRESHOLD_TOKENS` | `8192` | Estimated prompt token threshold to tag `x-zako-pd-route: prefill-disagg` (`deploy/zako-fe.service` sets `ZAKO_FE_PD_THRESHOLD=16384`). |
| `--api-key KEY` | `ZAKO_FE_API_KEY` | *(none)* | Optional edge Bearer token check. Leave unset when delegating RBAC to `zako-gateway`. |

## Routes

- `GET /healthz` — JSON status, `pd_threshold_tokens`, and per-worker pool snapshots (unauthenticated).
- `GET /metrics` — Prometheus text metrics (`zako_fe_worker_in_flight`, `zako_fe_worker_requests_total`, `zako_fe_sse_chunks_total`, `zako_fe_bytes_streamed_total`).
- `GET /v1/models` — Proxied to upstream.
- `POST /v1/chat/completions`, `POST /v1/completions` — Proxied with zero-copy SSE pass-through and `x-zako-worker` / `x-zako-pd-route` response headers.

## systemd User Service Setup

```bash
mkdir -p ~/.config/systemd/user ~/.config/zako
cp deploy/zako-fe.service ~/.config/systemd/user/zako-fe.service
# If your checkout is not at ~/zako, update WorkingDirectory in ~/.config/systemd/user/zako-fe.service
# (e.g., WorkingDirectory=%h/gemini-workspace/zako).

cat <<'EOF' > ~/.config/zako/fe.env
ZAKO_FE_LISTEN=127.0.0.1:8991
ZAKO_FE_WORKERS=http://127.0.0.1:8990
ZAKO_FE_PD_THRESHOLD=16384
EOF

systemctl --user daemon-reload
systemctl --user enable --now zako-fe.service
journalctl --user -u zako-fe.service -f
```

Verify locally before cutover:

```bash
curl -s http://127.0.0.1:8991/healthz
curl -s http://127.0.0.1:8991/metrics
```

## Tailscale Funnel Cutover

Switch `/v1` on Tailscale Funnel from `zako-gateway` (`:8990`) to `zako-fe` (`:8991`):

```bash
tailscale funnel --bg --set-path=/v1 http://127.0.0.1:8991/v1
tailscale funnel status
```

Rollback to `zako-gateway` directly:

```bash
tailscale funnel --bg --set-path=/v1 http://127.0.0.1:8990/v1
```
