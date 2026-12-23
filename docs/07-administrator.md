# Administrator Handbook

Operational procedures for running `zako-fe` and `zako-worker` under `systemd --user` with RBAC, API keys, quotas, and zero-downtime rollouts.

## Systemd Units

Keep `zako-fe.service` (gateway) and `zako-worker.service` (GPU worker) active under `systemctl --user`; any superseded unit files must remain disabled/stopped.

```bash
systemctl --user status zako-fe.service zako-worker.service
systemctl --user restart zako-worker.service
journalctl --user -u zako-worker.service -n 100 --no-pager
```

## Access Control & Keys

- **Roles**: `user` (`/chat`, `/account`, user `/docs`), `admin` (models, keys, users, serving/API `/docs`), `super_admin` (workers, cluster operations, policies, audit log, operations `/docs`).
- **API Keys**: Created and revoked in `/account` (self-service) or `/admin` (cluster-wide). Keys support per-key rate limits and token quotas.
- **Worker Auth**: Workers bind to private/overlay interfaces and require `x-zako-worker-secret` on every gateway request.

## Health, Quotas, and Rollback

1. **Non-waking health check**: `curl -fsS http://127.0.0.1:8990/health` verifies healthy workers, loaded models, and free slots without waking lazy-loaded engines.
2. **Release layout**: Deploy compiled binaries (`zako-fe`, `zako-worker`, `zako-core`, `zako-lamq14`, `zako-gemma4`, `zako-glimmer`) into a dedicated release directory referenced by systemd units. Use the SHA-256 verified atomic deploy/rollback scripts in `deploy/` (`deploy-fe.sh`, `deploy-worker.sh`, `rollback-fe.sh`, `rollback-worker.sh`) with `/ready` probes after restart.
3. **Incident recovery**: If a worker reports `degraded` or OOMs, hold routing in `/admin`, inspect `journalctl --user -u zako-worker.service`, verify `pool.json` `max_slots`/`max_seq` against GPU VRAM/UMA headroom, and restart the worker unit.

## Session Gate & Multimodal Limits

- **Prefix-cache session gate (`zako-fe`)**: Tune `ZAKO_FE_MAX_ACTIVE_SESSIONS` (`--max-active-sessions`, default `0` = auto `max_slots`), `ZAKO_FE_SESSION_TTL_SECS` (`--session-ttl-secs`, default `300`), `ZAKO_FE_SESSION_QUEUE_TIMEOUT_MS` (`--session-queue-timeout-ms`, default `30000`), `ZAKO_FE_PREFIX_HIT_RATE_MIN` (`--prefix-hit-rate-min`, default `0.30`), and `ZAKO_FE_PREFIX_HIT_MIN_SAMPLES` (default `4`). Monitor `zako_fe_active_sessions`, `zako_fe_session_gate_paused`, and `zako_fe_prefix_hit_ratio` on `GET /metrics` to detect KV prefix-cache thrashing or paused admission.
- **Request body & multimodal limits**: Set `ZAKO_FE_MAX_BODY_BYTES` on `zako-fe` and `ZAKO_MAX_BODY_BYTES` on `zako-worker` (CLI `--max-body-bytes`, default `64 MiB`, bounds `1 MiB..=512 MiB`) to the same ceiling when serving large image/video payloads. On GPU workers, `ZAKO_VIT_CACHE_MB` (default `128` MiB) sizes the `zako-core` host-RAM ViT embedding LRU cache, and `ZAKO_FFMPEG_TIMEOUT_SECS` (`45s`), `ZAKO_VIDEO_MAX_PNG_BYTES` (`256 MiB`), and `ZAKO_MM_SCRATCH_DIR` bound `zako-mm` video frame extraction.
- **Dynamic DFlash-2 cutoff (`zako-core`)**: Tune `ZAKO_SPEC_MAX_BATCH` (default `8`, `0..=4096`, `0` = unlimited), `ZAKO_SPEC_MIN_ACCEPT` (default `0.50`, `0.0..=16.0` finite, `0.0` = disable low-accept bypass), `ZAKO_SPEC_ACCEPT_WINDOW` (default `8`, `1..=32`, no disable sentinel), and `ZAKO_SPEC_PROBE_INTERVAL` (default `16`, `0..=4096`, `0` = disable periodic recovery probes). Invalid or out-of-range env values fall back to defaults (`engines/zako/csrc/include/adaptive_spec_controller.hpp`).

## Bounded Gateway Memory (`zako-mem`, Opt-In)

`zako-fe` supports strictly opt-in, bounded per-namespace memory backed by atomic CAS + SHA-256 `.zmem` files (`services/zako-mem`).

- Enable by setting `ZAKO_MEM_DIR` (`--mem-dir /path/to/mem`) and optionally `ZAKO_MEM_BUDGET_BYTES` (`--mem-budget-bytes`, default `131072` = 128 KB; presets `32 KB`–`4 MB`).
- Clients opt in per request with the `X-Zako-Memory-Id: <namespace>` header (validated `[A-Za-z0-9._-]{1,64}`; invalid IDs return `400 Bad Request`). When absent, `zako-fe` performs zero memory work and zero overhead.
- Recalled context is injected immediately before the final `user` turn so `messages[0]` (the static system prompt) stays byte-identical for radix KV prefix caching.
