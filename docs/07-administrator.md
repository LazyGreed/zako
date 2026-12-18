# Administrator handbook

## Control plane and deployment modes

The gateway owns accounts, API keys, browser sessions, model policy, aggregated usage and routing. Workers own actual model files, model process lifecycle, physical GPU and RAM allocation, quantization, context length, native slots, KV precision and runtime flags (`worker-pool.json` / `worker.env`). Saving `keep_hot` or `idle_timeout_sec` in `/admin` -> **Models** syncs residency settings live to registered workers on save and probe, while updating a catalog entry does not download weights or modify worker quantization, KV cache mode, or slot flags.

| Surface | Purpose |
| --- | --- |
| /admin | Overview, infrastructure, models, accounts, API keys, policy, security, operations |
| /account | Self-service credentials, usage, TOTP, password and client setup |
| /chat | OpenAI-compatible inference playground |
| /docs | Local reference and operating procedures |
| Gateway | Default port 8990 |
| Standalone / worker | Default port 8989 |

Only expose the gateway (`zako-fe`) to inference clients in a cluster. For public inference via Tailscale Funnel, bind `zako-fe` on port `8990` with `ZAKO_FE_LISTEN=0.0.0.0:8990` in `~/.config/zako/fe.env` and publish only `/v1` (`tailscale funnel --bg --set-path=/v1 http://127.0.0.1:8990/v1`) so `/admin` and `/account` remain private to the tailnet. Direct workers belong on a private network. Administrative routes on cluster workers return 404 by design. The shared machine credential is not a user API key. Use TLS for browser credentials; do not trust arbitrary client-provided proxy headers.

## Identity and credentials

### Roles and onboarding

| Role | Access |
| --- | --- |
| User | Own account, usage, keys, password, TOTP and allowed inference |
| Admin | Authorized user, key, catalog, policy and operational administration |
| Super-admin | Additional privileged operations including persistent routing controls, session revocation, audit and snapshot export |

Public self-registration is disabled. Provision accounts with unique usernames, optional email, strong temporary passwords and forced first-login change. Do not expose an installation with default credentials. A forced-password session can access its own account and password change but not normal protected inference or management. Refresh during onboarding resumes the required-password state.

Server role checks are authoritative. Disabling an account blocks subsequent authenticated requests; already-admitted work may finish. Do not delete/demote the last enabled super-admin. Deletion is destructive; export necessary records first. Review the exact user management endpoints in API Reference.

### Sessions, password and two-factor authentication

Sessions use signed HttpOnly cookies backed by a persistent registry. Logout revokes the current session; password changes and admin resets revoke old sessions. Interactive changes rotate the current cookie. Existing legacy stateless cookies are invalid. Session lifetime is separate from key expiry.

Initial navigation shows a session-check state, not login, until the account lookup resolves. A 401 means sign in again. A 403 can mean wrong role or forced password change. On errors check cookie origin, expiration, browser console and running service version.

To enable TOTP, generate the secret, scan its QR code and submit the current six-digit code. The accepted time step is consumed; wait for a new code before login or disable. One 30-second step on either side is accepted if not consumed. Replay protection persists across restarts. Synchronize server/authenticator clocks. Login, password and TOTP verification are rate-limited; respect Retry-After. Limits are process-local. Source-IP tracking uses a bounded LRU; unknown usernames do not allocate account buckets. Existing accounts have separate rate windows. High source churn can evict IP history, so use a trusted perimeter limiter for internet exposure. Socket-peer IP may represent multiple clients behind a proxy. No recovery-code generator is implemented; follow authorized account recovery procedures.

### API keys and client setup

Create one key per client/service; choose descriptive names and appropriate expiry. Plaintext is revealed once. Persist only in a secret store; the server stores hashes. Rotate by creating a replacement, switching clients, testing, then revoking the old key. API keys and browser sessions are revoked independently. The playground stores its entered API key for the tab session, not permanent localStorage. The browser clipboard may be restricted on HTTP; use fallback or select/copy manually.

Use your reachable gateway origin plus /v1 as the OpenAI SDK base URL, the key as an Authorization bearer header and an exact model ID from the authorized model list. In `/account`, users can view their **Available models** table (`Model ID`, `Context`, `Max output`, `Residency`) with one-click copyable IDs, and copy an auto-filled **Pi setup** quickstart JSON under **API keys** populated directly from their allowed models (no manual `REPLACE_WITH_MODEL_ID` placeholder). Never share machine secrets with user clients. API key metadata does not expose the raw key.

### Admin-controlled TOTP, key rotation and auth recovery

- **TOTP enrollment and lost-device recovery:** Users enroll TOTP in `/account` (`POST /api/me/2fa/setup` -> scan QR SVG -> `POST /api/me/2fa/enable` with a live 6-digit code). Because the consumed 30-second step is recorded in SQLite (`totp_last_step`), wait for the next 30-second code before testing login or disabling 2FA. No self-service recovery codes are implemented: if a user loses their authenticator, verify identity out-of-band, revoke active sessions (`POST /admin/api/operations/sessions/revoke-user`), reset the password with `must_change_password: true` (`POST /admin/api/users/{id}/reset-password`), and clear TOTP via authorized host recovery before having the user re-enroll.
- **Zero-downtime API key rotation:** Issue a replacement key (`POST /admin/api/keys` or user self-service `POST /api/me/keys`), deploy it to the client secret store, confirm `GET /v1/models` and a test completion succeed, then revoke the superseded key (`DELETE /admin/api/keys/{id}`). Revoking a key does not log out browser sessions; revoke browser sessions separately in Operations.
- **Rate-limit and auth diagnostics:**
  - `401 totp_required` / `401 invalid_totp`: password succeeded, but TOTP is missing, already consumed in the current 30s window, or skewed beyond `±1` step (check NTP clock sync).
  - `403 password_change_required`: account is still in forced first-login onboarding; complete `POST /auth/password` and use the rotated session cookie.
  - `429` on `/auth/login`, `/auth/password`, or `/api/me/2fa/*`: process-local brute-force window triggered for source IP or existing user bucket. Wait for `Retry-After` rather than restarting the gateway to clear limits.

## Limits and usage

Global defaults plus user-specific overrides determine effective context, generated-token, request-rate and concurrency limits. Allowed models restrict access. Global concurrency, selected worker capacity and physical hardware further constrain requests. The gateway estimates input tokens for routing; actual native tokenization is authoritative. Context includes input plus generated tokens. Gateway model policy (`Max Context`, `Max Output Tokens`, `RPM Limit`, `TPM Limit`, `Enabled`) is enforced at the gateway and `keep_hot` / `idle_timeout_sec` sync live to workers on save and probe; per-worker quantization, KV cache mode and slot counts remain worker-configured (`worker-pool.json` / `worker.env`).

- Use exact served model IDs; aliases depend on the registered model metadata.
- A configured context limit is not a promise that every worker supports it.
- HTTP 429 can reflect rate/quota or saturated concurrency. Back off and reduce concurrency.
- Already admitted work can continue after limits are lowered or credentials revoked.
- Streaming holds a slot until completion/release. Avoid retry storms after disconnect.
- Usage is aggregate counters, not stored chat history. Default flush interval is 5 s; abrupt failure can lose the unflushed tail. Manual flush is available.
- Changes to credentials, sessions and routing policies are immediate DB writes, independent of batched inference usage.

## Live worker state

The overview and Workers page distinguish logical inference workers from reported physical hosts. A gateway and workers on the same host share one resource card; individual worker health, routing, capacity and controls remain separate in the worker registry. Reports are correlated by matching hostname, boot time (within two seconds), CPU cores, total memory and GPU inventory; a common hostname alone is insufficient. The newest matching sample is displayed, with each service's status and sample age. Missing or conflicting reports remain separate; this is conservative telemetry correlation, not a hardware identity guarantee. Never sum per-service resource readings as if they were independent machines.


Infrastructure displays registered URL, tier, model discovery, per-worker model status (`Loaded` / `Unloaded`) with one-click **Warm** and **Unload** controls, context, capacity, health, active/queued work, sampled system resources, throughput, TTFT and prefix-cache metrics where available. Telemetry is sampled and may be missing or stale; unified-memory systems can report N/A instead of dedicated VRAM. Runtime counters are not historical time series.

A model can be installed on disk, catalogued, discovered, unloaded, loaded, pinned, held, saturated or eligible. These are different states. Health HTTP 200 alone does not guarantee that any specific model can be routed. An unloaded lazy model may be healthy and cold-start on first request.

## Persistent routing controls

Open Operations as a super-admin. Regular admins may read effective policy but cannot change it.

| Control | Behavior |
| --- | --- |
| Hold routing | Exclude node from new gateway dispatch; existing requests continue |
| Resume routing | Remove the operator hold, without overriding worker health/drain/disabled state |
| Weight | 1–100; blank/null inherits advertised worker weight |
| Slot cap | 1–4096; blank/null inherits worker capacity |
| Effective slots | Minimum of configured cap and physical reported capacity |

Policies are persisted by node name and applied on startup, registration and heartbeat. Offline saved policies remain visible. Reusing a node name inherits its policy. Weight is a relative preference inside the selected eligible tier, not a fixed traffic percentage. Context, model compatibility, affinity and load still determine routing. Explicit cap remains hard even in relaxed routing. Changing the cap cannot resize GPU allocations or create new physical capacity.

Manual node registration is runtime state unless defined in durable gateway configuration or re-registered by its worker. Removing a dynamic worker may only be temporary. An operator hold is the durable routing maintenance lock.

### Rolling maintenance procedure

1. Hold the node. Confirm alternative eligible capacity for the affected model/context/tenant.
2. Wait for active and queued work to reach zero; verify worker logs and native status. Direct worker clients are outside gateway admission.
3. Update the approved host config, native binary or model artifact using existing deployment tooling.
4. Restart the service on the host. Watch startup, registration and model discovery. Cold start may take tens of seconds or more.
5. Verify actual runtime model format, context, KV mode, slots, health and representative authorized inference.
6. Resume routing only after validation. Compare latency, throughput, memory and error rate to baseline.
7. On failure keep hold, roll back host config/binaries, retest. Holding the last eligible node intentionally stops new inference.

### Worker pool rollback (`worker.env.pre-pool-*`)

Before migrating a worker from single-model flags to `--pool-config ~/.config/zako/worker-pool.json`, snapshot `~/.config/zako/worker.env` with `cp -p ~/.config/zako/worker.env ~/.config/zako/worker.env.pre-pool-$(date +%Y%m%d-%H%M%S)`. If a multi-model pool fails cold start, OOMs, or misroutes:

1. Place a persistent routing hold on the worker: `POST /admin/api/operations/node-policy` with `{"node":"<worker-name>","hold":true}`.
2. Wait until `active_requests == 0` and `queued_requests == 0` on the worker's `GET /health`.
3. On the worker host, restore the pre-pool environment file while preserving `0600` permissions and restart:

```bash
cp -p ~/.config/zako/worker.env.pre-pool-<timestamp> ~/.config/zako/worker.env
systemctl --user restart zako-worker.service
journalctl --user -u zako-worker.service -n 80 --no-pager
```

4. Confirm `GET /health` reports `ready: true`, the expected `model`, `max_concurrent`, and `max_queue`, and that the worker re-registered in `GET /admin/api/cluster`.
5. Release the hold (`{"node":"<worker-name>","hold":false}`) only after a representative authorized inference check passes.

### Concurrency slots, queue capacity and configuration drift

Zako enforces capacity across three distinct layers; diagnose `429` and `503` errors by inspecting all three:

| Layer | Config source | Live telemetry field | Behavior when exceeded |
| --- | --- | --- | --- |
| Physical worker slots | `--max-slots` or `max_slots` in `worker-pool.json` (RTX 5070 Ti defaults to `1` slot; DGX GB10 scales concurrency within its `max_memory_gib` budget via `--serve-batch`) | Worker `GET /health` -> `active_requests` / `max_concurrent` | Additional arrivals wait in the worker queue |
| Worker pending queue | `max_queue` in `worker-pool.json` (default `16`) | Worker `GET /health` -> `queued_requests` / `max_queue` | Worker returns `429` (`Server overloaded: X active, Y/Z queued requests`) |
| Gateway policy ceilings | `global_max_concurrent`, per-user `max_concurrent`, per-node `concurrency_cap` | `/admin/api/operations/overview`, `GET /v1/models` (`available_slots`) | Gateway spills to another eligible node or returns `429` / `503` |

Standard model defaults are `131072` context / `32768` `max_tokens` for Qwen 4 (`32768` context on a 16 GB RTX 5070 Ti running `lamq14` with `1` slot by default) and `65536` context / `8192` `max_tokens` for Gemma 4. On DGX unified-memory hosts, size concurrent slots against `max_memory_gib` so active KV allocations stay inside the host memory budget.

Configuration drift occurs when `/admin/api/models` gateway policy diverges from live worker runtime flags, when `worker.env` / `worker-pool.json` is edited without restarting `zako-worker.service`, or when a reused node name inherits an old persistent `concurrency_cap` or `hold` from SQLite. Always compare live worker `GET /health` and gateway `GET /v1/models` against `/admin/api/operations/overview` and `worker-pool.json` to locate the mismatch.

### Model catalog and lifecycle

`/admin` -> **Models** is the streamlined gateway policy panel with fields for `Model ID`, `Display name`, `Max Context`, `Max Output Tokens`, `RPM Limit`, `TPM Limit`, `Idle Timeout (s)`, `Keep hot`, and `Enabled`. Per-worker quantization, KV cache mode, and slot counts are configured on each worker (`worker-pool.json` / `worker.env`) rather than in the gateway Models UI. Saving `Keep hot` (`keep_hot`) or `Idle Timeout (s)` (`idle_timeout_sec`) in `/admin` -> **Models** syncs live to registered workers on save and on cluster probe.

`/admin` -> **Workers** shows per-worker model residency (`Loaded` / `Unloaded`) and provides one-click **Warm** and **Unload** controls backed by `POST /admin/api/cluster/nodes/<name>/models/<model>/warm` and `POST /admin/api/cluster/nodes/<name>/models/<model>/unload` (authenticated to workers via `X-Zako-Worker-Secret`). Busy or pinned engines may reject unload with `409`; cold-start failures return `503`. For host-level config or binary changes, still hold the node first and use its approved host service procedure. Inspect mapped weights, page cache and process state separately if memory stays resident.

For lazy-loaded pool models (such as Gemma 4 configured with `pin: false`, `lazy_load: true`, `idle_timeout_sec: 300`), verify transitions with non-waking `GET /health`: expect `engine_state: "unloaded"` at idle (still HTTP `200`), `"loading"` during single-flight cold start, `"loaded"` while serving, and automatic return to `"unloaded"` with incremented `unload_count` and `page_cache_evictions` once `idle_seconds >= idle_timeout_sec`.

## Operations audit, sessions and export

A super-admin can revoke individual sessions or every session for an account. Revoking your own session takes effect on subsequent authenticated calls. Revoke API keys separately where needed.

The operator audit log records authenticated admin mutations with actor, time, method, route and HTTP status. Request bodies, query strings, raw credentials and cookies are excluded. Local retention is bounded to the latest 10,000 IDs. Page backward with an exclusive before-ID cursor. It is best-effort, not tamper-evident or compliance-grade, and does not record all inference, failed logins or external host changes. Preserve service journals or integrate external log collection where required.

Export snapshot returns sanitized JSON metadata: accounts, keys, settings, catalog, usage, cluster and node policy. It omits raw keys, password hashes, signing secrets, TOTP secrets and cookies. It still contains sensitive user and infrastructure data. Restrict access and storage. This export is NOT a restorable database backup.

## Operator API examples

Admin requests use an authenticated session or admin bearer. Super-admin is required for persistent routing mutation, session inspection/revocation, audit and export.

| Method | Endpoint | Body / result |
| --- | --- | --- |
| GET | /admin/api/operations/overview | Role, nodes, saved policies; cluster_supported |
| POST | /admin/api/operations/node-policy | {"node":"worker-name","hold":true} |
| POST | /admin/api/operations/node-policy | {"node":"worker-name","weight":2,"concurrency_cap":1} |
| POST | /admin/api/operations/node-policy | {"node":"worker-name","weight":null,"concurrency_cap":null} |
| POST | /admin/api/operations/node-policy | {"node":"worker-name","hold":false} |
| POST | /admin/api/cluster/nodes/<name>/models/<model>/warm | Warm/load a model on a specific worker |
| POST | /admin/api/cluster/nodes/<name>/models/<model>/unload | Unload an idle model on a specific worker (`409` if busy/pinned) |
| GET | /admin/api/operations/sessions | Active session metadata |
| POST | /admin/api/operations/sessions/revoke | {"id":"session-id-from-list"} |
| POST | /admin/api/operations/sessions/revoke-user | {"user_id":"account-id-from-users"} |
| GET | /admin/api/operations/audit?limit=100 | Latest events; max 500 per page |
| GET | /admin/api/operations/audit?before=123&limit=100 | Older events |
| GET | /admin/api/operations/export | JSON reporting snapshot |

Reject unknown node policy fields, malformed types or out-of-range limits. An unknown name returns 404 unless there is an existing saved policy. Revoking an expired or missing session can return a false/zero no-op result. Session IDs are revocation handles, not bearer credentials. Do not publish them.

## Backup, upgrades and recovery

Keep the config directory private (0700), database, WAL/SHM and environment files at 0600, service UMask 0077. Preserve ownership. A consistent backup of live SQLite must include committed WAL changes: use SQLite's online backup mechanism or a clean service stop. Do not copy only the main database while active. Treat DB backups as credential-bearing confidential data; encrypt and restrict them. JSON export is not a backup.

Before upgrading, record source commit and binary versions, take a consistent backup and preserve per-host deployment config. Test additive schema migrations in staging. Pulling a repo does not restart Python. Restart compatible services and validate asset routes, model discovery, routing and inference. A source rollback alone may not reverse schema changes; restore a compatible backup if required. Never overwrite an active gateway DB. Rotating signing material invalidates browser sessions. Rotate worker secrets across gateway and workers together.

Do not mirror gateway identity state by blindly copying worker databases. Single-gateway SQLite is not a multi-gateway HA architecture. Cross-gateway quotas and sessions need explicit shared authority.

### Systemd service recovery and host isolation

- **Single worker per port:** Ensure only one `zako-worker.service` binds port `8989` per GPU host, alongside `zako-fe.service` on port `8990` on the gateway host.
- **Enforce `UMask=0077` and file modes:** Both `deploy/zako-*.service` units run with `UMask=0077` so new SQLite WAL/SHM files stay `0600`. If a service fails with permission errors after a manual copy or restore, verify `~/.config/zako` is `0700` and `fe.env`, `worker.env`, `worker-pool.json`, and `access.db*` are `0600` owned by the service user.
- **Crash-loop and journal recovery:** Units set `StartLimitIntervalSec=120` and `StartLimitBurst=5`. Inspect logs with `journalctl --user -u zako-fe.service -n 100 --no-pager` or `journalctl --user -u zako-worker.service -n 100 --no-pager`, resolve the underlying error (missing weight path, mismatched `ZAKO_WORKER_SECRET`, port conflict, or malformed `worker-pool.json`), then run `systemctl --user reset-failed <unit>` and `systemctl --user restart <unit>`.

## Troubleshooting matrix

| Symptom | Action |
| --- | --- |
| Login keeps appearing | Check cookie origin, expiry, role, onboarding, browser console; refresh current assets |
| Worker model polls 401 | Check matching nonempty machine credential, header and running version; never disable checks |
| 403 password_change_required | Finish onboarding, use rotated cookie |
| 403 super_admin_required | Use authorized super-admin |
| TOTP rejected | Next unused step, synchronized clock, correct secret/account; obey rate limit |
| Worker admin route 404 | Expected; access gateway |
| Model missing/404 | Check exact ID, aliases, allowlist, registration and discovery |
| Engine busy/pinned 409 | Hold and drain; inspect lifecycle |
| 429 | Distinguish quota, RPM, tenant/global/worker concurrency; wait |
| 503 | No eligible capacity, startup, hold or config; inspect gateway and worker health |
| 502 / timeout | Inspect journals/network and engine; outcome can be uncertain |
| Healthy but inference fails | Check model, context, slots, hold, tier and native state |
| Catalog/runtime drift | Update gateway model policy or worker config (`worker-pool.json` / `worker.env`) |
| Stale UI after pull | Restart running service, verify assets |
| GPU N/A | Check driver, permissions, unified-memory behavior and sampling |
| OOM | Reduce context/slots or model/draft residency, test actual workload |
| Usage missing after crash | Confirm DB and flush cadence; unflushed tail may be lost |
| Removed worker returns | Dynamic registration; hold or change host deployment |
| Clipboard/CORS | Same origin, HTTPS/private network, manual clipboard fallback |
| Docs 404 | Check deployed commit and generated assets; use gateway not worker |
| Backup/export confusion | DB backup contains credentials; JSON is sanitized metadata only |

## Explicit boundaries

The console does not provide arbitrary host shell execution, remote filesystem browsing, package deployment, a secret manager, OIDC/SSO, billing, durable time-series monitoring, automated provisioning or multi-gateway HA. Use approved host tooling for these. No general claim of exhaustive security, reliability or hardware certification is implied.


## HTTP origin policy

Browser administration and sessions use `SameSite=Strict` cookies and require same-origin credentials. In gateway mode, `zako-fe` responds to `OPTIONS` CORS preflight requests with `Access-Control-Allow-Origin: *`, `Access-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE, OPTIONS`, and `Access-Control-Allow-Headers: authorization, content-type, x-api-key, x-goog-api-key, x-zako-routing-group` (without `Access-Control-Allow-Credentials`). If you need stricter origin allowlisting for internet-facing deployments, enforce it at your TLS reverse proxy. Native SDK and Pi clients are not affected by browser CORS. Duplicate `Content-Length` and any `Transfer-Encoding` request framing are rejected before dispatch.
