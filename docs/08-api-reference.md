# API payloads and edge cases

## Shared account and authentication routes

All paths below are relative to the gateway origin. JSON mutations require Content-Type application/json. Unless explicitly documented as empty, provide a JSON object. Do not send both Transfer-Encoding and Content-Length. Chunked request bodies are not accepted by the JSON adapter. SSE is response streaming, not chunked request support.

| Method / route | Request | Response / constraints |
| --- | --- | --- |
| POST /auth/login | username or email, password, optional totp_code | User metadata, must_change_password, Set-Cookie; 401 on invalid credentials or missing/invalid TOTP |
| POST /auth/logout | Empty | Clears and revokes session; idempotent |
| POST /auth/password | current_password, new_password | User metadata and forced-change flag; rotates interactive cookie |
| GET /api/me | Authenticated session/key | Profile, effective quotas, live usage, by_key/by_model |
| GET /api/me/keys | No body | Own key metadata |
| POST /api/me/keys | name, optional expires_at | Newly created key metadata and one-time raw_key |
| DELETE /api/me/keys/{id} | Owned key ID | Revocation result; cannot revoke another account's key |
| POST /api/me/2fa/setup | Empty | Pending secret, QR data and provisioning URI |
| POST /api/me/2fa/enable | code | Confirm current TOTP, enable 2FA; consumes step |
| POST /api/me/2fa/disable | code or password | Disable with authorized verification |

Role is resolved on each request. Forced-password and disabled-account checks apply independently of whether API-key enforcement is enabled for inference. Authorization headers and cookies are sensitive. Do not put them in URLs. Use the cookie's current value following password rotation.

## Administrative routes

| Method / route | Request / query | Notes |
| --- | --- | --- |
| GET /admin/api/summary or /admin/api/overview | None | Aggregate usage, users, keys, policy, model catalog and cluster when available |
| GET /admin/api/system-resources | None | Sampled live host/worker resource data |
| GET /admin/api/users | None | Account metadata, no password hash |
| POST /admin/api/users | username, email, password, must_change_password, role, enabled, max_ctx, max_tokens, max_rpm, max_concurrent, allowed_models | Server enforces account/role rules |
| PATCH /admin/api/users/{id} | Partial supported account fields | Null quota overrides restore inheritance where supported |
| DELETE /admin/api/users/{id} | Target ID | Destructive; last-super-admin protections |
| POST /admin/api/users/{id}/reset-password | Optional password, must_change_password | Revokes prior sessions |
| POST /admin/api/password | current_password, new_password | Changes admin's own password |
| POST /admin/api/super-admin/link | See account-link workflow | Super-admin promotion/linking only through authorized workflow |
| GET /admin/api/keys | Optional user_id | Filter metadata by account |
| POST /admin/api/keys | user_id, name, optional expires_at | One-time raw key; keep private |
| DELETE /admin/api/keys/{id} | Target key ID | Revokes key |
| PATCH /admin/api/settings | auth_enabled, max_users, default_max_ctx, default_max_tokens, default_max_rpm, default_max_concurrent, global_max_concurrent | Strict field validation; positive integer limits |
| POST /admin/api/flush | Empty | Flush pending aggregate usage |
| GET /admin/api/models or /model/info | None | Catalog, not live model discovery |
| POST /admin/api/models or /model/new | model_id and planner fields | Create/update planner record |
| PATCH /admin/api/models/{id} | Partial model config | ID taken from path |
| DELETE /admin/api/models/{id} | Model ID | Removes planner record, not model weights |
| POST /model/update or /model/delete | Model ID and update fields as applicable | Compatibility aliases |
| POST /admin/api/models/calculate | Resource planner fields | Estimated VRAM/KV allocation and headroom |

Model planner fields include display_name, track, quant, tier, max_ctx, max_tokens, max_slots, kv_mode, weights_gib, num_layers, num_kv_heads, head_dim, dflash_gib, runtime_overhead_gib, rpm_limit, tpm_limit, enabled, keep_hot, idle_timeout_sec, notes, and host_vram_gib for resource estimates. Unknown or unsupported values can return 400; the actual deployed engine has separate physical constraints.

## Cluster management

| Method / route | Payload / result |
| --- | --- |
| GET /admin/api/cluster | Registered nodes and current routing/health state |
| POST /admin/api/cluster/nodes | name, url, tier, max_ctx, max_concurrent, models, weight, api_key, enabled |
| DELETE /admin/api/cluster/nodes/{id} | Remove runtime registration; worker may re-register |
| POST /admin/api/cluster/nodes/{id}/drain | draining boolean; legacy transient drain, not persistent hold |
| POST /admin/api/cluster/probe | Probe current nodes |
| POST /internal/cluster/register | Worker registration and advertised capabilities |
| POST /internal/cluster/heartbeat | name plus current load, queue, model discovery, memory and resources |
| POST /internal/cluster/drain | name and draining flag |
| POST /internal/cluster/deregister | name |

Internal machine routes require the matching worker secret, not a user's admin key. Machine registration endpoints are not public provisioning APIs. Registration IDs must be stable and unique. The gateway does not install packages or start native engines on remote hosts. A worker can re-register after removal; hold its node through Operations for durable admission control. See the administrator handbook for persistent policy, active session management and audit payloads.

## Inference and engine endpoints

| Method / route | Behavior |
| --- | --- |
| GET /health or /v1/health | Non-waking health snapshot; gateway and standalone differ in detail |
| GET /v1/models or /models | Non-waking live model discovery (gateway aggregates eligible workers); not model catalog |
| POST /v1/chat/completions | OpenAI-style messages and optional tools; stream or synchronous |
| POST /v1/completions | Text prompt; stream or synchronous |
| POST /v1/context/inspect or /context/inspect | Standalone prompt/context diagnostic; backend support varies |
| POST /v1/engine/load or /engine/load | Standalone local engine warm/load |
| POST /v1/engine/unload or /engine/unload | Standalone local graceful unload; may conflict if busy/pinned |
| GET /v1/node/capabilities | Worker/standalone live capability metadata |
| POST /internal/drain | Worker internal drain signal; requires configured machine credential |

Inference payloads normally include model, messages (chat) or prompt (text), max_tokens, stream and sampling settings. Model/backend-dependent options include reasoning_effort, tool calls, response format, grammar and speculation settings; unsupported forms are not guaranteed to match every OpenAI feature. Optional stream_options.include_usage requests usage and include_zako_metrics requests Zako-specific telemetry. A missing metric means unavailable, not zero. Read the full serving guide for backend constraints, reasoning aliases and sampling defaults.

Context window includes input plus generation. Gateway estimates are approximate; worker tokenization is authoritative. Cold engine startup can increase TTFT without indicating a failure. Never retry an incomplete streamed response as if it were guaranteed idempotent. Direct worker routes are intentionally allowlisted in cluster mode: do not assume all standalone endpoints are exposed on workers.

## Response and retry decisions

| Status | Meaning | Client behavior |
| --- | --- | --- |
| 200/201 | Success / created | Inspect response; no-op revocation may return false |
| 400 | Invalid request / unsupported framing | Correct request, do not retry unchanged |
| 401 | Authentication missing/invalid | Obtain fresh credential; TOTP may be required |
| 403 | Role, account, onboarding or allowlist denial | Check effective policy |
| 404 | Unknown route, model or resource | Check topology and exact identifier |
| 409 | Busy, pinned or state conflict | Drain or resolve conflict |
| 429 | Limit / rate / saturation | Back off, honor Retry-After |
| 500 | Unexpected service error | Inspect journals, avoid leaking internals |
| 502 | Upstream failure | Check worker health and unknown completion outcome |
| 503 | Unavailable / no eligible capacity | Check health, holds, context, config and startup |

All request fields in this page are a practical guide; the generated inventory below reflects recognized route branches. The installed source and runtime validation remain authoritative for optional fields, exact error codes and backend-specific behavior.


## Authorized model discovery

GET /v1/models returns OpenAI-compatible model entries, filtered by the caller’s exact model allowlist. Worker-reported context_window, max_output_tokens, default_max_tokens, track, family, weight_format, max_concurrent and other available runtime metadata are retained by gateway polling. Effective account limits are applied; the limits object describes the account’s context, output, RPM and concurrency ceilings. Gateway worker_count and available_slots describe sampled eligible routing capacity, not a reservation. Missing backend metadata is omitted; node advertisements are marked metadata_source=node_advertisement. A catalog record or file on disk is not a live model. The context limit includes input and output. Actual admissible output depends on tokenization and remaining context.

The browser playground requires a valid account session and uses that session for inference. API keys remain for SDKs and harnesses. Built-in docs have user, admin and super-admin sections enforced by session role; public repository documentation remains public.
