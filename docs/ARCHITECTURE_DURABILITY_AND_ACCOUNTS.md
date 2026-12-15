# Zako Serving Architecture: Accounts, Durability & Zero-NVMe-Write Guarantees

## Storage & Durability Policy

| Data / Component | Policy |
| --- | --- |
| **Chat history** | Browser storage (`localStorage` / client-provided `messages[]`) |
| **KV cache** | VRAM + pinned host RAM only (no NVMe spill / no swap) |
| **Model weights** | NVMe reads allowed (read-only) |
| **Usage counters** | RAM accumulation + batched SQLite WAL flush every **60 seconds** (`--usage-flush-interval 60.0`, `ZAKO_USAGE_FLUSH_INTERVAL`) and on graceful shutdown (`--flush-usage-on-shutdown`, enabled by default) |
| **Accounts and API keys** | Immediate SQLite WAL persistence on mutation |
| **CUDA JIT cache** | Disabled (`CUDA_CACHE_DISABLE=1`) or tmpfs (`CUDA_CACHE_PATH=/dev/shm/zako-cuda-cache`) |

**Design rationale (usage counters)**: Stop pursuing absolute zero writes for usage counters—the NVMe endurance cost of a 1-minute batched WAL flush (~28 KiB per active window, `0 B` when idle) is trivial compared with losing usage records after a crash.

## 1. Account Model & RBAC (Centralized in `zako-gateway`)

- **Database**: SQLite in WAL mode (`PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`, `PRAGMA temp_store = MEMORY`). No external database (no PostgreSQL).
- **Roles**: `admin` and `user` (`users.role`). Public self-registration is disabled; admins provision accounts.
- **User Provisioning & Forced First-Login Password Change**:
  - Admins create users via `/admin` (`POST /admin/api/users`) with `username` and `email`.
  - Default initial password is **`zako666`** (stored as per-user salted `hashlib.scrypt` hash; never plaintext), with `must_change_password = 1`.
  - On first login (`POST /auth/login` -> `HttpOnly; SameSite=Strict` HMAC-SHA256 signed session cookie), users with `must_change_password = 1` are blocked (`HTTP 403`, `code: "password_change_required"`) from creating API keys (`/api/me/keys`) and running inference (`/v1/*`) until they set a new password (`POST /auth/password`, min 6 chars, cannot reuse `zako666`).
- **Self-Service User Portal (`/account`)**:
  - Users can sign in, change their password, create their own API keys (`POST /api/me/keys`, capped at `max_keys_per_user`, raw secret displayed once), revoke their own keys (`DELETE /api/me/keys/<id>`, ownership-enforced), and inspect their live + persisted usage (`GET /api/me`).
  - Users can never modify their own `role`, `enabled`, or quota limits (`max_ctx`, `max_tokens`, `max_rpm`, `max_concurrent`, `allowed_models`).

## 2. Usage Accounting & 60-Second (1-Minute) Batched SQLite WAL Persistence

- **RAM Accumulation**: During request handling, `AccessController` accumulates deltas exclusively in RAM (`_user_usage_ram`, `_key_usage_ram`, `_model_usage_ram`) with zero per-request disk I/O.
- **Tracked Dimensions & Metrics**:
  - **Per-user** (`users`), **per-API-key** (`api_keys`), and **per-user-per-model** (`usage_by_model`).
  - Persists `total_requests`, `total_prompt_tokens`, `total_completion_tokens`, `total_errors`, `total_latency_ms`, `avg_latency_ms`, `max_latency_ms`, and `last_seen_at` / `last_used_at`.
- **Batched Flush Policy**:
  - Both `zako-gateway` and standalone `serve_zako.py` default to a background daemon flusher every **60 seconds (1 minute)** (`flush_interval_s=60.0`, `--usage-flush-interval 60.0`, env `ZAKO_USAGE_FLUSH_INTERVAL`), committing all pending user, key, and model deltas in a **single SQLite WAL transaction** (no-op / `0 B` written when idle).
  - **Graceful shutdown flushing is enabled by default** (`flush_on_close=True`, `--flush-usage-on-shutdown`, opt-out via `--no-flush-usage-on-shutdown` or `ZAKO_FLUSH_USAGE_ON_SHUTDOWN=0`), and `AccessController.close()` flushes pending RAM deltas before closing SQLite.
  - **Rationale**: Absolute zero writes is not pursued for usage counters; the endurance cost of a 1-minute batched WAL flush is trivial compared with losing usage records after a crash.

## 3. Zero-NVMe-Write Inference Workers & Memory Ceilings

- **Inference Workers (`serve_zako.py`, `zako-core`, `zako-gemma4`)**:
  - **Cluster worker mode (`--gateway-url`)**: `zako-gateway` owns usage accounting, so stateless `serve_zako.py` workers accumulate zero usage deltas and the periodic flusher is a **`0 B` no-op** during inference.
  - **Standalone mode (`serve_zako.py` without `--gateway-url`)**: Defaults to `flush_interval_s=60.0` + `flush_on_close=True` (1-minute batched SQLite WAL flush + shutdown flush).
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
  - **`zako-gateway`** is the centralized control plane owning RBAC, API key verification, quota/RPM enforcement, and 60-second (1-minute) batched SQLite WAL usage accounting (`AccessController`, single writer, `flush_interval_s=60.0`, `flush_on_close=True`).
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
| **DGX** | `100.64.0.1` | Main `zako-gateway` (RBAC + SQLite WAL) + `capacity` worker | `256K` max context (`sm_121a` GB10 unified RAM) |
| **FTC** | `100.64.0.2` | Extended `fast` worker | `32K` max context (`sm_120a` RTX 5070 Ti) |

## 7. Production `systemd` User Unit Templates

Production `systemd --user` unit templates live under `deploy/` and load per-host overrides from `~/.config/zako/*.env`:

| Unit Template | Entrypoint & Role | Target Host(s) | Environment File |
| --- | --- | --- | --- |
| `deploy/zako-gateway.service` | `serve_gateway.py` centralized RBAC, router & SQLite WAL (`ZAKO_USAGE_FLUSH_INTERVAL=60.0`, CUDA JIT cache disabled / `/dev/shm/zako-cuda-cache`) | **DGX** | `~/.config/zako/gateway.env` |
| `deploy/zako-worker.service` | `serve_zako.py --gateway-url ...` stateless inference worker (`CUDA_CACHE_DISABLE=1`, `/dev/shm/zako-cuda-cache`) | **DGX**, **FTC** | `~/.config/zako/worker.env` |
| `deploy/zako-serve.service` | Standalone single-node `serve_zako.py` OpenAI-compatible HTTP/SSE server | Single-node hosts | `~/.config/zako/serve.env` |

Install and activate a unit on a target host:

```bash
mkdir -p ~/.config/systemd/user ~/.config/zako
cp deploy/zako-gateway.service ~/.config/systemd/user/   # or zako-worker.service / zako-serve.service
systemctl --user daemon-reload
systemctl --user enable --now zako-gateway.service
```
