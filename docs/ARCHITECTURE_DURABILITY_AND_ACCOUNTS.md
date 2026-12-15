# Zako Serving Architecture: Accounts, Durability & Zero-NVMe-Write Guarantees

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

## 2. Usage Accounting & 5-Second Batched SQLite WAL Persistence

- **RAM Accumulation**: During request handling, `AccessController` accumulates deltas exclusively in RAM (`_user_usage_ram`, `_key_usage_ram`, `_model_usage_ram`) with zero per-request disk I/O.
- **Tracked Dimensions & Metrics**:
  - **Per-user** (`users`), **per-API-key** (`api_keys`), and **per-user-per-model** (`usage_by_model`).
  - Persists `total_requests`, `total_prompt_tokens`, `total_completion_tokens`, `total_errors`, `total_latency_ms`, `avg_latency_ms`, `max_latency_ms`, and `last_seen_at` / `last_used_at`.
- **Batched Flush Policy**:
  - `zako-gateway` runs a background daemon flusher every **5 seconds** (`--usage-flush-interval 5.0`, env `ZAKO_USAGE_FLUSH_INTERVAL`), committing all pending user, key, and model deltas in a **single SQLite WAL transaction** (no-op / 0 B written when idle).
  - **Graceful shutdown flushing is enabled by default** (`--flush-usage-on-shutdown`, opt-out via `--no-flush-usage-on-shutdown` or `ZAKO_FLUSH_USAGE_ON_SHUTDOWN=0`), and `AccessController.close()` flushes pending RAM deltas before closing SQLite.

## 3. Zero-NVMe-Write Inference Workers & Memory Ceilings

- **Inference Workers (`serve_zako.py`, `zako-core`, `zako-gemma4`)**:
  - `flush_interval_s=0.0` (no background DB writes during inference).
  - `CUDA_CACHE_DISABLE=1`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/dev/shm`, `ZAKO_NO_NVME_WRITES=1`.
  - Autotuning persistence (`autotune.hpp`) is restricted to initialization and guarded against runtime disk writes.
- **KV Cache & Prefix Cache (VRAM + RAM Only)**:
  - Dynamic paged KV (`kv_page_pool.hpp`) with lazy `cudaHostAllocMapped` host-RAM overflow and CoW refcounted prefix pages stays strictly in VRAM + pinned host RAM.
  - Backpressure enforces `/proc/meminfo` `MemAvailable` reserve ceilings (no swap, no NVMe KV spilling).
- **Client-Side Conversation History**:
  - Conversation history is stored exclusively client-side (`chat_ui.js` / OpenAI API client). After any backend restart, KV cache is transparently reconstructed from client-provided `messages[]`.

## 4. Verified NVMe Write Volume & Host Ceilings (DGX `sm_121a`)

| Measurement | Result |
| --- | --- |
| Inference worker (`100` requests, `flush_interval_s=0.0`) | **`0 B`** kernel `write_bytes` (`0 B` WAL delta) |
| Gateway 5s batched WAL flush (`100` requests in 1 txn) | **`28,672 B`** (`28 KiB`) `write_bytes`, `20,632 B` WAL delta, **`3.26 ms`** |
| Idle gateway (no requests in 5s window) | **`0 B`** (flusher skips empty deltas) |
| DGX GB10 (`sm_121a`) memory ceiling | `124,610 MiB` unified RAM (`105,091 MiB` available at idle); `zako-core` 4x256K paged KV = `26,034.8 MiB`, `zako-gemma4` = `17,589.88 MiB` |
| FTC RTX 5070 Ti (`sm_120a`) memory ceiling | `16,303 MiB` VRAM + `47 GiB` host RAM |

## 5. Durability Guarantees & Recovery Limitations

- **Durable Immediately on Mutation**:
  - User accounts, emails, `scrypt` password hashes, `must_change_password` flags, API key hashes/revocations, global settings, and quota edits are committed immediately to SQLite WAL.
- **Durable Within <= 5 Seconds (and on Graceful Shutdown)**:
  - Per-user, per-model, and per-API-key request counts, input/output tokens, error counts, and latency statistics.
- **Recovery Limitations (Explicit Trade-Offs)**:
  - **Hard crash / `SIGKILL` / power loss**: Up to **5 seconds** of in-RAM usage counters since the last batched WAL flush may be lost.
  - **Ephemeral Runtime State**: KV/prefix caches (VRAM+RAM), active concurrency slots, 60s RPM sliding windows, and login brute-force windows reset on restart; clients reconstruct conversation context by resending client-side history.
  - **Single-Writer Gateway**: SQLite WAL assumes a single `zako-gateway` writer process per DB file; do not share one SQLite file across multiple concurrent writers over NFS/SMB.
