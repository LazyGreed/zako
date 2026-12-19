# Administrator Handbook

Operational procedures for running `zako-fe` and `zako-worker` under `systemd --user` with RBAC, API keys, quotas, and zero-downtime rollouts.

## Systemd Units

Keep `zako-fe.service` (gateway) and `zako-worker.service` (GPU worker) active under `systemctl --user`. Legacy `zako-serve.service` and `zako-gateway.service` must remain disabled/stopped.

```bash
systemctl --user status zako-fe.service zako-worker.service
systemctl --user restart zako-worker.service
journalctl --user -u zako-worker.service -n 100 --no-pager
```

## Access Control & Keys

- **Roles**: `user` (`/chat`, `/accounts`, user `/docs`), `admin` (models, keys, users, serving/API `/docs`), `super_admin` (workers, cluster operations, policies, audit log, operations `/docs`).
- **API Keys**: Created and revoked in `/accounts` (self-service) or `/admin` (cluster-wide). Keys support per-key rate limits and token quotas.
- **Worker Auth**: Workers bind to private/overlay interfaces and require `x-zako-worker-secret` on every gateway request.

## Health, Quotas, and Rollback

1. **Non-waking health check**: `curl -fsS http://127.0.0.1:8990/health` verifies healthy workers, loaded models, and free slots without waking lazy-loaded engines.
2. **Release layout**: Deploy compiled binaries (`zako-fe`, `zako-worker`, `zako-core`, `zako-lamq14`, `zako-gemma4`) into a dedicated release directory referenced by systemd units; keep previous binaries for instant rollback (`mv` + `systemctl --user restart`).
3. **Incident recovery**: If a worker reports `degraded` or OOMs, hold routing in `/admin`, inspect `journalctl --user -u zako-worker.service`, verify `pool.json` `max_slots`/`max_seq` against GPU VRAM/UMA headroom, and restart the worker unit.
