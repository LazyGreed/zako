# Production tuning

Use a 30-minute idle window for repeat Qwen traffic when Gemma can still load on demand. Keep both models lazy and unpinned. Memory pressure can evict an idle model before its timeout. A longer window reduces opportunities for a reload between requests. It does nothing to accelerate the load itself.

## Observed worker profiles on 2026-12-17

| Hardware | Model and engine | `kv` | `max_slots` | `max_memory_gib` | `vram_target_mib` | `max_seq` | `idle_timeout_sec` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| DGX GB10 `sm_121a` | Qwen4 `gb10` hybrid, `ad_q4_nomtp.q4iq` and `dflash2_q4.q4iq` | FP4 | 24 | 105 | Preserve existing setting | 131072 | 1800 |
| DGX GB10 `sm_121a` | Gemma 4 26B | FP8 | 4 | 90 | Preserve existing setting | 65536 | 300 |
| RTX 5070 Ti `sm_120a` | Qwen4 `lamq14`, `qwen4-35b-a3b-lamq14` | FP4 | 1 | 14 | 14336 | 131072 | 1800 |
| RTX 5070 Ti `sm_120a` | Gemma 4 12B | turbo4 | 2 | 15 | 14500 | 65536 | 300 |

Both Qwen entries use `max_tokens=32768`. All four use `lazy_load=true` and `pin=false`. Keep the existing representation of `pin` (also accepted as `resident` or `keep_hot`). Leave the global `memory_budget_gib` intact. The table gives per-model ceilings. Check effective concurrency under `/health` before routing.

Two rounds of four concurrent Pi requests asked for distinct short replies, two per worker per round. Client elapsed times ranged from 19.832 to 23.968 seconds cold and 1.247 to 3.249 seconds warm. All eight replies were correct with one load per worker. Two requests routed to the single-slot worker do not prove parallel execution. Both Qwen engines were still ready after more than 380 idle seconds with one load and zero unloads each. The run did not observe 1800-second expiration, isolate load time, or repeat the earlier 60-line workload.

## Optional serial scheduling on the Rust gateway

A serial engine runs one request at a time even if its worker advertises multiple slots. To queue requests at the gateway, set these variables in the gateway environment. Use comma-separated canonical model IDs.

```sh
ZAKO_SERIAL_MODELS=qwen4-35b-a3b
ZAKO_SERIAL_WAIT_SECS=1200
```

Serial scheduling is off by default (empty or unset list). Each gateway process dispatches at most one serial request at a time per worker endpoint. Replicas share neither reservations nor queues. All listed models share a queue of 64 waiting requests per process. Requests that need to wait when the queue is full receive HTTP 429. The gateway returns HTTP 503 if no worker qualifies at admission or the wait expires. The wait limit accepts 1–3600 seconds and defaults to 120 if unset or invalid.

After successful responses, the gateway may prefer the same idle worker for five minutes. It keeps up to 256 hints in memory using user- and model-scoped prefix hashes without prompt text. Anonymous requests get no hints.

Stop intake, drain queued and active requests, then restart the gateway. Verify with two overlapping requests through one gateway process and one eligible worker. Check that both succeed and worker `active_requests` stays at or below one. To roll back, remove both variables and repeat the drain and restart.

## 1. Stage a temporary change on one worker

The observed override used `$XDG_RUNTIME_DIR/zako-qwen1800/` with `pool.json`, `worker.env` and `override.conf`. Both hosts used a hard link at `$XDG_RUNTIME_DIR/systemd/user/zako-worker.service.d/99-qwen1800.conf`, verified by matching inodes. The original `~/.config/zako/worker-pool.json` still specified 300 seconds. The override disappears on reboot. If already active, verify the link with the rollback identity checks and skip directly to the health probes.

Keep host CPU at or below 50%. Leave local gateway and standalone serve units disabled on GPU workers. Keep `ZAKO_NO_NVME_WRITES=1`, `CUDA_CACHE_DISABLE=1` and `TMPDIR=/dev/shm`. Verify runtime and temporary directories are memory-backed. Keep samples, scratch files and logs off node NVMe. Stop if logging or caching would write there.

Inspect the effective user unit and its environment file locally. Confirm the base unit uses `~/.config/zako/worker.env` and `ZAKO_WORKER_EXTRA_ARGS` with one absolute `--pool-config` path. Preserve all other arguments and overrides. Stop on a different layout. Set `QWEN_ID` to the exact Qwen `model_id` from this node. Run in a fresh Bash shell. The example refuses to overwrite an existing staging directory.

```bash
set -euo pipefail
umask 077
run="${XDG_RUNTIME_DIR:?}/zako-qwen1800"
drop="$XDG_RUNTIME_DIR/systemd/user/zako-worker.service.d"
pid=$(systemctl --user show -p MainPID --value zako-worker.service)
python3 -B - "$pid" "${QWEN_ID:?}" "$run" <<'PY'
import json, re, sys
from pathlib import Path
pid, model_id, directory = sys.argv[1:]
run = Path(directory)
base = Path.home() / '.config/zako/worker-pool.json'
key = 'ZAKO_WORKER_EXTRA_ARGS='
env = Path(f'/proc/{int(pid)}/environ').read_bytes().split(b'\0')
args, = [v[len(key):].decode() for v in env if v.startswith(key.encode())]
if not run.is_absolute() or not re.fullmatch(r'[a-zA-Z0-9_./:=,+ -]+', args + str(run)) or ' ' in directory:
    sys.exit('Review complex arguments or runtime path manually')
words = args.split()
if [w for w in words if w.startswith(('--pool-config', '--config'))] != ['--pool-config']:
    sys.exit('Expected one pool option')
i = words.index('--pool-config') + 1
if words[i:i+1] != [str(base)]:
    sys.exit('Unexpected live pool path')
words[i] = str(run / 'pool.json')
pool = json.loads(base.read_text())
model, = [m for m in pool['models'] if m['model_id'] == model_id]
if ('qwen' not in model_id.lower() or model['idle_timeout_sec'] != 300 or
        model['max_seq'] != 131072 or model['lazy_load'] is not True or
        any(model.get(k) for k in ('pin', 'resident', 'keep_hot'))):
    sys.exit('Unexpected Qwen profile')
model['idle_timeout_sec'] = 1800
run.mkdir(mode=0o700)
(run / 'pool.json').write_text(json.dumps(pool) + '\n')
(run / 'worker.env').write_text(key + ' '.join(words) + '\n')
(run / 'override.conf').write_text(f'[Service]\nEnvironmentFile={run}/worker.env\n')
PY
```

Verify the parsed pool differs only at the selected timeout. The override sets only `ZAKO_WORKER_EXTRA_ARGS` from the running worker, replacing the pool path. Keep the base files untouched and the environment private.

## 2. Drain, restart and verify

1. Confirm the other worker can serve the intended traffic. Schedule a quiet window for any model unique to this node. Use [Hold routing](07-administrator.md) on the serving gateway. Stop direct traffic too. Wait for in-flight streams, engine work and active requests to finish. The Rust pool currently reports `queued_requests` as zero unconditionally. Check pending work upstream.
2. Activate the staged file only after drain. A worker restart drops volatile engine state. Run these commands in the staging shell.

```bash
mkdir -p "$drop"
ln "$run/override.conf" "$drop/99-qwen1800.conf"
test "$drop/99-qwen1800.conf" -ef "$run/override.conf"
systemctl --user daemon-reload
systemctl --user restart zako-worker.service
systemctl --user is-active zako-worker.service
```

3. Set `WORKER_URL` to the worker origin. Inspect the non-waking endpoints before sending inference traffic. Check model IDs, `ready`, idle policy, effective slots, KV and memory against the baseline. Lazy unloaded engines are expected.

```bash
curl -fsS "${WORKER_URL:?}/health" | python3 -B -c '
import json, sys
fields = "id ready engine_state lazy_load pin idle_timeout_sec idle_seconds load_count unload_count active_requests max_slots available_slots kv max_memory_gib".split()
models = json.load(sys.stdin)["models"]
if not models:
    sys.exit("Empty worker pool")
for model in models:
    print({k: model[k] for k in fields})'
curl -fsS "$WORKER_URL/metrics" > /dev/null
```

4. While held, use an authorized direct client for a cold Qwen reply and a warm repeat. Verify one load, correct output and slot recovery. Exercise Gemma and switch back. Allow a reload under memory pressure. Confirm Gemma still unloads after 300 idle seconds. Resume routing only after healthy registration and successful probes. Repeat on the second worker after the first is stable.
5. In an isolated window, leave Qwen idle without competing loads. Check it stays loaded past 300 seconds, unloads after 1800 seconds plus a reaper interval (15 seconds in this revision), and loads once on the next burst. Record counters before and after. Run the [quality and latency gates](10-performance-roadmap.md) before durable adoption.

## 3. Roll back or promote

Roll back on failed registration, incorrect output, stuck slots, repeated reloads, Gemma starvation, resource breaches or tail latency outside the gates. Hold and drain again. Confirm the untouched base still points to the 300-second pool. In a fresh Bash shell remove only the verified hard link.

```bash
set -eu
run="${XDG_RUNTIME_DIR:?}/zako-qwen1800"
link="$XDG_RUNTIME_DIR/systemd/user/zako-worker.service.d/99-qwen1800.conf"
test ! -L "$link"
test ! -L "$run/override.conf"
test "$link" -ef "$run/override.conf"
unlink "$link"
systemctl --user daemon-reload
systemctl --user restart zako-worker.service
```

Repeat health and both model probes at 300 seconds before resuming. Leave a failing node held.

For persistence, version the same one-field change in approved off-node configuration management. Provision each node's own pool into memory before worker startup on each boot, preserving its other fields and environment. Remove the temporary override during a drained rollout. Verify the boot path and repeat expiration tests. Retain the previous managed revision for rollback. The runtime experiment established no reboot persistence.
