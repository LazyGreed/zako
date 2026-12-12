#!/usr/bin/env python3
"""Extended prompt families: unified diffs, SQL analytics, JSON tool calls, multi-turn debugging, reasoning, long-context."""
from __future__ import annotations
import hashlib

from typing import List, Tuple

DIFF_EDIT_SPECS: List[Tuple[str, str, str, str]] = [
    ("diff_py_backoff", "a/net/retry.py", "Add jitter, cap max_delay=30.0, and only catch `(TimeoutError, ConnectionError)`",
     "```python\nimport time\ndef call_with_retry(fn, attempts=4, base=0.5):\n    for i in range(attempts):\n        try:\n            return fn()\n        except Exception:\n            if i == attempts - 1: raise\n            time.sleep(base * (2 ** i))\n```"),
    ("diff_py_lru_lock", "a/cache/lru.py", "Make `get` and `put` thread-safe using `threading.RLock` and track `hits`/`misses`",
     "```python\nfrom collections import OrderedDict\nclass LRU:\n    def __init__(self, cap=128):\n        self.cap, self.d = cap, OrderedDict()\n    def get(self, k):\n        if k not in self.d: return None\n        self.d.move_to_end(k)\n        return self.d[k]\n    def put(self, k, v):\n        self.d[k] = v\n        self.d.move_to_end(k)\n        if len(self.d) > self.cap: self.d.popitem(last=False)\n```"),
    ("diff_py_sql_param", "a/db/users.py", "Fix the SQL injection vulnerability using parameterized queries and add context-manager closing",
     "```python\nimport sqlite3\ndef find_users(db_path, role, min_age):\n    conn = sqlite3.connect(db_path)\n    cur = conn.cursor()\n    q = f\"SELECT id, name FROM users WHERE role = '{role}' AND age >= {min_age}\"\n    return cur.execute(q).fetchall()\n```"),
    ("diff_py_async_sem", "a/jobs/fetch.py", "Bound concurrency to `max_conc=8` with `asyncio.Semaphore` and add per-request 10s timeout",
     "```python\nimport asyncio\nasync def fetch_many(client, urls):\n    return await asyncio.gather(*(client.get(u) for u in urls))\n```"),
    ("diff_py_json_atomic", "a/state/store.py", "Write JSON atomically via temp file + `os.replace` and create parent directories if missing",
     "```python\nimport json\ndef save_state(path, obj):\n    with open(path, 'w') as f:\n        json.dump(obj, f, indent=2)\n```"),
    ("diff_py_csv_stream", "a/etl/sum.py", "Stream row-by-row instead of `readlines()`, handle malformed numbers by counting `skipped`, and use `csv.DictReader`",
     "```python\ndef sum_amounts(path):\n    total = 0.0\n    for line in open(path).readlines()[1:]:\n        total += float(line.split(',')[2])\n    return total\n```"),
    ("diff_py_path_safe", "a/http/static.py", "Fix the directory traversal bug by resolving canonical paths and checking `is_relative_to`",
     "```python\nfrom pathlib import Path\ndef read_asset(root: Path, rel: str) -> bytes:\n    return (root / rel).read_bytes()\n```"),
    ("diff_py_subproc_safe", "a/ops/run.py", "Eliminate `shell=True`, add `timeout=30`, and raise a descriptive error including stderr on non-zero exit",
     "```python\nimport subprocess\ndef git_log_file(repo, filepath, n=5):\n    cmd = f'git -C {repo} log -n {n} --oneline -- {filepath}'\n    return subprocess.check_output(cmd, shell=True, text=True)\n```"),
    ("diff_py_mut_default", "a/models/batch.py", "Fix the mutable default argument bug and validate that `items` is non-empty before flush",
     "```python\nclass Batch:\n    def __init__(self, items=[], tags={}):\n        self.items = items\n        self.tags = tags\n    def add(self, x):\n        self.items.append(x)\n```"),
    ("diff_py_float_money", "a/billing/invoice.py", "Replace `float` arithmetic with integer cents (or `Decimal` with `ROUND_HALF_UP`) so totals never drift",
     "```python\ndef invoice_total(prices, tax_rate=0.075):\n    sub = sum(prices)\n    tax = round(sub * tax_rate, 2)\n    return sub + tax\n```"),
    ("diff_rust_unwrap", "a/src/loader.rs", "Replace `.unwrap()` calls with `?` and a typed `LoadError` enum implementing `Display`",
     "```rust\nuse std::fs;\npub fn load_port(path: &str) -> u16 {\n    let s = fs::read_to_string(path).unwrap();\n    s.trim().parse::<u16>().unwrap()\n}\n```"),
    ("diff_rust_vec_cap", "a/src/encode.rs", "Pre-allocate output `Vec`, avoid per-item `format!` allocation, and handle empty input cleanly",
     "```rust\npub fn encode_ids(ids: &[u32]) -> String {\n    let mut out = String::new();\n    for id in ids {\n        out.push_str(&format!(\"{},\", id));\n    }\n    out.pop();\n    out\n}\n```"),
    ("diff_rust_lock_poison", "a/src/metrics.rs", "Switch from `Mutex<HashMap>` counter to `AtomicU64` fields for zero-contention increments",
     "```rust\nuse std::sync::Mutex;\npub struct Stats { inner: Mutex<(u64, u64)> }\nimpl Stats {\n    pub fn inc_ok(&self) { self.inner.lock().unwrap().0 += 1; }\n    pub fn inc_err(&self) { self.inner.lock().unwrap().1 += 1; }\n}\n```"),
    ("diff_rust_slice_oob", "a/src/frame.rs", "Fix potential panic on short buffers and integer overflow in `4 + len`",
     "```rust\npub fn parse_payload(buf: &[u8]) -> &[u8] {\n    let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;\n    &buf[4..4 + len]\n}\n```"),
    ("diff_cpp_raii_fd", "a/src/fd.hpp", "Fix the double-close bug by deleting copy ops and implementing proper move constructor/assignment",
     "```cpp\n#include <unistd.h>\nstruct FileDesc {\n    int fd = -1;\n    explicit FileDesc(int f) : fd(f) {}\n    ~FileDesc() { if (fd >= 0) close(fd); }\n};\n```"),
    ("diff_cpp_uaf_vec", "a/src/pool.cpp", "Fix iterator/reference invalidation when `push_back` reallocates by returning an index or reserving capacity",
     "```cpp\n#include <vector>\nstruct Item { int id; double val; };\nItem& add_item(std::vector<Item>& v, int id, double val) {\n    v.push_back({id, val});\n    return v.back();\n}\n```"),
    ("diff_cpp_sign_cmp", "a/src/search.cpp", "Fix signed/unsigned overflow in binary search midpoint and empty-vector underflow `hi = n - 1`",
     "```cpp\n#include <vector>\nint bsearch(const std::vector<int>& a, int target) {\n    size_t lo = 0, hi = a.size() - 1;\n    while (lo <= hi) {\n        size_t mid = (lo + hi) / 2;\n        if (a[mid] == target) return (int)mid;\n        if (a[mid] < target) lo = mid + 1; else hi = mid - 1;\n    }\n    return -1;\n}\n```"),
    ("diff_cuda_bounds", "a/kernels/scale.cu", "Fix missing grid-stride/bounds guard and switch scalar loads to `float4` when aligned",
     "```cuda\n__global__ void scale_f32(float* x, float s, int n) {\n    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    x[i] *= s;\n}\n```"),
    ("diff_cuda_sync", "a/kernels/reduce.cu", "Fix warp/block synchronization bug where `__syncthreads()` was skipped before reading `smem[0]` and handle `n` not power of 2",
     "```cuda\n__global__ void sum_block(const float* x, float* out, int n) {\n    __shared__ float s[256];\n    int tid = threadIdx.x;\n    s[tid] = (tid < n) ? x[tid] : 0.0f;\n    for (int stride = 128; stride > 0; stride >>= 1) {\n        if (tid < stride) s[tid] += s[tid + stride];\n    }\n    if (tid == 0) *out = s[0];\n}\n```"),
    ("diff_ts_race", "a/src/api.ts", "Add `AbortController` support and check `resp.ok` before calling `resp.json()`",
     "```ts\nexport async function getUser(id: string) {\n  const r = await fetch(`/api/users/${id}`);\n  return r.json();\n}\n```"),
    ("diff_ts_null_check", "a/src/price.ts", "Fix falsy-zero bug (`discount || 0` -> `discount ?? 0`) and clamp final price to `>= 0`",
     "```ts\nexport function finalPrice(base: number, discount?: number): number {\n  const d = discount || 10;\n  return base - d;\n}\n```"),
    ("diff_go_goroutine_leak", "a/pkg/fetch/race.go", "Fix goroutine leak by using a buffered channel of size `len(urls)` and cancelling losers via derived context",
     "```go\nfunc firstResult(ctx context.Context, urls []string, fetch func(context.Context, string) (string, error)) (string, error) {\n    ch := make(chan string)\n    for _, u := range urls {\n        go func(url string) {\n            if res, err := fetch(ctx, url); err == nil { ch <- res }\n        }(u)\n    }\n    return <-ch, nil\n}\n```"),
    ("diff_go_body_close", "a/pkg/httpc/get.go", "Always drain/close `resp.Body`, use a client with timeout instead of `http.DefaultClient`, and check status code",
     "```go\nfunc fetchBody(url string) ([]byte, error) {\n    resp, err := http.Get(url)\n    if err != nil { return nil, err }\n    return io.ReadAll(resp.Body)\n}\n```"),
    ("diff_go_map_race", "a/pkg/cache/store.go", "Guard map access with `sync.RWMutex` and return a copy of the byte slice so callers cannot mutate cached bytes",
     "```go\ntype Store struct { m map[string][]byte }\nfunc (s *Store) Get(k string) ([]byte, bool) { v, ok := s.m[k]; return v, ok }\nfunc (s *Store) Set(k string, v []byte) { s.m[k] = v }\n```"),
    ("diff_sql_n_plus_1", "a/sql/report.sql", "Rewrite correlated subquery to a single CTE + LEFT JOIN aggregation with `COALESCE(..., 0)`",
     "```sql\nSELECT u.id, u.email,\n  (SELECT COUNT(*) FROM orders o WHERE o.user_id = u.id) AS order_cnt,\n  (SELECT SUM(total_cents) FROM orders o WHERE o.user_id = u.id) AS spend\nFROM users u WHERE u.active = true;\n```"),
    ("diff_bash_quoting", "a/scripts/backup.sh", "Fix unquoted variables, add `set -euo pipefail`, and handle filenames with spaces safely",
     "```bash\n#!/bin/bash\nSRC=$1\nDST=$2\nfor f in $(ls $SRC/*.log); do\n  gzip -c $f > $DST/$(basename $f).gz\ndone\n```"),
    ("diff_py_hash_eq", "a/auth/verify.py", "Use `hmac.compare_digest` for constant-time comparison and validate hex length",
     "```python\nimport hashlib\ndef check_sig(secret: bytes, payload: bytes, sig: str) -> bool:\n    exp = hashlib.sha256(secret + payload).hexdigest()\n    return exp == sig\n```"),
    ("diff_py_iter_mod", "a/jobs/prune.py", "Fix `RuntimeError: dictionary changed size during iteration` and use `time.monotonic()`",
     "```python\nimport time\ndef prune_expired(sessions, ttl=300):\n    now = time.time()\n    for sid, ts in sessions.items():\n        if now - ts > ttl:\n            del sessions[sid]\n```"),
    ("diff_py_div_zero", "a/metrics/rate.py", "Guard against empty input and zero denominator, returning `0.0` cleanly",
     "```python\ndef error_rate(events):\n    errs = sum(1 for e in events if e['status'] >= 500)\n    return errs / len(events)\n```"),
    ("diff_py_ctx_mgr", "a/io/writer.py", "Ensure file handle is closed on exception and flush before close",
     "```python\ndef write_lines(path, lines):\n    f = open(path, 'w')\n    for line in lines:\n        f.write(line + '\\n')\n    f.close()\n```"),
    ("diff_rust_deadlock", "a/src/transfer.rs", "Fix AB-BA lock-order deadlock by locking accounts in deterministic ascending ID order",
     "```rust\npub fn transfer(a: &Account, b: &Account, amt: i64) -> bool {\n    let mut ga = a.bal.lock().unwrap();\n    let mut gb = b.bal.lock().unwrap();\n    if *ga < amt { return false; }\n    *ga -= amt; *gb += amt; true\n}\n```"),
    ("diff_cpp_memcpy_overlap", "a/src/buf.cpp", "Fix UB on overlapping `memcpy` by switching to `memmove` and bounds-checking `n <= len`",
     "```cpp\n#include <cstring>\nvoid consume_prefix(char* buf, size_t& len, size_t n) {\n    std::memcpy(buf, buf + n, len - n);\n    len -= n;\n}\n```"),
    ("diff_ts_memleak_listener", "a/src/useResize.ts", "Return a cleanup function removing the `resize` event listener and debounce updates",
     "```ts\nimport { useEffect, useState } from 'react';\nexport function useWidth() {\n  const [w, setW] = useState(window.innerWidth);\n  useEffect(() => {\n    window.addEventListener('resize', () => setW(window.innerWidth));\n  }, []);\n  return w;\n}\n```"),
    ("diff_go_slice_append", "a/pkg/batch/split.go", "Avoid aliasing the caller's slice backing array by using full-slice expressions `s[i:end:end]`",
     "```go\nfunc chunks(s []int, size int) [][]int {\n    var out [][]int\n    for i := 0; i < len(s); i += size {\n        end := min(i+size, len(s))\n        out = append(out, s[i:end])\n    }\n    return out\n}\n```"),
    ("diff_py_regex_redos", "a/parse/email.py", "Eliminate catastrophic ReDoS backtracking regex and add max length guard",
     "```python\nimport re\nPAT = re.compile(r'^([a-zA-Z0-9]+)+@([a-zA-Z0-9]+)+\\.[a-z]{2,}$')\ndef is_valid(s: str) -> bool:\n    return bool(PAT.match(s))\n```"),
    ("diff_py_thread_join", "a/workers/runner.py", "Propagate worker exceptions to caller and join all threads in a `finally` block",
     "```python\nimport threading\ndef run_all(fns):\n    ts = [threading.Thread(target=f) for f in fns]\n    for t in ts: t.start()\n    for t in ts: t.join()\n```"),
    ("diff_rust_hasher_det", "a/src/hash.rs", "Replace non-deterministic `DefaultHasher` with a deterministic 64-bit FNV-1a hash so output is stable across runs",
     "```rust\nuse std::collections::hash_map::DefaultHasher;\nuse std::hash::{Hash, Hasher};\npub fn stable_key(s: &str) -> u64 {\n    let mut h = DefaultHasher::new();\n    s.hash(&mut h);\n    h.finish()\n}\n```"),
    ("diff_cpp_dangling_sv", "a/src/env.cpp", "Fix dangling `std::string_view` returned from temporary `std::string` by returning `std::string`",
     "```cpp\n#include <string>\n#include <string_view>\nstd::string_view make_url(const char* host, int port) {\n    std::string s = std::string(\"http://\") + host + \":\" + std::to_string(port);\n    return s;\n}\n```"),
    ("diff_ts_sort_mutate", "a/src/rank.ts", "Avoid mutating the input array in place and fix lexicographical numeric sort bug",
     "```ts\nexport function topScores(scores: number[], k: number): number[] {\n  return scores.sort().reverse().slice(0, k);\n}\n```"),
    ("diff_go_defer_loop", "a/pkg/io/concat.go", "Fix `defer f.Close()` inside loop leaking file descriptors until function return",
     "```go\nfunc concatFiles(paths []string, dst io.Writer) error {\n    for _, p := range paths {\n        f, err := os.Open(p)\n        if err != nil { return err }\n        defer f.Close()\n        if _, err := io.Copy(dst, f); err != nil { return err }\n    }\n    return nil\n}\n```"),
    ("diff_py_timezone", "a/time/expiry.py", "Switch from naive `datetime.utcnow()` to timezone-aware `datetime.now(timezone.utc)`",
     "```python\nfrom datetime import datetime, timedelta\ndef expires_at(seconds: int) -> str:\n    return (datetime.utcnow() + timedelta(seconds=seconds)).isoformat()\n```"),
    ("diff_py_deepcopy_perf", "a/cfg/merge.py", "Fix shallow copy aliasing nested dicts without mutating `base` or `override`",
     "```python\ndef merge_cfg(base: dict, override: dict) -> dict:\n    out = base.copy()\n    for k, v in override.items():\n        if isinstance(v, dict) and isinstance(out.get(k), dict):\n            out[k].update(v)\n        else:\n            out[k] = v\n    return out\n```"),
    ("diff_rust_option_ref", "a/src/cache.rs", "Avoid cloning the entire `Vec<u8>` on lookup by returning `Option<&[u8]>`",
     "```rust\nuse std::collections::HashMap;\npub fn lookup(m: &HashMap<String, Vec<u8>>, k: &str) -> Option<Vec<u8>> {\n    m.get(k).cloned()\n}\n```"),
    ("diff_cpp_float_accum", "a/src/stats.cpp", "Use Kahan compensated summation (or `double` accumulator) to prevent precision loss on large arrays",
     "```cpp\nfloat sum_f32(const float* a, size_t n) {\n    float s = 0.0f;\n    for (size_t i = 0; i < n; ++i) s += a[i];\n    return s;\n}\n```"),
    ("diff_sql_null_not_in", "a/sql/orphan.sql", "Fix the `NOT IN` NULL trap by rewriting with `NOT EXISTS`",
     "```sql\nSELECT c.id FROM customers c\nWHERE c.id NOT IN (SELECT o.customer_id FROM orders o);\n```"),
]

SQL_TASKS = [
    ("sql_funnel_conv", "Write a PostgreSQL query computing a 4-step signup funnel (`visit -> signup -> activate -> purchase`) within a 7-day window per user using CTEs and conditional aggregation."),
    ("sql_gap_island", "Write a PostgreSQL query using the gaps-and-islands pattern (`ROW_NUMBER()` difference) to find the longest consecutive active-day streak for each user in `daily_logins(user_id, login_date)`."),
    ("sql_recursive_org", "Write a PostgreSQL `WITH RECURSIVE` query over `employees(id, manager_id, name, salary)` computing each employee's reporting depth, full manager path, and total subtree headcount."),
    ("sql_dedup_latest", "Write a PostgreSQL `DELETE` statement using `ctid` and `ROW_NUMBER() OVER (PARTITION BY ...)` to deduplicate `events(event_id, payload, received_at)` keeping only the latest row per `event_id`."),
    ("sql_moving_median", "Write a PostgreSQL query computing a 14-day rolling p50, p95, and mean latency per `service` from `metrics(service, ts, latency_ms)`."),
    ("sql_sessionize", "Write a PostgreSQL query that groups clickstream events `clicks(user_id, ts, page)` into sessions where a gap > 30 minutes starts a new session, returning `(user_id, session_id, start_ts, end_ts, page_count)`."),
    ("sql_pivot_crosstab", "Write a PostgreSQL query pivoting quarterly revenue (`Q1`..`Q4`) and YoY growth by `product_line` using `FILTER (WHERE ...)` without requiring the `tablefunc` extension."),
    ("sql_jsonb_gin", "Design a PostgreSQL table storing flexible product attributes in `JSONB` with a `jsonb_path_ops` GIN index and an expression B-tree index on `(attrs->>'sku')`, plus a query leveraging both."),
    ("sql_partition_range", "Write PostgreSQL DDL creating a monthly range-partitioned `audit_logs` table with a default partition, local index on `(tenant_id, created_at)`, and retention detach command."),
    ("sql_queue_skip_locked", "Write a PostgreSQL job-queue claim query using `FOR UPDATE SKIP LOCKED` inside a CTE that atomically marks up to 10 pending jobs as `running` and returns their payloads."),
    ("sql_running_balance", "Write a PostgreSQL query computing running account balances with overdraft flags (`balance < 0`) ordered by `(account_id, posted_at, id)` using window frames."),
    ("sql_top_n_per_group", "Write a PostgreSQL query using `LATERAL` join (and compare with `DENSE_RANK()`) to fetch the top 3 highest-value orders per customer with their line-item counts."),
    ("sql_scd_type2", "Write a PostgreSQL `MERGE` / CTE pattern implementing Slowly Changing Dimension Type 2 (`valid_from`, `valid_to`, `is_current`) for `dim_customers`."),
    ("sql_anomaly_zscore", "Write a PostgreSQL query flagging hourly traffic anomalies where `req_count` exceeds 3 standard deviations above the 28-day same-hour-of-day baseline."),
    ("sql_overlap_bookings", "Write a PostgreSQL `EXCLUDE USING gist` constraint using `btree_gist` and `tstzrange` to guarantee zero overlapping room bookings for the same `room_id`."),
    ("sql_upsert_conflict", "Write a PostgreSQL `INSERT ... ON CONFLICT (sku, warehouse_id) DO UPDATE` query that atomically adjusts inventory only if `stock + EXCLUDED.delta >= 0`."),
    ("sql_explain_diag", "Given a PostgreSQL `EXPLAIN (ANALYZE, BUFFERS)` showing a `Seq Scan` with 2M rows filtered down to 40 rows on `(tenant_id, status, updated_at)`, explain the exact index order and write the `CREATE INDEX CONCURRENTLY` statement."),
    ("sql_cohort_ltv", "Write a PostgreSQL query computing cumulative 30/60/90-day LTV per acquisition channel cohort from `users(id, channel, signup_at)` and `payments(user_id, amount_cents, paid_at)`."),
    ("sql_graph_bfs", "Write a PostgreSQL recursive CTE finding the shortest path (up to 6 hops) between two nodes in `edges(src, dst)` with cycle prevention using `CYCLE` or path array checks."),
    ("sql_bucket_hist", "Write a PostgreSQL query using `width_bucket` to build a 10-bucket latency histogram with counts, percentages, and cumulative share."),
    ("sql_churn_reactivate", "Write a PostgreSQL query classifying monthly active users into `new`, `retained`, `resurrected`, and `churned` cohorts."),
    ("sql_inventory_fifo", "Write a PostgreSQL query matching outbound sales against inbound purchase lots in FIFO order using cumulative quantity window sums."),
    ("sql_rate_burst", "Write a PostgreSQL query over `api_logs(api_key, ts)` identifying any key that made >100 requests in any 60-second sliding `RANGE BETWEEN INTERVAL '60 seconds' PRECEDING AND CURRENT ROW` window."),
    ("sql_duckdb_parquet", "Write a DuckDB SQL query scanning partitioned Parquet files `s3://logs/dt=*/part-*.parquet`, filtering by date range, unnesting a JSON tags array, and exporting daily aggregates to Parquet."),
    ("sql_clickhouse_mv", "Write a ClickHouse `ReplacingMergeTree` table and `MATERIALIZED VIEW` aggregating real-time HTTP status counts per minute using `AggregatingMergeTree` and `countState`."),
    ("sql_sqlite_fts5", "Write SQLite DDL creating an `FTS5` virtual table synced via triggers (`AFTER INSERT/UPDATE/DELETE`) with a `docs` content table, plus a BM25-ranked search query with snippet highlighting."),
    ("sql_temporal_asof", "Write a PostgreSQL `LATERAL` AS-OF join matching each trade in `trades(symbol, ts, qty)` to the most recent FX rate in `fx_rates(currency, ts, rate)` at or before `trades.ts`."),
    ("sql_percent_rank", "Write a PostgreSQL query computing department salary deciles (`NTILE(10)`), `PERCENT_RANK()`, and gap to department median (`PERCENTILE_CONT(0.5)`)."),
    ("sql_rls_tenant", "Write PostgreSQL Row-Level Security (RLS) policies on `invoices(id, tenant_id, amount)` enforcing tenant isolation via `current_setting('app.tenant_id', true)::uuid`."),
    ("sql_lock_diag", "Write a PostgreSQL diagnostic query joining `pg_stat_activity` and `pg_locks` to display blocking PIDs, blocked PIDs, wait duration, and offending SQL statements."),
    ("sql_dedup_merge", "Write a PostgreSQL query to reconcile duplicate customer profiles sharing the same normalized email, reassigning foreign keys in `orders` before deleting duplicates inside one transaction."),
    ("sql_calendar_fill", "Write a PostgreSQL query using `generate_series` to zero-fill missing calendar days per `store_id` before computing a 7-day moving average of daily sales."),
    ("sql_basket_pairs", "Write a PostgreSQL market-basket query finding the top 20 co-occurring product pairs (`p1 < p2`) with support and lift metrics from `order_items(order_id, product_id)`."),
    ("sql_audit_trigger", "Write a generic PostgreSQL `AFTER INSERT OR UPDATE OR DELETE` trigger function in PL/pgSQL logging `to_jsonb(OLD)` and `to_jsonb(NEW)` diffs into `audit_log`."),
    ("sql_idempotent_webhook", "Design a PostgreSQL schema and upsert query for idempotent webhook delivery tracking with `next_attempt_at`, exponential backoff calculation in SQL, and dead-letter transition after 8 tries."),
]

TOOL_TASKS = [
    ("tool_refactor_rename", "You have tools `grep(pattern, path)`, `read_file(path, start, end)`, `edit_file(path, old, new)`, `run_cmd(cmd)`. Task: Rename `max_retries` to `retry_limit` across `src/client/` and run `pytest tests/test_client.py`. Emit a JSON array of the exact sequential tool calls."),
    ("tool_debug_502", "You have tools `k8s_logs(pod, tail)`, `k8s_describe(pod)`, `prom_query(expr)`, `read_file(path)`. Task: Investigate 502 Bad Gateway spikes on `payments-api` in namespace `prod`. Output a JSON array of diagnostic tool calls."),
    ("tool_git_bisect", "You have tools `run_cmd(cmd)`, `read_file(path, start, end)`, `create_issue(title, body, labels)`. Task: Run `git bisect` between `v2.1.0` and `HEAD` using `pytest tests/test_auth.py` to find the regressing commit. Output a JSON array of tool calls."),
    ("tool_db_slow", "You have tools `pg_query(sql)`, `read_file(path)`, `apply_patch(path, diff)`. Task: Check top 5 slow queries in `pg_stat_statements`, inspect `migrations/014_orders.sql`, and add a missing index. Output a JSON array of tool calls."),
    ("tool_ci_flake", "You have tools `gh_run_logs(run_id)`, `read_file(path, start, end)`, `edit_file(path, old, new)`, `run_cmd(cmd)`. Task: Fetch failed CI logs for run `918273`, inspect the flaky timeout in `tests/e2e/login.spec.ts`, and re-run it 5 times. Emit a JSON array of tool calls."),
    ("tool_sec_audit", "You have tools `grep(pattern, path)`, `run_cmd(cmd)`, `read_file(path)`. Task: Audit a Node.js repo for hardcoded secrets, outdated CVEs via `npm audit --json`, and `eval(` usage. Output a JSON array of tool calls."),
    ("tool_docker_size", "You have tools `read_file(path)`, `run_cmd(cmd)`, `edit_file(path, old, new)`. Task: Inspect `Dockerfile`, measure image layer sizes, and convert it to a multi-stage slim build. Emit a JSON array of tool calls."),
    ("tool_perf_profile", "You have tools `run_cmd(cmd)`, `read_file(path, start, end)`, `apply_patch(path, diff)`. Task: Profile `scripts/ingest.py` with `cProfile`, inspect the hottest function, and apply a patch. Emit a JSON array of tool calls."),
    ("tool_openapi_webhooks", "Output a strict JSON OpenAPI 3.1 schema for `POST /v1/webhooks` (register URL, events array, secret) and `GET /v1/webhooks/{id}/deliveries` with cursor pagination."),
    ("tool_mcp_schema", "Output a strict JSON MCP tool definition array for 3 database tools: `list_tables(schema)`, `describe_table(schema, table)`, and `run_readonly_sql(sql, limit)` with complete JSON Schema `inputSchema`."),
    ("tool_github_action", "Output a clean JSON representation of a CI workflow plan with stages `lint`, `unit_test`, `build_matrix` (ubuntu/macos, python 3.11/3.12), and `publish` with explicit `needs` dependencies."),
    ("tool_terraform_plan", "You have tools `tf_plan(dir)`, `read_file(path)`, `edit_file(path, old, new)`. Task: Fix a drift in `infra/vpc/main.tf` where CIDR block changed and verify zero destructive replacements. Output a JSON array of tool calls."),
    ("tool_incident_triage", "Output a structured JSON incident report template filled for a realistic Redis OOM eviction incident: `{incident_id, severity, root_cause, timeline, mitigations, action_items}`."),
    ("tool_rust_clippy", "You have tools `run_cmd(cmd)`, `read_file(path, start, end)`, `edit_file(path, old, new)`. Task: Run `cargo clippy --all-targets -- -D warnings`, inspect warnings in `src/net/pool.rs`, fix them, and re-run `cargo test`. Output a JSON array of tool calls."),
    ("tool_cuda_oom", "You have tools `run_cmd(cmd)`, `read_file(path, start, end)`, `edit_file(path, old, new)`. Task: Check GPU VRAM usage with `nvidia-smi`, inspect `train.py` batch size and grad accumulation, reduce microbatch from 32 to 8 with `grad_accum=4`, and re-launch. Output a JSON array of tool calls."),
    ("tool_sql_migration", "You have tools `read_file(path)`, `write_file(path, content)`, `run_cmd(cmd)`. Task: Create forward and rollback migration files `0024_add_api_keys.up.sql` and `.down.sql` and validate them against a test DB. Emit a JSON array of tool calls."),
    ("tool_k8s_hpa", "Output a strict JSON Kubernetes `HorizontalPodAutoscaler` (`autoscaling/v2`) manifest scaling `worker-deploy` from 2 to 20 replicas on 70% CPU and custom metric `queue_depth_per_pod=50`."),
    ("tool_jsonschema_cfg", "Output a strict JSON Schema (Draft 2020-12) validating an LLM inference server config with `model_path`, `context_length` (power of 2 or 1024..262144), `quant` enum, `vram_cap_mib`, and `speculative` object."),
    ("tool_pr_review", "Output a structured JSON code-review response `{summary, verdict, comments: [{file, line, severity, issue, suggestion}]}` for a PR that introduced an unindexed foreign key and swallowed an exception."),
    ("tool_benchmark_spec", "Output a strict JSON benchmark suite manifest defining 6 coding evaluation tasks with `{id, language, prompt_file, max_tokens, temperature, timeout_s, grading_cmd}`."),
    ("tool_agent_loop_1", "You have tools `list_dir(path)`, `grep(pattern, path)`, `read_file(path, start, end)`, `edit_file(path, old, new)`, `run_tests(pattern)`. User: 'Fix the timezone bug in `billing/scheduler.py` where daily jobs run 1 hour off during DST.' Output a JSON array of tool calls."),
    ("tool_agent_loop_2", "You have tools `grep(pattern, path)`, `read_file(path, start, end)`, `apply_patch(path, diff)`, `run_cmd(cmd)`. User: 'Add `--json` output flag to `cli/status.go` and add a unit test.' Output a JSON array of tool calls."),
    ("tool_agent_loop_3", "You have tools `read_file(path)`, `grep(pattern, path)`, `edit_file(path, old, new)`, `run_cmd(cmd)`. User: 'Update `Cargo.toml` to enable `serde/derive` feature and derive `Serialize` on `MetricsSnapshot` in `src/metrics.rs`.' Output a JSON array of tool calls."),
    ("tool_agent_loop_4", "You have tools `read_file(path)`, `write_file(path, content)`, `run_cmd(cmd)`. User: 'Generate a minimal `pyproject.toml` with `ruff` and `pytest` config and run both.' Output a JSON array of tool calls."),
    ("tool_agent_loop_5", "You have tools `grep(pattern, path)`, `read_file(path, start, end)`, `edit_file(path, old, new)`, `run_cmd(cmd)`. User: 'Replace all calls to deprecated `os.popen` in `tools/` with `subprocess.run` and verify with `pytest`.' Output a JSON array of tool calls."),
    ("tool_agent_loop_6", "You have tools `run_cmd(cmd)`, `read_file(path)`, `edit_file(path, old, new)`. User: 'Check why `nginx.conf` fails `nginx -t` and fix the upstream syntax error.' Output a JSON array of tool calls."),
    ("tool_agent_loop_7", "You have tools `grep(pattern, path)`, `read_file(path, start, end)`, `apply_patch(path, diff)`, `run_cmd(cmd)`. User: 'Add rate-limit headers `X-RateLimit-Remaining` and `X-RateLimit-Reset` to `middleware/ratelimit.ts`.' Output a JSON array of tool calls."),
    ("tool_agent_loop_8", "You have tools `read_file(path)`, `grep(pattern, path)`, `edit_file(path, old, new)`, `run_cmd(cmd)`. User: 'Fix the CMakeLists.txt linker error `undefined reference to pthread_create` and rebuild.' Output a JSON array of tool calls."),
    ("tool_agent_loop_9", "You have tools `run_cmd(cmd)`, `read_file(path, start, end)`, `edit_file(path, old, new)`. User: 'Run `mypy src/`, fix the `Optional[str]` attribute error in `src/auth/jwt.py`, and re-verify.' Output a JSON array of tool calls."),
    ("tool_agent_loop_10", "You have tools `grep(pattern, path)`, `read_file(path, start, end)`, `apply_patch(path, diff)`, `run_cmd(cmd)`. User: 'Make `scripts/export.py` exit with code 2 when `--out` already exists unless `--force` is passed.' Output a JSON array of tool calls."),
    ("tool_graphql_schema", "Output a JSON introspection-style descriptor for a GraphQL API with types `Repository`, `PullRequest`, `CheckRun`, and mutations `mergePullRequest` and `rerunCheck`."),
    ("tool_otel_span", "Output a strict JSON OpenTelemetry trace payload containing a parent HTTP span and 2 child spans (Redis cache miss + PostgreSQL query) with realistic attributes and timestamps."),
    ("tool_iam_policy", "Output a least-privilege JSON IAM policy allowing a backup worker to read/write only `s3://prod-backups/db/*`, use a specific KMS key for encrypt/decrypt, and push CloudWatch metrics."),
    ("tool_alert_rules", "Output a JSON array of 4 Prometheus alerting rules covering high 5xx error rate, p99 latency > 500ms, disk usage > 85%, and consumer lag > 10000."),
    ("tool_eslint_flat", "Output a strict JSON rule-override config for TypeScript + React enforcing `no-floating-promises`, `consistent-type-imports`, and `exhaustive-deps`."),
    ("tool_dep_graph", "Output a JSON dependency resolution plan for upgrading `fastapi`, `pydantic`, and `uvicorn` with lockfile hash verification steps and rollback commands."),
    ("tool_eval_rubric", "Output a strict JSON rubric for automated grading of a coding agent's PR patch across `correctness`, `tests_pass`, `diff_minimality`, `security`, and `performance`."),
    ("tool_sbom_mini", "Output a compact CycloneDX 1.5 JSON SBOM snippet for a Python service with 3 pinned dependencies (`httpx`, `orjson`, `uvicorn`) including `purl` and SHA-256 hashes."),
    ("tool_feature_flags", "Output a strict JSON feature-flag evaluation ruleset supporting percentage rollouts, user-ID allowlists, and environment overrides with schema version."),
    ("tool_log_parser_spec", "Output a JSON configuration defining regex extraction rules, severity mapping, and PII redaction fields for an ingestion pipeline."),
]

MULTITURN_TASKS = [
    ("mt_py_asyncio_loop", "Turn 1 User: My pytest async test fails with `RuntimeError: Event loop is closed` on the second test.\nTurn 1 Assistant: Show me the fixture and client setup.\nTurn 2 User: I created `client = httpx.AsyncClient()` at module scope and reused it across `@pytest.mark.asyncio` tests.\nExplain the exact root cause and write the fixed async pytest fixture."),
    ("mt_rust_borrow", "Turn 1 User: Rust compiler says `cannot borrow *self as mutable because it is also borrowed as immutable` in my cache lookup.\nTurn 1 Assistant: Paste the method.\nTurn 2 User:\n```rust\nfn get_or_load(&mut self, k: &str) -> &str {\n    if let Some(v) = self.map.get(k) { return v; }\n    let v = load_from_disk(k);\n    self.map.insert(k.to_string(), v);\n    self.map.get(k).unwrap()\n}\n```\nExplain why NLL rejects this and give the clean idiomatic fix using `Entry` API."),
    ("mt_cpp_segfault", "Turn 1 User: ASan reports `heap-use-after-free` in our callback dispatcher.\nTurn 1 Assistant: How are callbacks stored and invoked?\nTurn 2 User: Inside `notify()`, we iterate `for (auto& cb : listeners_) cb(ev);`, and one listener calls `unsubscribe(id)` which calls `listeners_.erase(...)`.\nExplain the bug and write the safe snapshot or deferred-erase fix in C++17."),
    ("mt_cuda_illegal_mem", "Turn 1 User: `compute-sanitizer` reports `Invalid __global__ read of size 16` in my vectorized `float4` kernel.\nTurn 1 Assistant: What pointer and element count are you passing?\nTurn 2 User: `x` is a slice `&buf[1]` (4-byte aligned, not 16-byte aligned) and `n = 1003`.\nExplain both bugs (alignment + tail OOB) and show the safe fixed CUDA kernel."),
    ("mt_sql_deadlock", "Turn 1 User: Postgres logs `ERROR: deadlock detected` between two concurrent `UPDATE inventory` transactions.\nTurn 1 Assistant: What order do they lock rows?\nTurn 2 User: Each checkout updates `sku_id`s in the order they appear in the user's shopping cart JSON array.\nExplain why this deadlocks and show the exact SQL + application fix."),
    ("mt_go_race_loop", "Turn 1 User: `go test -race` flags a data race in our parallel fetcher on Go 1.21.\nTurn 1 Assistant: Paste the loop.\nTurn 2 User:\n```go\nvar results []Result\nvar wg sync.WaitGroup\nfor _, url := range urls {\n    wg.Add(1)\n    go func() { defer wg.Done(); r := fetch(url); results = append(results, r) }()\n}\nwg.Wait()\n```\nIdentify ALL races in this snippet and write the clean race-free version using pre-allocated indexed slice."),
    ("mt_ts_stale_closure", "Turn 1 User: My `setInterval` inside `useEffect` always logs `count = 0` even after clicking increment.\nTurn 1 Assistant: What is in your dependency array?\nTurn 2 User: `useEffect(() => { const id = setInterval(() => console.log(count), 1000); return () => clearInterval(id); }, []);`\nExplain stale closures in React and show both the `useRef` fix and functional updater pattern."),
    ("mt_py_pickle_mp", "Turn 1 User: `multiprocessing.Pool` crashes on macOS/Windows with `AttributeError: Can't pickle local object`.\nTurn 1 Assistant: How are you submitting the worker function?\nTurn 2 User: I passed a `lambda x: transform(x, cfg)` to `pool.map`.\nExplain why `spawn` requires top-level picklable callables and show the clean `functools.partial` or initializer fix."),
    ("mt_docker_signal", "Turn 1 User: Our container always takes 10 seconds to stop and gets SIGKILLed instead of shutting down gracefully.\nTurn 1 Assistant: Show your `Dockerfile` CMD line.\nTurn 2 User: `CMD python3 app.py --port 8080`\nExplain shell-form PID 1 signal swallowing and provide the exact exec-form fix + Python `signal` handler."),
    ("mt_git_rebase_conflict", "Turn 1 User: `git pull --rebase origin main` stopped with a conflict in `config.toml` and `src/lib.rs`, and I want to keep `origin/main`'s `config.toml` while merging `src/lib.rs`.\nTurn 1 Assistant: Note that during rebase, `ours` and `theirs` are flipped relative to merge!\nTurn 2 User: Give me the exact safe git commands to resolve both and verify before `git rebase --continue`."),
    ("mt_py_oom_pandas", "Turn 1 User: Loading a 2.5 GB CSV with `pd.read_csv` eats 14 GB RAM and gets OOM-killed.\nTurn 1 Assistant: What are the column types?\nTurn 2 User: 12 string ID columns with low cardinality, 8 float columns, and 1 timestamp.\nExplain why pandas inflates object strings 5x and write the low-RAM streaming/chunked or typed `pyarrow`/`category` fix."),
    ("mt_rust_tokio_block", "Turn 1 User: Our Tokio server stalls all HTTP requests whenever a background compression job runs.\nTurn 1 Assistant: How do you invoke the compressor?\nTurn 2 User: Directly inside `async fn handle()` with `zstd::encode_all(...)`.\nExplain why blocking the Tokio executor starves tasks and write the `tokio::task::spawn_blocking` + bounded semaphore fix."),
    ("mt_cpp_abi_odr", "Turn 1 User: Our C++ binary compiles fine but crashes with corrupt struct fields across `.cu` and `.cpp` translation units.\nTurn 1 Assistant: Check `#ifdef` guards in the shared header.\nTurn 2 User: `config.hpp` has `#ifdef USE_FAST_MATH` adding an extra `float` member, and only `.cu` files pass `-DUSE_FAST_MATH`.\nExplain the ODR violation and how to fix it permanently with `static_assert` and build-flag unification."),
    ("mt_pg_bloat", "Turn 1 User: Our 50K-row Postgres table grew to 18 GB on disk and `SELECT COUNT(*)` takes 6 seconds.\nTurn 1 Assistant: Check `n_dead_tup` and long-running idle transactions.\nTurn 2 User: `pg_stat_activity` shows an `idle in transaction` session open for 11 days, and autovacuum can't reclaim dead tuples.\nExplain MVCC `xmin` horizon pinning and give the exact SQL commands to fix and prevent it (`idle_in_transaction_session_timeout`)."),
    ("mt_k8s_crashloop", "Turn 1 User: Pod is in `CrashLoopBackOff` with exit code `137`.\nTurn 1 Assistant: Exit 137 = 128 + 9 (SIGKILL), usually OOMKilled.\nTurn 2 User: Confirmed `Reason: OOMKilled`. Container limit is 512Mi, Python app uses 480Mi RSS and spikes on startup.\nExplain cgroup memory accounting and give concrete memory cap + probe tuning fixes."),
    ("mt_ssl_cert", "Turn 1 User: Python `requests.get` fails in our corporate Linux container with `SSLCertVerificationError: unable to get local issuer certificate`.\nTurn 1 Assistant: Does `curl` work or fail too?\nTurn 2 User: `curl` works because `/etc/ssl/certs/ca-certificates.crt` has the corporate CA, but `requests` uses `certifi`.\nExplain why and show the clean `REQUESTS_CA_BUNDLE` / `SSL_CERT_FILE` fix without disabling TLS verification (`verify=False`)."),
    ("mt_py_unicode_csv", "Turn 1 User: `csv.DictReader` throws `KeyError: 'id'` on a CSV exported from Excel even though the first column header is `id`.\nTurn 1 Assistant: Check `repr(reader.fieldnames[0])`.\nTurn 2 User: It prints `'\\ufeffid'`!\nExplain UTF-8 BOM and show the one-line `encoding='utf-8-sig'` fix."),
    ("mt_js_float_id", "Turn 1 User: Frontend sends snowflake ID `7294810293847192837` from JSON API, and backend gets `7294810293847193000`.\nTurn 1 Assistant: IEEE-754 double precision stops being exact at `2^53 - 1` (`9007199254740991`).\nTurn 2 User: Show how to fix both the API schema (stringified 64-bit IDs) and TypeScript client parsing cleanly."),
    ("mt_cuda_nccl_hang", "Turn 1 User: Distributed PyTorch job hangs indefinitely at `dist.all_reduce` on step 42.\nTurn 1 Assistant: Could one rank have taken an early-return branch?\nTurn 2 User: Yes! Rank 3 skipped an empty microbatch with `continue` before calling `backward()`.\nExplain collective rank mismatch deadlocks and show the exact fix using `all_reduce` on a validity flag or dummy zero loss."),
    ("mt_py_torch_leak", "Turn 1 User: GPU VRAM grows by 150 MiB every training step until OOM at step 60.\nTurn 1 Assistant: Are you accumulating `loss` into a Python list or running total?\nTurn 2 User: `total_loss += loss` inside the batch loop!\nExplain why accumulating a tensor with `grad_fn` retains the entire autograd graph and show the `.item()` / `.detach()` fix."),
    ("mt_rust_lifetime_async", "Turn 1 User: `tokio::spawn` rejects my async block with `borrowed data escapes outside of method`.\nTurn 1 Assistant: `tokio::spawn` requires `'static` futures.\nTurn 2 User: I need to read `self.config` and `self.db_pool` inside the spawned task.\nShow the idiomatic `Arc::clone` pattern before `tokio::spawn(async move { ... })`."),
    ("mt_go_context_cancel", "Turn 1 User: Downstream gRPC call keeps failing with `context canceled` even though the background audit write should finish after the HTTP response is sent.\nTurn 1 Assistant: Are you passing `r.Context()` to the background goroutine?\nTurn 2 User: Yes!\nExplain why `r.Context()` cancels when the handler returns and show the Go 1.21 `context.WithoutCancel(r.Context())` + timeout fix."),
    ("mt_sql_tz_dst", "Turn 1 User: Daily revenue report double-counts or misses 1 hour twice a year.\nTurn 1 Assistant: What column type and grouping expression are you using?\nTurn 2 User: `TIMESTAMP WITHOUT TIME ZONE` and `DATE_TRUNC('day', created_at)`.\nExplain why `TIMESTAMPTZ` + `AT TIME ZONE` fixes DST ambiguity and write the exact migration and query."),
    ("mt_py_import_cycle", "Turn 1 User: `ImportError: cannot import name 'UserService' from partially initialized module`.\nTurn 1 Assistant: Are you importing `UserService` only for type hints in `models.py`?\nTurn 2 User: Yes, only in function signatures!\nShow the exact `from __future__ import annotations` + `if TYPE_CHECKING:` fix."),
    ("mt_bash_pipefail", "Turn 1 User: Our backup script reported `SUCCESS` even though `pg_dump` failed with permission denied.\nTurn 1 Assistant: Did you pipe `pg_dump | gzip > out.sql.gz`?\nTurn 2 User: Yes, and only `set -e` was enabled.\nExplain why `gzip` masked `pg_dump`'s exit code and show `set -euo pipefail` + `${PIPESTATUS[@]}` handling."),
    ("mt_ts_zod_env", "Turn 1 User: Production crashed at runtime because `PORT` was parsed as string `'8080'` and `PORT + 1` became `'80801'`.\nTurn 1 Assistant: `process.env` values are always `string | undefined`.\nTurn 2 User: Write a strict startup env parser in TypeScript that coerces/validates `PORT`, `WORKERS`, `DEBUG`, and `DATABASE_URL` and fails fast with a clear summary."),
    ("mt_cpp_move_const", "Turn 1 User: Moving a large `std::vector` into our job queue still triggers a full heap copy.\nTurn 1 Assistant: Check the parameter type of `std::move`.\nTurn 2 User: `const std::vector<int> data = build(); queue.push(std::move(data));`\nExplain why `std::move` on a `const` object silently invokes the copy constructor and show the fix."),
    ("mt_cuda_bank_conflict", "Turn 1 User: Nsight Compute shows 32-way shared memory bank conflicts in our matrix transpose kernel.\nTurn 1 Assistant: What is your shared memory tile shape?\nTurn 2 User: `__shared__ float tile[32][32];` accessed column-wise `tile[threadIdx.x][threadIdx.y]`.\nExplain the 32-bank stride collision and show the `[32][33]` padding (or XOR swizzle) fix."),
    ("mt_py_logging_dup", "Turn 1 User: Every log line is printed twice in our FastAPI app.\nTurn 1 Assistant: Did you attach a `StreamHandler` to both a child logger and the root logger?\nTurn 2 User: Yes, `logger.addHandler(...)` while uvicorn also configures root.\nExplain `logger.propagate` and show the clean single-handler configuration."),
    ("mt_rust_cargo_feat", "Turn 1 User: `cargo check` works on its own, but fails when workspace member B enables an optional feature on shared crate A.\nTurn 1 Assistant: Cargo features must be strictly additive!\nTurn 2 User: Crate A has mutually exclusive `sync` and `async` features.\nExplain why Cargo feature unification breaks mutually exclusive features and how to refactor the API cleanly."),
    ("mt_go_nil_iface", "Turn 1 User: `if err != nil` is true in Go even though the function returned a `nil` `*MyError`!\nTurn 1 Assistant: Classic typed-nil interface trap.\nTurn 2 User: Show the exact buggy code, explain `(type, value)` interface internals, and give the clean fix returning untyped `nil`."),
    ("mt_py_gil_cpu", "Turn 1 User: Spawning 8 Python threads to hash 10,000 files is slower than 1 thread.\nTurn 1 Assistant: Is the workload pure Python CPU or C-extension I/O?\nTurn 2 User: Pure Python regex parsing + JSON encoding on each file.\nExplain GIL contention and refactor it cleanly using `concurrent.futures.ProcessPoolExecutor` with chunked submission."),
    ("mt_sql_index_unused", "Turn 1 User: Postgres ignores my B-tree index on `email` when running `WHERE LOWER(email) = 'a@b.com'`.\nTurn 1 Assistant: Functional expressions prevent direct B-tree lookup unless indexed.\nTurn 2 User: Show both the functional index `CREATE INDEX ON users (LOWER(email))` and the `citext` alternative with pros/cons."),
    ("mt_ts_promise_all", "Turn 1 User: `Promise.all(batch.map(send))` aborted and lost track of which 47 of 50 notifications succeeded when 1 timed out.\nTurn 1 Assistant: Use `Promise.allSettled`!\nTurn 2 User: Write a typed TypeScript helper `partitionSettled<T>(results)` returning `{ fulfilled: T[], rejected: { index: number, reason: unknown }[] }`."),
    ("mt_cpp_false_sharing", "Turn 1 User: Scaling our 8-thread counter benchmark from 1 to 8 threads made it 4x slower!\nTurn 1 Assistant: Are per-thread counters stored in an adjacent `std::atomic<uint64_t> counts[8]` array?\nTurn 2 User: Yes!\nExplain 64-byte L1 cache-line MESI invalidation (false sharing) and write the `alignas(64)` padded struct fix."),
    ("mt_py_dict_order_eq", "Turn 1 User: Our cache key `hash(json.dumps(params))` misses even when two dicts have identical keys and values.\nTurn 1 Assistant: Dict insertion order differs across callers, and Python's `hash()` is salted per process!\nTurn 2 User: Write a deterministic canonical cache-key function using `json.dumps(..., sort_keys=True, separators=(',', ':'))` + `hashlib.blake2b`."),
    ("mt_cuda_tf32_drift", "Turn 1 User: Matrix multiply results on Ampere/Blackwell differ by `1e-3` from FP32 CPU reference.\nTurn 1 Assistant: cuBLAS / PyTorch defaults to TF32 on `fp32` matmuls.\nTurn 2 User: Explain TF32's 10-bit mantissa vs FP32's 23-bit mantissa and show how to control `torch.backends.cuda.matmul.allow_tf32` and `set_float32_matmul_precision`."),
    ("mt_rust_drop_order", "Turn 1 User: My struct holding a memory-mapped buffer and a slice/handle referencing it panics on drop.\nTurn 1 Assistant: Rust drops struct fields in declaration order (top to bottom).\nTurn 2 User: Show how field declaration order (or `ManuallyDrop`) guarantees child handles drop before the owning resource."),
    ("mt_go_json_num", "Turn 1 User: `json.Unmarshal` into `map[string]any` turns my `int64` user IDs into scientific notation floats `1.234567e+18`.\nTurn 1 Assistant: Go decodes untyped JSON numbers into `float64` by default.\nTurn 2 User: Show the `dec.UseNumber()` + `json.Number` fix with typed conversion."),
    ("mt_py_subproc_deadlock", "Turn 1 User: `proc = subprocess.Popen(..., stdout=PIPE, stderr=PIPE); proc.wait()` hangs forever on large output.\nTurn 1 Assistant: OS pipe buffer (64 KiB) fills up and blocks the child while parent waits.\nTurn 2 User: Explain the deadlock and show both `proc.communicate(timeout=...)` and streaming-reader fixes."),
]

REASONING_TASKS = [
    ("think_gpu_bw", "An RTX 5070 Ti has 896 GB/s GDDR7 memory bandwidth and 3.1B active parameters per token in 4-bit (0.5625 bytes/param including scales). Compute the exact memory-bandwidth ceiling in tokens/sec for batch=1 decode and explain how speculative decoding with E[acc]=5.0 shifts arithmetic intensity."),
    ("think_kv_mem", "Calculate the exact KV cache memory in MiB for a 40-layer GQA model (10 full-attention layers with 2 KV heads, head_dim=256, 30 recurrent layers with constant state) at 262,144 context length in BF16 vs INT4+FP16 scales (group size 32)."),
    ("think_spec_speedup", "A target model takes 12.0 ms for a 1-token step and 15.5 ms to verify a K=8 block. A drafter takes 2.2 ms to propose 7 tokens and achieves mean accepted length E[acc]=5.2. Compute the exact baseline TPS, speculative TPS, and net speedup ratio."),
    ("think_bsearch_inv", "Prove the loop invariant for lower-bound binary search (`lo < hi`, `mid = lo + (hi - lo) // 2`) and explain why `hi = len(a)` (half-open `[lo, hi)`) eliminates off-by-one bugs."),
    ("think_amortized_vec", "Prove using the potential method that dynamic array doubling (`cap *= 2`) has O(1) amortized push cost, and calculate the exact worst-case vs amortized copy count for `N = 1024` pushes."),
    ("think_raft_split", "In Raft consensus with 5 nodes, trace what happens if a network partition splits the cluster into `{A, B}` and `{C, D, E}` while A was the leader with uncommitted log entry #7. Why can't A commit #7, and what happens when the partition heals?"),
    ("think_lockfree_aba", "Explain the ABA problem in a lock-free Treiber stack using 64-bit `CAS`, walk through an exact 3-thread interleaving that corrupts the free list, and explain how tagged pointers or hazard pointers prevent it."),
    ("think_cache_tile", "For a matrix multiplication `C[M,N] = A[M,K] * B[K,N]` in FP32 on a CPU with 32 KiB L1d cache (64B lines), derive the optimal square tile size `T` so three `T x T` tiles fit in L1d and compute the reduction in DRAM traffic."),
    ("think_bloom_opt", "Given `n = 1,000,000` keys and desired false-positive rate `p = 0.01`, calculate the optimal Bloom filter size in bits/MiB (`m = -n ln(p) / (ln 2)^2`) and optimal number of hash functions `k = (m/n) ln 2`."),
    ("think_consistent_std", "In consistent hashing with `N = 10` servers and `V = 100` virtual nodes per server, explain why the standard deviation of key load scales as `1 / sqrt(V)` and compute the approximate load imbalance percentage."),
    ("think_tcp_bdp", "A 10 Gbps link between Singapore and Frankfurt has 160 ms RTT. Calculate the Bandwidth-Delay Product (BDP) in MiB and explain why a default 64 KiB TCP receive window caps throughput to ~3.2 Mbps."),
    ("think_mvcc_si", "Demonstrate a write-skew anomaly under PostgreSQL `REPEATABLE READ` (Snapshot Isolation) with two doctors on call, and explain how `SERIALIZABLE` (SSI) or `SELECT ... FOR UPDATE` prevents it."),
    ("think_q4_quant_err", "Compare symmetric Q4_0 (`round(x / scale)` in `[-8, 7]`) vs asymmetric Q4_1 quantization for a Gaussian weight block `N(0, 1)` of 32 elements. Compute the approximate quantization step size and SNR in dB."),
    ("think_rope_extrap", "Explain mathematically how RoPE encodes relative position `m - n` in `q_m^T k_n`, and why increasing `rope_theta` from `10,000` to `10,000,000` (ABF) extends effective context length to 256K."),
    ("think_gqa_arith", "Compare KV bandwidth per decode token between MHA (16 Q, 16 KV), GQA (16 Q, 2 KV), and MQA (16 Q, 1 KV) at seq_len=65536, head_dim=128, BF16. Show the exact bytes read per layer."),
    ("think_lsm_write_amp", "Compare leveled compaction (size ratio T=10, L=4 levels) vs size-tiered compaction in an LSM-tree: derive write amplification, read amplification, and space amplification for both."),
    ("think_wal_fsync", "Explain how group commit in a database WAL amortizes `fsync()` latency (e.g., 1.5 ms NVMe flush) from ~660 tx/s to >50,000 tx/s without sacrificing ACID durability."),
    ("think_simd_align", "Explain why unaligned 256-bit AVX2 loads crossing a 64-byte cache-line boundary incur a split-load penalty, and calculate what fraction of random 32-byte loads cross a 64-byte boundary."),
    ("think_hash_birthday", "Using the birthday approximation `p ≈ k^2 / (2N)`, calculate how many keys cause a 1% collision probability with 32-bit, 64-bit, and 128-bit hashes."),
    ("think_radix_vs_qsort", "Compare 8-bit LSD radix sort vs `std::sort` on `N = 10,000,000` random `uint32_t` keys: calculate the number of passes, bytes moved, and why radix sort beats O(N log N) comparison sorts."),
    ("think_async_backpress", "Explain how an unbounded channel between a 100k msg/s producer and a 20k msg/s consumer causes OOM, and design a bounded backpressure + load-shedding strategy with exact queue sizing for 200 ms burst absorption."),
    ("think_crc_vs_sha", "Compare CRC32C (hardware `crc32q`) vs SHA-256 for WAL frame integrity: compare throughput (GB/s), burst error detection, and why CRC32C cannot defend against malicious tampering."),
    ("think_branch_pred", "Explain why sorting an array before summing elements `> 128` speeds up a naive branchy loop by 3-5x on modern CPUs, and show how a branchless `cmov` or SIMD mask eliminates the dependency on sortedness."),
    ("think_memory_order", "Compare `memory_order_relaxed`, `acquire/release`, and `seq_cst` on x86-64 vs ARM64. Why does an SPSC ring buffer only need `acquire` on load and `release` on store, and what fails if you use `relaxed`?"),
    ("think_token_bucket_math", "A token bucket has refill rate `r = 50 req/s` and burst capacity `B = 200`. What is the maximum number of requests allowed in a `3.0 s` window, and how long must a burst of 200 wait before another 100 requests succeed?"),
    ("think_btree_fanout", "A PostgreSQL 8 KiB B-tree page holds 8-byte keys + 6-byte tuple pointers (~16 bytes/entry at 70% fill). Calculate the fanout per internal node and maximum rows addressable in a 3-level vs 4-level B-tree."),
    ("think_flash_attn_mem", "Derive the SRAM vs HBM memory traffic of standard attention (`O(N^2)` HBM) vs FlashAttention (`O(N^2 d^2 / M)` HBM) for `N = 4096, d = 128, M = 100 KiB`."),
    ("think_gc_pause", "Explain the tri-color mark-and-sweep invariant in concurrent garbage collectors and why a write barrier (Dijkstra or Yuasa) is mandatory to prevent collecting a live object."),
    ("think_tls_handshake", "Compare TLS 1.2 (2-RTT) vs TLS 1.3 (1-RTT and 0-RTT) handshakes, and explain why 0-RTT early data is vulnerable to replay attacks and must only be used for idempotent requests."),
    ("think_skip_list", "Analyze expected search time and pointer memory overhead of a skip list with promotion probability `p = 1/4` vs `p = 1/2` for `N = 1,000,000` elements."),
    ("think_moe_routing", "In a Mixture-of-Experts layer with 256 experts and top-8 routing, calculate the expected number of unique experts activated when verifying a speculative block of `T = 8` tokens under uniform vs skewed Zipfian routing."),
    ("think_fp8_e4m3", "Compare FP8 E4M3 (max 448, 3 mantissa bits) vs E5M2 (max 57344, 2 mantissa bits): explain why E4M3 is preferred for forward weights/activations while E5M2 is preferred for gradients."),
    ("think_docker_overlay", "Explain how Linux OverlayFS copy-up works in Docker containers and why `RUN chmod -R 777 /large_dir` in a new layer doubles image size."),
    ("think_epoll_et", "Compare Linux `epoll` level-triggered (LT) vs edge-triggered (ET) modes. Why must ET sockets be non-blocking and drained until `EAGAIN`, and what starvation hazard exists if one socket sends continuously?"),
    ("think_regex_nfa_dfa", "Explain why backtracking regex engines (PCRE/Python `re`) can take `O(2^n)` time on `(a+)+b` while Thompson NFA / RE2 guarantees `O(m * n)` time."),
    ("think_paxos_quorum", "Prove why any two majority quorums of size `floor(N/2) + 1` in a cluster of `N` nodes must intersect in at least one node, and explain how flexible quorums (`R + W > N`) generalize this."),
    ("think_hll_error", "Explain how HyperLogLog estimates cardinality using `m = 2^14 = 16384` registers (12 KiB at 6 bits/reg) and compute its theoretical standard error `1.04 / sqrt(m)`."),
    ("think_cuda_occupancy", "A kernel uses 64 registers/thread, 16 KiB shared memory/block, and 256 threads/block on an SM with 65536 registers, 100 KiB SMEM, max 48 warps/SM, and max 16 blocks/SM. Compute max active blocks/SM, active warps/SM, occupancy %, and limiting resource."),
    ("think_zero_copy_io", "Trace the exact data copies and context switches in `read() + write()` vs `sendfile()` vs `io_uring` for serving a 10 MiB static file over TCP."),
    ("think_gradient_accum", "Explain why gradient accumulation over `K = 8` microbatches is mathematically identical to an `8x` larger batch for linear/attention/RMSNorm layers, and name two layers (e.g. BatchNorm, dropout RNG) where care is required."),
]


def build_long_context_prompts() -> List[Tuple[str, bool, str]]:
    out: List[Tuple[str, bool, str]] = []
    long_mods = [
        ("session_store", "stale_leak"), ("artifact_cache", "lru_upgrade"), ("token_vault", "test_gen"),
        ("webhook_queue", "batch_add"), ("invoice_buffer", "stale_leak"), ("metric_window", "lru_upgrade"),
        ("feature_cache", "test_gen"), ("route_table", "batch_add"), ("schema_registry", "stale_leak"),
        ("quota_ledger", "lru_upgrade"), ("device_index", "test_gen"), ("audit_spool", "batch_add"),
        ("job_manifest", "stale_leak"), ("policy_store", "lru_upgrade"), ("lease_tracker", "test_gen"),
        ("cursor_state", "batch_add"), ("shard_catalog", "stale_leak"), ("secret_cache", "lru_upgrade"),
        ("rate_registry", "test_gen"), ("event_dedup", "batch_add"),
    ]
    for i, (mname, bkind) in enumerate(long_mods):
        svc_id = f"svc_{mname}_{i:02d}"
        cls = mname.title().replace("_", "")
        timeout_v = 5 + (i % 7) * 5
        cap_v = 64 * ((i % 4) + 1)
        code = "\n".join([
            f"# File: services/{mname}.py (module_id={svc_id})",
            "from __future__ import annotations",
            "import hashlib, logging, threading, time",
            "from dataclasses import dataclass, field",
            "from typing import Dict, List, Optional, Tuple",
            f"DEFAULT_TIMEOUT_S = {timeout_v}",
            f"DEFAULT_CAPACITY = {cap_v}",
            f"LOG = logging.getLogger('{svc_id}')",
            "@dataclass",
            f"class {cls}Record:",
            "    record_id: str",
            "    tenant_id: str",
            "    payload_bytes: int",
            "    created_ts: float",
            "    checksum: str",
            "    retries: int = 0",
            "    tags: List[str] = field(default_factory=list)",
            f"class {cls}Manager:",
            "    def __init__(self, cap: int = DEFAULT_CAPACITY, ttl_s: float = DEFAULT_TIMEOUT_S):",
            "        self.cap, self.ttl_s = cap, ttl_s",
            "        self._lock = threading.Lock()",
            "        self._items: Dict[str, Tuple[object, float]] = {}",
            "        self._stats = {'hits': 0, 'misses': 0, 'evictions': 0, 'errors': 0}",
            "    def _make_key(self, tenant_id: str, record_id: str) -> str:",
            "        return hashlib.sha256(f'{tenant_id}:{record_id}'.encode()).hexdigest()[:24]",
            "    def put(self, tenant_id: str, record_id: str, value: object) -> str:",
            "        key, now = self._make_key(tenant_id, record_id), time.time()",
            "        with self._lock:",
            "            if len(self._items) >= self.cap and key not in self._items:",
            "                del self._items[next(iter(self._items))]",
            "                self._stats['evictions'] += 1",
            "            self._items[key] = (value, now)",
            "        return key",
            "    def get(self, tenant_id: str, record_id: str) -> Optional[object]:",
            "        key, now = self._make_key(tenant_id, record_id), time.time()",
            "        with self._lock:",
            "            entry = self._items.get(key)",
            "            if entry is None or (now - entry[1] > self.ttl_s):",
            "                self._stats['misses'] += 1",
            "                return None",
            "            self._stats['hits'] += 1",
            "            return entry[0]",
            "    def snapshot_stats(self) -> Dict[str, int]:",
            "        with self._lock: return dict(self._stats)",
        ])
        if bkind == "stale_leak":
            ask = f"Read `services/{mname}.py`. Identify why expired entries leak memory in `get()`, explain how `time.time()` breaks under NTP jumps, and write the patched `get()` and `prune_expired()` methods preserving exact names."
        elif bkind == "lru_upgrade":
            ask = f"Read `services/{mname}.py`. Refactor `{cls}Manager` to use `OrderedDict` for true O(1) LRU eviction on `get()` and `put()`, returning a unified diff against `services/{mname}.py`."
        elif bkind == "test_gen":
            ask = f"Read `services/{mname}.py`. Write a concise `unittest.TestCase` testing `{cls}Manager` for tenant key isolation, capacity eviction counter, TTL expiration, and `snapshot_stats()`."
        else:
            ask = f"Read `services/{mname}.py`. Add a thread-safe `batch_put(self, records: List[{cls}Record]) -> Dict[str, str]` method with SHA-256 checksum validation and error counting in `self._stats['errors']`."
        out.append((f"long_py_{mname}", False, f"```python\n{code}\n```\n\n{ask}"))

    svcs = ["auth-gw", "order-engine", "ledger-sync", "search-idx", "media-proc",
            "notify-hub", "billing-core", "ml-router", "cache-proxy", "ingest-edge",
            "trace-col", "sched-ctl", "vault-kms", "cdn-origin", "hook-relay"]
    for i, svc in enumerate(svcs):
        err_code = f"ERR_{svc.upper().replace('-', '_')}_{4100 + i * 17}"
        port = 8100 + i * 13
        log_block = "\n".join([
            f"2026-12-12T09:{10+i:02d}:01.102Z INFO  [{svc}] listening on 0.0.0.0:{port} workers=8 max_conn=2048",
            f"2026-12-12T09:{10+i:02d}:04.441Z INFO  [{svc}] healthcheck ok db_pool=12/32 redis_rtt=1.4ms",
            f"2026-12-12T09:{10+i:02d}:09.812Z WARN  [{svc}] slow_query dur_ms=482 sql_hash=a9f3{i:02x} rows=14200",
            f"2026-12-12T09:{10+i:02d}:12.005Z INFO  [{svc}] batch_commit size=256 elapsed_ms=34.2",
            f"2026-12-12T09:{10+i:02d}:15.774Z ERROR [{svc}] code={err_code} req_id=req-{9000+i*31} upstream=10.24.{i}.9:{port+100} msg='connection pool exhausted after 5000ms (active=32/32, waiting=19)'",
            f"2026-12-12T09:{10+i:02d}:15.779Z WARN  [{svc}] circuit_breaker state=OPEN failures=15/15 cooldown_s=30",
            f"2026-12-12T09:{10+i:02d}:18.210Z ERROR [{svc}] code={err_code} req_id=req-{9001+i*31} msg='fast-fail: circuit open'",
            f"2026-12-12T09:{10+i:02d}:46.002Z INFO  [{svc}] circuit_breaker state=HALF_OPEN probe=1/3",
            f"2026-12-12T09:{10+i:02d}:46.118Z INFO  [{svc}] circuit_breaker state=CLOSED pool_active=9/32",
        ])
        out.append((
            f"long_log_{svc.replace('-', '_')}",
            False,
            f"Analyze these production logs for `{svc}`:\n```log\n{log_block}\n```\n\n"
            f"1. Extract the exact error code, failing request IDs, upstream address, and pool saturation metrics.\n"
            f"2. Write a small Python log-parser function that detects `{err_code}` bursts and outputs a JSON alert payload.",
        ))
    return out


def build_longctx_supp_prompts() -> List[Tuple[str, bool, str]]:
    """Generate 44 diverse long-context (1.5K-5K tok) needle/code-reading/multi-file + long-gen prompts."""
    out: List[Tuple[str, bool, str]] = []

    # A. 16 Long-context needle / config / incident-log extraction prompts (1.8K-4.5K tokens)
    needle_specs = [
        ("vault_audit", "VAULT-K92-PHNOM-4418", "payment-ledger", 26),
        ("k8s_deploy", "ROLLOUT-7731-BGP-WEST", "ingress-ctrl", 30),
        ("tls_rotate", "CERT-FP-9A4C-E102-88F1", "edge-proxy", 36),
        ("db_failover", "PRIMARY-REPLICA-LSN-884920", "pg-shard-04", 28),
        ("gpu_cluster", "NODE-SM120-RACK07-T55", "trainer-pool", 40),
        ("fraud_rule", "RULE-VEL-904-STRICT", "risk-engine", 26),
        ("kafka_lag", "OFFSET-COMMIT-5192044", "order-stream", 32),
        ("s3_lifecycle", "BUCKET-ARCHIVE-2026Q4-Z9", "blob-store", 24),
        ("iam_policy", "ROLE-ARN-PROD-AUDITOR-19", "iam-broker", 34),
        ("dns_cutover", "TXT-VERIFY-8821-DKIM", "dns-sync", 28),
        ("cache_stampede", "SHARD-KEY-HOT-99182", "redis-mesh", 38),
        ("ci_artifact", "SHA256-BUILD-7F2E91A0", "release-pipe", 32),
        ("billing_recon", "INVOICE-BATCH-202612-884", "settlement", 26),
        ("grpc_deadline", "TRACE-ID-44C9-B712-901A", "mesh-gw", 34),
        ("ml_canary", "MODEL-CKPT-V3-EP04-091", "serve-router", 40),
        ("sec_alert", "INCIDENT-SOC-2026-6631", "siem-ingest", 28),
    ]
    for i, (tag, secret_val, svc, n_blocks) in enumerate(needle_specs):
        lines = []
        target_pos = (n_blocks * ((i % 3) + 1)) // 4
        for b in range(n_blocks):
            ts = f"2026-12-12T{b // 6:02d}:{(b * 7) % 60:02d}:{(b * 13) % 60:02d}Z"
            lines.append(
                f"{ts} INFO  [{svc}] worker={b%8} region=ap-southeast-{1 + (b%3)} "
                f"req_rate={420 + b*11}/s p50_ms={4.2 + (b%5)*0.7:.1f} p99_ms={18.5 + (b%7)*2.3:.1f} "
                f"mem_mb={2048 + b*19} queue_depth={b%12} checksum=0x{(0x1a2b3c4d + b*97 + i*31):08x}"
            )
            lines.append(
                f"{ts} DEBUG [{svc}] pool_conn active={8 + (b%16)}/32 idle={16 - (b%8)} "
                f"upstream=10.42.{b%16}.{10 + (b%200)}:8443 tls=1.3 cipher=AES256-GCM retries={b%3}"
            )
            if b == target_pos:
                lines.append(
                    f"{ts} WARN  [{svc}] CRITICAL_CHECKPOINT token={secret_val} "
                    f"owner=ops-team-{i%5} threshold_ms={250 + i*15} status=ACTION_REQUIRED "
                    f"note='Verify {secret_val} before promoting {svc} release.'"
                )
        body = "\n".join(lines)
        ask = (
            f"Read the full operational log stream for `{svc}` above.\n"
            f"1. Quote the exact `CRITICAL_CHECKPOINT` token, owner, and threshold_ms.\n"
            f"2. Write a compact JSON object with keys `service`, `token`, `owner`, `threshold_ms`, and `recommended_action`."
        )
        out.append((f"lctx_needle_{tag}", False, f"```log\n{body}\n```\n\n{ask}"))

    # B. 14 Multi-file code-reading & cross-file bug/refactor prompts (1.5K-3.5K tokens)
    domains = [
        ("ledger_svc", "Transaction", "amount_cents", "currency"),
        ("job_runner", "JobSpec", "max_retries", "queue_name"),
        ("rate_guard", "QuotaRule", "burst_limit", "tenant_id"),
        ("search_rank", "DocScore", "bm25_weight", "index_name"),
        ("event_bus", "Envelope", "partition_key", "topic_name"),
        ("cache_tier", "CacheEntry", "ttl_seconds", "namespace"),
        ("auth_token", "SessionClaim", "expires_at", "issuer_id"),
        ("file_sync", "ChunkMeta", "byte_offset", "bucket_id"),
        ("metric_agg", "SamplePoint", "window_sec", "metric_key"),
        ("order_book", "LimitOrder", "price_ticks", "symbol_id"),
        ("notify_pipe", "AlertEvent", "severity_lvl", "channel_id"),
        ("schema_mig", "MigrationStep", "version_num", "table_name"),
        ("route_mesh", "BackendNode", "weight_score", "cluster_id"),
        ("feature_srv", "FeatureVec", "freshness_s", "entity_key"),
    ]
    for i, (dom, cls, f1, f2) in enumerate(domains):
        files_txt = []
        for mod_idx, mod_role in enumerate(["models", "storage", "validator", "service", "api"]):
            files_txt.append(f"# === File {mod_idx+1}: {dom}/{mod_role}.py ===")
            files_txt.append("from __future__ import annotations")
            files_txt.append("import hashlib, json, logging, threading, time")
            files_txt.append("from dataclasses import dataclass, field")
            files_txt.append("from typing import Any, Dict, List, Optional, Tuple")
            files_txt.append(f"LOG = logging.getLogger('{dom}.{mod_role}')")
            if mod_role == "models":
                files_txt.extend([
                    "@dataclass",
                    f"class {cls}:",
                    "    item_id: str",
                    f"    {f1}: int",
                    f"    {f2}: str",
                    "    created_ts: float = 0.0",
                    "    tags: List[str] = field(default_factory=list)",
                ])
            elif mod_role == "storage":
                files_txt.extend([
                    f"class {cls}Store:",
                    f"    def __init__(self, cap: int = {128 + i*16}):",
                    "        self.cap = cap",
                    "        self._lock = threading.Lock()",
                    "        self._rows: Dict[str, Dict[str, Any]] = {}",
                    "    def upsert(self, key: str, row: Dict[str, Any]) -> None:",
                    "        with self._lock:",
                    "            if len(self._rows) >= self.cap and key not in self._rows:",
                    "                oldest = next(iter(self._rows))",
                    "                del self._rows[oldest]",
                    "            self._rows[key] = dict(row)",
                    "    def fetch(self, key: str) -> Optional[Dict[str, Any]]:",
                    "        with self._lock:",
                    "            return self._rows.get(key)",
                ])
            elif mod_role == "validator":
                files_txt.extend([
                    f"def validate_{dom}(row: Dict[str, Any]) -> Tuple[bool, str]:",
                    "    if not row.get('item_id'): return False, 'missing item_id'",
                    f"    if int(row.get('{f1}', -1)) < 0: return False, 'negative {f1}'",
                    f"    if not row.get('{f2}'): return False, 'missing {f2}'",
                    "    return True, 'ok'",
                ])
            elif mod_role == "service":
                files_txt.extend([
                    f"class {cls}Service:",
                    "    def __init__(self, store):",
                    "        self.store = store",
                    "        self.processed = 0",
                    "        self.rejected = 0",
                    "    def ingest(self, row: Dict[str, Any]) -> Dict[str, Any]:",
                    f"        # BUG: skips validate_{dom} and mutates caller dict without lock on counters",
                    "        row['ingested_ts'] = time.time()",
                    "        self.store.upsert(row['item_id'], row)",
                    "        self.processed += 1",
                    "        return {'ok': True, 'id': row['item_id'], 'processed': self.processed}",
                ])
            else:
                files_txt.extend([
                    "def handle_request(service, payload_json: str) -> str:",
                    "    data = json.loads(payload_json)",
                    "    res = service.ingest(data)",
                    "    return json.dumps(res, sort_keys=True)",
                ])
        code_bundle = "\n".join(files_txt)
        ask = (
            f"Review all 5 files in `{dom}/` above. Identify the cross-file bugs in `{cls}Service.ingest` and `handle_request`, "
            f"then provide the corrected `{cls}Service` class and a concise unit test verifying invalid `{f1}` rejection and thread-safe counters."
        )
        out.append((f"lctx_multi_{dom}", False, f"```python\n{code_bundle}\n```\n\n{ask}"))

    # C. 14 Long-generation coding / architecture / SQL / JSON prompts
    long_gen_tasks = [
        ("lgen_rust_ring", "Implement a complete, self-contained Rust bounded MPMC ring buffer with sequence numbers, `try_push`, `try_pop`, `len`, and unit tests. No external crates."),
        ("lgen_py_sched", "Write a complete Python asyncio DAG task scheduler supporting dependencies, concurrency limits, per-task retries with exponential backoff, cancellation, and structured execution metrics."),
        ("lgen_sql_cohort", "Write a PostgreSQL analytics script with CTEs for monthly user retention cohorts, 30-day rolling revenue, churn hazard rate, and top-5 product categories per cohort, with clear comments."),
        ("lgen_cuda_norm", "Write a complete CUDA C++ fused RMSNorm + residual add + FP16/BF16 quantization kernel using warp-shuffle reductions, vectorized 128-bit loads, and a host launch wrapper with error checks."),
        ("lgen_go_ratelimit", "Implement a Go distributed-ready token bucket + sliding window rate limiter HTTP middleware with per-key cleanup, Prometheus-style counters, and table-driven unit tests."),
        ("lgen_ts_state", "Write a TypeScript finite state machine library with typed transitions, guards, async entry/exit actions, serialization snapshots, and an order-fulfillment workflow example."),
        ("lgen_py_btree", "Implement an in-memory B+ tree in Python supporting insert, point lookup, range scan `[lo, hi]`, and node splitting with invariant assertions."),
        ("lgen_cpp_arena", "Write a C++17 bump/slab memory arena allocator with alignment support, scoped checkpoints/rewind, high-water mark stats, and a benchmark harness."),
        ("lgen_json_openapi", "Generate a complete OpenAPI 3.1 JSON specification for a multi-tenant Inference Gateway API with `/v1/chat/completions`, `/v1/models`, `/v1/health`, streaming SSE schema, and error schemas."),
        ("lgen_py_diff", "Implement Myers shortest-edit-script diff algorithm in Python that outputs standard unified diff hunks (`@@ -a,b +c,d @@`) with configurable context lines and tests."),
        ("lgen_rust_lru", "Write a safe Rust O(1) LRU cache with TTL expiration using `HashMap` and an arena-indexed doubly-linked list (no `unsafe`), including `get`, `put`, `evict_expired`, and tests."),
        ("lgen_sql_ledger", "Design a double-entry accounting ledger schema in PostgreSQL with accounts, journal_entries, postings, balance-check triggers, idempotency keys, and reconciliation queries."),
        ("lgen_py_parser", "Write a recursive-descent expression & query filter parser in Python supporting boolean logic (`AND`, `OR`, `NOT`), comparisons, `IN (...)`, parentheses, AST nodes, and evaluator."),
        ("lgen_k8s_runbook", "Write a concise, structured incident response runbook in Markdown for diagnosing GPU inference server OOMs, PCIe bandwidth bottlenecks, and KV-cache eviction storms, with concrete shell commands."),
    ]
    for name, prompt in long_gen_tasks:
        out.append((name, False, prompt))

    return out


def _make_realistic_module(pkg: str, mod_idx: int, role: str, cls: str, f1: str, f2: str, extra_methods: int = 3) -> str:
    """Build a realistic multi-method Python/service module for 4K-20K context prompts."""
    lines = [
        f"# === File {mod_idx}: {pkg}/{role}.py ===",
        "from __future__ import annotations",
        "import asyncio, hashlib, hmac, json, logging, math, threading, time",
        "from dataclasses import dataclass, field",
        "from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple",
        f"LOG = logging.getLogger('{pkg}.{role}')",
        f"SCHEMA_VERSION = '2026.12.{mod_idx:02d}'",
        "",
        "@dataclass",
        f"class {cls}Record_{mod_idx}:",
        "    record_id: str",
        f"    {f1}: int",
        f"    {f2}: str",
        "    tenant_id: str = 'default'",
        "    created_ms: int = 0",
        "    updated_ms: int = 0",
        "    version: int = 1",
        "    metadata: Dict[str, Any] = field(default_factory=dict)",
        "",
        "    def fingerprint(self) -> str:",
        f"        raw = f'{{self.record_id}}|{{self.{f1}}}|{{self.{f2}}}|{{self.tenant_id}}|{{self.version}}'",
        "        return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:20]",
        "",
        f"class {cls}{role.title().replace('_', '')}Handler:",
        "    def __init__(self, max_items: int = 4096, ttl_ms: int = 300_000) -> None:",
        "        self._lock = threading.RLock()",
        "        self._max_items = max_items",
        "        self._ttl_ms = ttl_ms",
        f"        self._store: Dict[str, {cls}Record_{mod_idx}] = {{}}",
        "        self._stats: Dict[str, int] = {'hits': 0, 'misses': 0, 'evictions': 0, 'errors': 0}",
        "",
        f"    def upsert(self, rec: {cls}Record_{mod_idx}, now_ms: Optional[int] = None) -> bool:",
        "        ts = now_ms if now_ms is not None else int(time.time() * 1000)",
        "        with self._lock:",
        "            prev = self._store.get(rec.record_id)",
        "            if prev is not None and rec.version < prev.version:",
        "                self._stats['errors'] += 1",
        "                return False",
        "            if len(self._store) >= self._max_items and rec.record_id not in self._store:",
        "                oldest_k = min(self._store, key=lambda k: self._store[k].updated_ms)",
        "                del self._store[oldest_k]",
        "                self._stats['evictions'] += 1",
        "            rec.updated_ms = ts",
        "            self._store[rec.record_id] = rec",
        "            return True",
        "",
    ]
    for m in range(extra_methods):
        lines.extend([
            f"    def compute_window_metric_{m}(self, tenant_id: str, cutoff_ms: int, limit: int = 64) -> Dict[str, Any]:",
            "        with self._lock:",
            "            matched = [r for r in self._store.values() if r.tenant_id == tenant_id and r.updated_ms >= cutoff_ms]",
            f"        matched.sort(key=lambda r: (r.{f1}, r.updated_ms), reverse=True)",
            "        top = matched[:limit]",
            f"        total_val = sum(r.{f1} for r in top)",
            "        avg_val = (total_val / len(top)) if top else 0.0",
            f"        return {{'role': '{role}', 'bucket': {m}, 'count': len(top), 'sum': total_val, 'avg': round(avg_val, 3)}}",
            "",
        ])
    return "\n".join(lines)


def build_thinking_longctx_prompts() -> List[Tuple[str, bool, str]]:
    """Generate 36 diverse sampled-thinking + 4K-20K context coding/debugging/SQL/tool-call prompts."""
    out: List[Tuple[str, bool, str]] = []

    # 1. 8 <think> systems/algorithmic reasoning prompts with 4K-10K context
    think_specs = [
        ("gpu_occ_sm120", 45, "CUDA SM_120A MoE kernel occupancy & register spill trace"),
        ("raft_split_vote", 55, "Raft consensus election log with asymmetric network partition"),
        ("lockfree_aba", 65, "C++20 lock-free MPMC queue memory-ordering & hazard-pointer audit"),
        ("kv_quant_err", 50, "Q8_0 KV-cache attention drift analysis across 64K-256K context"),
        ("pg_card_bug", 75, "PostgreSQL query planner cardinality misestimation & hash-join spill"),
        ("evict_storm", 85, "Redis + local LRU tiered cache eviction storm under Zipf skew"),
        ("async_deadlock", 60, "Python asyncio + ThreadPoolExecutor lock-inversion deadlock trace"),
        ("regalloc_spill", 70, "LLVM linear-scan vs graph-coloring register allocation spill trace"),
    ]
    for i, (tag, n_events, title) in enumerate(think_specs):
        rows = [f"# Diagnostic Trace: {title} (case={tag})"]
        bug_idx = (n_events * (2 + (i % 3))) // 5
        for k in range(n_events):
            ts = f"2026-12-12T{10 + (k // 60):02d}:{k % 60:02d}:{(k * 17) % 60:02d}.{(k * 31) % 1000:03d}Z"
            rows.append(
                f"{ts} TRACE [{tag}] step={k:04d} node=w{k%8} tid={1000+(k%16)} "
                f"lat_us={120 + (k*29)%890} mem_kb={4096 + k*32} q_depth={k%24} "
                f"hit_rate={0.71 + ((k*7)%25)*0.01:.2f} epoch={(k//20)+1} crc=0x{(0x8a1f0000 + k*131 + i*19):08x}"
            )
            if k == bug_idx:
                rows.append(
                    f"{ts} ERROR [{tag}] ANOMALY_ROOT_CAUSE step={k:04d} node=w{k%8} "
                    f"invariant_violated='expected_monotonic_epoch' observed_delta=-{3 + i} "
                    f"stall_ms={412 + i*37} retry_budget_exhausted=true ref_id=BUG-{tag.upper()}-{k:04d}"
                )
        body = "\n".join(rows)
        ask = (
            f"Analyze the `{title}` trace above carefully step by step.\n"
            f"1. Identify the exact `ANOMALY_ROOT_CAUSE` step, `ref_id`, and why the invariant broke.\n"
            f"2. Derive the quantitative impact (throughput or latency bound) and propose a concrete code-level fix."
        )
        out.append((f"v4_think_{tag}", True, f"{body}\n\n{ask}"))

    # 2. 8 Multi-file repository edits & refactoring prompts (6K-18K context)
    repo_specs = [
        ("ledger_core", "Posting", "amount_cents", "currency", 4, 2, "Fix race condition on concurrent balance check and add idempotency_key deduplication across storage & service."),
        ("spec_router", "DraftSlot", "verify_width", "mode_name", 6, 3, "Wire live UVA expert miss-rate feedback into verify-width selection and add per-tenant stats export."),
        ("k8s_autoscale", "ReplicaMetric", "cpu_millicores", "pod_zone", 8, 3, "Fix scale-down thrashing by adding a cooldown hysteresis window and respecting PodDisruptionBudget."),
        ("stream_ingest", "BatchChunk", "byte_offset", "partition_id", 10, 4, "Prevent duplicate offset commits on consumer rebalance and add backpressure watermarks."),
        ("auth_gateway", "TokenClaim", "expires_epoch", "issuer_key", 5, 2, "Fix constant-time signature verification bug and support dual-key JWKS rotation without downtime."),
        ("search_engine", "IndexShard", "doc_count", "analyzer_id", 9, 4, "Fix tombstone leak during segment compaction and add bounded memory merge scheduling."),
        ("ml_scheduler", "GpuLease", "vram_mib", "worker_host", 11, 4, "Enforce hard 70% VRAM cap during gang scheduling and preempt lowest-priority leases cleanly."),
        ("billing_sync", "InvoiceRow", "tax_bps", "region_code", 7, 3, "Fix rounding drift in multi-currency prorated invoices and emit deterministic audit hashes."),
    ]
    roles = ["models", "storage", "cache", "validator", "router", "service", "worker", "metrics", "audit", "api",
             "scheduler", "reconciler", "client", "middleware", "codec", "policy", "health", "cli"]
    for pkg, cls, f1, f2, n_files, extra_m, task_desc in repo_specs:
        files = []
        for fi in range(n_files):
            files.append(_make_realistic_module(pkg, fi + 1, roles[fi % len(roles)], cls, f1, f2, extra_methods=extra_m))
        repo_blob = "\n\n".join(files)
        ask = (
            f"You are refactoring the `{pkg}` repository ({n_files} files shown above).\n"
            f"Task: {task_desc}\n"
            f"Reason through the cross-file dependencies first, then output a clean unified diff (`---`/`+++`) covering the exact files that need changes plus 2 unit tests."
        )
        out.append((f"v4_multifile_{pkg}", True, f"```python\n{repo_blob}\n```\n\n{ask}"))

    # 3. 7 Production debugging & log/trace forensics prompts (8K-20K context)
    debug_specs = [
        ("cuda_oom_256k", 52, "zako-lamq14", "ERR_VRAM_BUDGET_EXCEEDED_11412MIB", "KV-cache UVA spillover threshold off-by-one at 64K boundary"),
        ("grpc_deadline_cascade", 68, "mesh-ingress", "DEADLINE_EXCEEDED_HOP4_RETRY_STORM", "Unbounded exponential retry amplification across 4 microservices"),
        ("pg_wal_bloat", 80, "pg-primary-02", "REPLICATION_SLOT_INACTIVE_WAL_180GB", "Orphaned logical replication slot blocking WAL recycling"),
        ("tls_handshake_drop", 48, "edge-envoy", "SSL_R_WRONG_VERSION_NUMBER_SNI_MISMATCH", "Stale SNI certificate map after canary reload"),
        ("kafka_rebalance_loop", 95, "order-consumer", "MAX_POLL_INTERVAL_EXCEEDED_300000MS", "Synchronous downstream DB flush exceeding max.poll.interval.ms"),
        ("nvme_io_stall", 105, "checkpoint-io", "FDATASYNC_LATENCY_SPIKE_4200MS", "Unthrottled dirty-page writeback colliding with mmap reads"),
        ("dns_conntrack_drop", 115, "kube-dns", "NF_CONNTRACK_TABLE_FULL_UDP_DROP", "Conntrack table exhaustion from uncached ndots:5 lookups"),
    ]
    for i, (tag, n_blocks, svc, err_code, hint) in enumerate(debug_specs):
        lines = []
        fault_pos = (n_blocks * (3 + (i % 4))) // 8
        for b in range(n_blocks):
            ts = f"2026-12-12T{b // 60:02d}:{b % 60:02d}:{(b * 11) % 60:02d}Z"
            lines.append(
                f"{ts} INFO  [{svc}] pod={svc}-{b%12:02d} az=ap-se1-{chr(97 + b%3)} "
                f"rps={800 + (b*17)%1400} p50={3.1 + (b%7)*0.4:.1f}ms p99={22.4 + (b%19)*3.1:.1f}ms "
                f"rss_mb={1800 + (b*13)%900} fd_open={140 + (b*5)%400} tx=0x{(0x40000000 + b*257 + i*17):08x}"
            )
            lines.append(
                f"{ts} DEBUG [{svc}] upstream=10.88.{b%32}.{20 + b%200}:9090 inflight={4 + b%28} "
                f"pool_wait_us={90 + (b*23)%600} gc_pause_ms={0.4 + (b%5)*0.3:.1f} retries={b%3}"
            )
            if b == fault_pos:
                lines.append(
                    f"{ts} FATAL [{svc}] code={err_code} pod={svc}-{b%12:02d} "
                    f"root_signal='{hint}' impacted_tenants=14 fallback=DEGRADED_MODE"
                )
        body = "\n".join(lines)
        ask = (
            f"Perform root-cause forensics on the `{svc}` production log above.\n"
            f"1. Quote the exact `FATAL` timestamp, `code`, `pod`, and `root_signal`.\n"
            f"2. Explain the failure mechanism and provide both an immediate mitigation command and a permanent fix."
        )
        out.append((f"v4_debug_{tag}", True, f"```log\n{body}\n```\n\n{ask}"))

    # 4. 6 Complex SQL analytics & schema/migration debugging prompts (4K-14K context)
    sql_specs = [
        ("ledger_recon", 10, "Find accounts where journal_entries sum diverges from cached account_balances by > 0 cents and write a lock-safe reconciliation CTE."),
        ("cohort_ltv", 13, "Write a PostgreSQL query computing 90-day net revenue retention, rolling 28-day churn hazard, and top-3 upgrade paths per signup cohort."),
        ("slow_join_plan", 18, "Diagnose why the composite index is bypassed in the query plan below and write the exact covering index + rewritten LATERAL query."),
        ("fraud_velocity", 12, "Detect card-testing rings with >=5 declined authorizations across >=3 distinct merchants within a sliding 10-minute window using window frames."),
        ("inventory_alloc", 16, "Write an idempotent `SELECT ... FOR UPDATE SKIP LOCKED` warehouse reservation query preventing overselling across regional hubs."),
        ("sla_breach_agg", 22, "Compute per-service p95/p99 latency, error budget burn rate over 1h/6h/24h windows, and alert-eligible breaches from partitioned telemetry."),
    ]
    for i, (tag, n_tables, task_desc) in enumerate(sql_specs):
        ddl_parts = [f"-- Database Schema & Telemetry Catalog for {tag}"]
        for t in range(n_tables):
            tname = f"{tag}_tbl_{t:02d}"
            cols = [
                "    id BIGSERIAL PRIMARY KEY,",
                "    tenant_id UUID NOT NULL,",
                "    account_id BIGINT NOT NULL,",
                f"    metric_{t}_cents BIGINT NOT NULL DEFAULT 0,",
                f"    status_code SMALLINT NOT NULL DEFAULT {t % 4},",
                "    region_code VARCHAR(16) NOT NULL,",
                "    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,",
                "    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),",
                "    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()",
            ]
            ddl_parts.append(f"CREATE TABLE {tname} (\n" + "\n".join(cols) + "\n);")
            ddl_parts.append(f"CREATE INDEX idx_{tname}_tenant_ts ON {tname} (tenant_id, created_at DESC) INCLUDE (account_id, metric_{t}_cents);")
            # Sample EXPLAIN rows & stats
            for s in range(4):
                ddl_parts.append(
                    f"-- stats[{tname}] partition_2026_{9+s:02d}: rows={120000 + t*15000 + s*8000} "
                    f"dead_tuples={400 + t*90 + s*110} seq_scans={12 + (t+s)%9} idx_scans={9800 + t*310}"
                )
        schema_txt = "\n".join(ddl_parts)
        ask = (
            f"Given the PostgreSQL 16 schema and partition statistics above:\n"
            f"{task_desc}\n"
            f"Think through index selectivity, null handling, and edge cases before writing the final SQL."
        )
        out.append((f"v4_sql_{tag}", True, f"```sql\n{schema_txt}\n```\n\n{ask}"))

    # 5. 7 Agentic multi-step tool calls & JSON orchestration prompts (4K-16K context)
    tool_specs = [
        ("ci_flaky_triage", 85, "Triage the failing GPU CI suite, inspect the failing test file, and emit the exact sequence of JSON tool calls to reproduce and patch."),
        ("sec_dep_audit", 105, "Identify all high-severity CVEs in the dependency manifest below and emit structured JSON tool calls to bump pinned versions and run tests."),
        ("k8s_canary_rollback", 145, "Evaluate canary error-rate metrics across 12 clusters and emit the exact JSON tool calls to abort rollout in degraded regions only."),
        ("db_mig_orchestrate", 120, "Plan a zero-downtime expand-contract schema migration from the repo diff below and emit JSON tool calls for dry-run, apply, and verify."),
        ("perf_bisect_agent", 185, "Locate the commit introducing the 14% decode TPS regression in the benchmark history below and emit JSON tool calls to bisect and verify."),
        ("incident_pager_flow", 160, "Correlate alerts across 8 services from the incident feed and emit JSON tool calls to page the primary owner, snapshot heap dumps, and open a postmortem."),
        ("api_contract_sync", 130, "Find all breaking OpenAPI v3.1 schema mismatches against the server routes below and emit JSON tool calls to update client SDKs and contract tests."),
    ]
    tool_schema = (
        "Available tools (emit a JSON array of calls `{tool, args}`):\n"
        "- `read_file(path, start_line, end_line)`\n"
        "- `grep_search(pattern, path)`\n"
        "- `run_command(cmd, timeout_sec)`\n"
        "- `edit_file(path, old_text, new_text)`\n"
        "- `emit_alert(service, severity, summary)`"
    )
    for i, (tag, n_entries, task_desc) in enumerate(tool_specs):
        entries = [f"# Workspace Context Manifest ({tag})"]
        hit_idx = (n_entries * (2 + (i % 3))) // 5
        for k in range(n_entries):
            entries.append(
                f"item[{k:03d}] path=services/svc_{k%16}/module_{k%9}.py "
                f"sha={hashlib.md5(f'{tag}:{k}'.encode()).hexdigest()[:12]} "
                f"status={'OK' if k != hit_idx else 'FAIL'} "
                f"latency_ms={11.2 + (k%23)*1.4:.1f} owner=team_{k%7}"
            )
            if k == hit_idx:
                entries.append(
                    f"item[{k:03d}] DETAIL failure='AssertionError: expected <= 11412 MiB, got 12190 MiB in test_{tag}_cap' "
                    f"file='services/svc_{k%16}/module_{k%9}.py' line={142 + i*11}"
                )
        body = "\n".join(entries)
        ask = (
            f"{tool_schema}\n\n{task_desc}\n"
            f"Reason briefly about the exact failure item and minimal safe steps, then output ONLY valid JSON for the tool-call plan."
        )
        out.append((f"v4_tool_{tag}", True, f"{body}\n\n{ask}"))

    return out
