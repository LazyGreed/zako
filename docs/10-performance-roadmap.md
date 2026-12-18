# Performance roadmap

Start with the [production profiles](11-production-tuning.md). Track how many correct replies meet a deadline as load rises. A faster kernel can still leave the next request waiting for a slot.

## Current coverage and planned work

The replay and equivalence tools below exist today. The timeout in phase 1 is an observation with an unresolved cause. All 34 [dispatch tasks](#dispatch-plan) are implemented offline as code, fixtures and tests at the v58 baseline (`2f7d661`); that is repository evidence, not a live GPU run, a promotion or a measured speedup. The release gates and the live work in sections 0-4 remain open as promotion gates. A passing fixture alone does not qualify a release.

### v59 priorities

v59 keeps the offline fixtures green and spends live effort on gates that fixtures cannot settle:

1. **Paired throughput.** Alternate baseline and candidate on one host per backend over the phase 0 workload matrix. Apply the paired confidence-interval rule in the release gates and report delivered tokens/s together with goodput. A single unpaired run is not a promotion result.
2. **Cancellation.** Reproduce the phase 1 timeout through the gateway and directly against the worker. Then check queued, loading, prefilling and decoding disconnects, exactly one slot release per acquisition and abort-to-release latency.
3. **Long context.** Exercise the 512 to 120K prefill ladder, long-prefix decode and retrieval at multiple offsets. Keep configured context, processed context and output budget distinct.
4. **Opt-in experiments.** Profile before changing defaults: phase timers (M0d), DFlash2 draft lengths, chunked WY GDN, grouped MoE tiles and bounded read-ahead stay behind explicit flags until paired results clear the gates.
5. **Later goals.** Memory (slot isolation, KV pages, paged sparse parity), distributed serving (pool drain, routing, release and rollback) and agent workloads (tool selection, argument schemas, streamed client behavior) follow only after the earlier gates pass.

This document records no v59 measurement and promotes nothing; no item above changes a default.

## 0. Establish a baseline per backend

Keep `sm_121a` GB10 and `sm_120a` LAMQ14 results separate. Isolate each GPU, record clocks, thermals, driver, CUDA, revision, binary and weight hashes, KV format, memory peaks and CPU use. Freeze tokenizer, template, reasoning, sampling, stop rules and request order. Alternate baseline and candidate on the same host over at least five paired runs. Change one variable at a time.

| Replay | What to vary |
| --- | --- |
| Interactive | Four distinct short Pi replies, then a separate 60-line generation workload. Include natural EOS and record actual lengths. |
| Prefill | 512, 4096, 32768 and 120000 input tokens with 64 output tokens on Qwen. Compare unique prefixes with measured reuse. Stay within each model's combined context limit. |
| Decode | Fixed 512-token prompt with 256 and 2048 output budgets. Repeat after a long prefix and with concurrent prefills. |
| Saturation | Offer 1, 2, 4, 8, 16, 24 and 32 simultaneous requests. Start overload tests in isolation with bounded queues and deadlines. Replay fixed arrival timestamps including bursts, mixed lengths, cancellations and Gemma switches. |

The client, `zako-fe`, `zako-worker` and native engine need a shared opaque request ID. Use monotonic durations within each process. Record these spans without prompt text.

- Separate routing and admission wait, worker queue time, waits on a shared load and engine spawn to ready. Split loading into reads, transfers, allocation and CUDA graph capture. Label OS page cache cold, warm or unknown independently of engine residency and prefix hits.
- Count cached and newly evaluated tokens separately. Divide new tokens by prefill seconds. For decode, divide tokens after the first by first-to-last token time. Leave single-token decode rates undefined.
- Measure client TTFT from submission to first generated token, excluding empty stream frames. Track inter-token latency (ITL) at token emission and client chunk gaps separately. Record end-to-end time through stream close.
- Report p50/p95/p99 by workload, node and concurrency with sample counts. Collect at least 1000 requests per reported p99 cell. Show raw cold samples for small runs. Count refusals, timeouts, errors, abandoned tokens and slot occupancy.
- Fix TTFT and completion deadlines per workload before testing. Report aggregate delivered output tokens/s and goodput in correct, on-time completions/s over the same wall interval including queue and drain. Count each request once across retries. Report offered load and deadline misses alongside goodput.

## Release gates for every phase

These acceptance criteria remain the promotion gates; the offline fixtures alone do not satisfy them. Start with the [equivalence harness](../scripts/verify_equivalence_gates.py) for parity and sampling checks and the [cross-engine suite](../benchmarks/bench_cross_engine.py) for matched workloads. Their hardware contracts and the [historical benchmarks](04-benchmarks.md) differ from these worker budgets. Record actual backend coverage and skipped cases. Add live cancellation, mixed traffic and multimodal replays separately.

1. At `T=0`, compare every generated token ID and stop reason with a deterministic, non-speculative reference on the same backend and weights. Require exact matches across batching, prefix reuse, eviction, speculation rejection and slot reuse. Investigate any unstable reference before promotion.
2. For sampling, freeze production parameters and use independent seed sets. Compare next-token frequencies on fixed prefixes, output lengths and EOS rates against repeated reference runs. Predeclare bins, sample size and 95% reference-to-reference variation bounds. Block unexplained drift or underpowered results. Matching one seed cannot establish distribution equivalence.
3. Require no lost passing fixtures or lower task scores on coding tests, math, long-context retrieval at multiple offsets, tool selection, argument schemas, stop handling and supported image/audio tasks. Include malformed input and concurrent session isolation. Keep precision, experts, context and output limits unchanged.
4. For speed changes require at least 5% improvement in the named metric with a paired 95% confidence interval excluding zero. Reject over 5% regression in p95/p99 TTFT, ITL or completion time, any goodput loss, new failures, OOM, CPU or memory budget breach, or worse Gemma availability. Revert the individual change and replay the failing cell.

## 1. Recover capacity after cancellation

On worker revision `70673a0`, the client timed out 100 seconds after submission. Around cancellation, the single-slot RTX 5070 Ti worker’s completed-request counter advanced. The completion-token counter delta attributed 7063 tokens to the request. These counters cannot establish whether generation continued after abort. The cause remains unknown. Checked-in cancellation and admission fixtures cover parts of this path, but they are not a live reproduction. Reproduce through the gateway and directly against the worker before changing scheduling.

Trace downstream close, upstream body drop, worker HTTP stream drop, `send_cancel` in `services/zako-worker/src/engine/mod.rs`, IPC receipt, final engine step, accounting and pool release. Disconnect while queued, loading, prefilling and decoding, including a slow reader. Keep a second request waiting. Verify the shared load and unrelated streams survive.

Across 1000 trials per stage, require zero starts for cancelled queued work, no new decode step after engine acknowledgement, exactly one release per acquired slot and p99 abort-to-release under one second. Track in-flight work separately. Block routing changes until leaks and duplicate charges are ruled out.

## 2. Route by measured service time

Trace ordinary routing through `select_snapshot` in `services/zako-fe/src/cluster/mod.rs` (line 888). Serial Qwen reservations go through `reserve` in `services/zako-fe/src/cluster/serial.rs`. After waiter selection, `ClusterInner::choose` (line 205) filters available nodes and honors priority groups. Compare shadow choices on the same arrivals using queue delay, load penalty, prompt length, prefix reuse and decode rate by batch size.

Serial admission defaults to one per worker. Only opted-in Qwen with current eligible metadata can reach two. LAMQ14 stays at one. Higher offered loads test queueing. Keep the existing serial dispatcher as an independent fallback. Before live routing require phase 1 cancellation checks, bounded queue age for both models and higher mixed goodput under the release gates. Test stale heartbeats, saturation, starvation and failover.

## 3. Reduce engine cold time and prefill stalls

Use phase 0 traces to choose the larger cost. Test independently before combining with routing.

- In the native loader, compare demand reads against one then two bounded read-ahead buffers. Cap bytes in flight against spare host memory. Cancel pending reads on unload and measure page faults, RSS, CPU and cold TTFT. Preserve lazy loading and single-flight startup.
- In CUDA graph setup, capture the common batch shape first. Bound additional shapes by memory and time, with eager fallback for misses. Include the first uncommon request in timing so deferred capture cannot hide a stall.
- In `engines/zako/csrc/core`, prototype chunked WY GDN at 32 and 64 tokens against the recurrent path. Bound scratch space to two chunks plus boundary state and fall back on unsupported shapes. Compare recurrent state at chunk boundaries, partial tails, rejected drafts and cache restores with the reference. Require higher uncached prefill tokens/s without delaying active decoders.

## 4. Improve sustained decode

After reference parity, sweep DFlash2 draft length `L` independently on each supported backend. Compare speculation off, current default and supported lengths among 2, 4, 8 and 16 at `T=0` and production sampling. Measure accepted tokens per verification, rejection depth, draft and verify time, rollback cost, peak memory, decode tokens/s and mixed goodput. Keep the default if acceptance rises without a measured speed gain.

Profile MoE separately in `core` and `lamq14_sm120`. Test candidate grouped MoE tiles of 8 and 16 tokens per expert against the existing path. Measure register spills, occupancy and tail padding before trying bounded transfer overlap. Check router top-k IDs, weights, accumulation precision and spill traffic. Exercise skewed and sparse batches. Reject dropped experts, stale buffers or changed token decisions. Repeat the full mixed replay before adopting any combination.

## Dispatch plan

All 34 tasks below landed as offline code, fixtures and tests before the v58 baseline. The dependency order and exclusive write files remain the acceptance record: re-run each check after changing a shared file, and keep each change independently reversible. A green fixture is evidence for its stated check only. Live GPU, service and end-to-end gates are tracked in sections 0-4 and the release gates.

M0h owns the measurement schedule and device records. Give one benchmark owner exclusive use of each GPU through paired runs and cooldown. Run independent devices concurrently and keep their results separate. Offline fixtures can proceed during measurement.

Before switching on any fast path, profile the baseline, demonstrate a parity fixture that fails on the target defect or an injected mismatch, then pass it with the candidate and run the release gates. Keep the original path available for rollback. For M1c, `include_idx` at line 1848 currently excludes paged KV and nonzero slots. After M1a storage, M1b dispatch and verified snapshot restore, enable contiguous sparse calls to `forward_target_body` in `prefill_slot_chunk` and `prefill_slot` in `engine_iq_kv_cache.cuh` (lines 561 and 675). Keep paged KV dense until separate parity checks pass.

### Wave 1 · Measurement and slot isolation

| Task | Wave | Depends on | Write files | First change | Pass and failure checks |
| --- | --- | --- | --- | --- | --- |
| M0a | 1 | none | `scripts/bench_workloads.py` `benchmarks/bench_cross_engine.py` `benchmarks/test_bench_replay.py` (new) | Pair validated finite trials by corpus version, mode, workload, trial and metric unit. | Reordering preserves per-metric counts. Reject duplicates and report N/A for empty pairs. |
| M0b | 1 | none | `scripts/verify_equivalence_gates.py` `tests/test_equivalence_gates.py` | Repeat greedy NOSPEC before candidate exceptions. | Stable IDs and stops pass. Changed or missing tokens fail with case and first index. |
| M0c | 1 | none | `services/zako-worker/src/engine/mod.rs` `services/zako-worker/tests/integration.rs` | Time idle wait, ZKIP Add, first token and Done on one monotonic clock. | Mock replies emit ordered spans once. Cancel emits no false completion. |
| M0d | 1 | none | `engines/zako/csrc/core/engine_iq_forward.cuh` `tests/test_qsa_profile.cu` (new) | Bracket score, top-k, staging and attention with opt-in events on their own streams. Collect later. | Overlap preserves IDs with finite nonnegative times. Reject missing phases or drift. |
| M0e | 1 | none | `benchmarks/bench_sustained_decode.py` (new) `benchmarks/test_sustained_decode.py` (new) | Validate backend usage and finish reason for sustained decode. | Require 98,043 prompt and 32,768 completion tokens ending by length. Early EOS is inconclusive. Reject missing usage. |
| M0g | 1 | none | `tests/test_gemma_modalities.py` (new) `tests/fixtures/m0g/red.png` (new) `tests/fixtures/m0g/seven.wav` (new) | Probe Gemma image and audio capabilities before sending fixed fixtures. | Require red and seven respectively. Unsupported input skips without inference. Wrong answers fail. |
| M0h | 1 | none | `scripts/bench_gpu_controls.py` (new) `tests/test_gpu_controls.py` (new) | Reuse thermal telemetry to log requested and actual backend, GPU UUID, driver, revision, clocks and temperature. | Accept stable matched runs. Reject throttling, missing clocks or backend mismatch. |
| M1a | 1 | none | `engines/zako/csrc/core/engine_iq_state.cuh` `engines/zako/csrc/core/engine_iq_init.cuh` `tests/test_qsa_slots.cu` (new) | Allocate checked slot views for grouped keys, scales, three-token tails and verify scratch. | Slot zero retains layout. Two distinct sentinels survive neighbor writes. Reject invalid slots. |
| M1d | 1 | none | `tests/test_qwen_slot_parity.py` (new) | Run Qwen QSA prefill at 2051 and 2052 tokens, swap slots, cancel one request and reuse its slot. | Match isolated greedy token IDs for the survivor and replacement. An injected stale index must trigger a mismatch. |

### Wave 1 · Scheduling and engine tests

| Task | Wave | Depends on | Write files | First change | Pass and failure checks |
| --- | --- | --- | --- | --- | --- |
| M2a | 1 | none | `engines/zako/csrc/core/interactive_prefill.hpp` `engines/zako/csrc/core/engine_iq.cu` `engines/zako/tests/interactive_prefill_deadline.cpp` (new) | Test a monotonic predicate before each chunk using slice start and last decode time. | Fake clock allows early work and idle progress. Forbid another chunk at either active deadline. |
| M3a | 1 | none | `services/zako-worker/src/pool/mod.rs` `services/zako-worker/src/cluster/mod.rs` `services/zako-fe/src/cluster/mod.rs` | Round-trip execution slots separately from dispatch concurrency in heartbeat tests. | A synthetic one-slot, two-dispatch report stays distinct. Legacy updates clear stale dispatch without losing capacity. |
| M3c | 1 | none | `services/zako-fe/src/cluster/serial.rs` | Insert 257 successful affinity hints, then force the cursor opposite the oldest hint. | Oldest key immediately follows eligible cursor. Stale preference or waiting fails. |
| M4a | 1 | none | `engines/zako/csrc/include/kv_page_pool.hpp` `tests/test_kv_page_pool.cpp` | Unwind only pages appended by a failed growth request, clearing table entries and restoring counts. | With two pages and no spill, growth from one to three fails intact. Retry to two succeeds. |
| M5a | 1 | none | `tests/test_dflash_tree.cu` | Batch immediate and partial rejection across warps with padded strides and a partial last block. | Match isolated nodes, tokens, correction-inclusive counts and anchors. Reject sentinel writes. |
| M5b | 1 | none | `services/zako-worker/src/domain/config.rs` `services/zako-worker/src/domain/gpu_profile.rs` (new) `services/zako-worker/src/domain/mod.rs` | Add a pure profile selector with explicit GPU identity, capability and track inputs. | Match GB10 12.1 and RTX 5070 Ti 12.0. Missing or conflicting data must preserve config and overrides. |
| M5c | 1 | none | `engines/zako/csrc/gemma4/zako_gemma4_forward.cuh` `engines/zako/csrc/gemma4/zako_gemma4_types.cuh` `tests/test_gemma4_graph_shapes.cu` (new) | Count verification shapes on stable buffers and test deferred capture for rare shapes. | Common B=4 captures once and replays. First rare B=7 stays eager. Reject extra captures or logit drift. |
| M5d | 1 | none | `engines/zako/tests/gdn_prefill_parity.cu` (new) | Clone nonzero GDN state and compare WY with recurrence at 64, 65 and 128 tokens. | Require finite matching boundary and tail states within declared tolerance. Perturb one element to prove failure. |
| M5e | 1 | none | `engines/zako/tests/bench_grouped_moe.cu` (new) | Time current and candidate grouped MoE tiles with CUDA events per architecture. | Require matching outputs and lower median latency. Reject mixed architectures or changed expert IDs. |

### Wave 1 · Service and release tests

| Task | Wave | Depends on | Write files | First change | Pass and failure checks |
| --- | --- | --- | --- | --- | --- |
| M6b | 1 | none | `services/zako-fe/src/proxy/mod.rs` | Extend retry and SSE tests at lines 1185 and 1207 around response handoff at 650–750. | Pre-stream transport failure can retry on an eligible peer. After output, terminate without replay. Fail on drained targets or leaked leases. |
| M7a | 1 | none | `engines/zako/tools/zako_serving/web/admin/overview.js` | Add a native meter beside each worker count using effective concurrency then configured maximum. | Render 2 of 4 half full and 5 of 4 capped with exact text. Unknown capacity must hide the meter. |
| M8a | 1 | none | `deploy/zako-worker.service` `deploy/deploy-worker.sh` (new) `deploy/rollback-worker.sh` (new) `.github/workflows/worker-release.yml` (new) `tests/test_worker_deploy.py` (new) | Stage a revision-bound, digest-checked binary and simulate service restart with fake controls. | Healthy candidate persists. Bad digest leaves current untouched. Failed health restores and probes previous binary, then exits nonzero. |
| M8b | 1 | none | `tests/test_client_streaming.py` (new) | Replay fragmented Pi reasoning and indexed tool arguments over two SSE streams, then abort one. | Exact arguments and separate reasoning survive. Fail on lost fragments or interrupted peer. |
| M8c | 1 | none | `tests/test_release_gate.py` `docs/04-benchmarks.md` `website/content/docs/benchmarks.mdx` | Exercise stored GPU receipts offline against the release gate and sync the coverage table. | Complete required profiles pass. Reject missing or failed gates. Never count offline replay as a GPU run. |

### Waves 2–4 · Follow-up work

| Task | Wave | Depends on | Write files | First change | Pass and failure checks |
| --- | --- | --- | --- | --- | --- |
| M0f | 2 | M0b | `scripts/verify_equivalence_gates.py` `tests/test_equivalence_gates.py` | Apply compute_tvd_power separately to first tokens with draw boundaries intact. | Balanced identical binary draws at 2,000 per arm pass. Require INSUFFICIENT_POWER for 32 long draws despite pooled power. |
| M1b | 2 | M0b, M0d, M1a, M1d | `engines/zako/csrc/core/engine_iq_forward.cuh` `tests/test_qsa_dispatch.cu` (new) | Test nonzero-base FP4 Tensor Core GQA and sparse group offsets separately against slot zero. | Match token IDs, selected groups and FP4 splits 4, 2, 1 at batches 8, 16, 32. Reject aliasing or paged sparse dispatch. |
| M2b | 2 | M0c | `services/zako-worker/tests/integration.rs` | Run A and B in one native process, then repeat on independent replicas. Queue C, D, E and disconnect D then A. | Cancel A once. B progresses. Admit C after matching drain, then E. Fail on D admission or premature reuse. |
| M3b | 2 | M3a, M3c, M0c | `services/zako-fe/src/cluster/serial.rs` `services/zako-fe/src/cluster/mod.rs` | Trace reserve to ClusterInner::choose after fairness. Shadow-score only available nodes by predicted finish time. Keep priority groups intact. | Warm eligible peer wins a shorter estimate. Reject stale or held picks, changed live order or extra leases. |
| M6c | 2 | M1a | `engines/zako/csrc/core/engine_iq_init.cuh` `engines/zako/csrc/core/engine_iq_model_io.cuh` `tests/test_tensor_readahead.cu` (new) | Test one bounded read-ahead buffer with a caller cancellation signal between chunks. | Match synchronous bytes within cap. Mid-read cancel stops further reads and frees staging. |
| M7b | 2 | M6b | `services/zako-fe/src/proxy/mod.rs` `services/zako-fe/src/storage/usage.rs` | Bind trusted account identity and reserve quota atomically before retries. Record terminal usage once. | Retry then SSE success debits once. Exhaustion dispatches nothing. Reject duplicate charges or forwarded credentials. |
| M8d | 2 | M3a | `services/zako-worker/src/pool/mod.rs` | Inject startup failure, shared process exit and independent replica loss. | Shared exit must fail both streams and release each lease once. An independent sibling must finish. Reject leaked reservations or dispatch to dead engines. |
| M1c | 3 | M1a, M1b, M1d, M2a | `engines/zako/csrc/core/engine_iq_kv_cache.cuh` `engines/zako/csrc/core/engine_iq_state.cuh` `engines/zako/csrc/core/engine_iq.cu` `tests/test_qsa_prefix_reuse.cu` (new) | For contiguous KV only, account for slot-local index snapshots and radix ownership, restore tails and invalidate on eviction. Wire prefill last. | Restore 2053 tokens across slots and compare with fresh prefill. Evict, poison and reuse. Reject incomplete hits or stale bytes. |
| M6a | 3 | M2b, M8d | `services/zako-worker/src/pool/mod.rs` `services/zako-worker/tests/integration.rs` | Detach explicit unload completion before awaiting shutdown. Hold reservation through shutdown and wake waiters. | Abort blocked Qwen unload under a one-model budget. Gemma enters only after shutdown. Early entry or timeout fails. |
| M6d | 3 | M3b, M7b | `services/zako-fe/src/cluster/serial.rs` `services/zako-fe/src/proxy/mod.rs` | Recheck serial deadline under the write lock before admission. | Timely waiter acquires once. Expiry returns 503 without a lease. Full queue returns 429. |
| M4b | 4 | M1b, M1c, M4a | `engines/zako/csrc/core/engine_iq_forward.cuh` `tests/test_qsa_paged_parity.cu` (new) | In a test-only path, map logical sparse groups through fixed slot-zero pages before testing dynamic growth. | Permuted pages across a boundary match contiguous groups and attention. Reject dense bypass, stale reads or drift. |
