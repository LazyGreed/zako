# Performance roadmap

Start with the [production profiles](11-production-tuning.md). Track how many correct replies meet a deadline as load rises. A faster kernel can still leave the next request waiting for a slot.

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

These are proposed acceptance criteria. Start with the [equivalence harness](../scripts/verify_equivalence_gates.py) for parity and sampling checks and the [cross-engine suite](../benchmarks/bench_cross_engine.py) for matched workloads. Their hardware contracts and the [historical benchmarks](04-benchmarks.md) differ from these worker budgets. Record actual backend coverage and skipped cases. Add live cancellation, mixed traffic and multimodal replays separately.

1. At `T=0`, compare every generated token ID and stop reason with a deterministic, non-speculative reference on the same backend and weights. Require exact matches across batching, prefix reuse, eviction, speculation rejection and slot reuse. Investigate any unstable reference before promotion.
2. For sampling, freeze production parameters and use independent seed sets. Compare next-token frequencies on fixed prefixes, output lengths and EOS rates against repeated reference runs. Predeclare bins, sample size and 95% reference-to-reference variation bounds. Block unexplained drift or underpowered results. Matching one seed cannot establish distribution equivalence.
3. Require no lost passing fixtures or lower task scores on coding tests, math, long-context retrieval at multiple offsets, tool selection, argument schemas, stop handling and supported image/audio tasks. Include malformed input and concurrent session isolation. Keep precision, experts, context and output limits unchanged.
4. For speed changes require at least 5% improvement in the named metric with a paired 95% confidence interval excluding zero. Reject over 5% regression in p95/p99 TTFT, ITL or completion time, any goodput loss, new failures, OOM, CPU or memory budget breach, or worse Gemma availability. Revert the individual change and replay the failing cell.

## 1. Recover capacity after cancellation

On worker revision `70673a0`, the client timed out 100 seconds after submission. Around cancellation, the single-slot RTX 5070 Ti worker’s completed-request counter advanced. The completion-token counter delta attributed 7063 tokens to the request. These counters cannot establish whether generation continued after abort. The cause remains unknown. Reproduce through the gateway and directly against the worker before changing scheduling.

Trace downstream close, upstream body drop, worker HTTP stream drop, `send_cancel` in `services/zako-worker/src/engine/mod.rs`, IPC receipt, final engine step, accounting and pool release. Disconnect while queued, loading, prefilling and decoding, including a slow reader. Keep a second request waiting. Verify the shared load and unrelated streams survive.

Across 1000 trials per stage, require zero starts for cancelled queued work, no new decode step after engine acknowledgement, exactly one release per acquired slot and p99 abort-to-release under one second. Track in-flight work separately. Block routing changes until leaks and duplicate charges are ruled out.

## 2. Route by measured service time

After phase 1, replay the same arrivals against `services/zako-fe/src/cluster/mod.rs` and a shadow policy. The existing load score divides active requests by weight. Estimate finish time from observed queue, load penalty, prompt length, prefix reuse and decode rate by batch size. Respect model eligibility, holds, health and effective free slots. Reserve admission atomically and release on every terminal path.

Keep the LAMQ14 Qwen cap at one. Sweep GB10 admission up to its effective limit, at most 24. Calibrate weights from sustainable goodput by workload. A configured slot ratio alone cannot predict throughput. Test stale heartbeats, saturation, starvation and failover. Promote only if mixed goodput improves under the release gates with bounded queue age for both models.

## 3. Reduce engine cold time and prefill stalls

Use phase 0 traces to choose the larger cost. Test independently before combining with routing.

- In the native loader, compare demand reads against one then two bounded read-ahead buffers. Cap bytes in flight against spare host memory. Cancel pending reads on unload and measure page faults, RSS, CPU and cold TTFT. Preserve lazy loading and single-flight startup.
- In CUDA graph setup, capture the common batch shape first. Bound additional shapes by memory and time, with eager fallback for misses. Include the first uncommon request in timing so deferred capture cannot hide a stall.
- In `engines/zako/csrc/core`, prototype chunked WY GDN at 32 and 64 tokens against the recurrent path. Bound scratch space to two chunks plus boundary state and fall back on unsupported shapes. Compare recurrent state at chunk boundaries, partial tails, rejected drafts and cache restores with the reference. Require higher uncached prefill tokens/s without delaying active decoders.

## 4. Improve sustained decode

After reference parity, sweep DFlash2 draft length `L` independently on each supported backend. Compare speculation off, current default and supported lengths among 2, 4, 8 and 16 at `T=0` and production sampling. Measure accepted tokens per verification, rejection depth, draft and verify time, rollback cost, peak memory, decode tokens/s and mixed goodput. Keep the default if acceptance rises without a measured speed gain.

Profile MoE separately in `core` and `lamq14_sm120`. Test candidate grouped MoE tiles of 8 and 16 tokens per expert against the existing path. Measure register spills, occupancy and tail padding before trying bounded transfer overlap. Check router top-k IDs, weights, accumulation precision and spill traffic. Exercise skewed and sparse batches. Reject dropped experts, stale buffers or changed token decisions. Repeat the full mixed replay before adopting any combination.
