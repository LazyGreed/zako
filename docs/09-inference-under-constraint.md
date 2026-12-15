# Inference under constraint

Research questions and measurement methodology. Use the benchmark guide for recorded results and the architecture guide for implementation contracts.

The Living Notebook article synthesizes the mechanisms and evidence behind Zako v0.1.0. It is written for readers who want to understand why the engine works, not only how to run it.

**[Read the full interactive article](https://zako.kosal.dev/research/inference-under-constraint)** — December 14, 2026 · [source snapshot 4df3c98](https://github.com/LazyGreed/zako/tree/4df3c98f1eef0d86a426cf84ab8cbe56403c3bbf).

## The research question

How much local inference performance can be recovered by treating memory placement, verification, and reuse as part of the algorithm? Zako specializes execution across Ampere, discrete Blackwell, and GB10 unified memory while preserving a common inference contract.

The article develops the argument through token cost, memory hierarchy, hardware specialization, speculative computation, correctness, measured performance, context reuse, serving, evidence boundaries and next experiments.

## Evidence in context

| Hardware | NOSPEC | HYBRID | Practical speedup |
| --- | ---: | ---: | ---: |
| RTX 3050 | 24.46 tok/s | 39.17 tok/s | 1.60× |
| RTX 5070 Ti | 79.20 tok/s | 108.96 tok/s | 1.38× |

Arithmetic means over eight practical greedy workloads in the repository's benchmark matrix; the synthetic lookup ceiling is excluded. Same-profile comparisons are more directly informative about decoding mode than comparisons between different hardware and quantizations.

The 262,144-token context capacity and 32,768-token maximum output share the total sequence budget. A 250K needle pass and a separate 32K generation test do not establish that both fit simultaneously. Cached 64K prefill represents reuse of state, not newly computed prefill.

## Established facts, assumptions, and open questions

**Established:** Native C++17/CUDA tracks; explicit allocation and thread contracts; tiered model residency; adaptive speculative verification and state rollback; reusable prefix state. The repository contains historical benchmark and certification evidence, including 250K retrieval and separate 32K generation tests on the discrete profiles.

**Reasonable assumptions:** Data movement is a major bottleneck under limited memory; adaptive verification can help heterogeneous workloads; prefix reuse can reduce latency in multi-turn coding agents.

**Open questions:** Matched third-party engine baselines; transfer beyond Qwen4-35B-A3B; long-context multi-hop reasoning; energy and thermal efficiency; broader distribution and quality testing. Finite parity and permutation tests do not prove universal implementation equivalence. The RTX 5070 Ti historical release certificate records a dirty checkout; the inspected website source revision is not the revision of every benchmark.

## Next experiments

Sweep memory budgets with matched weights, ablate adaptive verification, replay real coding-agent sessions, compare engines with equal caps, and evaluate reasoning with long-context distractors. Report p50/p95 latency, sustained throughput, memory, task success and energy per token. Include negative results.

## Technical references

- [Architecture](01-architecture.md)
- [Benchmarks and reproduction](04-benchmarks.md)
- [Optimization techniques](https://github.com/LazyGreed/zako/blob/085779be6bff71f56881e07f22bb14875b48f0f8/docs/08-techniques.md)
- [Serving and clients](06-serving-and-clients.md)
- [RTX 3050 certificate](release_cert_256k_sm86.json)
- [RTX 5070 Ti certificate](release_cert_256k_sm120.json)
