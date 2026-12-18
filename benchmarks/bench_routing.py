#!/usr/bin/env python3
"""Deterministic offline replay of request routing policies.

SIMULATED: this compares policies on a synthetic trace; it does not measure a
live backend and it does not change any serving default.  Both policies see the
same fixed arrivals, heterogeneous workers, per-worker affinity caches and
worker hold windows.  Decisions use only state observable at dispatch time:
``predicted_finish`` estimates from configured rates, current queues and fresh
cache entries -- never from future arrivals or future service times.

Reported per policy: ``deadline_goodput`` is the fraction of requests that
finish by their deadline, ``starvation`` counts requests never completed, and
the queue percentiles are dispatch waits (start - arrival) over completions.

Usage:
    python benchmarks/bench_routing.py [--seed N] [--requests N] [--json]
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Optional, Protocol, Sequence

HIT_FACTOR: float = 0.4


@dataclass(frozen=True)
class Request:
    rid: int
    arrival: float
    cost: float
    deadline: float
    affinity: Optional[str] = None


@dataclass(frozen=True)
class WorkerSpec:
    name: str
    rate: float = 1.0
    # Half-open [start, end) windows where the worker accepts no new work.
    held: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class Scenario:
    name: str
    workers: tuple[WorkerSpec, ...]
    requests: tuple[Request, ...]
    ttl: float = 30.0
    cache_capacity: int = 4
    hit_factor: float = HIT_FACTOR


def is_held(spec: WorkerSpec, now: float) -> bool:
    return any(start <= now < end for start, end in spec.held)


def next_available(spec: WorkerSpec, now: float) -> float:
    """Earliest time >= now at which the worker accepts new work."""
    t = now
    while True:
        for start, end in spec.held:
            if start <= t < end:
                t = end
                break
        else:
            return t


@dataclass
class AffinityCache:
    capacity: int
    ttl: float
    entries: dict[str, float] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0
    stale: int = 0

    def is_fresh(self, key: Optional[str], now: float) -> bool:
        """Read-only freshness check; stale entries never influence routing."""
        if key is None:
            return False
        last = self.entries.get(key)
        return last is not None and now - last <= self.ttl

    def probe(self, key: Optional[str], now: float) -> bool:
        """Freshness check that discards a stale entry, counting it once."""
        if self.is_fresh(key, now):
            return True
        if key is not None and key in self.entries:
            del self.entries[key]
            self.stale += 1
        return False

    def lookup(self, key: Optional[str], now: float) -> bool:
        if key is not None and self.probe(key, now):
            self.hits += 1
            return True
        self.misses += 1
        return False

    def record(self, key: Optional[str], now: float) -> None:
        if key is None:
            return
        self.entries[key] = now
        while len(self.entries) > self.capacity:
            del self.entries[min(self.entries, key=lambda k: self.entries[k])]


@dataclass
class _WorkerState:
    spec: WorkerSpec
    cache: AffinityCache
    queue: deque[Request] = field(default_factory=deque)
    busy_until: float = 0.0
    mean_service: float = 1.0

    def __post_init__(self) -> None:
        self.mean_service = 1.0 / self.spec.rate


class Policy(Protocol):
    name: str

    def choose(self, request: Request, workers: Sequence[_WorkerState], now: float) -> int: ...


def _eligible(workers: Sequence[_WorkerState], now: float) -> list[int]:
    return [i for i, w in enumerate(workers) if not is_held(w.spec, now)]


def _fallback(workers: Sequence[_WorkerState], now: float) -> int:
    """When every worker is held, queue on the one available soonest."""
    return min(range(len(workers)), key=lambda i: (next_available(workers[i].spec, now), i))


class RoundRobin:
    name = "round_robin"

    def __init__(self) -> None:
        self._next = 0

    def choose(self, request: Request, workers: Sequence[_WorkerState], now: float) -> int:
        eligible = _eligible(workers, now)
        if not eligible:
            return _fallback(workers, now)
        for offset in range(len(workers)):
            index = (self._next + offset) % len(workers)
            if index in eligible:
                self._next = (index + 1) % len(workers)
                return index
        raise AssertionError("unreachable")


class PredictedFinish:
    name = "predicted_finish"

    def __init__(self, hit_factor: float = HIT_FACTOR) -> None:
        self._hit_factor = hit_factor

    def estimate(self, worker: _WorkerState, request: Request, now: float) -> float:
        # Fresh affinity only: a stale entry is not evidence of a cache hit.
        fresh = worker.cache.probe(request.affinity, now)
        service = worker.mean_service * (self._hit_factor if fresh else 1.0)
        start = next_available(worker.spec, max(now, worker.busy_until))
        return start + len(worker.queue) * worker.mean_service + service

    def choose(self, request: Request, workers: Sequence[_WorkerState], now: float) -> int:
        eligible = _eligible(workers, now)
        if not eligible:
            return _fallback(workers, now)
        return min(eligible, key=lambda i: (self.estimate(workers[i], request, now), i))


@dataclass(frozen=True)
class Metrics:
    policy: str
    simulated: bool
    requests: int
    completed: int
    on_time: int
    deadline_goodput: float
    starvation: int
    queue_p50: float
    queue_p90: float
    queue_p99: float
    max_wait: float
    makespan: float
    cache_hits: int
    cache_stale: int

    def as_dict(self) -> dict[str, object]:
        return {
            "policy": self.policy,
            "simulated": self.simulated,
            "requests": self.requests,
            "completed": self.completed,
            "on_time": self.on_time,
            "deadline_goodput": round(self.deadline_goodput, 4),
            "starvation": self.starvation,
            "queue_p50": round(self.queue_p50, 4),
            "queue_p90": round(self.queue_p90, 4),
            "queue_p99": round(self.queue_p99, 4),
            "max_wait": round(self.max_wait, 4),
            "makespan": round(self.makespan, 4),
            "cache_hits": self.cache_hits,
            "cache_stale": self.cache_stale,
        }


@dataclass(frozen=True)
class SimulationResult:
    metrics: Metrics
    dispatches: tuple[tuple[float, int, int], ...]


def percentile(values: Iterable[float], p: float) -> float:
    """Nearest-rank percentile; an empty sample reports 0.0."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = max(0, math.ceil(p / 100.0 * len(ordered)) - 1)
    return ordered[rank]


def simulate(scenario: Scenario, policy: Policy) -> SimulationResult:
    workers = [
        _WorkerState(spec, AffinityCache(scenario.cache_capacity, scenario.ttl))
        for spec in scenario.workers
    ]
    events: list[tuple[float, int, int, Request]] = []
    for request in sorted(scenario.requests, key=lambda r: (r.arrival, r.rid)):
        heapq.heappush(events, (request.arrival, 0, request.rid, request))

    starts: dict[int, float] = {}
    waits: list[float] = []
    dispatches: list[tuple[float, int, int]] = []
    on_time = 0
    makespan = 0.0

    def start(worker_index: int, now: float) -> None:
        worker = workers[worker_index]
        if not worker.queue or worker.busy_until > now:
            return
        request = worker.queue[0]
        begin = next_available(worker.spec, max(now, worker.busy_until))
        if math.isinf(begin):
            worker.busy_until = math.inf
            return
        hit = worker.cache.lookup(request.affinity, begin)
        service = request.cost * (scenario.hit_factor if hit else 1.0) / worker.spec.rate
        worker.queue.popleft()
        worker.busy_until = begin + service
        starts[request.rid] = begin
        heapq.heappush(events, (worker.busy_until, 1, worker_index, request))

    while events:
        now, kind, index, request = heapq.heappop(events)
        if kind == 0:
            chosen = policy.choose(request, workers, now)
            dispatches.append((now, request.rid, chosen))
            workers[chosen].queue.append(request)
            start(chosen, now)
            continue

        begin = starts.pop(request.rid)
        wait = begin - request.arrival
        waits.append(wait)
        makespan = max(makespan, now)
        if now <= request.deadline:
            on_time += 1
        worker = workers[index]
        worker.mean_service = 0.7 * worker.mean_service + 0.3 * (now - begin)
        worker.cache.record(request.affinity, now)
        start(index, now)

    total = len(scenario.requests)
    return SimulationResult(
        metrics=Metrics(
            policy=policy.name,
            simulated=True,
            requests=total,
            completed=len(waits),
            on_time=on_time,
            deadline_goodput=on_time / total if total else 0.0,
            starvation=total - len(waits),
            queue_p50=percentile(waits, 50),
            queue_p90=percentile(waits, 90),
            queue_p99=percentile(waits, 99),
            max_wait=max(waits, default=0.0),
            makespan=makespan,
            cache_hits=sum(w.cache.hits for w in workers),
            cache_stale=sum(w.cache.stale for w in workers),
        ),
        dispatches=tuple(dispatches),
    )


def replay(scenario: Scenario, policy: Policy) -> Metrics:
    return simulate(scenario, policy).metrics


def compare_policies(scenario: Scenario) -> dict[str, Metrics]:
    policies: tuple[Policy, ...] = (RoundRobin(), PredictedFinish(scenario.hit_factor))
    return {policy.name: replay(scenario, policy) for policy in policies}


def build_scenario(seed: int = 7, request_count: int = 200) -> Scenario:
    """Fixed synthetic trace: four heterogeneous workers, holds, shared prefixes."""
    rng = random.Random(seed)
    workers = (
        WorkerSpec("w0", rate=1.4),
        WorkerSpec("w1", rate=1.0, held=((12.0, 16.0),)),
        WorkerSpec("w2", rate=0.8),
        WorkerSpec("w3", rate=0.6, held=((25.0, 30.0),)),
    )
    keys = [f"session-{i}" for i in range(6)]
    requests: list[Request] = []
    arrival = 0.0
    for rid in range(request_count):
        arrival += rng.expovariate(2.0)
        cost = max(0.2, rng.gauss(1.0, 0.3))
        affinity = keys[rng.randrange(len(keys))] if rng.random() < 0.7 else None
        requests.append(Request(rid, arrival, cost, arrival + 2.0 + cost, affinity))
    return Scenario(
        name="heterogeneous-affinity",
        workers=workers,
        requests=tuple(requests),
        ttl=8.0,
        cache_capacity=3,
    )


def _format_table(results: dict[str, Metrics]) -> str:
    header = (
        f"{'policy':<17}{'goodput':>8}{'starved':>8}{'p50':>7}"
        f"{'p90':>7}{'p99':>7}{'hits':>6}{'stale':>6}"
    )
    lines = ["SIMULATED (offline replay, not a live measurement)", header]
    for metrics in results.values():
        lines.append(
            f"{metrics.policy:<17}{metrics.deadline_goodput:>8.3f}"
            f"{metrics.starvation:>8}{metrics.queue_p50:>7.2f}"
            f"{metrics.queue_p90:>7.2f}{metrics.queue_p99:>7.2f}"
            f"{metrics.cache_hits:>6}{metrics.cache_stale:>6}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    scenario = build_scenario(seed=args.seed, request_count=args.requests)
    results = compare_policies(scenario)
    if args.json:
        payload = {
            "scenario": scenario.name,
            "simulated": True,
            "seed": args.seed,
            "policies": {name: metrics.as_dict() for name, metrics in results.items()},
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
