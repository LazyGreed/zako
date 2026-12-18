#!/usr/bin/env python3
"""Focused tests for the offline routing replay benchmark."""
from __future__ import annotations

import json
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_routing as br


def scenario(
    workers,
    requests,
    *,
    ttl=30.0,
    capacity=4,
    hit_factor=br.HIT_FACTOR,
) -> br.Scenario:
    return br.Scenario(
        name="test",
        workers=tuple(workers),
        requests=tuple(requests),
        ttl=ttl,
        cache_capacity=capacity,
        hit_factor=hit_factor,
    )


def request(rid, arrival, cost=1.0, deadline=100.0, affinity=None) -> br.Request:
    return br.Request(rid, arrival, cost, deadline, affinity)


class TestAffinityCache:
    def test_freshness_expires_and_stale_lookup_is_a_miss(self):
        cache = br.AffinityCache(capacity=2, ttl=5.0)
        cache.record("a", 10.0)
        assert cache.is_fresh("a", 14.0) is True
        assert cache.is_fresh("a", 16.0) is False
        assert cache.lookup("a", 16.0) is False
        assert cache.stale == 1
        assert "a" not in cache.entries

    def test_capacity_evicts_least_recently_used(self):
        cache = br.AffinityCache(capacity=1, ttl=100.0)
        cache.record("a", 1.0)
        cache.record("b", 2.0)
        assert set(cache.entries) == {"b"}

    def test_no_affinity_key_is_never_a_hit(self):
        cache = br.AffinityCache(capacity=1, ttl=100.0)
        assert cache.lookup(None, 0.0) is False
        assert cache.hits == 0


class TestPercentile:
    def test_empty_sample_reports_zero(self):
        assert br.percentile([], 99) == 0.0

    def test_nearest_rank_and_monotonicity(self):
        values = [4.0, 1.0, 3.0, 2.0]
        assert br.percentile(values, 50) == 2.0
        assert br.percentile(values, 90) == 4.0
        assert br.percentile(values, 50) <= br.percentile(values, 90) <= br.percentile(values, 99)


class TestEligibility:
    def test_held_worker_is_skipped(self):
        scenario_ = scenario(
            [br.WorkerSpec("held", 1.0, held=((0.0, 5.0),)), br.WorkerSpec("free", 1.0)],
            [request(0, 1.0)],
        )
        result = br.simulate(scenario_, br.RoundRobin())
        assert result.dispatches == ((1.0, 0, 1),)
        assert result.metrics.completed == 1

    def test_permanently_held_worker_starves_the_queue(self):
        scenario_ = scenario(
            [br.WorkerSpec("held", 1.0, held=((0.0, float("inf")),))],
            [request(0, 0.0)],
        )
        metrics = br.replay(scenario_, br.PredictedFinish())
        assert metrics.completed == 0
        assert metrics.starvation == 1
        assert metrics.makespan == 0.0


class TestPolicyBehavior:
    def test_round_robin_cycles_across_idle_workers(self):
        scenario_ = scenario(
            [br.WorkerSpec("a", 10.0), br.WorkerSpec("b", 10.0)],
            [request(0, 0.0), request(1, 1.0), request(2, 2.0)],
        )
        choices = [choice for _, _, choice in br.simulate(scenario_, br.RoundRobin()).dispatches]
        assert choices == [0, 1, 0]

    def test_predicted_finish_prefers_the_faster_idle_worker(self):
        scenario_ = scenario(
            [br.WorkerSpec("slow", 1.0), br.WorkerSpec("fast", 2.0)],
            [request(0, 0.0)],
        )
        predicted = br.simulate(scenario_, br.PredictedFinish()).dispatches[0][2]
        round_robin = br.simulate(scenario_, br.RoundRobin()).dispatches[0][2]
        assert predicted == 1
        assert round_robin == 0

    def test_fresh_affinity_wins_but_stale_affinity_is_ignored(self):
        workers = [br.WorkerSpec("cached", 2.0), br.WorkerSpec("other", 1.0)]
        requests = [
            request(0, 0.0, cost=10.0, affinity="k"),
            request(1, 6.0, cost=1.0, affinity="k"),
        ]
        fresh = br.simulate(scenario(workers, requests, ttl=10.0), br.PredictedFinish())
        stale = br.simulate(scenario(workers, requests, ttl=0.0), br.PredictedFinish())
        assert [d[2] for d in fresh.dispatches] == [0, 0]
        assert fresh.metrics.cache_hits == 1
        assert [d[2] for d in stale.dispatches] == [0, 1]
        assert stale.metrics.cache_hits == 0
        assert stale.metrics.cache_stale == 1

    def test_future_arrivals_do_not_change_earlier_decisions(self):
        workers = [br.WorkerSpec("a", 1.0), br.WorkerSpec("b", 1.2)]
        prefix = [request(0, 0.0), request(1, 1.0)]
        short = scenario(workers, prefix)
        long = scenario(workers, prefix + [request(2, 50.0)])
        cutoff = 2.0

        def early(result):
            return [d for d in result.dispatches if d[0] <= cutoff]

        assert early(br.simulate(short, br.PredictedFinish())) == early(
            br.simulate(long, br.PredictedFinish())
        )


class TestMetrics:
    def test_deadline_miss_is_not_goodput(self):
        scenario_ = scenario([br.WorkerSpec("w", 1.0)], [request(0, 0.0, cost=2.0, deadline=1.0)])
        metrics = br.replay(scenario_, br.RoundRobin())
        assert metrics.on_time == 0
        assert metrics.deadline_goodput == 0.0
        assert metrics.completed == 1
        assert metrics.starvation == 0

    def test_deadline_met_is_goodput(self):
        scenario_ = scenario([br.WorkerSpec("w", 1.0)], [request(0, 0.0, cost=2.0, deadline=3.0)])
        metrics = br.replay(scenario_, br.RoundRobin())
        assert metrics.on_time == 1
        assert metrics.deadline_goodput == 1.0

    def test_replay_is_deterministic_and_labeled_simulated(self):
        trace = br.build_scenario(seed=3, request_count=40)
        first = {name: m.as_dict() for name, m in br.compare_policies(trace).items()}
        second = {name: m.as_dict() for name, m in br.compare_policies(trace).items()}
        assert first == second
        assert set(first) == {"round_robin", "predicted_finish"}
        assert all(m["simulated"] is True for m in first.values())

    def test_json_report_round_trips(self):
        trace = br.build_scenario(seed=1, request_count=5)
        payload = {
            "scenario": trace.name,
            "simulated": True,
            "policies": {name: m.as_dict() for name, m in br.compare_policies(trace).items()},
        }
        restored = json.loads(json.dumps(payload, sort_keys=True))
        assert restored == payload
