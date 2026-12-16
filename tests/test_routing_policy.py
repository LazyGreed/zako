"""Unit tests for zako_serving.routing_policy."""

from __future__ import annotations

from pathlib import Path
import sys
import threading

import pytest

_TOOLS_DIR = Path(__file__).resolve().parent.parent / "engines" / "zako" / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from zako_serving.routing_policy import (
    NodeCooldownTracker,
    RoutingDecisionLog,
    RoutingGroupRegistry,
    StickySessionStore,
)


# ---------------------------------------------------------------------------
# RoutingGroupRegistry
# ---------------------------------------------------------------------------


def test_group_crud_and_passthrough() -> None:
    reg = RoutingGroupRegistry()
    assert reg.resolve_candidates("qwen4-35b-a3b") == ["qwen4-35b-a3b"]
    assert reg.get_group("group/coding") is None
    assert reg.delete_group("group/coding") is False

    created = reg.set_group(
        "group/coding",
        ["qwen4-35b-a3b", "gemma-4-26b-a4b-it", "qwen4-35b-a3b"],
        strategy="priority",
        description="Primary coding models",
    )
    assert created == {
        "members": ["qwen4-35b-a3b", "gemma-4-26b-a4b-it"],
        "strategy": "priority",
        "description": "Primary coding models",
    }
    assert reg.get_group("group/coding") == created
    assert reg.list_groups() == {"group/coding": created}
    assert reg.resolve_candidates("group/coding") == [
        "qwen4-35b-a3b",
        "gemma-4-26b-a4b-it",
    ]

    # Returned dicts are copies, not internal references.
    created["members"].append("mutated")
    assert reg.get_group("group/coding")["members"] == [
        "qwen4-35b-a3b",
        "gemma-4-26b-a4b-it",
    ]

    assert reg.delete_group("group/coding") is True
    assert reg.get_group("group/coding") is None
    assert reg.resolve_candidates("group/coding") == ["group/coding"]


def test_group_validation_and_load_groups() -> None:
    reg = RoutingGroupRegistry()
    with pytest.raises(ValueError):
        reg.set_group("", ["m1"])
    with pytest.raises(ValueError):
        reg.set_group("group/bad", ["m1"], strategy="random")

    reg.set_group("group/old", ["m0"])
    reg.load_groups(
        {
            "group/fast": {
                "members": ["gemma-4-26b-a4b-it", "qwen4-35b-a3b"],
                "strategy": "priority",
                "description": "Fast tier",
            },
            "group/balanced": {
                "members": ["m1", "m2", "m3"],
                "strategy": "round_robin",
            },
        }
    )
    assert reg.get_group("group/old") is None
    assert set(reg.list_groups().keys()) == {"group/fast", "group/balanced"}


def test_group_round_robin_rotates_start() -> None:
    reg = RoutingGroupRegistry()
    reg.set_group("group/rr", ["m1", "m2", "m3"], strategy="round_robin")

    assert reg.resolve_candidates("group/rr") == ["m1", "m2", "m3"]
    assert reg.resolve_candidates("group/rr") == ["m2", "m3", "m1"]
    assert reg.resolve_candidates("group/rr") == ["m3", "m1", "m2"]
    assert reg.resolve_candidates("group/rr") == ["m1", "m2", "m3"]


def test_group_nested_flattening_and_dedup() -> None:
    reg = RoutingGroupRegistry()
    reg.set_group("group/tier1", ["qwen4-35b-a3b", "gemma-4-26b-a4b-it"])
    reg.set_group("group/tier2", ["gemma-4-26b-a4b-it", "deepseek-r1"])
    reg.set_group("group/all", ["group/tier1", "group/tier2", "qwen4-35b-a3b"])

    assert reg.resolve_candidates("group/all") == [
        "qwen4-35b-a3b",
        "gemma-4-26b-a4b-it",
        "deepseek-r1",
    ]


def test_group_cycle_detection() -> None:
    reg = RoutingGroupRegistry()
    reg.set_group("group/a", ["group/b", "m1"])
    reg.set_group("group/b", ["group/a", "m2"])
    reg.set_group("group/self", ["group/self"])

    assert reg.resolve_candidates("group/a") == ["m2", "m1"]
    assert reg.resolve_candidates("group/b") == ["m1", "m2"]
    assert reg.resolve_candidates("group/self") == []


# ---------------------------------------------------------------------------
# NodeCooldownTracker
# ---------------------------------------------------------------------------


def test_cooldown_threshold_backoff_expiry_and_reset() -> None:
    tracker = NodeCooldownTracker(
        failure_threshold=3,
        base_cooldown_sec=15.0,
        max_cooldown_sec=45.0,
    )
    t0 = 1000.0

    # Below threshold: no cooldown yet.
    s1 = tracker.record_failure("ftc", error="timeout 1", now=t0)
    assert s1["cooling_down"] is False
    assert s1["consecutive_failures"] == 1
    assert s1["trips"] == 0
    assert tracker.is_cooling_down("ftc", now=t0) is False

    s2 = tracker.record_failure("ftc", error="timeout 2", now=t0 + 1)
    assert s2["cooling_down"] is False
    assert s2["consecutive_failures"] == 2
    assert tracker.is_cooling_down("ftc", now=t0 + 1) is False

    # 3rd failure trips circuit: 15s cooldown.
    s3 = tracker.record_failure("ftc", error="timeout 3", now=t0 + 2)
    assert s3["cooling_down"] is True
    assert s3["trips"] == 1
    assert s3["remaining_sec"] == pytest.approx(15.0)
    assert tracker.is_cooling_down("ftc", now=t0 + 16.9) is True
    assert tracker.is_cooling_down("ftc", now=t0 + 17.0) is False

    # Probe fails after expiry -> 2nd trip: 30s backoff.
    s4 = tracker.record_failure("ftc", error="timeout 4", now=t0 + 20.0)
    assert s4["trips"] == 2
    assert s4["remaining_sec"] == pytest.approx(30.0)
    assert tracker.is_cooling_down("ftc", now=t0 + 49.9) is True
    assert tracker.is_cooling_down("ftc", now=t0 + 50.0) is False

    # 3rd trip -> 60s capped at max_cooldown_sec=45s.
    s5 = tracker.record_failure("ftc", error="timeout 5", now=t0 + 60.0)
    assert s5["trips"] == 3
    assert s5["remaining_sec"] == pytest.approx(45.0)

    # Success resets consecutive failures, trips, and active cooldown.
    tracker.record_success("ftc", now=t0 + 110.0)
    st = tracker.status("ftc", now=t0 + 110.0)
    assert st["cooling_down"] is False
    assert st["consecutive_failures"] == 0
    assert st["trips"] == 0
    assert st["last_error"] == ""
    assert st["total_failures"] == 5

    # Next single failure should not immediately trip again.
    s6 = tracker.record_failure("ftc", error="blip", now=t0 + 111.0)
    assert s6["cooling_down"] is False
    assert s6["consecutive_failures"] == 1


def test_cooldown_clear_and_all_statuses() -> None:
    tracker = NodeCooldownTracker(failure_threshold=1, base_cooldown_sec=10.0)
    tracker.record_failure("dgx", error="oom", now=500.0)
    tracker.record_failure("workstation-1", error="conn refused", now=500.0)

    statuses = tracker.all_statuses(now=505.0)
    assert set(statuses.keys()) == {"dgx", "workstation-1"}
    assert statuses["dgx"]["cooling_down"] is True
    assert statuses["dgx"]["remaining_sec"] == pytest.approx(5.0)

    tracker.clear("dgx")
    assert tracker.is_cooling_down("dgx", now=505.0) is False
    assert set(tracker.all_statuses(now=505.0).keys()) == {"workstation-1"}


# ---------------------------------------------------------------------------
# StickySessionStore
# ---------------------------------------------------------------------------


def test_sticky_session_ttl_and_model_match() -> None:
    store = StickySessionStore(default_ttl_sec=60.0, max_entries=16)
    t0 = 2000.0

    store.pin("sess-1", "ftc", model_id="qwen4-35b-a3b", now=t0)
    assert store.get("sess-1", model_id="qwen4-35b-a3b", now=t0 + 10) == "ftc"
    assert store.get("sess-1", now=t0 + 10) == "ftc"
    assert store.get("sess-1", model_id="gemma-4-26b-a4b-it", now=t0 + 10) is None

    # Expires at t0 + 60.
    assert store.get("sess-1", model_id="qwen4-35b-a3b", now=t0 + 60) is None
    st = store.stats(now=t0 + 60)
    assert st["active_entries"] == 0
    assert st["hits"] == 2
    assert st["misses"] == 2
    assert st["expired"] == 1


def test_sticky_session_lru_eviction_and_invalidate() -> None:
    store = StickySessionStore(default_ttl_sec=300.0, max_entries=3)
    t0 = 3000.0

    store.pin("k1", "node-a", model_id="m1", now=t0)
    store.pin("k2", "node-b", model_id="m1", now=t0 + 1)
    store.pin("k3", "node-a", model_id="m1", now=t0 + 2)

    # Touch k1 so k2 becomes least-recently-used.
    assert store.get("k1", model_id="m1", now=t0 + 3) == "node-a"

    # Adding k4 evicts k2.
    store.pin("k4", "node-c", model_id="m1", now=t0 + 4)
    assert store.get("k2", model_id="m1", now=t0 + 5) is None
    assert store.get("k1", model_id="m1", now=t0 + 5) == "node-a"
    assert store.get("k3", model_id="m1", now=t0 + 5) == "node-a"
    assert store.get("k4", model_id="m1", now=t0 + 5) == "node-c"

    st = store.stats(now=t0 + 5)
    assert st["evictions"] == 1
    assert st["active_entries"] == 3

    # Invalidate node-a removes k1 and k3, leaving k4.
    removed = store.invalidate_node("node-a")
    assert removed == 2
    assert store.get("k1", now=t0 + 6) is None
    assert store.get("k3", now=t0 + 6) is None
    assert store.get("k4", now=t0 + 6) == "node-c"


# ---------------------------------------------------------------------------
# RoutingDecisionLog
# ---------------------------------------------------------------------------


def test_routing_decision_log_order_cap_and_clear() -> None:
    log = RoutingDecisionLog(max_entries=5)
    for i in range(8):
        rec = log.record({"request_id": f"req-{i}", "node": "ftc"})
        assert rec["seq"] == i + 1
        assert "ts" in rec

    recent = log.list_recent(limit=10)
    assert len(recent) == 5
    assert [r["request_id"] for r in recent] == [
        "req-7",
        "req-6",
        "req-5",
        "req-4",
        "req-3",
    ]

    top2 = log.list_recent(limit=2)
    assert [r["request_id"] for r in top2] == ["req-7", "req-6"]
    assert log.list_recent(limit=0) == []

    # Mutating returned entry does not affect internal ring buffer.
    top2[0]["node"] = "mutated"
    assert log.list_recent(limit=1)[0]["node"] == "ftc"

    log.clear()
    assert log.list_recent() == []


# ---------------------------------------------------------------------------
# Thread safety smoke test
# ---------------------------------------------------------------------------


def test_thread_safety_across_components() -> None:
    reg = RoutingGroupRegistry()
    reg.set_group("group/rr", ["m1", "m2", "m3"], strategy="round_robin")
    tracker = NodeCooldownTracker(failure_threshold=5, base_cooldown_sec=5.0)
    store = StickySessionStore(default_ttl_sec=120.0, max_entries=64)
    log = RoutingDecisionLog(max_entries=50)

    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            for i in range(40):
                cands = reg.resolve_candidates("group/rr")
                assert len(cands) == 3
                node = f"node-{tid % 3}"
                if i % 4 == 0:
                    tracker.record_failure(node, error="err", now=100.0 + i)
                else:
                    tracker.record_success(node, now=100.0 + i)
                store.pin(f"s-{tid}-{i}", node, model_id=cands[0], now=100.0 + i)
                store.get(f"s-{tid}-{i}", model_id=cands[0], now=100.0 + i)
                log.record({"tid": tid, "i": i, "node": node})
        except Exception as exc:  # pragma: no cover - surfaced by assertion below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(log.list_recent(limit=100)) == 50
    assert store.stats(now=150.0)["active_entries"] <= 64
