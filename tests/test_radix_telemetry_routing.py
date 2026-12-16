"""Tests for end-to-end Radix KV 256-token page-hash telemetry & residency-aware routing."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "engines" / "zako" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from zako_serving.gateway_cluster import (  # noqa: E402
    BackendNode,
    ClusterRouter,
    FNV1A_64_OFFSET_BASIS,
    RADIX_PAGE_TOKENS,
    compute_prefix_page_hashes,
    hash_page_chain,
    hash_single_page,
    match_resident_prefix_pages,
)
from zako_serving.native import EngineWorker, parse_kv_delta_line  # noqa: E402


def _make_prompt_tokens(page_seeds: list[int], page_tokens: int = RADIX_PAGE_TOKENS) -> list[int]:
    toks: list[int] = []
    for s in page_seeds:
        for i in range(page_tokens):
            toks.append(s * 1000 + i)
    return toks


def test_fnv1a_64_parity_with_cpp_radix_kv_tree() -> None:
    """Verify exact bit-for-bit FNV-1a 64-bit hash parity between C++ RadixKvTree and Python."""
    parity_toks = [(i * 131 + 17) % 151936 for i in range(512)]
    py_p0 = hash_single_page(parity_toks[:256], 256)
    py_p1 = hash_page_chain(py_p0, parity_toks[256:512], 256)
    py_chain = compute_prefix_page_hashes(parity_toks, 256)

    assert py_chain == [py_p0, py_p1]
    assert py_p0 == 0xC99178099590D925
    assert py_p1 == 0x2C62E2B6CDFEC325

    # Cross-check against compiled C++ test_radix_kv_tree.cpp if g++ is available
    gxx = shutil.which("g++")
    if gxx:
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "test_radix_kv_tree"
            subprocess.run(
                [
                    gxx,
                    "-O2",
                    "-std=c++17",
                    "-I",
                    str(REPO_ROOT / "engines/zako/csrc/include"),
                    "-I",
                    str(REPO_ROOT / "engines/zako/csrc/core"),
                    str(REPO_ROOT / "tests/test_radix_kv_tree.cpp"),
                    "-o",
                    str(bin_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            res = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
            assert f"PARITY_256_P0={py_p0:016x} PARITY_256_P1={py_p1:016x}" in res.stdout
            assert "ALL_RADIX_KV_TREE_TESTS_PASSED!" in res.stdout


def test_parse_kv_delta_line_formats_and_resilience() -> None:
    """Verify KV_DELTA, KV_INS, KV_EVICT parsing and safe skipping of malformed tokens."""
    cleared, events = parse_kv_delta_line(
        ["KV_DELTA", "+000000000000000a", "-deadbeefcafebabe", "badtok", "+nothex", "+1"]
    )
    assert not cleared
    assert events == [(True, 0xA), (False, 0xDEADBEEFCAFEBABE), (True, 0x1)]

    cleared2, events2 = parse_kv_delta_line(
        ["KV_DELTA", "+1111", "CLEAR", "+2222", "-3333"]
    )
    assert cleared2
    assert events2 == [(True, 0x2222), (False, 0x3333)]

    c3, e3 = parse_kv_delta_line(["KV_INS", "abcd", "+ef01"])
    assert not c3 and e3 == [(True, 0xABCD), (True, 0xEF01)]

    c4, e4 = parse_kv_delta_line(["KV_EVICT", "abcd", "-ef01"])
    assert not c4 and e4 == [(False, 0xABCD), (False, 0xEF01)]


def test_engine_worker_batch_stream_with_interleaved_kv_delta() -> None:
    """Verify EngineWorker parses interleaved KV_DELTA lines without breaking TOK/DONE streaming."""
    mock_script = """
import sys
print("READY 4 32768", flush=True)
for line in sys.stdin:
    parts = line.strip().split()
    if not parts:
        continue
    if parts[0] == "QUIT":
        break
    if parts[0] == "ADD":
        rid = parts[1]
        print("KV_DELTA +0123456789abcdef +fedcba9876543210", flush=True)
        print(f"TOK {rid} 101", flush=True)
        print("KV_DELTA -fedcba9876543210 +0000000000000042 malformed_garbage", flush=True)
        print(f"TOK {rid} 102", flush=True)
        print(f"DONE {rid} 2 500.0 80.0 1.000", flush=True)
"""
    worker = EngineWorker(
        [sys.executable, "-u", "-c", mock_script, "--serve-batch"],
        auto_start=True,
        startup_timeout_s=10.0,
    )
    try:
        toks: list[int] = []
        done_stats = None
        for kind, payload in worker.stream_tokens([1, 2, 3], max_new=8, stop_ids=[]):
            if kind == "tokens":
                toks.extend(payload)
            elif kind == "done":
                done_stats = payload

        assert toks == [101, 102]
        assert done_stats is not None
        assert done_stats["completion_tokens"] == 2

        snap = worker.radix_snapshot()
        assert snap["resident_count"] == 2
        assert set(snap["resident_hashes"]) == {"0123456789abcdef", "0000000000000042"}
        assert snap["total_inserts"] == 3
        assert snap["total_evictions"] == 1

        delta = worker.peek_radix_delta()
        assert set(delta["ins"]) == {"0123456789abcdef", "0000000000000042"}
        assert set(delta["evict"]) == {"fedcba9876543210"}
        worker.ack_radix_delta(delta["seq"])
        delta_after = worker.peek_radix_delta()
        assert delta_after["ins"] == []
        assert delta_after["evict"] == []
        assert not delta_after["clear"]
    finally:
        worker.stop()


def test_residency_aware_routing_hits_warm_worker_and_reroutes_on_eviction() -> None:
    """Verify gateway routes to longest resident prefix match, tie-breaks by load, and reroutes on eviction."""
    n_a = BackendNode(
        name="worker-a",
        url="http://127.0.0.1:18001",
        tier="fast",
        max_ctx=65536,
        max_concurrent=4,
        models=["Qwen4-35B-A3B"],
    )
    n_b = BackendNode(
        name="worker-b",
        url="http://127.0.0.1:18002",
        tier="fast",
        max_ctx=65536,
        max_concurrent=4,
        models=["Qwen4-35B-A3B"],
    )
    router = ClusterRouter([n_a, n_b])

    prompt_toks = _make_prompt_tokens([10, 20, 30, 40])
    page_hashes = compute_prefix_page_hashes(prompt_toks)
    assert len(page_hashes) == 4
    hex_hashes = [f"{h:016x}" for h in page_hashes]

    # Pin static sticky session to worker-a (stale), while worker-b actually holds 3 warm pages!
    prefix_key = "Qwen4-35B-A3B|shared-system-prompt"
    router.sticky_sessions.pin(prefix_key, "worker-a", "Qwen4-35B-A3B")

    router.heartbeat_node(
        "worker-a",
        radix_kv={"Qwen4-35B-A3B": {"seq": 1, "ins": hex_hashes[:1], "evict": []}},
    )
    router.heartbeat_node(
        "worker-b",
        radix_kv={"Qwen4-35B-A3B": {"seq": 1, "ins": hex_hashes[:3], "evict": []}},
    )

    chosen, reason = router.select_node(
        model="Qwen4-35B-A3B",
        prefix_key=prefix_key,
        prompt_token_ids=prompt_toks,
    )
    assert chosen.name == "worker-b"
    assert "radix_kv" in reason
    assert router.routing_log.list_recent(1)[0]["radix_matched_pages"] == 3

    # Tie-breaker: when both workers match 3 pages, lower-load worker wins!
    router.heartbeat_node(
        "worker-a",
        active_requests=0,
        radix_kv={"Qwen4-35B-A3B": {"seq": 2, "ins": hex_hashes[:3], "evict": []}},
    )
    router.heartbeat_node(
        "worker-b",
        active_requests=2,
    )
    chosen_tie, reason_tie = router.select_node(
        model="Qwen4-35B-A3B",
        prefix_key=prefix_key,
        prompt_page_hashes=page_hashes,
    )
    assert chosen_tie.name == "worker-a"
    assert "radix_kv" in reason_tie

    # Eviction delta on worker-a evicts pages [1, 2] -> worker-a drops to 1 page, worker-b still has 3!
    router.heartbeat_node(
        "worker-a",
        active_requests=0,
        radix_kv={"Qwen4-35B-A3B": {"seq": 3, "ins": [], "evict": hex_hashes[1:3]}},
    )
    chosen_after_evict, reason_after_evict = router.select_node(
        model="Qwen4-35B-A3B",
        prefix_key=prefix_key,
        prompt_page_hashes=page_hashes,
    )
    assert chosen_after_evict.name == "worker-b"
    assert "radix_kv" in reason_after_evict
    assert router.routing_log.list_recent(1)[0]["radix_matched_pages"] == 3

    # Evict page 0 on BOTH workers -> 0-page match -> falls back cleanly to sticky/HRW!
    router.heartbeat_node(
        "worker-a",
        radix_kv={"Qwen4-35B-A3B": {"seq": 4, "clear": True, "ins": [], "evict": []}},
    )
    router.heartbeat_node(
        "worker-b",
        radix_kv={"Qwen4-35B-A3B": {"seq": 4, "clear": True, "ins": [], "evict": []}},
    )
    chosen_fallback, reason_fallback = router.select_node(
        model="Qwen4-35B-A3B",
        prefix_key=prefix_key,
        prompt_page_hashes=page_hashes,
    )
    assert chosen_fallback.name == "worker-a"  # sticky pin fallback
    assert "sticky" in reason_fallback
    assert router.routing_log.list_recent(1)[0]["radix_matched_pages"] == 0


def test_router_tokenizer_fn_and_prefix_gap_stops_matching() -> None:
    """Verify tokenizer_fn computes hashes and match_resident_prefix_pages stops at first gap."""
    toks = _make_prompt_tokens([1, 2, 3, 4])
    hashes = compute_prefix_page_hashes(toks)
    # Resident has pages 0, 2, 3 (missing page 1!) -> contiguous prefix match must be 1, not 3!
    assert match_resident_prefix_pages(hashes, {hashes[0], hashes[2], hashes[3]}) == 1

    router = ClusterRouter(tokenizer_fn=lambda body, model: toks if body.get("messages") else None)
    computed = router.compute_request_page_hashes(
        {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": "hi"}]},
        "Qwen4-35B-A3B",
    )
    assert computed == tuple(hashes)


def test_radix_zero_match_falls_back_to_hrw_without_sticky_pin() -> None:
    """When no worker holds any resident page for the prompt, routing falls back cleanly to HRW."""
    n_a = BackendNode(
        name="worker-a",
        url="http://127.0.0.1:18011",
        tier="fast",
        max_ctx=65536,
        max_concurrent=4,
        models=["Qwen4-35B-A3B"],
    )
    n_b = BackendNode(
        name="worker-b",
        url="http://127.0.0.1:18012",
        tier="fast",
        max_ctx=65536,
        max_concurrent=4,
        models=["Qwen4-35B-A3B"],
    )
    router = ClusterRouter([n_a, n_b])
    prompt_toks = _make_prompt_tokens([77, 88])
    prefix_key = "Qwen4-35B-A3B|cold-hrw-prompt"

    # Populate workers with unrelated pages so residency maps are non-empty, but 0-page match for prompt_toks
    unrelated = compute_prefix_page_hashes(_make_prompt_tokens([999]))
    router.update_node_radix_telemetry(
        "worker-a", {"Qwen4-35B-A3B": {"seq": 1, "ins": [f"{unrelated[0]:016x}"], "evict": []}}
    )
    router.update_node_radix_telemetry(
        "worker-b", {"Qwen4-35B-A3B": {"seq": 1, "ins": [f"{unrelated[0]:016x}"], "evict": []}}
    )

    chosen, reason = router.select_node(
        model="Qwen4-35B-A3B",
        prefix_key=prefix_key,
        prompt_token_ids=prompt_toks,
    )
    expected_hrw = max(
        [n_a, n_b],
        key=lambda n: (router._hrw_score(prefix_key, n), n.name),
    )
    assert chosen.name == expected_hrw.name
    assert "sticky" in reason
    assert router.routing_log.list_recent(1)[0]["radix_matched_pages"] == 0
