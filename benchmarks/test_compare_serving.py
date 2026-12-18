#!/usr/bin/env python3
"""Offline fixture tests for benchmarks/compare_serving.py."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import compare_serving as cs


class _StreamingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    chunks = 4

    def log_message(self, *args):  # keep test output quiet
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        if body.get("model") == "fail":
            self.send_error(500, "fixture failure")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("x-cache-hit-tokens", "3")
        self.send_header("Connection", "close")
        self.end_headers()
        for index in range(self.chunks):
            event = {"choices": [{"index": 0, "delta": {"content": f" tok{index}"}}]}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
            self.wfile.flush()
            time.sleep(0.002)
        usage = {
            "prompt_tokens": 10,
            "completion_tokens": self.chunks,
            "prompt_tokens_details": {"cached_tokens": 7},
        }
        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


@pytest.fixture()
def endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_chat_url_normalizes_base_and_v1():
    assert cs.chat_url("http://host:1") == "http://host:1/v1/chat/completions"
    assert cs.chat_url("http://host:1/v1/") == "http://host:1/v1/chat/completions"
    assert cs.chat_url("http://host:1/v1/chat/completions") == "http://host:1/v1/chat/completions"


def test_extract_cache_counters_prefers_usage_over_headers():
    usage = {"prompt_tokens_details": {"cached_tokens": 4}}
    got = cs.extract_cache_counters(usage, {"x-cache-hit-tokens": "9", "x-cache-hit": "true"})
    assert got == {"cached_tokens": 4, "cache_hit": True}


def test_extract_cache_counters_falls_back_to_headers():
    got = cs.extract_cache_counters({}, {"x-prefix-cache-hit-tokens": "5"})
    assert got == {"cached_tokens": 5, "cache_hit": True}


def test_extract_cache_counters_absent_is_null():
    assert cs.extract_cache_counters({}, {}) == {"cached_tokens": None, "cache_hit": None}


def test_summarize_percentiles():
    stats = cs.summarize([1, 2, 3, 4, 5, None])
    assert stats["n"] == 5
    assert stats["p50"] == 3.0
    assert stats["p90"] == pytest.approx(4.6)
    assert stats["p99"] == pytest.approx(4.96)
    assert cs.summarize([])["p50"] is None


def test_measure_stream_reports_ttft_itl_and_usage(endpoint):
    sample = cs.measure_request(endpoint, "fixture", "hello", max_tokens=8, timeout_s=5)
    assert sample.ok
    assert sample.prompt_tokens == 10
    assert sample.completion_tokens == 4
    assert sample.cached_tokens == 7
    assert sample.cache_hit is True
    assert sample.ttft_ms is not None and sample.ttft_ms >= 0
    assert len(sample.itl_ms) == 3
    assert sample.total_ms >= sample.ttft_ms
    assert sample.decode_tps is not None and sample.decode_tps > 0


def test_measure_http_error_is_recorded(endpoint):
    sample = cs.measure_request(endpoint, "fail", "hello", timeout_s=5)
    assert not sample.ok
    assert "HTTPError" in (sample.error or "")
    assert sample.total_ms is not None


def test_aggregate_level_counts_errors_and_rates():
    samples = [
        cs.RequestSample(
            ok=True,
            ttft_ms=10.0,
            itl_ms=(1.0, 2.0),
            completion_tokens=3,
            prompt_tokens=5,
            cached_tokens=2,
            total_ms=100.0,
        ),
        cs.RequestSample(ok=False, error="boom", total_ms=50.0),
    ]
    level = cs.aggregate_level(samples, concurrency=2, wall_s=0.5)
    assert level["ok"] == 1
    assert level["errors"] == 1
    assert level["error_examples"] == ["boom"]
    assert level["ttft_ms"]["p50"] == 10.0
    assert level["itl_ms"]["n"] == 2
    assert level["cache_hit_rate"] == 0.4
    assert level["throughput_tps"] == 6.0
    assert level["memory"] == {"rss_mib_max": None, "gpu_mem_mib_max": None}


def test_run_endpoint_uses_concurrency_and_request_count(endpoint):
    result = cs.run_endpoint(
        "fixture",
        endpoint,
        "fixture",
        "hello",
        levels=[2],
        requests=4,
        warmup=0,
        max_tokens=4,
        timeout_s=5,
    )
    level = result["levels"][0]
    assert level["concurrency"] == 2
    assert level["requests"] == 4
    assert level["ok"] == 4
    assert level["errors"] == 0
    assert level["throughput_tps"] > 0


def test_compare_endpoints_pairs_levels_and_marks_direction():
    baseline = {
        "levels": [
            {
                "concurrency": 1,
                "ttft_ms": {"p50": 10.0},
                "throughput_tps": 100.0,
                "memory": {"rss_mib_max": 500.0},
            }
        ]
    }
    candidate = {
        "levels": [
            {
                "concurrency": 1,
                "ttft_ms": {"p50": 8.0},
                "throughput_tps": 90.0,
                "memory": {"rss_mib_max": 400.0},
            }
        ]
    }
    rows = {row["metric"]: row for row in cs.compare_endpoints(baseline, candidate)}
    assert rows["ttft_ms.p50"]["verdict"] == "better"
    assert rows["ttft_ms.p50"]["delta_pct"] == -20.0
    assert rows["throughput_tps"]["verdict"] == "worse"
    assert rows["memory.rss_mib_max"]["verdict"] == "better"


def test_memory_sampler_reads_own_rss():
    with cs.MemorySampler(pid=os.getpid(), interval_s=0.01) as sampler:
        time.sleep(0.03)
    assert sampler.result()["rss_mib_max"] > 0
    assert cs.read_proc_rss_mib(999999999) is None


def test_parse_levels_dedupes_sorts_and_rejects_zero():
    assert cs._parse_levels("4,1,4") == [1, 4]
    with pytest.raises(ValueError):
        cs._parse_levels("0")


def test_main_runs_both_endpoints(endpoint, capsys):
    code = cs.main(
        [
            "--baseline-url",
            endpoint,
            "--candidate-url",
            endpoint,
            "--concurrency",
            "1",
            "--requests",
            "2",
            "--warmup",
            "0",
            "--max-tokens",
            "4",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "# Serving Comparison" in out
    assert "## Baseline vs candidate" in out


def _pair(trial, *, ttft=10.0, throughput=100.0, base_errors=0, cand_errors=0):
    return {
        "trial": trial,
        "baseline": {
            "ok": 2,
            "errors": base_errors,
            "throughput_tps": throughput,
            "ttft_ms": {"p50": ttft},
        },
        "candidate": {
            "ok": 2,
            "errors": cand_errors,
            "throughput_tps": throughput - 10.0,
            "ttft_ms": {"p50": ttft - 2.0},
        },
    }


def test_bootstrap_mean_ci_reproducible_and_brackets_mean():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    first = cs.bootstrap_mean_ci(values, resamples=500, seed=7)
    second = cs.bootstrap_mean_ci(values, resamples=500, seed=7)
    assert first == second
    assert first["n"] == 6
    assert first["ci_low"] <= first["mean"] <= first["ci_high"]


def test_bootstrap_mean_ci_requires_five_values():
    stats = cs.bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0], resamples=100, seed=0)
    assert stats["n"] == 4
    assert stats["mean"] == 2.5
    assert stats["ci_low"] is None and stats["ci_high"] is None
    assert "at least 5" in stats["reason"]


def test_paired_intervals_rejects_invalid_pairs():
    pairs = [_pair(trial) for trial in range(1, 6)] + [_pair(6, cand_errors=1)]
    summary = cs.paired_intervals(pairs, resamples=300, seed=3)
    assert summary["pairs"] == 6
    assert summary["valid_pairs"] == 5
    assert summary["rejected_pairs"] == [{"trial": 6, "reason": "failed requests"}]
    throughput = summary["metrics"]["throughput_tps"]
    assert throughput["n"] == 5
    assert throughput["mean"] == -10.0
    assert throughput["ci_low"] is not None
    assert summary["metrics"]["ttft_ms.p50"]["mean"] == -2.0


def test_paired_intervals_no_inference_under_five_pairs():
    summary = cs.paired_intervals([_pair(trial) for trial in range(1, 5)], resamples=100, seed=0)
    assert summary["valid_pairs"] == 4
    assert summary["metrics"]["throughput_tps"]["ci_low"] is None
    assert "at least 5" in summary["metrics"]["ttft_ms.p50"]["reason"]


def test_run_paired_endpoints_alternates_order(endpoint):
    baseline, candidate, paired = cs.run_paired_endpoints(
        "base",
        endpoint,
        "cand",
        endpoint,
        "fixture",
        "hello",
        levels=[2],
        trials=5,
        requests=2,
        warmup=0,
        max_tokens=4,
        timeout_s=5,
        bootstrap_seed=11,
        include_requests=True,
    )
    level = paired[0]
    assert [record["order"] for record in level["records"]] == ["AB", "BA", "AB", "BA", "AB"]
    assert level["valid_pairs"] == 5
    assert level["metrics"]["throughput_tps"]["ci_low"] is not None
    assert level["metrics"] == cs.paired_intervals(level["records"], seed=11)["metrics"]
    assert baseline["levels"][0]["requests"] == candidate["levels"][0]["requests"] == 10
    assert baseline["levels"][0]["ok"] == candidate["levels"][0]["ok"] == 10


def test_main_paired_mode_renders_intervals(endpoint, capsys):
    code = cs.main(
        [
            "--baseline-url",
            endpoint,
            "--candidate-url",
            endpoint,
            "--concurrency",
            "1",
            "--requests",
            "2",
            "--warmup",
            "0",
            "--max-tokens",
            "4",
            "--paired-trials",
            "5",
            "--bootstrap-seed",
            "5",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "## Paired AB/BA trials" in out
    assert "| 1 | throughput_tps | tok/s | 5/5 |" in out
    assert "insufficient" not in out


def test_main_rejects_negative_paired_trials(capsys):
    code = cs.main(
        ["--baseline-url", "http://127.0.0.1:1/v1", "--candidate-url", "http://127.0.0.1:1/v1", "--paired-trials", "-1"]
    )
    assert code == 2
    assert "--paired-trials" in capsys.readouterr().err
