#!/usr/bin/env python3
"""Offline protocol tests for benchmarks/bench_draft.py (no GPU or weights)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_draft as bd

FAKE_ENGINE = r'''#!/usr/bin/env python3
import json, os, sys

args = sys.argv[1:]

def opt(name):
    return args[args.index(name) + 1] if name in args else None

log = os.environ.get("FAKE_ENGINE_LOG")
if log:
    with open(log, "a") as handle:
        handle.write(json.dumps({
            "argv": args,
            "stale": {key: os.environ.get(key) for key in
                      ("ZAKO_DFLASH_TREE", "QWEN4_HYBRID_COPY", "BW_PAGED_KV")},
            "adaptive": os.environ.get("ZAKO_ADAPTIVE_SPEC"),
        }) + "\n")

print("READY 2 4096", flush=True)
for line in sys.stdin:
    parts = line.split()
    if not parts:
        continue
    if parts[0] == "QUIT":
        break
    if parts[0] != "ADD":
        continue
    rid = parts[1]
    if os.environ.get("FAKE_ERR"):
        print(f"ERR {rid} boom", flush=True)
        continue
    tokens = [11, 12, 13, 14]
    diverge = os.environ.get("FAKE_DIVERGE_T")
    if diverge and opt("--df-verify-t") == diverge:
        tokens = [11, 12, 99, 14]
    for token in tokens:
        print(f"TOK {rid} {token}", flush=True)
    print(f"DONE {rid} {len(tokens)} 100.0 50.0 2.5 cached_tokens=7", flush=True)
'''


@pytest.fixture()
def fake_engine(tmp_path: Path) -> list[str]:
    script = tmp_path / "fake_engine.py"
    script.write_text(FAKE_ENGINE)
    return [sys.executable, str(script)]


def test_sweep_configs_cli_args():
    configs = {c.name: c for c in bd.sweep_configs()}
    assert list(configs) == ["nospec", "t2", "t4", "t8", "adaptive"]
    assert configs["nospec"].cli_args() == ["--mode", "nospec"]
    assert configs["t2"].cli_args() == ["--df-verify-t", "2"]
    assert configs["adaptive"].cli_args() == []
    assert configs["adaptive"].env == {"ZAKO_ADAPTIVE_SPEC": "1"}
    assert configs["t2"].env == {}
    with pytest.raises(ValueError, match="outside"):
        bd.sweep_configs([1])


def test_clean_env_drops_stale_engine_knobs():
    env = bd.clean_env(
        base={"PATH": "/bin", "ZAKO_DFLASH_TREE": "1", "QWEN4_HYBRID_COPY": "1",
              "BW_PAGED_KV": "1", "CUDA_VISIBLE_DEVICES": "0"},
        overrides=["ZAKO_PREFIX_CACHE=0"],
    )
    assert env == {"PATH": "/bin", "CUDA_VISIBLE_DEVICES": "0", "ZAKO_PREFIX_CACHE": "0"}


def test_parse_done_exposes_metrics_and_optional_fields():
    stats = bd.parse_done("DONE r 4 100.0 50.0 2.5 cached_tokens=7".split())
    assert stats.completion_tokens == 4
    assert (stats.prefill_tps, stats.decode_tps, stats.avg_accept) == (100.0, 50.0, 2.5)
    assert stats.cached_tokens == 7
    bare = bd.parse_done("DONE r 2 10.0 0.0 cached_tokens=0".split())
    assert bare.avg_accept is None and bare.cached_tokens == 0


def test_sweep_runs_batch_cli_and_reports_throughput(fake_engine, tmp_path, monkeypatch):
    log = tmp_path / "engine.jsonl"
    monkeypatch.setenv("FAKE_ENGINE_LOG", str(log))
    results = bd.run_sweep(fake_engine, [1, 2, 3], 4, timeout_s=10)

    assert [r.config.name for r in results] == ["nospec", "t2", "t4", "t8", "adaptive"]
    assert all(r.token_ids == [11, 12, 13, 14] for r in results)
    assert len({r.token_sha256 for r in results}) == 1
    fixed = results[1]
    assert fixed.decode_tps == 50.0
    assert fixed.measured_decode_tps is not None and fixed.measured_decode_tps > 0
    assert fixed.avg_accept == 2.5

    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == 5
    assert all("--serve-batch" in rec["argv"] and "--max-slots" in rec["argv"] for rec in records)
    assert "--mode" in records[0]["argv"] and "--df-verify-t" not in records[0]["argv"]
    assert records[1]["argv"][records[1]["argv"].index("--df-verify-t") + 1] == "2"
    assert "--df-verify-t" not in records[-1]["argv"]
    assert [rec["adaptive"] for rec in records] == [None, None, None, None, "1"]


def test_sweep_scrubs_stale_env_for_every_config(fake_engine, tmp_path, monkeypatch):
    log = tmp_path / "engine.jsonl"
    monkeypatch.setenv("FAKE_ENGINE_LOG", str(log))
    monkeypatch.setenv("ZAKO_DFLASH_TREE", "1")
    monkeypatch.setenv("QWEN4_HYBRID_COPY", "1")
    monkeypatch.setenv("BW_PAGED_KV", "1")
    bd.run_sweep(fake_engine, [1, 2, 3], 4, timeout_s=10)
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == 5
    for record in records:
        assert record["stale"] == {"ZAKO_DFLASH_TREE": None, "QWEN4_HYBRID_COPY": None, "BW_PAGED_KV": None}


def test_sweep_fails_on_divergent_greedy_tokens(fake_engine, monkeypatch):
    monkeypatch.setenv("FAKE_DIVERGE_T", "4")
    with pytest.raises(bd.DraftMismatchError, match=r"t4: greedy tokens diverged.*index 2"):
        bd.run_sweep(fake_engine, [1, 2, 3], 4, timeout_s=10)


def test_sweep_checks_parity_when_nospec_is_not_first(fake_engine, monkeypatch):
    monkeypatch.setenv("FAKE_DIVERGE_T", "2")
    configs = [bd.DraftConfig("t2", verify_t=2), bd.DraftConfig("nospec", mode="nospec")]
    with pytest.raises(bd.DraftMismatchError, match=r"t2: greedy tokens diverged.*index 2"):
        bd.run_sweep(fake_engine, [1, 2, 3], 4, configs, timeout_s=10)


def test_engine_error_fails_the_run(fake_engine, monkeypatch):
    monkeypatch.setenv("FAKE_ERR", "1")
    with pytest.raises(bd.ProtocolError, match="boom"):
        bd.run_config(fake_engine, [1, 2, 3], 4, bd.DraftConfig("t2", verify_t=2), timeout_s=10)
