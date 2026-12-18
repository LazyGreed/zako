#!/usr/bin/env python3
"""Offline and opt-in native tests for the long-context retrieval benchmark.

Offline tests use a deterministic stub tokenizer and a fake EngineWorker. The
native test follows tests/test_qwen_prefix_matrix.py: it is skipped unless
``ZAKO_RETRIEVAL_CMD`` and ``ZAKO_RETRIEVAL_TOKENIZER`` point at an engine and a
local tokenizer.json, and it skips any context length that does not fit the
engine's ``--max-seq`` budget.
"""
from __future__ import annotations

import os
import shlex
import shutil
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for path in (BENCH_DIR, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import bench_retrieval as br
from eval_long_context import DeterministicWhitespaceTokenizer

MODES = ("nospec", "hybrid")


@pytest.fixture()
def tok() -> DeterministicWhitespaceTokenizer:
    return DeterministicWhitespaceTokenizer()


class _FakeWorker:
    def __init__(self, replies: dict[str, list[int]]):
        self._replies = replies
        self.calls: list[tuple[str | None, list[int]]] = []

    def stream_tokens(self, prompt, max_new, stop_ids, mode=None, **kwargs):
        self.calls.append((mode, list(prompt)))
        yield "tokens", list(self._replies[mode])


def _reply(tok: DeterministicWhitespaceTokenizer, case: br.RetrievalCase) -> list[int]:
    return tok.encode(case.passcode, add_special_tokens=False)


def test_build_case_records_actual_length_and_depth(tok):
    case = br.build_case(tok, 512, 0.5)
    assert case.length == 512
    assert case.actual_tokens == len(case.prompt_ids) == 512
    assert 0.4 < case.actual_depth < 0.6
    text = tok.decode(list(case.prompt_ids))
    assert text.count(case.passcode) == 1


def test_depths_move_the_needle_monotonically(tok):
    cases = [br.build_case(tok, 600, depth) for depth in br.DEPTHS]
    positions = [case.needle_at for case in cases]
    assert positions == sorted(positions)
    assert len(set(positions)) == len(positions)
    assert all(0.0 < case.actual_depth < 1.0 for case in cases)


def test_build_case_rejects_impossible_length(tok):
    with pytest.raises(ValueError, match="too short"):
        br.build_case(tok, 1, 0.5)


def test_parse_max_seq_accepts_both_flag_forms():
    assert br.parse_max_seq(["--serve-batch", "--max-seq", "32768"]) == 32768
    assert br.parse_max_seq(["--max-seq=4096"]) == 4096
    assert br.parse_max_seq(["--serve-batch"]) == 0
    with pytest.raises(ValueError):
        br.parse_max_seq(["--max-seq"])


def test_admit_rejects_prompt_plus_generation_over_max_seq():
    assert br.admit(32736, 32, 32768) == (True, "")
    admitted, reason = br.admit(32737, 32, 32768)
    assert not admitted
    assert "exceeds --max-seq 32768" in reason
    assert br.admit(120000, 32, 0) == (True, ""), "0 disables the guard"


def test_build_plan_skips_lengths_beyond_max_seq(tok):
    max_seq = br.CONTEXT_LENGTHS[1] + br.DEFAULT_MAX_NEW
    cases, skips = br.build_plan(
        tok, br.CONTEXT_LENGTHS, br.DEPTHS, br.DEFAULT_MAX_NEW, max_seq
    )
    assert {case.length for case in cases} == set(br.CONTEXT_LENGTHS[:2])
    assert [length for length, _, _ in skips] == [br.CONTEXT_LENGTHS[2]] * len(br.DEPTHS)
    assert all("exceeds --max-seq" in reason for _, _, reason in skips)


def test_run_retrieval_compares_answer_and_ids_by_mode(tok):
    case = br.build_case(tok, 256, 0.5)
    reply = _reply(tok, case)
    worker = _FakeWorker({"nospec": reply, "hybrid": reply})
    results = br.run_retrieval(tok, worker, [case], MODES)
    assert len(results) == 1
    assert [mode.mode for mode in results[0].modes] == list(MODES)
    assert all(mode.hit for mode in results[0].modes)
    assert [mode for mode, _ in worker.calls] == list(MODES)
    assert all(prompt == list(case.prompt_ids) for _, prompt in worker.calls)


def test_mode_id_mismatch_fails(tok):
    case = br.build_case(tok, 256, 0.5)
    reply = _reply(tok, case)
    worker = _FakeWorker({"nospec": reply, "hybrid": reply + [1]})
    with pytest.raises(AssertionError, match="IDs differ"):
        br.run_retrieval(tok, worker, [case], MODES)


def test_wrong_answer_is_a_miss_not_a_mode_mismatch(tok):
    case = br.build_case(tok, 256, 0.5)
    wrong = tok.encode("00000", add_special_tokens=False)
    results = br.run_retrieval(tok, _FakeWorker({"nospec": wrong, "hybrid": wrong}), [case], MODES)
    assert [mode.hit for mode in results[0].modes] == [False, False]


def test_results_json_records_actual_lengths_and_modes(tok):
    case = br.build_case(tok, 300, 0.25)
    results = br.run_retrieval(tok, _FakeWorker({"hybrid": _reply(tok, case)}), [case], ("hybrid",))
    payload = br.results_json(results)
    assert payload[0]["length"] == 300
    assert payload[0]["actual_tokens"] == 300
    assert payload[0]["actual_depth"] == pytest.approx(case.actual_depth)
    assert payload[0]["modes"][0]["mode"] == "hybrid"
    assert payload[0]["modes"][0]["hit"] is True


def _engine_cmd() -> list[str]:
    raw = os.environ.get(br.CMD_ENV, "").strip()
    if not raw:
        pytest.skip(f"set {br.CMD_ENV} to run the native retrieval benchmark")
    cmd = shlex.split(raw)
    exe = cmd[0]
    if not (Path(exe).is_file() or shutil.which(exe)):
        pytest.fail(f"engine binary not found: {exe}")
    return cmd


def _tokenizer_path() -> Path:
    raw = os.environ.get(br.TOKENIZER_ENV, "").strip()
    if not raw:
        pytest.skip(f"set {br.TOKENIZER_ENV} to run the native retrieval benchmark")
    path = Path(raw)
    if not path.is_file():
        pytest.fail(f"tokenizer not found: {path}")
    return path


def _engine_worker(cmd):
    tools = REPO_ROOT / "engines/zako/tools"
    sys.path.insert(0, str(tools))
    try:
        from zako_serving.native import EngineWorker
    except Exception as exc:  # optional serving dependencies
        pytest.skip(f"zako_serving.native unavailable: {exc}")
    return EngineWorker(cmd, max_inflight=1, token_stall_timeout_s=br.DEFAULT_TIMEOUT_S)


@pytest.mark.parametrize("length", br.CONTEXT_LENGTHS)
def test_qwen_retrieval_native(length):
    cmd = _engine_cmd()
    tokenizer_path = _tokenizer_path()
    max_seq = br.parse_max_seq(cmd)
    admitted, reason = br.admit(length, br.DEFAULT_MAX_NEW, max_seq)
    if not admitted:
        pytest.skip(reason)
    try:
        tok = br.LocalTokenizer(tokenizer_path)
    except Exception as exc:
        pytest.skip(f"local tokenizer unavailable: {exc}")
    modes = tuple(
        part
        for part in os.environ.get("ZAKO_RETRIEVAL_MODES", ",".join(br.DEFAULT_MODES)).split(",")
        if part
    )
    cases, skips = br.build_plan(tok, (length,), br.DEPTHS, br.DEFAULT_MAX_NEW, max_seq)
    assert cases and not skips
    worker = _engine_worker(cmd)
    try:
        results = br.run_retrieval(
            tok,
            worker,
            cases,
            modes,
            max_new=br.DEFAULT_MAX_NEW,
            timeout_s=br.DEFAULT_TIMEOUT_S,
        )
    finally:
        worker.stop()
    misses = [
        (result.case.depth, mode.mode, mode.answer)
        for result in results
        for mode in result.modes
        if not mode.hit
    ]
    assert not misses, f"retrieval misses: {misses}"
