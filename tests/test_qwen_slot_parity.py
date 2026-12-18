"""Qwen QSA slot parity across the 2048-token block boundary.

Opt-in real fixture (IPC + GPU engine). Set ``ZAKO_QWEN_SLOT_PARITY_CMD`` to a
``zako-core --serve-batch --max-slots 2 ...`` command with a Qwen model, e.g.::

    ZAKO_QWEN_SLOT_PARITY_CMD='./engines/zako/zako-core --model ... \
        --serve-batch --max-slots 2 --max-seq 4096' \
        pytest tests/test_qwen_slot_parity.py

The fixture prefills 2051 and 2052 tokens concurrently (both straddle the
2048-token QSA block boundary), submits the pair in both orders so the two
requests swap slots, cancels one request, and reuses its slot for a
replacement. Survivor and replacement greedy token IDs must match isolated
single-request runs. The cancelled stream's stale token is injected at a
reused index to prove the parity check can fail.
"""
from __future__ import annotations

import os
import shlex
import shutil
import sys
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engines/zako/tools"))

PREFILL_LENS = (2051, 2052)
MAX_NEW = 12
TIMEOUT_S = float(os.environ.get("ZAKO_QWEN_SLOT_PARITY_TIMEOUT_S", "900"))
CMD_ENV = "ZAKO_QWEN_SLOT_PARITY_CMD"
TOKEN_ID_ENV = "ZAKO_QWEN_SLOT_TOKEN_ID"
DEFAULT_TOKEN_ID = 9707


def _assert_token_parity(label, observed, reference):
    assert observed, f"{label}: no tokens observed"
    assert len(observed) == len(reference), (
        f"{label}: got {len(observed)} tokens, isolated run produced {len(reference)}")
    for index, (got, want) in enumerate(zip(observed, reference)):
        assert got == want, (
            f"{label}: stale slot at index {index}: got {got}, isolated {want}")


def _stale_injection(replacement, victim, reference):
    """Replace one reused index with the cancelled request's stale token."""
    injected = list(replacement)
    limit = min(len(injected), len(reference))
    assert limit > 0, "replacement produced no tokens"
    for index in range(min(limit, len(victim))):
        if victim[index] != reference[index]:
            injected[index] = victim[index]
            return injected, index
    # The cancelled stream is observationally identical; force the sentinel.
    index = min(limit, max(1, len(victim))) - 1
    injected[index] = reference[index] + 1
    return injected, index


def test_parity_check_rejects_injected_stale_index():
    reference = [11, 22, 33, 44]
    _assert_token_parity("clean", list(reference), reference)
    injected, index = _stale_injection(list(reference), [11, 999, 33, 44], reference)
    assert index == 1
    with pytest.raises(AssertionError, match="stale slot at index 1"):
        _assert_token_parity("stale", injected, reference)


class _Stream:
    def __init__(self):
        self.tokens = []
        self.error = None
        self.done = False
        self.cancel = threading.Event()
        self.started = threading.Event()
        self.finished = threading.Event()
        self.thread = None


def _prompt(length):
    token_id = int(os.environ.get(TOKEN_ID_ENV, str(DEFAULT_TOKEN_ID)))
    return [token_id] * length


def _wait(rec, event, what):
    if not event.wait(TIMEOUT_S):
        raise TimeoutError(f"{what} timed out")
    if rec.error is not None:
        raise rec.error


def _start(worker, prompt, max_new):
    rec = _Stream()

    def run():
        try:
            for event, payload in worker.stream_tokens(
                prompt,
                max_new,
                [],
                cancel_event=rec.cancel,
                sampling={"temperature": 0.0},
                timeout_s=TIMEOUT_S,
            ):
                if event in ("tokens", "tok"):
                    rec.tokens.extend(int(t) for t in payload)
                    rec.started.set()
                elif event == "done":
                    rec.done = True
        except BaseException as exc:  # surfaced by _wait / join checks
            rec.error = exc
        finally:
            rec.finished.set()

    rec.thread = threading.Thread(target=run, daemon=True)
    rec.thread.start()
    return rec


def _isolated(worker, length):
    rec = _start(worker, _prompt(length), MAX_NEW)
    _wait(rec, rec.started, f"isolated prefill {length}")
    rec.thread.join(TIMEOUT_S)
    assert rec.finished.is_set(), f"isolated run {length} did not finish"
    if rec.error is not None:
        raise rec.error
    return rec.tokens


def _round(worker, survivor_len, victim_len):
    survivor = _start(worker, _prompt(survivor_len), MAX_NEW)
    victim = _start(worker, _prompt(victim_len), MAX_NEW)
    _wait(survivor, survivor.started, f"survivor prefill {survivor_len}")
    _wait(victim, victim.started, f"victim prefill {victim_len}")
    victim.cancel.set()
    victim.thread.join(TIMEOUT_S)
    assert victim.finished.is_set(), "cancelled request did not finish"
    # stream_tokens wrote CANCEL before returning, so the replacement ADD is
    # read after it and the engine holds the draining slot against reuse.
    assert not survivor.finished.is_set(), (
        "survivor finished before slot reuse; raise MAX_NEW for a valid round")
    replacement = _start(worker, _prompt(victim_len), MAX_NEW)
    try:
        _wait(replacement, replacement.started, f"replacement prefill {victim_len}")
        for rec in (survivor, replacement):
            rec.thread.join(TIMEOUT_S)
            assert rec.finished.is_set(), "request did not finish"
            if rec.error is not None:
                raise rec.error
    finally:
        if not replacement.finished.is_set():
            replacement.cancel.set()
            replacement.thread.join(TIMEOUT_S)
    return survivor, victim, replacement


def _engine_cmd():
    raw = os.environ.get(CMD_ENV, "").strip()
    if not raw:
        pytest.skip(f"set {CMD_ENV} to run the real Qwen QSA slot-parity fixture")
    cmd = shlex.split(raw)
    if "--serve-batch" not in cmd:
        pytest.skip(f"{CMD_ENV} must contain --serve-batch")
    exe = cmd[0]
    if not (Path(exe).is_file() or shutil.which(exe)):
        pytest.skip(f"engine binary not found: {exe}")
    if "--max-slots" not in cmd and not any(t.startswith("--max-slots=") for t in cmd):
        cmd += ["--max-slots", "2"]
    return cmd


def _engine_worker_class():
    try:
        from zako_serving.native import EngineWorker
    except Exception as exc:  # optional serving dependencies
        pytest.skip(f"zako_serving.native unavailable: {exc}")
    return EngineWorker


def test_qwen_qsa_slot_parity_after_cancel_and_reuse():
    engine_worker = _engine_worker_class()
    cmd = _engine_cmd()
    worker = engine_worker(
        cmd,
        max_inflight=2,
        token_stall_timeout_s=TIMEOUT_S,
        extra_env={"ZAKO_PREFIX_CACHE": "0"},
    )
    try:
        reference = {length: _isolated(worker, length) for length in PREFILL_LENS}
        for survivor_len, victim_len in (
            (PREFILL_LENS[0], PREFILL_LENS[1]),
            (PREFILL_LENS[1], PREFILL_LENS[0]),
        ):
            survivor, victim, replacement = _round(
                worker, survivor_len, victim_len)
            _assert_token_parity(
                f"survivor {survivor_len}", survivor.tokens, reference[survivor_len])
            _assert_token_parity(
                f"replacement {victim_len}", replacement.tokens, reference[victim_len])
            injected, index = _stale_injection(
                replacement.tokens, victim.tokens, reference[victim_len])
            with pytest.raises(AssertionError, match=f"stale slot at index {index}"):
                _assert_token_parity("injected stale index", injected, reference[victim_len])
    finally:
        worker.stop()
