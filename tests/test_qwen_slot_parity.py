"""Qwen QSA slot parity across the 2048-token block boundary.

Opt-in real fixture (IPC + GPU engine). Set ``ZAKO_QWEN_SLOT_PARITY_CMD`` to a
``zako-core --serve-batch --max-slots 2 ...`` command with a Qwen model, e.g.::

    ZAKO_QWEN_SLOT_PARITY_CMD='./engines/zako/zako-core --model ... \
        --serve-batch --max-slots 2 --max-seq 4096' \
        pytest tests/test_qwen_slot_parity.py

The fixture prefills 2051 and 2052 tokens concurrently (both straddle the
2048-token QSA block boundary), submits the pair in both orders so the two
requests swap slots, cancels one request, and reuses its slot for a
replacement with a distinct prompt. Survivor and replacement greedy token IDs
must each match their own isolated single-request run. When the cancelled
stream's stale token would be observable at a reused index it is injected to
prove the parity check can fail; the helper's negative control is a clearly
synthetic mismatch, not a stale-KV claim.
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
MAX_NEW = int(os.environ.get("ZAKO_QWEN_SLOT_PARITY_MAX_NEW", "64"))
TIMEOUT_S = float(os.environ.get("ZAKO_QWEN_SLOT_PARITY_TIMEOUT_S", "900"))
CMD_ENV = "ZAKO_QWEN_SLOT_PARITY_CMD"
TOKEN_ID_ENV = "ZAKO_QWEN_SLOT_TOKEN_ID"
DEFAULT_TOKEN_ID = 9707
REPLACEMENT_TOKEN_ID = 4823


def _assert_token_parity(label, observed, reference):
    assert observed, f"{label}: no tokens observed"
    assert len(observed) == len(reference), (
        f"{label}: got {len(observed)} tokens, isolated run produced {len(reference)}")
    for index, (got, want) in enumerate(zip(observed, reference)):
        assert got == want, (
            f"{label}: mismatch at index {index}: got {got}, isolated {want}")


def _stale_injection(replacement, victim, reference):
    """Inject a genuinely stale victim token; never fabricate a mismatch.

    Returns ``(None, None)`` when the cancelled stream is observationally
    identical to the isolated reference, so a synthetic sentinel cannot be
    mistaken for stale-KV evidence.
    """
    for index in range(min(len(replacement), len(victim), len(reference))):
        if victim[index] != reference[index]:
            injected = list(replacement)
            injected[index] = victim[index]
            return injected, index
    return None, None


def test_parity_check_rejects_synthetic_mismatch():
    reference = [11, 22, 33, 44]
    _assert_token_parity("clean", list(reference), reference)
    # Synthetic mismatch proves the helper rejects a wrong token. It is not a
    # stale-KV injection and says nothing about engine behavior.
    injected = [11, 999, 33, 44]
    with pytest.raises(AssertionError, match="mismatch at index 1"):
        _assert_token_parity("synthetic", injected, reference)
    # No artificial sentinel when the victim is observationally identical.
    assert _stale_injection(list(reference), list(reference), reference) == (None, None)


class _Stream:
    def __init__(self):
        self.tokens = []
        self.error = None
        self.done = False
        self.cancel = threading.Event()
        self.started = threading.Event()
        self.finished = threading.Event()
        self.thread = None


def _prompt(length, token_id=None):
    if token_id is None:
        token_id = int(os.environ.get(TOKEN_ID_ENV, str(DEFAULT_TOKEN_ID)))
    return [token_id] * length


def _wait(rec, event, what):
    try:
        if not event.wait(TIMEOUT_S):
            raise TimeoutError(f"{what} timed out")
        if rec.error is not None:
            raise rec.error
    except BaseException:
        _stop(rec)
        raise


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


def _isolated(worker, prompt):
    rec = _start(worker, prompt, MAX_NEW)
    try:
        _wait(rec, rec.started, f"isolated prefill {len(prompt)}")
        rec.thread.join(TIMEOUT_S)
        assert rec.finished.is_set(), f"isolated run {len(prompt)} did not finish"
        if rec.error is not None:
            raise rec.error
    finally:
        _stop(rec)
    return rec.tokens


def _stop(rec):
    if rec.thread is None or rec.finished.is_set():
        return
    rec.cancel.set()
    rec.thread.join(TIMEOUT_S)


def _require_running(rec, what):
    if rec.error is not None:
        raise rec.error
    if rec.finished.is_set() or rec.done:
        pytest.skip(
            f"{what} finished before cancel/reuse; raise "
            f"ZAKO_QWEN_SLOT_PARITY_MAX_NEW (currently {MAX_NEW})")


def _round(worker, survivor_len, victim_len):
    replacement_prompt = _prompt(victim_len, REPLACEMENT_TOKEN_ID)
    survivor = _start(worker, _prompt(survivor_len), MAX_NEW)
    victim = _start(worker, _prompt(victim_len), MAX_NEW)
    replacement = None
    try:
        _wait(survivor, survivor.started, f"survivor prefill {survivor_len}")
        _wait(victim, victim.started, f"victim prefill {victim_len}")
        _require_running(victim, "victim")
        _require_running(survivor, "survivor")
        victim.cancel.set()
        victim.thread.join(TIMEOUT_S)
        assert victim.finished.is_set(), "cancelled request did not finish"
        if victim.error is not None:
            raise victim.error
        _require_running(survivor, "survivor")
        # stream_tokens wrote CANCEL before returning, so this ADD is read
        # after it and the engine holds the draining slot against reuse.
        replacement = _start(worker, replacement_prompt, MAX_NEW)
        _wait(replacement, replacement.started, f"replacement prefill {victim_len}")
        _require_running(survivor, "survivor")
        for rec in (survivor, replacement):
            rec.thread.join(TIMEOUT_S)
            assert rec.finished.is_set(), "request did not finish"
            if rec.error is not None:
                raise rec.error
    finally:
        for rec in (survivor, victim, replacement):
            if rec is not None:
                _stop(rec)
    return survivor, victim, replacement


def _max_slots(cmd):
    for index, token in enumerate(cmd):
        if token == "--max-slots" and index + 1 < len(cmd):
            value = cmd[index + 1]
        elif token.startswith("--max-slots="):
            value = token.split("=", 1)[1]
        else:
            continue
        try:
            return int(value)
        except ValueError:
            pytest.fail(f"{CMD_ENV}: invalid --max-slots value {value!r}")
    return None


def _engine_cmd():
    raw = os.environ.get(CMD_ENV, "").strip()
    if not raw:
        pytest.skip(f"set {CMD_ENV} to run the real Qwen QSA slot-parity fixture")
    cmd = shlex.split(raw)
    if "--serve-batch" not in cmd:
        pytest.fail(f"{CMD_ENV} must contain --serve-batch")
    exe = cmd[0]
    if not (Path(exe).is_file() or shutil.which(exe)):
        pytest.fail(f"engine binary not found: {exe}")
    slots = _max_slots(cmd)
    if slots is None:
        cmd += ["--max-slots", "2"]
    elif slots < 2:
        pytest.fail(f"{CMD_ENV} needs --max-slots >= 2, got {slots}")
    return cmd


def _engine_worker_class():
    try:
        from zako_serving.native import EngineWorker
    except Exception as exc:  # optional serving dependencies
        pytest.skip(f"zako_serving.native unavailable: {exc}")
    return EngineWorker


def test_qwen_qsa_slot_parity_after_cancel_and_reuse():
    cmd = _engine_cmd()
    engine_worker = _engine_worker_class()
    worker = engine_worker(
        cmd,
        max_inflight=2,
        token_stall_timeout_s=TIMEOUT_S,
        extra_env={"ZAKO_PREFIX_CACHE": "0"},
    )
    try:
        reference = {}
        for prompt in (
            _prompt(PREFILL_LENS[0]),
            _prompt(PREFILL_LENS[1]),
            _prompt(PREFILL_LENS[0], REPLACEMENT_TOKEN_ID),
            _prompt(PREFILL_LENS[1], REPLACEMENT_TOKEN_ID),
        ):
            reference[tuple(prompt)] = _isolated(worker, prompt)
        for survivor_len, victim_len in (
            (PREFILL_LENS[0], PREFILL_LENS[1]),
            (PREFILL_LENS[1], PREFILL_LENS[0]),
        ):
            survivor, victim, replacement = _round(
                worker, survivor_len, victim_len)
            _assert_token_parity(
                f"survivor {survivor_len}", survivor.tokens,
                reference[tuple(_prompt(survivor_len))])
            replacement_reference = reference[
                tuple(_prompt(victim_len, REPLACEMENT_TOKEN_ID))]
            _assert_token_parity(
                f"replacement {victim_len}", replacement.tokens,
                replacement_reference)
            injected, index = _stale_injection(
                replacement.tokens, victim.tokens, replacement_reference)
            if injected is not None:
                with pytest.raises(
                        AssertionError, match=f"mismatch at index {index}"):
                    _assert_token_parity(
                        "victim stale token", injected, replacement_reference)
    finally:
        worker.stop()
