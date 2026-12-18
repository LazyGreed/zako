"""Qwen prefix-cache matrix: dense FP4 partial reuse, eviction, cold/cached.

The dense contiguous batch FP4 KV path can resume a partial prefix only at a
cold-prefill chunk boundary (or a GDN checkpoint boundary); unaligned partials
fall back to a cold prefill. Offline tests validate that expectation model with
a batch-slot prefix pool: longest full-token prefix, LRU eviction, 64-token
minimum. The native test is opt-in and needs an engine binary plus a Qwen model
on the DGX::

    ZAKO_QWEN_PREFIX_MATRIX_CMD='/path/to/zako-core --model /path/to/model \
        --max-slots 2 --max-seq 16384 --serve-batch --kv fp4' \
        pytest tests/test_qwen_prefix_matrix.py

The shelf prompt from the v58 repro is reused verbatim. Point
``ZAKO_QWEN_PREFIX_MATRIX_TOKENIZER`` at a tokenizer.json to encode it; without a
tokenizer the test falls back to deterministic token IDs of the same lengths.
Every expected ``cached_tokens`` count is exact.
"""
from __future__ import annotations

import os
import shlex
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CMD_ENV = "ZAKO_QWEN_PREFIX_MATRIX_CMD"
TOKENIZER_ENV = "ZAKO_QWEN_PREFIX_MATRIX_TOKENIZER"
DEFAULT_TOKENIZER = REPO_ROOT / "models/Atomic-Qwen4-35B-A3B-AD-Q4-NoMTP/tokenizer.json"
TIMEOUT_S = float(os.environ.get("ZAKO_QWEN_PREFIX_MATRIX_TIMEOUT_S", "900"))
MAX_NEW = int(os.environ.get("ZAKO_QWEN_PREFIX_MATRIX_MAX_NEW", "2"))
MIN_CACHED = 64
SESSIONS = 2
PF_CHUNK = 1024
GDN_INTERVAL = 0
QUERY_LEN = 4105
ALIGNED_LEN = 4096
UNALIGNED_BELOW = 4095
UNALIGNED_ABOVE = 4099
SPARSE_TOKEN = 4823
SPARSE_SEED = 2049  # above the sparse-prefill threshold, not chunk aligned

_ENGINE_ENV = {
    "ZAKO_PREFIX_CACHE": "1",
    "ZAKO_PREFIX_CACHE_SESSIONS": str(SESSIONS),
    "ZAKO_PREFIX_CACHE_MB": "768",
    "ZAKO_GDN_CHECKPOINT_INTERVAL": str(GDN_INTERVAL),
    "ZAKO_PF_CHUNK": str(PF_CHUNK),
    "ZAKO_QSA_SLOT_PREFILL": "0",
    "ZAKO_QSA_PHASE_PROF": "0",
    "ZAKO_PREFIX_SCHED": "0",
    "ZAKO_BATCH_INTERACTIVE_PREFILL": "1",
    "ZAKO_BATCH_FP4_GQA": "1",
    "BW_PAGED_KV": "0",
    "BW_TENSOR_READAHEAD_MB": "0",
}
_SPARSE_ENV = {**_ENGINE_ENV, "ZAKO_QSA_SLOT_PREFILL": "1"}


def _reuse_safe(P, N, prefill_chunk=PF_CHUNK, checkpoint_interval=GDN_INTERVAL):
    """Mirror prefix_partial_batch_reuse_safe for dense batch FP4 KV."""
    if P >= N:
        return P == N  # exact prompt reuse is preserved
    if P <= 0:
        return False
    if prefill_chunk > 0 and P % prefill_chunk == 0:
        return True
    return checkpoint_interval > 0 and P % checkpoint_interval == 0


class _PrefixModel:
    """Minimal batch-slot prefix pool: full prompts, LRU, exact-prefix lookup."""

    def __init__(self, sessions=SESSIONS, dense_fp4=True,
                 prefill_chunk=PF_CHUNK, checkpoint_interval=GDN_INTERVAL):
        self.sessions = sessions
        self.dense_fp4 = dense_fp4
        self.prefill_chunk = prefill_chunk
        self.checkpoint_interval = checkpoint_interval
        self.entries = []

    def lookup(self, prompt):
        best = 0
        for entry in self.entries:
            P = len(entry)
            if P > len(prompt) or P <= best:
                continue
            if self.dense_fp4 and not _reuse_safe(
                    P, len(prompt), self.prefill_chunk, self.checkpoint_interval):
                continue
            if prompt[:P] == entry:
                best = P
        return best

    def record(self, prompt):
        if len(prompt) < MIN_CACHED:
            return
        for index, entry in enumerate(self.entries):
            if entry == prompt:
                self.entries.append(self.entries.pop(index))
                return
        while len(self.entries) >= self.sessions:
            self.entries.pop(0)
        self.entries.append(list(prompt))


def _dense(length, salt=0):
    return [1000 + salt + (index * 37) % 40000 for index in range(length)]


def _sparse(length):
    return [SPARSE_TOKEN] * length


def _shelf_prompt():
    """The v58 repro shelf prompt; deterministic IDs when no tokenizer exists."""
    path = Path(os.environ.get(TOKENIZER_ENV, str(DEFAULT_TOKENIZER)))
    if not path.is_absolute():
        path = REPO_ROOT / path
    if path.is_file():
        try:
            from tokenizers import Tokenizer
        except Exception:  # optional tokenizer dependency
            pass
        else:
            tokenizer = Tokenizer.from_file(str(path))
            text = "".join(
                f"Shelf {i} holds book {(i * 37) % 103}.\n" for i in range(850))
            base = tokenizer.encode(text).ids[:UNALIGNED_ABOVE]
            suffix = tokenizer.encode(
                "\nThe capital of France is", add_special_tokens=False).ids
            if len(base) + len(suffix) == QUERY_LEN:
                return base + suffix
    return _dense(QUERY_LEN, 11)


def _fillers():
    return (_dense(97, 7000), _dense(97, 7500), _dense(97, 8000),
            _dense(97, 8500))


def _dense_plan():
    """Dense FP4 matrix: 4095/4096/4099 restores versus a cold 4105 prompt.

    Each seed is followed by a filler so the previous full 4105 entry is
    evicted before the restore; otherwise it would exact-hit and mask the
    partial-reuse decision.
    """
    query = _shelf_prompt()
    f0, f1, f2, f3 = _fillers()
    steps = [("cold 4105", query)]
    for n, filler in ((UNALIGNED_ABOVE, f0), (ALIGNED_LEN, f1),
                      (UNALIGNED_BELOW, f2)):
        steps.append((f"seed {n}", query[:n]))
        steps.append((f"filler {n}", filler))
        steps.append((f"restore {n} vs cold 4105", query))
    steps.append(("seed 4099 exact", query[:UNALIGNED_ABOVE]))
    steps.append(("exact 4099", query[:UNALIGNED_ABOVE]))
    sparse = _sparse(QUERY_LEN)
    steps.append((f"seed sparse {SPARSE_SEED}", sparse[:SPARSE_SEED]))
    steps.append(("filler sparse", f3))
    steps.append(("dense sparse is unaligned", sparse))
    model = _PrefixModel(dense_fp4=True)
    plan = []
    for label, prompt in steps:
        expected = model.lookup(prompt)
        model.record(prompt)
        plan.append((label, prompt, expected))
    return plan


def _sparse_plan():
    """Opt-in sparse prefill keeps partial reuse above 2048 tokens."""
    query = _sparse(QUERY_LEN)
    f0 = _dense(97, 9000)
    steps = [
        ("cold sparse 4105", query),
        (f"seed sparse {SPARSE_SEED}", query[:SPARSE_SEED]),
        ("filler sparse", f0),
        ("opt-in sparse restores 2049", query),
        ("exact sparse 4105", query),
    ]
    model = _PrefixModel(dense_fp4=False)
    plan = []
    for label, prompt in steps:
        expected = model.lookup(prompt)
        model.record(prompt)
        plan.append((label, prompt, expected))
    return plan


def _check_cached(label, observed, expected, prompt_len):
    assert 0 <= observed <= prompt_len, (
        f"{label}: cached {observed} outside [0, {prompt_len}]")
    assert observed == expected, (
        f"{label}: cached {observed}, expected {expected}")
    if observed:
        assert observed >= MIN_CACHED, (
            f"{label}: hit below the {MIN_CACHED}-token minimum")


def test_dense_fp4_partial_reuse_requires_alignment():
    aligned = _PrefixModel(4)
    aligned.record(_dense(ALIGNED_LEN))
    assert aligned.lookup(_dense(QUERY_LEN)) == ALIGNED_LEN
    unaligned = _PrefixModel(4)
    unaligned.record(_dense(UNALIGNED_ABOVE))
    assert unaligned.lookup(_dense(QUERY_LEN)) == 0
    opt_in = _PrefixModel(4, dense_fp4=False)
    opt_in.record(_dense(UNALIGNED_ABOVE))
    assert opt_in.lookup(_dense(QUERY_LEN)) == UNALIGNED_ABOVE


def test_checkpoint_interval_boundaries_allow_partial_reuse():
    assert not _reuse_safe(UNALIGNED_BELOW, QUERY_LEN, checkpoint_interval=4096)
    assert _reuse_safe(ALIGNED_LEN, QUERY_LEN, checkpoint_interval=4096)
    assert _reuse_safe(2048, QUERY_LEN, prefill_chunk=4096, checkpoint_interval=2048)


def test_short_grown_prompt_is_not_a_dense_partial_restore():
    model = _PrefixModel(4)
    model.record(_dense(128))
    assert model.lookup(_dense(129)) == 0, "128 is not a 1024-token boundary"


def test_prefix_model_rejects_mismatches_and_shorter_prompts():
    prompt = _dense(UNALIGNED_ABOVE)
    model = _PrefixModel(4)
    model.record(prompt)
    changed = list(prompt)
    changed[100] += 1
    assert model.lookup(changed) == 0
    assert model.lookup(prompt[:-1]) == 0
    assert model.lookup([]) == 0


def test_prefix_model_evicts_least_recently_used():
    model = _PrefixModel(2)
    a, b, c = _dense(80, 0), _dense(80, 100), _dense(80, 200)
    model.record(a)
    model.record(b)
    model.record(a)  # a restore refreshes a; b is now the oldest
    model.record(c)
    assert model.lookup(b) == 0
    assert model.lookup(a) == 80
    assert model.lookup(c) == 80


def test_dense_plan_falls_back_to_cold_for_unaligned_partials():
    plan = _dense_plan()
    assert [expected for _, _, expected in plan] == [
        0, 0, 0, 0, 0, 0, 4096, 0, 0, 0, 0, 4099, 0, 0, 0]
    counts = {label: expected for label, _, expected in plan}
    assert counts["cold 4105"] == 0
    assert counts["restore 4096 vs cold 4105"] == 4096
    assert counts["restore 4095 vs cold 4105"] == 0
    assert counts["restore 4099 vs cold 4105"] == 0
    assert counts["exact 4099"] == 4099
    assert counts["dense sparse is unaligned"] == 0


def test_sparse_plan_reuses_only_when_opted_in():
    plan = _sparse_plan()
    assert [expected for _, _, expected in plan] == [0, 0, 0, SPARSE_SEED, QUERY_LEN]
    for label, prompt, expected in plan:
        _check_cached(label, expected, expected, len(prompt))


def test_cached_count_guard_rejects_impossible_values():
    _check_cached("valid", 96, 96, 100)
    for observed, expected, prompt_len in (
        (97, 96, 100),
        (96, 96, 50),
        (-1, 96, 100),
        (32, 32, 100),
    ):
        with pytest.raises(AssertionError):
            _check_cached("bad", observed, expected, prompt_len)


def _engine_cmd():
    raw = os.environ.get(CMD_ENV, "").strip()
    if not raw:
        pytest.skip(f"set {CMD_ENV} to run the native Qwen prefix matrix")
    cmd = shlex.split(raw)
    required = (("--serve-batch", None), ("--max-slots", "2"),
                ("--max-seq", "16384"), ("--kv", "fp4"))
    for flag, value in required:
        if flag not in cmd:
            pytest.fail(f"{CMD_ENV} must contain {flag}")
        if value is not None:
            index = cmd.index(flag)
            if index + 1 >= len(cmd) or cmd[index + 1] != value:
                pytest.fail(f"{CMD_ENV} must contain {flag} {value}")
    exe = cmd[0]
    if not (Path(exe).is_file() or shutil.which(exe)):
        pytest.fail(f"engine binary not found: {exe}")
    return cmd


def _engine_worker(cmd, extra_env):
    sys.path.insert(0, str(REPO_ROOT / "engines/zako/tools"))
    try:
        from zako_serving.native import EngineWorker
    except Exception as exc:  # optional serving dependencies
        pytest.skip(f"zako_serving.native unavailable: {exc}")
    import inspect
    if "extra_env" not in inspect.signature(EngineWorker).parameters:
        pytest.fail("EngineWorker lacks extra_env support")
    return EngineWorker(
        cmd,
        max_inflight=1,
        token_stall_timeout_s=TIMEOUT_S,
        extra_env=extra_env,
    )


def _generate(worker, prompt):
    cached = None
    tokens = []
    for event, payload in worker.stream_tokens(
        prompt,
        MAX_NEW,
        [],
        sampling={"temperature": 0.0},
        timeout_s=TIMEOUT_S,
    ):
        if event in ("tokens", "tok"):
            tokens.extend(int(token) for token in payload)
        elif event == "done":
            cached = int(payload.get("cached_tokens", -1))
    assert cached is not None, "engine finished without DONE"
    assert tokens, "engine produced no tokens"
    return cached, tokens


class _FakeWorker:
    def __init__(self, counts):
        self._counts = iter(counts)
        self.prompts = []

    def stream_tokens(self, prompt, max_new, stop_ids, **kwargs):
        self.prompts.append(list(prompt))
        yield "tokens", [sum(prompt) % 997]
        yield "done", {"cached_tokens": next(self._counts)}


def _run_plan(worker, plan):
    query = plan[0][1]
    reference = None
    for label, prompt, expected in plan:
        cached, tokens = _generate(worker, prompt)
        _check_cached(label, cached, expected, len(prompt))
        if prompt == query:
            if reference is None:
                reference = tokens
            else:
                assert tokens == reference, (
                    f"{label}: restored tokens differ from cold prefill")


def test_plan_runner_accepts_only_exact_counts():
    plan = _dense_plan()
    fake = _FakeWorker([expected for _, _, expected in plan])
    _run_plan(fake, plan)
    assert fake.prompts == [prompt for _, prompt, _ in plan]
    bad = [expected for _, _, expected in plan]
    bad[0] = 1
    with pytest.raises(AssertionError, match="cached 1, expected 0"):
        _run_plan(_FakeWorker(bad), plan)


def test_qwen_prefix_matrix_native():
    cmd = _engine_cmd()
    dense_worker = _engine_worker(cmd, _ENGINE_ENV)
    try:
        _run_plan(dense_worker, _dense_plan())
    finally:
        dense_worker.stop()
    sparse_worker = _engine_worker(cmd, _SPARSE_ENV)
    try:
        _run_plan(sparse_worker, _sparse_plan())
    finally:
        sparse_worker.stop()
