#!/usr/bin/env python3
"""Focused tests for the M0e sustained-decode receipt gate."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
for path in (BENCH_DIR, REPO_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import bench_sustained_decode as bsd
from eval_long_context import DeterministicWhitespaceTokenizer


def receipt(
    prompt: object = bsd.PROMPT_TOKENS,
    completion: object = bsd.COMPLETION_TOKENS,
    finish: object = "length",
) -> bsd.DecodeReceipt:
    return bsd.DecodeReceipt(
        prompt_tokens=prompt,  # type: ignore[arg-type]
        completion_tokens=completion,  # type: ignore[arg-type]
        finish_reason=finish,  # type: ignore[arg-type]
        usage_present=True,
    )


class TestExtractReceipt:
    def test_reads_usage_and_finish_reason(self):
        body = {
            "id": "cmpl-1",
            "choices": [{"index": 0, "text": "x", "finish_reason": "length"}],
            "usage": {"prompt_tokens": 98043, "completion_tokens": 32768, "total_tokens": 130811},
        }
        got = bsd.extract_receipt(body)
        assert got == bsd.DecodeReceipt(98043, 32768, "length", True)

    def test_missing_usage_is_not_admitted(self):
        got = bsd.extract_receipt({"id": "cmpl-1", "choices": [{"finish_reason": "length"}]})
        assert got.usage_present is False
        assert got.prompt_tokens is None
        assert got.completion_tokens is None

    def test_partial_or_malformed_usage_is_not_admitted(self):
        assert bsd.extract_receipt({"usage": {"prompt_tokens": 98043}}).completion_tokens is None
        bad = bsd.extract_receipt({"usage": {"prompt_tokens": "98043", "completion_tokens": 32768}})
        assert bad.prompt_tokens is None
        boolean = bsd.extract_receipt({"usage": {"prompt_tokens": True, "completion_tokens": 32768}})
        assert boolean.prompt_tokens is None

    def test_missing_choice_or_finish_reason(self):
        body = {"usage": {"prompt_tokens": 98043, "completion_tokens": 32768}}
        assert bsd.extract_receipt(body).finish_reason is None
        body["choices"] = [{"finish_reason": None}]
        assert bsd.extract_receipt(body).finish_reason is None


class TestValidateReceipt:
    def test_exact_full_length_receipt_passes(self):
        result = bsd.validate_receipt(receipt())
        assert result.verdict is bsd.Verdict.PASS
        assert result.reasons == ()

    def test_early_eos_is_inconclusive(self):
        result = bsd.validate_receipt(receipt(completion=32767, finish="stop"))
        assert result.verdict is bsd.Verdict.INCONCLUSIVE
        assert "early EOS" in result.reasons[0]

    def test_stop_at_full_length_is_not_length_termination(self):
        result = bsd.validate_receipt(receipt(finish="stop"))
        assert result.verdict is bsd.Verdict.FAIL
        assert "finish_reason" in result.reasons[0]

    def test_length_termination_before_budget_is_a_failure(self):
        result = bsd.validate_receipt(receipt(completion=100, finish="length"))
        assert result.verdict is bsd.Verdict.FAIL

    def test_missing_usage_is_rejected(self):
        result = bsd.validate_receipt(bsd.DecodeReceipt(None, None, "length", False))
        assert result.verdict is bsd.Verdict.FAIL
        assert result.reasons == ("missing usage",)

    def test_missing_usage_field_is_rejected_even_with_finish_reason(self):
        result = bsd.validate_receipt(receipt(completion=None))
        assert result.verdict is bsd.Verdict.FAIL
        assert "missing usage.completion_tokens" in result.reasons

    def test_missing_finish_reason_is_rejected(self):
        result = bsd.validate_receipt(receipt(finish=None))
        assert result.verdict is bsd.Verdict.FAIL
        assert "missing choices[0].finish_reason" in result.reasons

    @pytest.mark.parametrize("prompt_tokens", [0, 98042, 98044])
    def test_prompt_token_count_must_match_exactly(self, prompt_tokens):
        result = bsd.validate_receipt(receipt(prompt=prompt_tokens))
        assert result.verdict is bsd.Verdict.FAIL
        assert "prompt_tokens" in result.reasons[0]

    def test_completion_over_budget_fails(self):
        result = bsd.validate_receipt(receipt(completion=32769, finish="length"))
        assert result.verdict is bsd.Verdict.FAIL


class TestExactPromptBuilder:
    def test_builds_exact_requested_length(self):
        tok = DeterministicWhitespaceTokenizer()
        text = bsd.build_exact_token_prompt(tok, 5000)
        assert len(tok.encode(text, add_special_tokens=False)) == 5000

    def test_builds_the_real_sustained_decode_prompt_length(self):
        tok = DeterministicWhitespaceTokenizer()
        text = bsd.build_exact_token_prompt(tok, bsd.PROMPT_TOKENS)
        assert len(tok.encode(text, add_special_tokens=False)) == 98043

    @pytest.mark.parametrize("target", [0, -1])
    def test_rejects_nonpositive_target(self, target):
        with pytest.raises(ValueError):
            bsd.build_exact_token_prompt(DeterministicWhitespaceTokenizer(), target)
