#!/usr/bin/env python3
"""Strict sustained-decode receipt validation for an OpenAI-compatible backend.

The sustained-decode run is only accepted when the backend reports the exact
requested token counts and terminated because the output budget was exhausted:

  * prompt tokens   == 98,043
  * completion tokens == 32,768
  * finish_reason   == "length"

An early natural EOS is inconclusive: it says nothing about sustained decode
because the model stopped on its own.  A response without a complete `usage`
object is rejected outright.

Usage (live backend):
    python benchmarks/bench_sustained_decode.py \
        --base-url http://127.0.0.1:8989/v1 \
        --model qwen4 \
        --tokenizer /path/to/tokenizer.json

Usage (validate a saved OpenAI-compatible response):
    python benchmarks/bench_sustained_decode.py --receipt-file response.json

Exit codes: 0 PASS, 1 FAIL, 2 INCONCLUSIVE.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Protocol, Sequence

PROMPT_TOKENS: int = 98_043
COMPLETION_TOKENS: int = 32_768
EXPECTED_FINISH_REASON: str = "length"
EARLY_EOS_FINISH_REASON: str = "stop"

DEFAULT_BASE_URL: str = "http://127.0.0.1:8989/v1"
DEFAULT_MODEL: str = "qwen4"
DEFAULT_TIMEOUT_S: float = 3600.0

# Deterministic prose used to grow a prompt to an exact token count.
FILLER_TEXT: str = (
    "The decoder processes one token at a time while the key-value cache grows. "
    "Each step reads the previous state, computes attention over the cached keys, "
    "and appends the newly produced token. Sustained decode measures that loop "
    "over a long horizon, so the backend must report authoritative token counts "
    "and the reason the loop ended. "
)


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True)
class DecodeReceipt:
    """The fields of an OpenAI-compatible response that the gate trusts."""

    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    finish_reason: Optional[str]
    usage_present: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
            "usage_present": self.usage_present,
        }


@dataclass(frozen=True)
class ValidationResult:
    verdict: Verdict
    reasons: tuple[str, ...] = ()
    receipt: Optional[DecodeReceipt] = None

    @property
    def passed(self) -> bool:
        return self.verdict is Verdict.PASS

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"verdict": self.verdict.value, "reasons": list(self.reasons)}
        if self.receipt is not None:
            out["receipt"] = self.receipt.as_dict()
        return out


def _as_token_count(value: Any) -> Optional[int]:
    # bool is an int subclass; token counts must be real non-negative integers.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def extract_receipt(body: Mapping[str, Any]) -> DecodeReceipt:
    """Pull usage and finish reason out of one OpenAI-compatible response."""
    usage = body.get("usage")
    usage_present = isinstance(usage, dict) and bool(usage)
    prompt_tokens = _as_token_count(usage.get("prompt_tokens")) if isinstance(usage, dict) else None
    completion_tokens = _as_token_count(usage.get("completion_tokens")) if isinstance(usage, dict) else None

    finish_reason: Optional[str] = None
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        raw = choices[0].get("finish_reason")
        if isinstance(raw, str) and raw:
            finish_reason = raw

    return DecodeReceipt(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        finish_reason=finish_reason,
        usage_present=usage_present,
    )


def validate_receipt(
    receipt: DecodeReceipt,
    *,
    expected_prompt_tokens: int = PROMPT_TOKENS,
    expected_completion_tokens: int = COMPLETION_TOKENS,
) -> ValidationResult:
    """Apply the sustained-decode acceptance rules to one receipt."""
    reasons: list[str] = []

    if not receipt.usage_present:
        return ValidationResult(Verdict.FAIL, ("missing usage",), receipt)
    if receipt.prompt_tokens is None:
        reasons.append("missing usage.prompt_tokens")
    if receipt.completion_tokens is None:
        reasons.append("missing usage.completion_tokens")
    if receipt.finish_reason is None:
        reasons.append("missing choices[0].finish_reason")
    if reasons:
        return ValidationResult(Verdict.FAIL, tuple(reasons), receipt)

    assert receipt.prompt_tokens is not None
    assert receipt.completion_tokens is not None
    assert receipt.finish_reason is not None

    if receipt.prompt_tokens != expected_prompt_tokens:
        return ValidationResult(
            Verdict.FAIL,
            (f"prompt_tokens {receipt.prompt_tokens} != {expected_prompt_tokens}",),
            receipt,
        )
    if receipt.completion_tokens > expected_completion_tokens:
        return ValidationResult(
            Verdict.FAIL,
            (f"completion_tokens {receipt.completion_tokens} > {expected_completion_tokens}",),
            receipt,
        )

    if receipt.completion_tokens == expected_completion_tokens:
        if receipt.finish_reason == EXPECTED_FINISH_REASON:
            return ValidationResult(Verdict.PASS, (), receipt)
        return ValidationResult(
            Verdict.FAIL,
            (
                f"finish_reason {receipt.finish_reason!r} != {EXPECTED_FINISH_REASON!r} "
                f"at {expected_completion_tokens} completion tokens",
            ),
            receipt,
        )

    # Short completion: only a natural EOS makes the run inconclusive.
    if receipt.finish_reason == EARLY_EOS_FINISH_REASON:
        return ValidationResult(
            Verdict.INCONCLUSIVE,
            (
                f"early EOS after {receipt.completion_tokens}/{expected_completion_tokens} "
                "completion tokens; sustained decode not exercised",
            ),
            receipt,
        )
    return ValidationResult(
        Verdict.FAIL,
        (
            f"short completion {receipt.completion_tokens}/{expected_completion_tokens} "
            f"with finish_reason {receipt.finish_reason!r}",
        ),
        receipt,
    )


def build_exact_token_prompt(
    tokenizer: TokenizerLike,
    target_tokens: int = PROMPT_TOKENS,
    *,
    seed_text: str = FILLER_TEXT,
    max_rounds: int = 8,
) -> str:
    """Return text whose tokenizer encoding has exactly ``target_tokens`` ids.

    The prompt is grown from deterministic filler, truncated to the target id
    slice, then decoded and re-encoded until the round trip is exact.  A BPE
    tokenizer can merge across a truncation boundary, so the loop repairs the
    slice instead of assuming that decode(encode(x)) is length preserving.
    """
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    if not seed_text:
        raise ValueError("seed_text must be non-empty")

    text = seed_text
    base_ids = tokenizer.encode(text, add_special_tokens=False)
    while len(base_ids) < target_tokens:
        text = f"{text}\n{seed_text}"
        base_ids = tokenizer.encode(text, add_special_tokens=False)

    ids = base_ids[:target_tokens]
    for _ in range(max_rounds):
        text = tokenizer.decode(ids)
        got = tokenizer.encode(text, add_special_tokens=False)
        if len(got) == target_tokens:
            return text
        if len(got) < target_tokens:
            ids = got + base_ids[len(got):target_tokens]
        else:
            ids = got[:target_tokens]

    raise ValueError(
        f"tokenizer could not round-trip to exactly {target_tokens} tokens "
        f"(last attempt produced {len(tokenizer.encode(text, add_special_tokens=False))})"
    )


def load_tokenizer(path: str | os.PathLike[str]) -> TokenizerLike:
    from tokenizers import Tokenizer  # core project dependency

    tok = Tokenizer.from_file(str(path))

    class _TokenizerAdapter:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return tok.encode(text, add_special_tokens=add_special_tokens).ids

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            return tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

    return _TokenizerAdapter()


def request_decoded(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = COMPLETION_TOKENS,
    *,
    api_key: Optional[str] = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    ignore_eos: bool = False,
) -> dict[str, Any]:
    """POST one non-streaming /completions request and return the JSON body."""
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if ignore_eos:
        payload["ignore_eos"] = True

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = base_url.rstrip("/") + "/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not isinstance(body, dict):
        raise ValueError(f"backend returned non-object JSON: {type(body).__name__}")
    return body


def _write_json(path: Optional[str], report: Mapping[str, Any]) -> None:
    if not path:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _exit_code(verdict: Verdict) -> int:
    return {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.INCONCLUSIVE: 2}[verdict]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Strict sustained-decode receipt validation (M0e)")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tokenizer", help="tokenizer.json used to build the exact-length prompt")
    ap.add_argument("--api-key", default=os.environ.get("ZAKO_API_KEY"))
    ap.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS)
    ap.add_argument("--max-tokens", type=int, default=COMPLETION_TOKENS)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--ignore-eos", action="store_true", help="ask the backend to ignore EOS")
    ap.add_argument("--receipt-file", help="validate a saved OpenAI-compatible JSON response")
    ap.add_argument("--json-out", help="write the full report to this path")
    return ap


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    report: dict[str, Any] = {
        "id": "M0e",
        "expected": {
            "prompt_tokens": args.prompt_tokens,
            "completion_tokens": args.max_tokens,
            "finish_reason": EXPECTED_FINISH_REASON,
        },
    }

    if args.receipt_file:
        body = json.loads(Path(args.receipt_file).read_text(encoding="utf-8"))
        if not isinstance(body, dict):
            report.update({"verdict": Verdict.FAIL.value, "reasons": ["receipt is not a JSON object"]})
            _write_json(args.json_out, report)
            print(json.dumps(report, indent=2, sort_keys=True))
            return _exit_code(Verdict.FAIL)
    else:
        if not args.tokenizer:
            report.update(
                {
                    "verdict": Verdict.FAIL.value,
                    "reasons": ["--tokenizer is required for a live run (or use --receipt-file)"],
                }
            )
            _write_json(args.json_out, report)
            print(json.dumps(report, indent=2, sort_keys=True))
            return _exit_code(Verdict.FAIL)

        tokenizer = load_tokenizer(args.tokenizer)
        prompt = build_exact_token_prompt(tokenizer, args.prompt_tokens)
        measured = len(tokenizer.encode(prompt, add_special_tokens=False))
        if measured != args.prompt_tokens:
            raise AssertionError(f"prompt construction produced {measured} tokens")
        report["prompt_tokens_built"] = measured

        started = time.monotonic()
        try:
            body = request_decoded(
                args.base_url,
                args.model,
                prompt,
                args.max_tokens,
                api_key=args.api_key,
                timeout_s=args.timeout,
                ignore_eos=args.ignore_eos,
            )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as exc:
            report.update(
                {
                    "verdict": Verdict.FAIL.value,
                    "reasons": [f"backend request failed: {exc}"],
                    "elapsed_s": round(time.monotonic() - started, 3),
                }
            )
            _write_json(args.json_out, report)
            print(json.dumps(report, indent=2, sort_keys=True))
            return _exit_code(Verdict.FAIL)
        report["elapsed_s"] = round(time.monotonic() - started, 3)

    receipt = extract_receipt(body)
    result = validate_receipt(
        receipt,
        expected_prompt_tokens=args.prompt_tokens,
        expected_completion_tokens=args.max_tokens,
    )
    report.update(result.as_dict())
    report["backend"] = {
        "id": body.get("id"),
        "model": body.get("model"),
        "object": body.get("object"),
    }
    _write_json(args.json_out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return _exit_code(result.verdict)


if __name__ == "__main__":
    sys.exit(main())
