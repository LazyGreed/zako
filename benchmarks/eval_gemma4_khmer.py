#!/usr/bin/env python3
"""Khmer multimodal (text, vision, audio) evaluation harness for Gemma 4.

Self-contained Python 3 CLI using only the standard library. Targets any
OpenAI-compatible `/v1/chat/completions` endpoint (e.g., `zako-worker`) and
measures TTFT, decode tok/s, total latency, and Khmer output validity across:

  1. text   : Khmer factual summarization + structured JSON translation
  2. vision : Image understanding with Khmer prompt (default: red.png)
  3. audio  : Native audio understanding with Khmer prompt (default: seven.wav)

Exits 0 if all enabled modalities pass, 1 if any enabled modality fails.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:8989"
DEFAULT_MODEL = "gemma-4-12b-it"
DEFAULT_TIMEOUT_S = 180.0
ALL_MODALITIES = ("text", "vision", "audio")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = REPO_ROOT / "tests" / "fixtures" / "m0g" / "red.png"
DEFAULT_AUDIO = REPO_ROOT / "tests" / "fixtures" / "m0g" / "seven.wav"

KHMER_RE = re.compile(r"[\u1780-\u17FF]")
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class StreamMetrics:
    content: str
    ttft_ms: float
    total_ms: float
    prompt_tokens: int | None
    completion_tokens: int
    usage_reported: bool
    decode_tok_s: float
    finish_reason: str | None


@dataclass(frozen=True)
class CaseResult:
    modality: str
    case_id: str
    passed: bool
    ttft_ms: float
    decode_tok_s: float
    total_ms: float
    prompt_tokens: int | None
    completion_tokens: int
    khmer_chars: int
    detail: str
    output_preview: str


def _normalize_completions_url(base_url: str) -> str:
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/v1/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def _build_headers(api_key: str | None) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["X-Zako-Worker-Secret"] = api_key
    return headers


def _count_khmer_chars(text: str) -> int:
    return len(KHMER_RE.findall(text))


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    candidates: list[str] = []
    fence = JSON_FENCE_RE.search(stripped)
    if fence:
        candidates.append(fence.group(1))
    candidates.append(stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _stream_chat_completion(
    url: str,
    headers: dict[str, str],
    model: str,
    content: str | list[dict[str, Any]],
    max_tokens: int,
    timeout_s: float,
) -> StreamMetrics:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    t0 = time.perf_counter()
    first_token_t: float | None = None
    chunks: list[str] = []
    chunk_count = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        ctype = resp.headers.get("Content-Type", "")
        if "text/event-stream" not in ctype.lower():
            raw = resp.read().decode("utf-8", errors="replace")
            t_end = time.perf_counter()
            obj = json.loads(raw)
            choices = obj.get("choices") or []
            text = ""
            if choices:
                text = (choices[0].get("message") or {}).get("content") or ""
                finish_reason = choices[0].get("finish_reason")
            usage = obj.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            total_ms = (t_end - t0) * 1000.0
            eff_tokens = int(completion_tokens or max(1, len(text.split())))
            tok_s = eff_tokens / (total_ms / 1000.0) if total_ms > 0 else 0.0
            return StreamMetrics(
                content=text,
                ttft_ms=total_ms,
                total_ms=total_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=eff_tokens,
                usage_reported=completion_tokens is not None,
                decode_tok_s=tok_s,
                finish_reason=finish_reason,
            )

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = event.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])

            choices = event.get("choices") or []
            if choices:
                choice = choices[0]
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                piece = delta.get("content")
                if piece:
                    if first_token_t is None:
                        first_token_t = time.perf_counter()
                    chunks.append(piece)
                    chunk_count += 1

    t_end = time.perf_counter()
    total_ms = (t_end - t0) * 1000.0
    ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else total_ms
    usage_reported = completion_tokens is not None
    eff_tokens = completion_tokens if completion_tokens is not None else chunk_count

    decode_s = max(0.0, (total_ms - ttft_ms) / 1000.0)
    if eff_tokens > 1 and decode_s > 1e-6:
        decode_tok_s = (eff_tokens - 1) / decode_s
    elif eff_tokens > 0 and total_ms > 1e-3:
        decode_tok_s = eff_tokens / (total_ms / 1000.0)
    else:
        decode_tok_s = 0.0

    return StreamMetrics(
        content="".join(chunks),
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=eff_tokens,
        usage_reported=usage_reported,
        decode_tok_s=decode_tok_s,
        finish_reason=finish_reason,
    )


def _preview(text: str, limit: int = 96) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _run_case(
    modality: str,
    case_id: str,
    url: str,
    headers: dict[str, str],
    model: str,
    content: str | list[dict[str, Any]],
    max_tokens: int,
    timeout_s: float,
    validator: Any,
) -> CaseResult:
    try:
        m = _stream_chat_completion(
            url=url,
            headers=headers,
            model=model,
            content=content,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return CaseResult(
            modality=modality,
            case_id=case_id,
            passed=False,
            ttft_ms=0.0,
            decode_tok_s=0.0,
            total_ms=0.0,
            prompt_tokens=None,
            completion_tokens=0,
            khmer_chars=0,
            detail=f"HTTP {exc.code}: {_preview(body, 80)}",
            output_preview="",
        )
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return CaseResult(
            modality=modality,
            case_id=case_id,
            passed=False,
            ttft_ms=0.0,
            decode_tok_s=0.0,
            total_ms=0.0,
            prompt_tokens=None,
            completion_tokens=0,
            khmer_chars=0,
            detail=f"request error: {exc}",
            output_preview="",
        )

    khmer_chars = _count_khmer_chars(m.content)
    passed, detail = validator(m.content, khmer_chars)
    return CaseResult(
        modality=modality,
        case_id=case_id,
        passed=passed,
        ttft_ms=round(m.ttft_ms, 2),
        decode_tok_s=round(m.decode_tok_s, 2),
        total_ms=round(m.total_ms, 2),
        prompt_tokens=m.prompt_tokens,
        completion_tokens=m.completion_tokens,
        khmer_chars=khmer_chars,
        detail=detail,
        output_preview=_preview(m.content),
    )


def _eval_text(url: str, headers: dict[str, str], model: str, timeout_s: float) -> list[CaseResult]:
    def validate_factual(text: str, khmer_chars: int) -> tuple[bool, str]:
        if not text.strip():
            return False, "empty output"
        if khmer_chars < 15:
            return False, f"insufficient Khmer chars ({khmer_chars} < 15)"
        return True, f"valid Khmer ({khmer_chars} chars)"

    def validate_json(text: str, khmer_chars: int) -> tuple[bool, str]:
        obj = _extract_json_object(text)
        if obj is None:
            return False, "invalid JSON"
        kh_val = obj.get("khmer")
        if not isinstance(kh_val, str) or _count_khmer_chars(kh_val) < 3:
            return False, f"missing/non-Khmer 'khmer' field: {kh_val!r}"
        return True, f"valid JSON + Khmer ({_count_khmer_chars(kh_val)} chars)"

    factual = _run_case(
        modality="text",
        case_id="text_factual",
        url=url,
        headers=headers,
        model=model,
        content=(
            "សូមសង្ខេបអំពីប្រាសាទអង្គរវត្ត និងសារៈសំខាន់ប្រវត្តិសាស្ត្ររបស់វា"
            "ជាភាសាខ្មែរត្រឹម២ទៅ៣ប្រយោគ។"
        ),
        max_tokens=256,
        timeout_s=timeout_s,
        validator=validate_factual,
    )
    structured = _run_case(
        modality="text",
        case_id="text_json",
        url=url,
        headers=headers,
        model=model,
        content=(
            'បកប្រែប្រយោគ "Good morning, welcome to Phnom Penh." ទៅជាភាសាខ្មែរ '
            'ហើយឆ្លើយតបជា JSON តែប៉ុណ្ណោះដែលមាន key "khmer" និង "english"។'
        ),
        max_tokens=160,
        timeout_s=timeout_s,
        validator=validate_json,
    )
    return [factual, structured]


def _eval_vision(
    url: str,
    headers: dict[str, str],
    model: str,
    image_path: Path,
    expect_red: bool,
    timeout_s: float,
) -> list[CaseResult]:
    if not image_path.is_file():
        return [
            CaseResult(
                modality="vision",
                case_id="vision_khmer",
                passed=False,
                ttft_ms=0.0,
                decode_tok_s=0.0,
                total_ms=0.0,
                prompt_tokens=None,
                completion_tokens=0,
                khmer_chars=0,
                detail=f"image fixture not found: {image_path}",
                output_preview="",
            )
        ]

    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    data_url = f"data:{mime};base64,{b64}"

    def validate_vision(text: str, khmer_chars: int) -> tuple[bool, str]:
        if not text.strip():
            return False, "empty output"
        if khmer_chars < 2:
            return False, f"non-Khmer output ({khmer_chars} chars)"
        if expect_red:
            lower = text.lower()
            if "ក្រហម" not in text and "red" not in lower:
                return False, "expected red/ក្រហម not found"
            return True, f"matched red/ក្រហម ({khmer_chars} Khmer chars)"
        return True, f"valid Khmer vision response ({khmer_chars} chars)"

    res = _run_case(
        modality="vision",
        case_id="vision_khmer",
        url=url,
        headers=headers,
        model=model,
        content=[
            {
                "type": "text",
                "text": "តើរូបភាពនេះមានពណ៌អ្វី? សូមឆ្លើយជាភាសាខ្មែរដោយខ្លី។",
            },
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
        max_tokens=64,
        timeout_s=timeout_s,
        validator=validate_vision,
    )
    return [res]


def _eval_audio(
    url: str,
    headers: dict[str, str],
    model: str,
    audio_path: Path,
    expect_seven: bool,
    timeout_s: float,
) -> list[CaseResult]:
    if not audio_path.is_file():
        return [
            CaseResult(
                modality="audio",
                case_id="audio_khmer",
                passed=False,
                ttft_ms=0.0,
                decode_tok_s=0.0,
                total_ms=0.0,
                prompt_tokens=None,
                completion_tokens=0,
                khmer_chars=0,
                detail=f"audio fixture not found: {audio_path}",
                output_preview="",
            )
        ]

    fmt = audio_path.suffix.lstrip(".").lower() or "wav"
    b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")

    def validate_audio(text: str, khmer_chars: int) -> tuple[bool, str]:
        if not text.strip():
            return False, "empty output"
        if khmer_chars < 2:
            return False, f"non-Khmer output ({khmer_chars} chars)"
        if expect_seven:
            lower = text.lower()
            if not any(tok in text or tok in lower for tok in ("ប្រាំពីរ", "៧", "7", "seven")):
                return False, "expected seven/ប្រាំពីរ/7 not found"
            return True, f"matched seven/ប្រាំពីរ ({khmer_chars} Khmer chars)"
        return True, f"valid Khmer audio response ({khmer_chars} chars)"

    res = _run_case(
        modality="audio",
        case_id="audio_khmer",
        url=url,
        headers=headers,
        model=model,
        content=[
            {
                "type": "text",
                # Short 1s single-word clips trigger Gemma 4 12B's pure-Khmer text-only refusal;
                # requesting the spoken number + Khmer translation exercises genuine audio + Khmer.
                "text": "Which number is spoken? Answer with one word (English) and its Khmer translation.",
            },
            {"type": "input_audio", "input_audio": {"data": b64, "format": fmt}},
        ],
        max_tokens=64,
        timeout_s=timeout_s,
        validator=validate_audio,
    )
    return [res]


def _print_table(results: list[CaseResult], model: str) -> None:
    headers = ("Case", "Modality", "Status", "TTFT(ms)", "Decode(tok/s)", "Total(ms)", "Toks", "Khmer", "Detail")
    rows = [
        (
            r.case_id,
            r.modality,
            "PASS" if r.passed else "FAIL",
            f"{r.ttft_ms:.1f}",
            f"{r.decode_tok_s:.2f}",
            f"{r.total_ms:.1f}",
            str(r.completion_tokens),
            str(r.khmer_chars),
            r.detail,
        )
        for r in results
    ]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(f"Gemma 4 Khmer Multimodal Eval | model={model}")
    print(fmt.format(*headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt.format(*row))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Gemma 4 text, vision, and audio capabilities in Khmer."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"OpenAI-compatible base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model ID to evaluate (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key (falls back to ZAKO_API_KEY or ZAKO_WORKER_SECRET)",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional override path for vision image fixture (default: tests/fixtures/m0g/red.png)",
    )
    parser.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="Optional override path for audio fixture (default: tests/fixtures/m0g/seven.wav)",
    )
    parser.add_argument(
        "--modalities",
        default=",".join(ALL_MODALITIES),
        help="Comma-separated modalities to run: text,vision,audio (default: all)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT_S})",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Send a tiny warmup request before measuring modalities (avoids cold lazy-load skew)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full JSON results",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    enabled = [m.strip().lower() for m in args.modalities.split(",") if m.strip()]
    unknown = [m for m in enabled if m not in ALL_MODALITIES]
    if unknown or not enabled:
        print(f"error: invalid --modalities {args.modalities!r}; choose from {ALL_MODALITIES}", file=sys.stderr)
        return 2

    api_key = args.api_key or os.environ.get("ZAKO_API_KEY") or os.environ.get("ZAKO_WORKER_SECRET")
    url = _normalize_completions_url(args.base_url)
    headers = _build_headers(api_key)

    warmup_ms: float | None = None
    if args.warmup:
        t0 = time.perf_counter()
        try:
            _stream_chat_completion(
                url=url,
                headers=headers,
                model=args.model,
                content="សួស្តី",
                max_tokens=4,
                timeout_s=args.timeout,
            )
            warmup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception as exc:
            print(f"warmup warning: {exc}", file=sys.stderr)

    results: list[CaseResult] = []
    if "text" in enabled:
        results.extend(_eval_text(url, headers, args.model, args.timeout))
    if "vision" in enabled:
        image_path = args.image if args.image is not None else DEFAULT_IMAGE
        results.extend(
            _eval_vision(
                url,
                headers,
                args.model,
                image_path,
                expect_red=(args.image is None),
                timeout_s=args.timeout,
            )
        )
    if "audio" in enabled:
        audio_path = args.audio if args.audio is not None else DEFAULT_AUDIO
        results.extend(
            _eval_audio(
                url,
                headers,
                args.model,
                audio_path,
                expect_seven=(args.audio is None),
                timeout_s=args.timeout,
            )
        )

    _print_table(results, args.model)
    all_passed = all(r.passed for r in results)

    if args.output_json is not None:
        report = {
            "model": args.model,
            "modalities": enabled,
            "warmup_ms": warmup_ms,
            "all_passed": all_passed,
            "results": [asdict(r) for r in results],
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
