#!/usr/bin/env python3
"""Deterministic quality suite for an OpenAI-compatible llama-server endpoint.

Cases come from a fixed prompt set stored in the repo
(benchmarks/quality/prompts.json, override with --prompts) and cover:

  * coding            -- generated Python is executed against fixed tests
  * math reasoning    -- numeric answer checked with a regex + tolerance
  * tool calling      -- structured function-call validity (name, JSON args, schema)
  * structured output -- JSON schema conformance
  * long-context      -- needle retrieval at several lengths and depths
  * perplexity        -- continuation perplexity from token logprobs

Every case reports its wall time, completion tokens, tokens/s and an
accuracy-per-second score (score / seconds; perplexity has no pass/fail score
and is reported separately). Scoring is exact match, regex, JSON schema,
retrieval hit or executed tests -- never a model judging a model.

Usage: scripts/quality_check.py --help
"""
import argparse
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PROMPTS = os.path.join(ROOT, "benchmarks", "quality", "prompts.json")


# --------------------------------------------------------------------------
# endpoint
# --------------------------------------------------------------------------

def endpoint_healthy(base, timeout=5):
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def http_json(url, payload=None, timeout=1800):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


_tokenize_source = None


def tokenize(base, text):
    global _tokenize_source
    try:
        toks = http_json(base + "/tokenize", {"content": text}, timeout=600)["tokens"]
        _tokenize_source = "server /tokenize"
        return toks
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    except urllib.error.URLError:
        pass
    _tokenize_source = "approximation: len(text)//4 (server /tokenize unavailable)"
    return [0] * max(1, len(text) // 4)


def chat(base, payload, timeout):
    t0 = time.monotonic()
    j = http_json(base + "/v1/chat/completions", payload, timeout=timeout)
    seconds = time.monotonic() - t0
    choice = (j.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {"content": msg.get("content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason"),
            "usage": j.get("usage") or {},
            "timings": j.get("timings") or {},
            "seconds": seconds}


def completion_with_logprobs(base, prompt, n_predict, timeout):
    payload = {"prompt": prompt, "n_predict": n_predict, "temperature": 0,
               "logprobs": True, "top_logprobs": 1}
    t0 = time.monotonic()
    try:
        j = http_json(base + "/v1/completions", payload, timeout=timeout)
        seconds = time.monotonic() - t0
        choice = (j.get("choices") or [{}])[0]
        logprobs = ((choice.get("logprobs") or {}).get("content") or [])
        text = choice.get("text") or ""
    except (RuntimeError, urllib.error.HTTPError):
        chat_payload = {
            "model": "qwen4",
            "messages": [{"role": "user", "content": f"Continue the following text verbatim without commentary:\n\n{prompt}"}],
            "max_tokens": n_predict,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        j = http_json(base + "/v1/chat/completions", chat_payload, timeout=timeout)
        seconds = time.monotonic() - t0
        choice = (j.get("choices") or [{}])[0]
        logprobs = ((choice.get("logprobs") or {}).get("content") or [])
        text = ((choice.get("message") or {}).get("content")) or ""
    return {"seconds": seconds, "logprobs": logprobs, "text": text,
            "usage": j.get("usage") or {}, "timings": j.get("timings") or {}}


# --------------------------------------------------------------------------
# deterministic scoring
# --------------------------------------------------------------------------

def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def _limits(mem_mib=512, cpu_s=10):
    """Resource limits for the generated-code child (best effort, not a jail)."""
    def apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mib * 2**20, mem_mib * 2**20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


def run_generated(code):
    """Run model-written code with limits; -I means no path/user env, no site."""
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True,
                          text=True, timeout=30, preexec_fn=_limits())


def extract_json(text):
    """First JSON value in text, or raise ValueError."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = dec.raw_decode(text[i:])
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON value found")


def validate_schema(value, schema, path="$"):
    """Small JSON-schema subset: type, required, properties, items, enum, const,
    numeric/length/array bounds, pattern, additionalProperties, anyOf/oneOf."""
    errors = []

    def type_ok(v, t):
        if t == "object":
            return isinstance(v, dict)
        if t == "array":
            return isinstance(v, list)
        if t == "string":
            return isinstance(v, str)
        if t == "integer":
            return isinstance(v, int) and not isinstance(v, bool)
        if t == "number":
            return isinstance(v, (int, float)) and not isinstance(v, bool)
        if t == "boolean":
            return isinstance(v, bool)
        if t == "null":
            return v is None
        return True

    t = schema.get("type")
    if t:
        types = t if isinstance(t, list) else [t]
        if not any(type_ok(value, x) for x in types):
            return [f"{path}: expected type {t}, got {type(value).__name__}"]
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in enum {schema['enum']!r}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required property {key!r}")
        props = schema.get("properties", {})
        for key, val in value.items():
            if key in props:
                errors.extend(validate_schema(val, props[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected property {key!r}")
            elif isinstance(schema.get("additionalProperties"), dict):
                errors.extend(validate_schema(val, schema["additionalProperties"], f"{path}.{key}"))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if isinstance(schema.get("items"), dict):
            for i, item in enumerate(value):
                errors.extend(validate_schema(item, schema["items"], f"{path}[{i}]"))
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: does not match {schema['pattern']!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: above maximum {schema['maximum']}")
    for key in ("anyOf", "oneOf"):
        if key in schema:
            matches = [i for i, sub in enumerate(schema[key])
                       if not validate_schema(value, sub, path)]
            if not matches:
                errors.append(f"{path}: matches none of {key}")
            elif key == "oneOf" and len(matches) > 1:
                errors.append(f"{path}: matches more than one of oneOf")
    return errors


# --------------------------------------------------------------------------
# prompt-set expansion
# --------------------------------------------------------------------------

def load_prompts(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema") != "qwen4.quality.prompts":
        raise SystemExit(f"{path}: not a qwen4.quality.prompts document")
    return doc


def build_needle(base, case, length_tokens, depth):
    filler = case["filler"]
    needle_line = f"\nIMPORTANT RECORD: the maintenance access code for vault 12 is {case['needle']}.\n"
    header = "Read the following notes and answer the question at the end.\n\n"
    tail = f"\n\nQuestion: {case['question']} Reply with the code only."
    fixed = len(tokenize(base, header + needle_line + tail))
    ft = len(tokenize(base, filler))
    budget = max(length_tokens - fixed, 0)
    before_target = int(budget * depth)
    before, before_n = "", 0
    while before_n + ft <= before_target:
        before += filler
        before_n += ft
    after, after_n = "", 0
    while after_n + ft <= budget - before_n:
        after += filler
        after_n += ft
    text = header + before + needle_line + after + tail
    return text, len(tokenize(base, text))


def expand_cases(base, doc, only, needle_lengths, needle_depths):
    cases = []
    for case in doc.get("cases", []):
        kind = case.get("kind")
        if case.get("scoring", {}).get("type") == "retrieval_hit":
            lengths = needle_lengths or case.get("lengths_tokens") or [1024]
            depths = needle_depths or case.get("depths") or [0.5]
            for length in lengths:
                for depth in depths:
                    text, tokens = build_needle(base, case, length, depth)
                    cases.append({"id": f"{case['id']}@{length}/{depth}", "kind": kind,
                                  "max_tokens": case.get("max_tokens", 128),
                                  "prompt": text, "tokens": tokens,
                                  "scoring": case["scoring"], "needle": case["needle"],
                                  "depth": depth, "length": length})
        else:
            cases.append(case)
    if only:
        needles = {"needle", "retrieval"}
        cases = [c for c in cases
                 if c["id"] in only or c["kind"] in only
                 or (c["kind"] == "needle" and needles & set(only))]
    return cases


# --------------------------------------------------------------------------
# case execution
# --------------------------------------------------------------------------

def payload_for(args, case):
    p = {"model": args.model,
         "messages": [{"role": "user", "content": case["prompt"]}],
         "max_tokens": args.max_tokens or case.get("max_tokens", 512),
         "temperature": 0,
         "seed": 0}
    if args.no_thinking:
        p["chat_template_kwargs"] = {"enable_thinking": False}
    if case.get("tools"):
        p["tools"] = case["tools"]
        p["tool_choice"] = "auto"
    return p


def score_case(base, args, case):
    kind = case["kind"]
    scoring = case["scoring"]
    stype = scoring["type"]
    result = {"id": case["id"], "kind": kind, "scoring": stype,
              "prompt_sha256": None, "prompt_tokens": case.get("tokens")}
    import hashlib
    result["prompt_sha256"] = hashlib.sha256(case["prompt"].encode()).hexdigest()
    try:
        if stype == "perplexity":
            r = completion_with_logprobs(base, case["prompt"],
                                         scoring.get("continuation_tokens", 64), args.timeout)
            lps = [x.get("logprob") for x in r["logprobs"] if isinstance(x.get("logprob"), (int, float))]
            ppl = math.exp(-sum(lps) / len(lps)) if lps else None
            result.update({"seconds": r["seconds"], "usage": r["usage"], "timings": r["timings"],
                           "perplexity": ppl, "logprob_tokens": len(lps),
                           "pass": None, "score": None,
                           "detail": {"definition": "continuation perplexity: exp(-mean logprob) over "
                                                    "greedy continuation tokens, not corpus perplexity"}})
        else:
            r = chat(base, payload_for(args, case), args.timeout)
            content = r["content"]
            detail = {"answer": content[:2000]}
            if stype == "python_tests":
                code = extract_code(content)
                proc = run_generated(code + "\n" + scoring["test_code"])
                ok = proc.stdout.strip().endswith("OK") and proc.returncode == 0
                detail.update({"code": code, "stdout": proc.stdout[-1000:],
                               "stderr": proc.stderr[-1000:], "returncode": proc.returncode})
            elif stype == "numeric":
                nums = re.findall(scoring.get("regex", r"-?\d+(?:\.\d+)?"), content)
                expected = float(scoring["expected"])
                tol = float(scoring.get("tolerance", 1e-6))
                ok = any(abs(float(n) - expected) <= tol for n in nums)
                detail.update({"expected": expected, "numbers": nums})
            elif stype == "tool_call":
                calls = r["tool_calls"]
                problems = []
                if not calls:
                    problems.append("no tool_calls returned")
                for call in calls:
                    fn = (call.get("function") or {})
                    if fn.get("name") != scoring["function"]:
                        problems.append(f"unexpected function {fn.get('name')!r}")
                        continue
                    try:
                        arguments = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError as e:
                        problems.append(f"arguments are not JSON: {e}")
                        continue
                    for key, val in scoring.get("required", {}).items():
                        if arguments.get(key) != val:
                            problems.append(f"argument {key!r}={arguments.get(key)!r}, expected {val!r}")
                    if scoring.get("argument_schema"):
                        problems.extend(validate_schema(arguments, scoring["argument_schema"], "$.arguments"))
                ok = not problems
                detail.update({"tool_calls": calls, "problems": problems})
            elif stype == "json_schema":
                try:
                    value = extract_json(content)
                    errors = validate_schema(value, scoring["schema"])
                    ok = not errors
                    detail.update({"value": value, "schema_errors": errors})
                except ValueError as e:
                    ok = False
                    detail.update({"schema_errors": [str(e)]})
            elif stype == "retrieval_hit":
                needle = case["needle"]
                ok = needle in content
                detail.update({"needle": needle, "depth": case.get("depth"),
                               "length": case.get("length")})
            else:
                raise SystemExit(f"{case['id']}: unknown scoring type {stype!r}")
            usage = r["usage"]
            timings = r["timings"]
            result.update({"seconds": r["seconds"], "usage": usage, "timings": timings,
                           "pass": ok, "score": 1.0 if ok else 0.0, "detail": detail,
                           "finish_reason": r["finish_reason"]})
    except Exception as e:  # noqa: BLE001 - one bad case must not kill the suite
        # perplexity has no pass/fail score; an endpoint error must not be
        # counted as a wrong answer in the accuracy aggregate
        result.update({"pass": None if stype == "perplexity" else False,
                       "score": None if stype == "perplexity" else 0.0,
                       "error": f"{type(e).__name__}: {e}"})

    tokens = (result.get("usage") or {}).get("completion_tokens")
    seconds = result.get("seconds")
    result["completion_tokens"] = tokens
    result["tokens_per_second"] = (tokens / seconds) if tokens and seconds else None
    timings = result.get("timings") or {}
    result["prefill_tps"] = timings.get("prompt_per_second")
    result["decode_tps"] = timings.get("predicted_per_second")
    result["accuracy_per_second"] = (result["score"] / seconds) if result.get("score") is not None and seconds else None
    return result


def aggregate(results):
    scored = [r for r in results if r.get("score") is not None]
    seconds = sum(r["seconds"] for r in scored if r.get("seconds"))
    tokens = sum(r.get("completion_tokens") or 0 for r in results)
    total_seconds = sum(r["seconds"] for r in results if r.get("seconds"))
    passed = sum(1 for r in scored if r.get("pass"))
    ppl = [r["perplexity"] for r in results if r.get("perplexity") is not None]
    by_kind = {}
    for r in results:
        k = r["kind"]
        entry = by_kind.setdefault(k, {"cases": 0, "scored": 0, "passed": 0,
                                       "seconds": 0.0, "completion_tokens": 0})
        entry["cases"] += 1
        entry["seconds"] += r.get("seconds") or 0
        entry["completion_tokens"] += r.get("completion_tokens") or 0
        if r.get("score") is not None:
            entry["scored"] += 1
            entry["passed"] += 1 if r.get("pass") else 0
    for entry in by_kind.values():
        entry["accuracy"] = (entry["passed"] / entry["scored"]) if entry["scored"] else None
        entry["accuracy_per_second"] = (entry["passed"] / entry["seconds"]) if entry["scored"] and entry["seconds"] else None
        entry["tokens_per_second"] = (entry["completion_tokens"] / entry["seconds"]) if entry["seconds"] else None
    return {
        "cases": len(results),
        "scored": len(scored),
        "passed": passed,
        "accuracy": (passed / len(scored)) if scored else None,
        "seconds": total_seconds,
        "completion_tokens": tokens,
        "tokens_per_second": (tokens / total_seconds) if total_seconds else None,
        "accuracy_per_second": (passed / seconds) if seconds else None,
        "perplexity": (sum(ppl) / len(ppl)) if ppl else None,
        "by_kind": by_kind,
    }


SCHEMA_SKELETON = {
    "schema": "qwen4.quality.result",
    "schema_version": 1,
    "generated_at_utc": "<UTC timestamp>",
    "provenance": {"command_line": "<argv joined>", "url": "<endpoint>",
                   "prompt_set": "benchmarks/quality/prompts.json",
                   "prompt_set_sha256": "<hex>", "tokenizer_source": "<source>",
                   "generation": {"temperature": 0, "seed": 0, "thinking": "<bool>",
                                  "max_tokens_override": "<int or null>"}},
    "cases": [{"id": "<case id>", "kind": "<kind>", "scoring": "<scoring type>",
               "prompt_sha256": "<hex>", "seconds": "<float>",
               "completion_tokens": "<int>", "tokens_per_second": "<float or null>",
               "prefill_tps": "<float or null>", "decode_tps": "<float or null>",
               "accuracy_per_second": "<float or null>",
               "pass": "<bool or null>", "score": "<float or null>",
               "detail": {}, "perplexity": "<float or null>"}],
    "summary": {"cases": "<int>", "scored": "<int>", "passed": "<int>",
                "accuracy": "<float or null>", "seconds": "<float>",
                "completion_tokens": "<int>", "tokens_per_second": "<float or null>",
                "accuracy_per_second": "<float or null>",
                "perplexity": "<float or null>", "by_kind": {}},
}


def print_result(r):
    if r.get("error"):
        print(f"{r['id']}: ERROR {r['error']}")
        return
    secs = f"{r['seconds']:.2f}s" if r.get("seconds") is not None else "-"
    tps = f"{r['tokens_per_second']:.2f}" if r.get("tokens_per_second") else "-"
    aps = f"{r['accuracy_per_second']:.3f}" if r.get("accuracy_per_second") is not None else "-"
    if r.get("score") is None:
        ppl = f"{r['perplexity']:.3f}" if r.get("perplexity") is not None else "-"
        print(f"{r['id']}: PERPLEXITY {ppl}  {secs}  {r.get('completion_tokens') or 0} tok  {tps} tok/s  acc/s {aps}")
    else:
        print(f"{r['id']}: {'PASS' if r.get('pass') else 'FAIL'}  {secs}  "
              f"{r.get('completion_tokens') or 0} tok  {tps} tok/s  acc/s {aps}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Deterministic quality suite (coding, math, tool calling, structured "
                    "output, needle retrieval, perplexity) for an OpenAI-compatible endpoint.",
        epilog=f"Default prompt set: {os.path.relpath(DEFAULT_PROMPTS, ROOT)}")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--prompts", default=DEFAULT_PROMPTS, help="fixed prompt set JSON")
    ap.add_argument("--only", action="append", default=[],
                    help="repeatable case id or kind (e.g. coding, math, tool, structured, needle, perplexity)")
    ap.add_argument("--needle-lengths", type=int, nargs="+", default=[],
                    help="override needle context lengths in tokens")
    ap.add_argument("--needle-depths", type=float, nargs="+", default=[],
                    help="override needle insertion depths (0.0 = start, 1.0 = end)")
    ap.add_argument("--max-tokens", type=int, default=0, help="override every case's max_tokens")
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--list-cases", action="store_true", help="list cases without calling the endpoint")
    ap.add_argument("--print-schema", action="store_true", help="print the result layout and exit")
    args = ap.parse_args(argv)

    if args.print_schema:
        print(json.dumps(SCHEMA_SKELETON, indent=2))
        return 0

    doc = load_prompts(args.prompts)
    if args.list_cases:
        base = args.url.rstrip("/")
        for case in expand_cases(base, doc, args.only, args.needle_lengths, args.needle_depths):
            print(f"{case['id']}  kind={case['kind']}  scoring={case['scoring']['type']}")
        return 0

    base = args.url.rstrip("/")
    if not endpoint_healthy(base):
        print(f"endpoint {base} is not healthy (GET {base}/health); start llama-server first",
              file=sys.stderr)
        return 2
    cases = expand_cases(base, doc, args.only, args.needle_lengths, args.needle_depths)
    if not cases:
        raise SystemExit("no cases selected")
    results = []
    for case in cases:
        r = score_case(base, args, case)
        results.append(r)
        print_result(r)
        sys.stdout.flush()

    summary = aggregate(results)
    print("summary: " + json.dumps(summary, sort_keys=True))
    out = {"schema": "qwen4.quality.result", "schema_version": 1,
           "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "provenance": {"command_line": " ".join(sys.argv if argv is None else [sys.argv[0], *argv]),
                          "url": base,
                          "prompt_set": os.path.relpath(args.prompts, ROOT),
                          "prompt_set_sha256": _file_sha256(args.prompts),
                          "tokenizer_source": _tokenize_source,
                          "generation": {"temperature": 0, "seed": 0,
                                         "thinking": not args.no_thinking,
                                         "max_tokens_override": args.max_tokens or None}},
           "cases": results, "summary": summary}
    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        os.makedirs(out_dir, exist_ok=True)
        tmp = args.json_out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
            f.write("\n")
        os.replace(tmp, args.json_out)
        print(f"wrote {args.json_out}")
    return 0


def _file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
