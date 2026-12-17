#!/usr/bin/env python3
"""Independent Baseline Comparison Harness for zako v0.1.0 Evaluation Gate.

Unified runner comparing zako (core / lamq14) against independent external baselines:
  - llama.cpp (llama-cli / llama-server via --llama-bin / --llama-model)
  - ik_llama.cpp (via --ik-llama-bin / --ik-llama-model)
  - ollama (auto-detected if installed, via --ollama-model)
  - Any OpenAI-compatible HTTP endpoint (--baseline-url, --baseline-model, --baseline-name)

Runs identical prompts from bench_heldout_coding.HELDOUT_TASKS (or custom JSON),
emitting a side-by-side comparison JSON and Markdown table with honest
`not_installed` / `skipped` status whenever an external binary or config is absent
(never fabricating numbers).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_heldout_coding as bhc


def detect_installed_baselines() -> Dict[str, Optional[str]]:
    """Probe PATH for external inference baseline binaries (read-only)."""
    bins = ("llama-cli", "llama-bench", "llama-server", "ik-llama-cli", "ollama", "vllm")
    return {name: shutil.which(name) for name in bins}


def _not_installed_entry(name: str, kind: str, reason: str) -> Dict[str, Any]:
    return {
        "name": name,
        "kind": kind,
        "status": "not_installed",
        "reason": reason,
        "tasks_run": 0,
        "passed": None,
        "pass_rate": None,
        "mean_decode_tps": None,
        "mean_e2e_tps": None,
        "mean_ttft_s": None,
        "peak_rss_mib": None,
        "peak_vram_mib": None,
        "results": [],
    }


def _skipped_entry(name: str, kind: str, reason: str) -> Dict[str, Any]:
    return {
        "name": name,
        "kind": kind,
        "status": "skipped",
        "reason": reason,
        "tasks_run": 0,
        "passed": None,
        "pass_rate": None,
        "mean_decode_tps": None,
        "mean_e2e_tps": None,
        "mean_ttft_s": None,
        "peak_rss_mib": None,
        "peak_vram_mib": None,
        "results": [],
    }


def _aggregate_engine_results(
    name: str,
    kind: str,
    rows: List[Dict[str, Any]],
    peak_rss_mib: Optional[float] = None,
    peak_vram_mib: Optional[float] = None,
) -> Dict[str, Any]:
    if not rows:
        return _skipped_entry(name, kind, "no_tasks_executed")
    passed_n = sum(1 for r in rows if r.get("passed"))
    dec_vals = [r["decode_tps"] for r in rows if isinstance(r.get("decode_tps"), (int, float))]
    e2e_vals = [r["e2e_tps"] for r in rows if isinstance(r.get("e2e_tps"), (int, float))]
    ttft_vals = [r["ttft_s"] for r in rows if isinstance(r.get("ttft_s"), (int, float))]
    return {
        "name": name,
        "kind": kind,
        "status": "ok",
        "reason": "completed",
        "tasks_run": len(rows),
        "passed": passed_n,
        "pass_rate": round(passed_n / len(rows), 4),
        "mean_decode_tps": round(statistics.mean(dec_vals), 2) if dec_vals else None,
        "mean_e2e_tps": round(statistics.mean(e2e_vals), 2) if e2e_vals else None,
        "mean_ttft_s": round(statistics.mean(ttft_vals), 3) if ttft_vals else None,
        "peak_rss_mib": peak_rss_mib,
        "peak_vram_mib": peak_vram_mib,
        "results": rows,
    }


def query_openai_compatible(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.0,
    api_key: Optional[str] = None,
    stream: bool = True,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    """Query an OpenAI-compatible /v1/chat/completions endpoint using stdlib urllib."""
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        if not url.endswith("/v1"):
            url = f"{url}/v1"
        url = f"{url}/chat/completions"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: Optional[float] = None
    content_chunks: List[str] = []
    reasoning_chunks: List[str] = []
    completion_tokens = 0
    reasoning_text = ""

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if stream and "text/event-stream" in ctype:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    reasoning_piece = delta.get("reasoning_content") or ""
                    content_piece = delta.get("content") or ""
                    if reasoning_piece:
                        if first_t is None:
                            first_t = time.perf_counter() - t0
                        reasoning_chunks.append(reasoning_piece)
                        completion_tokens += 1
                    if content_piece:
                        if first_t is None:
                            first_t = time.perf_counter() - t0
                        content_chunks.append(content_piece)
                        completion_tokens += 1
                usage = ev.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = usage["completion_tokens"]
            content_text = "".join(content_chunks)
            reasoning_text = "".join(reasoning_chunks)
            text = content_text if content_text else reasoning_text
        else:
            body = json.loads(resp.read().decode("utf-8"))
            first_t = time.perf_counter() - t0
            choices = body.get("choices") or []
            msg = (choices[0].get("message") or {}) if choices else {}
            content_text = msg.get("content") or ""
            reasoning_text = msg.get("reasoning_content") or ""
            text = content_text if content_text else reasoning_text
            usage = body.get("usage") or {}
            if isinstance(usage.get("completion_tokens"), int):
                completion_tokens = usage["completion_tokens"]
            else:
                completion_tokens = max(1, len(text.split())) if text else 0

    total_s = max(time.perf_counter() - t0, 1e-6)
    ttft_s = first_t if first_t is not None else total_s
    decode_s = max(total_s - ttft_s, 1e-6)
    decode_tps = completion_tokens / decode_s if completion_tokens > 0 else 0.0
    e2e_tps = completion_tokens / total_s if completion_tokens > 0 else 0.0
    return {
        "text": text,
        "reasoning_text": reasoning_text,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 3),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
    }


def run_openai_baseline(
    name: str,
    base_url: str,
    model: str,
    tasks: List[bhc.HeldOutTask],
    max_tokens: int = 512,
    temperature: float = 0.0,
    api_key: Optional[str] = None,
    stream: bool = True,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for task in tasks:
        try:
            out = query_openai_compatible(
                base_url=base_url,
                model=model,
                prompt=task.prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                api_key=api_key,
                stream=stream,
                timeout_s=timeout_s,
            )
            ver = task.verifier(out["text"])
            rows.append(
                {
                    "task_id": task.task_id,
                    "completion_tokens": out["completion_tokens"],
                    "ttft_s": out["ttft_s"],
                    "decode_tps": out["decode_tps"],
                    "e2e_tps": out["e2e_tps"],
                    "passed": ver["passed"],
                    "verify_reason": ver["reason"],
                }
            )
        except Exception as exc:
            return {
                "name": name,
                "kind": "openai_http",
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
                "tasks_run": len(rows),
                "passed": None,
                "pass_rate": None,
                "mean_decode_tps": None,
                "mean_e2e_tps": None,
                "mean_ttft_s": None,
                "peak_rss_mib": None,
                "peak_vram_mib": None,
                "results": rows,
            }
    return _aggregate_engine_results(name=name, kind="openai_http", rows=rows)


def run_llama_cli_baseline(
    name: str,
    binary_path: Optional[str],
    model_path: Optional[str],
    tasks: List[bhc.HeldOutTask],
    max_tokens: int = 512,
    temperature: float = 0.0,
    extra_args: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if not binary_path or not Path(binary_path).exists():
        return _not_installed_entry(name, "llama_cli", f"binary_not_found: {binary_path or name}")
    if not model_path or not Path(model_path).exists():
        return _skipped_entry(name, "llama_cli", f"model_path_missing: {model_path}")

    rows: List[Dict[str, Any]] = []
    for task in tasks:
        cmd = [
            str(binary_path),
            "-m", str(model_path),
            "-p", task.prompt,
            "-n", str(max_tokens),
            "--temp", str(temperature),
            "--no-display-prompt",
        ] + (extra_args or [])
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except Exception as exc:
            return {
                "name": name,
                "kind": "llama_cli",
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
                "tasks_run": len(rows),
                "passed": None,
                "pass_rate": None,
                "mean_decode_tps": None,
                "mean_e2e_tps": None,
                "mean_ttft_s": None,
                "peak_rss_mib": None,
                "peak_vram_mib": None,
                "results": rows,
            }
        if proc.returncode != 0:
            err_lines = (proc.stderr or proc.stdout or "").strip().splitlines()
            err_tail = err_lines[-1] if err_lines else ""
            reason = f"exit_code={proc.returncode}" + (f": {err_tail}" if err_tail else "")
            return {
                "name": name,
                "kind": "llama_cli",
                "status": "error",
                "reason": reason,
                "tasks_run": len(rows),
                "passed": None,
                "pass_rate": None,
                "mean_decode_tps": None,
                "mean_e2e_tps": None,
                "mean_ttft_s": None,
                "peak_rss_mib": None,
                "peak_vram_mib": None,
                "results": rows,
            }
        total_s = max(time.perf_counter() - t0, 1e-6)
        text = proc.stdout.strip()
        # Parse llama.cpp eval rate if present in stderr
        m_tps = re.search(r"eval time\s*=.*?(\d+(?:\.\d+)?)\s*tokens per second", proc.stderr)
        m_tok = re.search(r"eval time\s*=.*?/\s*(\d+)\s*runs", proc.stderr)
        comp_tok = int(m_tok.group(1)) if m_tok else max(1, len(text.split()))
        dec_tps = float(m_tps.group(1)) if m_tps else round(comp_tok / total_s, 2)
        ver = task.verifier(text)
        rows.append(
            {
                "task_id": task.task_id,
                "completion_tokens": comp_tok,
                "ttft_s": round(total_s, 3),
                "decode_tps": round(dec_tps, 2),
                "e2e_tps": round(comp_tok / total_s, 2),
                "passed": ver["passed"],
                "verify_reason": ver["reason"],
            }
        )
    return _aggregate_engine_results(name=name, kind="llama_cli", rows=rows)


def run_zako_track(
    track: str,
    mode: str,
    tasks: List[bhc.HeldOutTask],
    max_seq: int = 16384,
    max_new: int = 512,
    temperature: float = 0.0,
    dflash: Optional[str] = None,
    tokenizer_path: str = "models/LookAtMyQuant-5.3-13.5GB/tokenizer.json",
) -> Dict[str, Any]:
    name = f"zako-{track} ({mode})"
    binary = REPO_ROOT / "engines" / "zako" / (f"zako-{track}")
    if not binary.exists():
        return _not_installed_entry(name, "zako", f"binary_not_found: {binary}")
    tok_p = Path(tokenizer_path)
    if not tok_p.exists():
        return _skipped_entry(name, "zako", f"tokenizer_not_found: {tok_p}")

    sys.path.insert(0, str(REPO_ROOT / "engines" / "zako" / "tools"))
    import bench_p2_matrix as bpm
    from zako_serving import native as srv

    tok = bpm.PureQwen4Tokenizer(tok_p)
    cmd = bpm.build_bench_engine_cmd(track, max_seq, cli_dflash=dflash)
    os.environ["ZAKO_PREFIX_CACHE"] = "0"
    worker = srv.EngineWorker(cmd, default_mode=mode, startup_timeout_s=180.0, request_timeout_s=300.0)
    pid = worker.proc.pid
    stop_ids = [248046, 248044]
    sampling = {"temperature": temperature}
    rows: List[Dict[str, Any]] = []
    peak_rss = 0.0
    peak_vram = 0.0
    try:
        warm_ids = bpm.format_prompt(tok, "Say ok.")
        list(worker.stream_tokens(warm_ids, 4, stop_ids, mode=mode, sampling={"temperature": 0.0}))
        for task in tasks:
            pids = bpm.format_prompt(tok, task.prompt)
            t0 = time.perf_counter()
            first_t = None
            gen_ids: List[int] = []
            stats: Dict[str, Any] = {}
            for ev, payload in worker.stream_tokens(pids, max_new, stop_ids, mode=mode, sampling=sampling):
                if ev == "tok":
                    if first_t is None:
                        first_t = time.perf_counter() - t0
                    gen_ids.append(payload)
                elif ev == "done":
                    stats = payload or {}
            total_s = max(time.perf_counter() - t0, 1e-6)
            text = tok.decode(gen_ids, skip_special_tokens=True)
            ver = task.verifier(text)
            rss = bhc.read_proc_rss_mib(pid)
            vram = bhc.query_gpu_vram_mib()
            peak_rss = max(peak_rss, rss)
            peak_vram = max(peak_vram, vram)
            rows.append(
                {
                    "task_id": task.task_id,
                    "completion_tokens": len(gen_ids),
                    "ttft_s": round(first_t or total_s, 3),
                    "decode_tps": round(float(stats.get("decode_tps", 0.0)), 2),
                    "e2e_tps": round(len(gen_ids) / total_s, 2),
                    "avg_accept": round(float(stats.get("avg_accept", 1.0)), 3),
                    "passed": ver["passed"],
                    "verify_reason": ver["reason"],
                }
            )
    finally:
        worker.stop()
    return _aggregate_engine_results(
        name=name,
        kind="zako",
        rows=rows,
        peak_rss_mib=peak_rss if peak_rss > 0 else None,
        peak_vram_mib=peak_vram if peak_vram > 0 else None,
    )


def render_markdown_table(report: Dict[str, Any]) -> str:
    """Render side-by-side comparison Markdown table with honest status markers."""
    lines = [
        "# Independent Baseline Comparison",
        "",
        f"- **Tasks**: {', '.join(report.get('task_ids', []))}",
        f"- **Max new tokens**: {report.get('max_new')}",
        "",
        "| Engine / Baseline | Status | Pass Rate | Mean Decode tok/s | Mean E2E tok/s | Mean TTFT (s) | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in report.get("engines", []):
        st = entry.get("status", "unknown")
        if st == "ok":
            pr = f"{entry['passed']}/{entry['tasks_run']} ({entry['pass_rate']*100:.1f}%)"
            dec = f"{entry['mean_decode_tps']:.2f}" if entry.get("mean_decode_tps") is not None else "n/a"
            e2e = f"{entry['mean_e2e_tps']:.2f}" if entry.get("mean_e2e_tps") is not None else "n/a"
            ttft = f"{entry['mean_ttft_s']:.3f}" if entry.get("mean_ttft_s") is not None else "n/a"
            note = entry.get("reason", "")
        else:
            pr = dec = e2e = ttft = "—"
            note = entry.get("reason", st)
        lines.append(f"| {entry['name']} | `{st}` | {pr} | {dec} | {e2e} | {ttft} | {note} |")
    lines.append("")
    return "\n".join(lines)


def build_comparison_report(
    task_ids: List[str],
    max_new: int,
    engines: List[Dict[str, Any]],
    detected_binaries: Optional[Dict[str, Optional[str]]] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": "baseline_comparison_v1",
        "task_ids": task_ids,
        "max_new": max_new,
        "detected_binaries": detected_binaries if detected_binaries is not None else detect_installed_baselines(),
        "engines": engines,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent Baseline Comparison Harness")
    ap.add_argument("--track", choices=["core", "lamq14", "none"], default="none", help="Run zako track (or 'none' to skip zako)")
    ap.add_argument("--zako-mode", default="hybrid")
    ap.add_argument("--dflash", default=None)
    ap.add_argument("--max-seq", type=int, default=16384)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tasks", default=None, help="Comma-separated held-out task IDs (default: all 12)")
    ap.add_argument("--llama-bin", default=None, help="Path to llama-cli binary")
    ap.add_argument("--llama-model", default=None, help="GGUF model path for llama-cli")
    ap.add_argument("--ik-llama-bin", default=None, help="Path to ik_llama.cpp binary")
    ap.add_argument("--ik-llama-model", default=None, help="GGUF model path for ik_llama.cpp")
    ap.add_argument("--baseline-url", default=None, help="OpenAI-compatible HTTP endpoint URL (e.g. http://127.0.0.1:8989/v1)")
    ap.add_argument("--baseline-name", default="openai-compat-baseline")
    ap.add_argument("--baseline-model", default="default")
    ap.add_argument("--baseline-api-key", default=None)
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--out-json", default="docs/baseline_comparison.json")
    ap.add_argument("--out-md", default="docs/baseline_comparison.md")
    args = ap.parse_args()

    detected = detect_installed_baselines()
    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else [t.task_id for t in bhc.HELDOUT_TASKS]
    tasks = [bhc.HELDOUT_BY_ID[tid] for tid in task_ids]
    engines: List[Dict[str, Any]] = []

    if args.track != "none":
        engines.append(
            run_zako_track(
                track=args.track,
                mode=args.zako_mode,
                tasks=tasks,
                max_seq=args.max_seq,
                max_new=args.max_new,
                temperature=args.temperature,
                dflash=args.dflash,
            )
        )
    else:
        engines.append(_skipped_entry("zako", "zako", "skipped_by_cli_flag"))

    llama_bin = args.llama_bin or detected.get("llama-cli")
    engines.append(
        run_llama_cli_baseline(
            name="llama.cpp (llama-cli)",
            binary_path=llama_bin,
            model_path=args.llama_model,
            tasks=tasks,
            max_tokens=args.max_new,
            temperature=args.temperature,
        )
    )

    ik_bin = args.ik_llama_bin or detected.get("ik-llama-cli")
    engines.append(
        run_llama_cli_baseline(
            name="ik_llama.cpp",
            binary_path=ik_bin,
            model_path=args.ik_llama_model,
            tasks=tasks,
            max_tokens=args.max_new,
            temperature=args.temperature,
        )
    )

    if args.baseline_url:
        engines.append(
            run_openai_baseline(
                name=args.baseline_name,
                base_url=args.baseline_url,
                model=args.baseline_model,
                tasks=tasks,
                max_tokens=args.max_new,
                temperature=args.temperature,
                api_key=args.baseline_api_key,
                stream=not args.no_stream,
            )
        )
    else:
        engines.append(_skipped_entry(args.baseline_name, "openai_http", "no_baseline_url_provided"))

    report = build_comparison_report(task_ids=task_ids, max_new=args.max_new, engines=engines, detected_binaries=detected)
    md = render_markdown_table(report)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
