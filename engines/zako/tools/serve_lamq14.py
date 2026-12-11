#!/usr/bin/env python3
"""zako — Unified OpenAI-compatible HTTP server for both LAMQ (262K) and Cyber Q4_K_M (131K)."""
import argparse, glob, json, os, random, subprocess, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Official Qwen4 High-Quality Sampling Presets (matches serve_q4km.py)
QWEN4_THINKING_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}
QWEN4_NON_THINKING_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
}
GREEDY_SAMPLING = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}


def resolve_sampling(req: dict, preset: str, thinking: bool) -> dict:
    if preset == "greedy":
        base = dict(GREEDY_SAMPLING)
    else:
        base = dict(QWEN4_THINKING_SAMPLING if thinking else QWEN4_NON_THINKING_SAMPLING)

    has_temp = req.get("temperature") is not None
    temp = float(req["temperature"]) if has_temp else base["temperature"]
    has_pen = any(req.get(k) is not None for k in ("presence_penalty", "repetition_penalty"))
    if has_temp and temp <= 0.0 and not has_pen:
        return dict(GREEDY_SAMPLING, seed=int(req.get("seed") or random.randint(1, 2**31 - 1)))

    return {
        "temperature": temp,
        "top_p": float(req["top_p"]) if req.get("top_p") is not None else base["top_p"],
        "top_k": int(req["top_k"]) if req.get("top_k") is not None else base["top_k"],
        "min_p": float(req["min_p"]) if req.get("min_p") is not None else base["min_p"],
        "presence_penalty": float(req["presence_penalty"]) if req.get("presence_penalty") is not None else base["presence_penalty"],
        "repetition_penalty": float(req["repetition_penalty"]) if req.get("repetition_penalty") is not None else base["repetition_penalty"],
        "seed": int(req["seed"]) if req.get("seed") is not None else random.randint(1, 2**31 - 1),
    }


class ZakoLAMQDaemon:
    def __init__(self, binary: str, model_dir: str, max_seq: int, vram_target_mib: float, pace_ms: float, sampling_preset: str):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.eos_ids = {248046, 248044, 151645, 151643}
        self.sampling_preset = sampling_preset
        self.lock = threading.Lock()
        self.proc = subprocess.Popen(
            [
                binary, "--backend", "lamq",
                "--model-dir", model_dir,
                "--max-seq", str(max_seq),
                "--vram-target-mib", str(vram_target_mib),
                "--pace-ms", str(pace_ms),
                "--daemon",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def generate(self, req_body: dict, default_max_tokens: int = 32768):
        messages = req_body.get("messages", [])
        ctk = req_body.get("chat_template_kwargs") or {}
        effort = str(req_body.get("reasoning_effort", ctk.get("reasoning_effort", "high"))).lower()
        if "enable_thinking" in req_body:
            enable_thinking = bool(req_body["enable_thinking"])
        elif "enable_thinking" in ctk:
            enable_thinking = bool(ctk["enable_thinking"])
        else:
            enable_thinking = effort not in ("off", "none", "disabled")
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n")
        if enable_thinking:
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        prompt_ids = self.tok.encode("".join(parts), add_special_tokens=False).ids

        max_tokens = int(req_body.get("max_tokens") or req_body.get("max_completion_tokens") or default_max_tokens)
        sp = resolve_sampling(req_body, self.sampling_preset, bool(enable_thinking))
        payload = {"ids": prompt_ids, "max_tokens": max_tokens, "stop_on_eos": 1, **sp}

        with self.lock:
            self.proc.stdin.write(json.dumps(payload) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        res = json.loads(line)
        toks = []
        for t in res.get("tokens", []):
            if t in self.eos_ids:
                break
            toks.append(t)
        # Token 248069 is </think> (special token in Qwen4 tokenizer.json)
        reasoning, content = None, ""
        if enable_thinking and 248069 in toks:
            idx = toks.index(248069)
            reasoning = self.tok.decode(toks[:idx], skip_special_tokens=True).strip()
            content = self.tok.decode(toks[idx + 1:], skip_special_tokens=True).lstrip("\n")
        else:
            raw = self.tok.decode(toks, skip_special_tokens=True)
            content = raw
            if enable_thinking and "</think>" in raw:
                reasoning, content = raw.split("</think>", 1)
                reasoning = reasoning.strip()
                content = content.lstrip("\n")
        return content, reasoning, res, sp


def main():
    ap = argparse.ArgumentParser(description="zako Unified OpenAI Server (LAMQ 262K + Cyber 131K)", allow_abbrev=False)
    ap.add_argument("--binary", "--engine", dest="binary", default="./engines/zako/zako")
    ap.add_argument("--model", required=True, help="Path to LAMQ model dir or Cyber .q4iq file/dir")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-seq", type=int, default=262144)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--vram-target-mib", type=float, default=12000.0)
    ap.add_argument("--pace-ms", type=float, default=0.0)
    ap.add_argument("--sampling-preset", choices=["qwen4", "greedy"], default="qwen4")
    args, extra = ap.parse_known_args()

    # Auto-detect Cyber (.q4iq) -> exec serve_q4km.py pointed at zako-cyber with official Qwen4 preset!
    q4iq = None
    if args.model.endswith(".q4iq"):
        q4iq = args.model
    elif os.path.isdir(args.model) and not os.path.exists(os.path.join(args.model, "manifest.json")):
        hits = sorted(glob.glob(os.path.join(args.model, "*.q4iq")))
        if hits:
            q4iq = hits[0]

    if q4iq is not None:
        cyber_bin = os.path.join(os.path.dirname(os.path.abspath(args.binary)), "zako-cyber")
        serve_q4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serve_q4km.py")
        cmd = [
            sys.executable, serve_q4,
            "--engine", cyber_bin,
            "--model", q4iq,
            "--host", args.host,
            "--port", str(args.port),
            "--sampling-preset", args.sampling_preset,
            "--max-seq", str(args.max_seq),
        ] + extra
        os.execv(sys.executable, cmd)

    client = ZakoLAMQDaemon(args.binary, args.model, args.max_seq, args.vram_target_mib, args.pace_ms, args.sampling_preset)

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{"id": "zako-qwen4-35b-a3b", "object": "model"}]})
            else:
                self._json(200, {"status": "ok", "engine": "zako", "sampling_preset": args.sampling_preset})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode() or "{}")
            if self.path == "/tokenize":
                ids = client.tok.encode(req.get("content", ""), add_special_tokens=False).ids
                self._json(200, {"tokens": ids})
                return
            content, reasoning, meta, sp = client.generate(req, default_max_tokens=args.max_tokens)
            msg = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            self._json(200, {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.get("model", "zako-qwen4-35b-a3b"),
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": meta["prompt_len"], "completion_tokens": meta["gen_len"], "total_tokens": meta["prompt_len"] + meta["gen_len"]},
                "sampling": sp,
                "timings": {"decode_tps": meta["decode_tps"], "prefill_tps": meta["prefill_tps"], "predicted_per_second": meta["decode_tps"], "prompt_per_second": meta["prefill_tps"]},
            })

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
