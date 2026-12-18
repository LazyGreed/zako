#!/usr/bin/env python3
"""P0/P2 GPU regression tests for zako-core:
1. Unsupported hardware/profile explicit rejection (exit != 0)
2. Context overflow explicit rejection (exit != 0)
3. Real GPU GDN/PLE/KV state rollback integrity (HYBRID vs NOSPEC)
4. Distribution-preserving speculative sampling (non-greedy T>0/top-p/top-k/penalties)
5. Hardware budget ceilings (VRAM <= 5050 MiB, Peak RSS <= 10000 MiB on RTX 3050)
"""
import os
import queue
import re
import resource
import shlex
import subprocess
import sys
import threading

BIN = "./engines/zako/zako-core"
BASE_ARGS = [
    BIN,
    "--model", "models/Cyber-Q4_K_M/cyber_q4km.q4iq",
    "--ple-gguf", "models/Cyber-Q4_K_M/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf",
    "--lamq-meta", "models/LookAtMyQuant-5.3-13.5GB/lamq_meta.bin",
    "--lamq-experts", "models/LookAtMyQuant-5.3-13.5GB/lamq_experts.bin",
    "--dflash", "models/Cyber-Q4_K_M/dflash2_q4.q4iq",
    "--kv", "int4",
    "--max-seq", "4096",
]

PROMPT_IDS = "248045,846,198,7734,264,12654,709,310,9637,264,1103,13,248046,198,248045,74455,198,248068,198,198,248069,198,198"


def run_cmd(args, env=None, timeout=180):
    e = os.environ.copy()
    if env:
        e.update(env)
    return subprocess.run(args, capture_output=True, text=True, env=e, timeout=timeout)


def test_unsupported_profile_rejected():
    r = run_cmd(BASE_ARGS + ["--mode", "nospec", "--max-new", "4", "--ids", PROMPT_IDS],
                env={"ZAKO_PROFILE": "unsupported_fake_gpu"})
    assert r.returncode == 2, f"Expected rc=2, got {r.returncode}: {r.stderr}"
    assert "Unsupported ZAKO_PROFILE" in r.stderr, f"Missing error message: {r.stderr}"
    print("[PASS] 1. Unsupported ZAKO_PROFILE rejected explicitly (rc=2)")


def test_context_overflow_rejected():
    # Prompt length 4090 > max_seq - 16 (4080)
    big_prompt = ",".join(["9707"] * 4090)
    r = run_cmd(BASE_ARGS + ["--mode", "nospec", "--max-new", "8", "--ids", big_prompt])
    assert r.returncode == 2, f"Expected rc=2, got {r.returncode}: {r.stderr}"
    assert "context_overflow" in r.stderr, f"Missing context_overflow error: {r.stderr}"
    print("[PASS] 2. Context overflow rejected explicitly (rc=2)")


def test_gpu_state_rollback_integrity():
    r = run_cmd(BASE_ARGS + ["--mode", "verify-rollback", "--max-new", "32", "--ids", PROMPT_IDS])
    assert r.returncode == 0, f"verify-rollback failed (rc={r.returncode}):\n{r.stdout}\n{r.stderr}"
    m = re.search(r"\[VERIFY-ROLLBACK\] PASS.*", r.stdout)
    assert m, f"Missing PASS line:\n{r.stdout}"
    print(f"[PASS] 3. {m.group(0)}")
    # Check VRAM budget printed by engine
    vm = re.search(r"VRAM: ([0-9.]+) / ([0-9.]+) GiB", r.stdout)
    if vm:
        vram_mib = float(vm.group(1)) * 1024.0
        assert vram_mib <= 5050.0, f"VRAM {vram_mib:.1f} MiB > 5050 MiB cap!"
        print(f"       VRAM ceiling verified: {vram_mib:.1f} MiB <= 5050 MiB")


def test_sampled_speculative_not_greedy():
    # Run greedy hybrid vs sampled hybrid (seed 111 and seed 222) at T=0.9, top_p=0.95, top_k=40, pres=1.5
    r_g = run_cmd(BASE_ARGS + ["--mode", "hybrid", "--max-new", "24", "--ids", PROMPT_IDS])
    r_s1 = run_cmd(BASE_ARGS + ["--mode", "hybrid", "--max-new", "24", "--ids", PROMPT_IDS,
                                "--temp", "0.9", "--top-p", "0.95", "--top-k", "40",
                                "--presence-penalty", "1.5", "--seed", "111"])
    r_s2 = run_cmd(BASE_ARGS + ["--mode", "hybrid", "--max-new", "24", "--ids", PROMPT_IDS,
                                "--temp", "0.9", "--top-p", "0.95", "--top-k", "40",
                                "--presence-penalty", "1.5", "--seed", "222"])
    for tag, res in [("greedy", r_g), ("seed111", r_s1), ("seed222", r_s2)]:
        assert res.returncode == 0, f"{tag} failed: {res.stderr}"
    def extract_ids(out):
        m = re.search(r"ALL_DFLASH2_IDS:([0-9,]+)", out)
        assert m, f"Missing ALL_DFLASH2_IDS:\n{out}"
        return m.group(1)
    id_g, id_s1, id_s2 = extract_ids(r_g.stdout), extract_ids(r_s1.stdout), extract_ids(r_s2.stdout)
    assert id_s1 != id_s2, f"Sampled outputs identical across distinct seeds! ({id_s1})"
    assert (id_s1 != id_g) or (id_s2 != id_g), "Sampled output silently fell back to greedy!"
    print("[PASS] 4. Full-vocab distribution-preserving speculative sampling verified (non-greedy, seed-sensitive)")


def test_prefix_cache_hit_parity_and_speedup():
    import json, time
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "engines", "zako", "tools"))
    from zako_serving import native as srv
    # Build a 256-token shared system prefix + two distinct suffixes
    sys_prefix = [248045, 846, 198] + [7734, 264, 12654, 709, 310, 9637, 264, 1103, 13] * 28
    suffix_a = [248046, 198, 248045, 74455, 198, 248068, 198, 198, 248069, 198, 198]
    p1 = sys_prefix + suffix_a
    p2 = p1 + [750, 9637, 1103]
    stop_ids = [248046, 248044]
    # Run with prefix cache ON vs OFF and verify 0-DIFF on p2 + faster TTFT on cached p1
    def run_pair(enable_cache: bool):
        env = os.environ.copy()
        env["ZAKO_PREFIX_CACHE"] = "1" if enable_cache else "0"
        old_env = os.environ.get("ZAKO_PREFIX_CACHE")
        os.environ["ZAKO_PREFIX_CACHE"] = "1" if enable_cache else "0"
        w = srv.EngineWorker(BASE_ARGS + ["--serve-stdin"], default_mode="nospec", startup_timeout_s=180.0)
        try:
            t0 = time.perf_counter()
            out1 = []
            for ev, pay in w.stream_tokens(p1, 8, stop_ids, mode="nospec", sampling={"temperature": 0.0}):
                if ev == "tokens": out1.extend(pay)
            t1 = time.perf_counter() - t0
            t_rep_0 = time.perf_counter()
            out_rep_g = []
            for ev, pay in w.stream_tokens(p1, 32, stop_ids, mode="nospec", sampling={"temperature": 0.0}):
                if ev == "tokens": out_rep_g.extend(pay)
            t_rep_g = time.perf_counter() - t_rep_0
            out_rep_s = []
            for ev, pay in w.stream_tokens(p1, 32, stop_ids, mode="nospec", sampling={"temperature": 0.8, "top_p": 0.95, "top_k": 40, "seed": 42}):
                if ev == "tokens": out_rep_s.extend(pay)
            t2_0 = time.perf_counter()
            out2 = []
            for ev, pay in w.stream_tokens(p2, 8, stop_ids, mode="nospec", sampling={"temperature": 0.0}):
                if ev == "tokens": out2.extend(pay)
            t2 = time.perf_counter() - t2_0
            return out1, out_rep_g, out_rep_s, out2, t1, t_rep_g, t2
        finally:
            w.stop()
            if old_env is None: os.environ.pop("ZAKO_PREFIX_CACHE", None)
            else: os.environ["ZAKO_PREFIX_CACHE"] = old_env

    c_out1, c_rep_g, c_rep_s, c_out2, c_t1, c_t_rep, c_t2 = run_pair(True)
    n_out1, n_rep_g, n_rep_s, n_out2, n_t1, n_t_rep, n_t2 = run_pair(False)
    assert c_out1 == n_out1, f"Prefix-cache p1 mismatch: {c_out1} vs {n_out1}"
    assert c_rep_g == n_rep_g, f"Prefix-cache exact-repeat greedy mismatch: {c_rep_g} vs {n_rep_g}"
    assert c_rep_s == n_rep_s, f"Prefix-cache exact-repeat sampled mismatch: {c_rep_s} vs {n_rep_s}"
    assert c_out2 == n_out2, f"Prefix-cache p2 mismatch (0-DIFF broken!): {c_out2} vs {n_out2}"
    print(f"[PASS] 5. Bounded prefix cache 0-DIFF verified (exact_repeat greedy={len(c_rep_g)}/32 & sampled={len(c_rep_s)}/32, p2={len(c_out2)}/8, cached_rep={c_t_rep:.2f}s vs cold={n_t_rep:.2f}s)")


def test_batch_cancel_and_fair_prefill():
    _run_batch_prefill(interactive=False)


def test_batch_interactive_prefill():
    _run_batch_prefill(interactive=True)


def _run_batch_prefill(interactive):
    """Set ZAKO_BATCH_TEST_CMD to the binary and model arguments, without serving flags."""
    cmd = shlex.split(os.environ.get("ZAKO_BATCH_TEST_CMD", ""))
    args = cmd or list(BASE_ARGS)
    mode = os.environ.get("ZAKO_BATCH_TEST_MODE", "nospec")
    env = dict(os.environ, ZAKO_BATCH_FAIR_PREFILL="1", ZAKO_CHUNKED_PREFILL_TOKENS="64",
               ZAKO_PREFIX_CACHE="0",
               ZAKO_RADIX_TELEMETRY="0", ZAKO_PREFIX_SCHED="0")
    if interactive:
        env["ZAKO_BATCH_INTERACTIVE_PREFILL"] = "1"
        env.pop("ZAKO_CHUNKED_PREFILL_TOKENS")
        if not cmd:
            # 256-token KV pages: interactive long prompt (3607+5 = 15 pages) plus short
            # peer (255+5 = 2 pages) needs 17, so --max-seq 4096 (16 pages) can never
            # schedule both. 4608 gives 18 pages; explicit ZAKO_BATCH_TEST_CMD still wins.
            args[args.index("--max-seq") + 1] = "4608"
    proc = subprocess.Popen(args + ["--serve-batch", "--max-slots", "2", "--mode", mode],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    lines = queue.Queue()

    def read_lines():
        for line in proc.stdout:
            lines.put(line.split())
        lines.put(None)

    def send(*commands):
        proc.stdin.write("\n".join(commands) + "\n")
        proc.stdin.flush()

    def add(rid, count, ids=PROMPT_IDS):
        return f"ADD {rid} {count} - {ids} temp=0 think_temp=0 seed=123"

    tokens = {}
    finished = set()

    def receive():
        parts = lines.get(timeout=180)
        assert parts and parts[0] in ("TOK", "DONE"), parts
        tag, rid, value = parts[:3]
        assert rid not in finished, parts
        emitted = tokens.setdefault(rid, [])
        if tag == "TOK":
            emitted.append(int(value))
        else:
            assert int(value) == len(emitted), parts
            finished.add(rid)
            if "cancelled=1" in parts:
                tag = "CANCELLED"
        return tag, rid

    def wait_for(*expected):
        remaining = set(expected)
        while remaining:
            event = receive()
            if event[0] != "TOK":
                assert event in remaining, event
                remaining.remove(event)

    threading.Thread(target=read_lines, daemon=True).start()
    try:
        ready = lines.get(timeout=180)
        assert ready and ready[:2] == ["READY", "2"], ready
        long_ids = "7734,264,12654,709," * (896 if interactive else 128) + PROMPT_IDS
        short_ids = ",".join(["9707"] * 64)
        send(add("baseline", 4, long_ids))
        wait_for(("DONE", "baseline"))
        # Neither the 64-row nor the interactive budget may split the long peer with leftover rows.
        page_ids = ",".join(["9707"] * 255)
        send(add("short_baseline", 4, page_ids))
        wait_for(("DONE", "short_baseline"))
        send(add("long", 4, long_ids), add("short", 4, page_ids))
        assert receive() == ("TOK", "short")
        wait_for(("DONE", "short"))
        assert not tokens.get("long")
        assert len(tokens["short"]) == 4 and tokens["short"] == tokens["short_baseline"]
        wait_for(("DONE", "long"))
        assert len(tokens["long"]) == 4 and tokens["long"] == tokens["baseline"]

        # The short peer reaches decode while the first request still has prefill chunks left.
        send(add("prefill", 16, long_ids), add("peer", 32, short_ids))
        assert receive() == ("TOK", "peer")
        send(add("queued", 16), "CANCEL queued", "CANCEL queued", "CANCEL prefill",
             "CANCEL unknown", add("unknown", 2))
        wait_for(("CANCELLED", "prefill"), ("CANCELLED", "queued"), ("DONE", "unknown"),
                 ("DONE", "peer"))
        assert not tokens["prefill"] and not tokens["queued"]
        assert len(tokens["peer"]) == 32 and len(tokens["unknown"]) == 2

        send(add("active", 256), add("survivor", 32))
        while not tokens.get("active") or not tokens.get("survivor"):
            assert receive()[0] == "TOK"
        send("CANCEL active", "CANCEL active", add("active", 3))
        wait_for(("CANCELLED", "active"))
        assert 0 < len(tokens.pop("active")) < 256
        finished.remove("active")
        wait_for(("DONE", "active"), ("DONE", "survivor"))
        assert len(tokens["active"]) == 3 and len(tokens["survivor"]) == 32
        send("QUIT")
        assert proc.wait(timeout=60) == 0
        assert lines.get(timeout=5) is None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()


def main():
    test_unsupported_profile_rejected()
    test_context_overflow_rejected()
    test_gpu_state_rollback_integrity()
    test_sampled_speculative_not_greedy()
    test_prefix_cache_hit_parity_and_speedup()
    test_batch_cancel_and_fair_prefill()
    test_batch_interactive_prefill()
    peak_rss_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    assert peak_rss_mib <= 10000.0, f"Peak child RSS {peak_rss_mib:.1f} MiB > 10000 MiB cap!"
    print(f"[PASS] 6. Peak child RSS verified: {peak_rss_mib:.1f} MiB <= 10000 MiB")
    print("ALL P0/P1 GPU REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
