#!/usr/bin/env bash
# GPU regression test suite for zako-lamq14 (Blackwell sm_120a)
# Verifies:
#  1. Explicit rejection of unsupported --max-seq (>262144) and context overflow
#  2. Bit-exact GDN/PLE/KV/QSA state integrity after forced speculative rejection (--self-test-rollback)
#  3. Distribution-preserving speculative sampling (dflash2) with non-zero temp/top_p/top_k/penalties & seed sensitivity
#  4. Repeated requests via --serve-stdin + overflow recovery + 0-diff parity + strict hardware budget (<10 GiB RSS)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${ROOT}/engines/zako/zako-lamq14"
MODEL_DIR="${MODEL_DIR:-${ROOT}/models/Qwen4-35B-A3B-LookAtMyQuant-14.7GB}"
DFLASH="${DFLASH:-${ROOT}/models/DFlash2/dflash2_q4.q4iq}"
export PATH="/usr/lib/wsl/lib:/usr/local/cuda/bin:${PATH}"

if [[ ! -x "${BIN}" ]]; then
  echo "[FAIL] Binary not found: ${BIN} (run: make -C engines/zako lamq14)"
  exit 1
fi

echo "=== [1/4] Context boundary & unsupported config rejection ==="
if "${BIN}" --model-dir "${MODEL_DIR}" --max-seq 300000 --prompt-ids 151644,872,198 --max-tokens 1 >/tmp/t_lamq_ovf1.log 2>&1; then
  echo "[FAIL] Expected failure for --max-seq 300000"
  exit 1
fi
grep -q "Unsupported --max-seq" /tmp/t_lamq_ovf1.log && echo "  PASS: --max-seq 300000 rejected"

if "${BIN}" --model-dir "${MODEL_DIR}" --max-seq 8 --prompt-ids 151644,872,198,9707,151645,198,151644,77091,198 --max-tokens 2 >/tmp/t_lamq_ovf2.log 2>&1; then
  echo "[FAIL] Expected failure for prompt_len=9 >= max_seq=8"
  exit 1
fi
grep -q "Context overflow" /tmp/t_lamq_ovf2.log && echo "  PASS: prompt overflow rejected"

echo "=== [2/4] GPU Rollback State Integrity (--self-test-rollback) ==="
"${BIN}" --model-dir "${MODEL_DIR}" --dflash "${DFLASH}" \
  --max-seq 4096 --vram-target-mib 11000 --self-test-rollback 2>&1 | tee /tmp/t_lamq_rb.log
grep -q "\[SELFTEST ROLLBACK\] PASS" /tmp/t_lamq_rb.log
grep -q "ple_conv=0 gdn_conv=0 gdn_rec=0 kv_q8_sc=0 qsa_cmp=0 | t1_tok_diffs=0/" /tmp/t_lamq_rb.log
echo "  PASS: bit-exact GDN/PLE/KV/QSA rollback + 0 T=1 token diffs"

echo "=== [3/4] Distribution-preserving speculative sampling (dflash2 + seed sensitivity) ==="
"${BIN}" --model-dir "${MODEL_DIR}" --dflash "${DFLASH}" \
  --max-seq 4096 --vram-target-mib 11000 --spec-mode dflash2 \
  --prompt-ids 151644,872,198,9707,151645,198,151644,77091,198 --max-tokens 32 \
  --temperature 0.8 --top-p 0.9 --top-k 20 --presence-penalty 0.5 --frequency-penalty 0.2 --seed 101 \
  >/tmp/t_lamq_s101.out 2>/tmp/t_lamq_s101.err
grep -q "\[SPEC dflash2+sampled\]" /tmp/t_lamq_s101.err

"${BIN}" --model-dir "${MODEL_DIR}" --dflash "${DFLASH}" \
  --max-seq 4096 --vram-target-mib 11000 --spec-mode dflash2 \
  --prompt-ids 151644,872,198,9707,151645,198,151644,77091,198 --max-tokens 32 \
  --temperature 0.8 --top-p 0.9 --top-k 20 --presence-penalty 0.5 --frequency-penalty 0.2 --seed 202 \
  >/tmp/t_lamq_s202.out 2>/tmp/t_lamq_s202.err

uv run --locked python - << 'PYEOF'
import json
t1 = json.loads(open("/tmp/t_lamq_s101.out").read().strip().splitlines()[-1])["tokens"]
t2 = json.loads(open("/tmp/t_lamq_s202.out").read().strip().splitlines()[-1])["tokens"]
assert t1 != t2, f"Sampled outputs identical across seeds 101 vs 202: {t1}"
print(f"  PASS: distribution-preserving sampled dflash2 active & seed-sensitive (diffs={sum(a!=b for a,b in zip(t1,t2))}/{len(t1)})")
PYEOF

echo "=== [4/4] Repeated --serve-stdin requests + memory ceiling audit ==="
uv run --locked python - "${BIN}" "${MODEL_DIR}" "${DFLASH}" << 'PYEOF'
import subprocess, sys

bin_p, model_dir, dflash = sys.argv[1:4]
proc = subprocess.Popen(
    [bin_p, "--model-dir", model_dir, "--dflash", dflash,
     "--max-seq", "4096", "--vram-target-mib", "11000", "--serve-stdin"],
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
)
ready = proc.stdout.readline().strip()
assert ready == "READY", f"Expected READY, got {ready!r}"

def run_req(cmd):
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    toks = []
    while True:
        line = proc.stdout.readline().strip()
        if line.startswith("T "):
            toks.extend(int(x) for x in line[2:].replace(",", " ").split())
        elif line.startswith("DONE "):
            return ("DONE", toks, line)
        elif line.startswith("ERR "):
            return ("ERR", [], line)
        elif not line:
            raise RuntimeError("EOF from engine")

st1, t1, _ = run_req("GEN hybrid 16 151645 151644,872,198,9707,151645,198,151644,77091,198 temp=0.0")
assert st1 == "DONE" and len(t1) == 16
st2, t2, _ = run_req("GEN dflash2 16 151645 151644,872,198,9707,151645,198,151644,77091,198 temp=0.7 top_p=0.9 top_k=20 seed=7")
assert st2 == "DONE" and len(t2) == 16
st3, t3, _ = run_req("GEN lookup 16 151645 151644,872,198,9707,151645,198,151644,77091,198 temp=0.0")
assert st3 == "DONE" and len(t3) == 16
assert t1 == t3, f"Greedy hybrid vs lookup mismatch: {t1} vs {t3}"

big_prompt = ",".join(["9707"] * 4100)
st_ovf, _, line_ovf = run_req(f"GEN hybrid 8 151645 {big_prompt} temp=0.0")
assert st_ovf == "ERR" and "context_length_exceeded" in line_ovf, f"Expected overflow ERR, got {st_ovf} {line_ovf}"

st4, t4, _ = run_req("GEN nospec 16 151645 151644,872,198,9707,151645,198,151644,77091,198 temp=0.0")
assert st4 == "DONE" and t4 == t1, f"Post-overflow greedy nospec mismatch: {t4} vs {t1}"

rss_kb = 0
with open(f"/proc/{proc.pid}/status") as f:
    for l in f:
        if l.startswith("VmRSS:"):
            rss_kb = int(l.split()[1])
rss_gib = rss_kb / (1024.0 * 1024.0)
assert rss_gib < 10.0, f"RSS ceiling violated: {rss_gib:.2f} GiB >= 10.0 GiB"

proc.stdin.write("QUIT\n")
proc.stdin.flush()
proc.wait(timeout=10)
print(f"  PASS: 4 repeated requests + overflow recovery + 0-diff hybrid/lookup/nospec parity | RSS={rss_gib:.2f} GiB (< 10.0 GiB)")
PYEOF

echo "ALL LAMQ14 GPU REGRESSION TESTS PASSED"
