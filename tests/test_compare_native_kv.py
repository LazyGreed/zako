#!/usr/bin/env python3
"""Offline tests for engines/zako/tests/compare_native_kv.py (no weights)."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engines" / "zako" / "tests"))

import compare_native_kv as cnk


FAKE_BINARY = '''#!/usr/bin/env python3
import json, os, struct, sys

args = sys.argv[1:]
kv = "bf16"
ids = []
i = 0
while i < len(args):
    if args[i] == "--kv":
        kv = args[i + 1]
        i += 2
    elif args[i] == "--prompt-ids":
        ids = [int(x) for x in args[i + 1].split(",")]
        i += 2
    elif args[i] in ("--model", "--max-new", "--max-seq"):
        i += 2
    else:
        i += 1

vocab = max(32, max(ids) + 1)
logits = [0.0] * vocab
logits[13] = 11.0
logits[5] = 10.0
if kv == "turbo3":
    logits[5] = 10.8
elif kv == "turbo4":
    logits[5] = 10.5
elif kv == "fp8":
    logits[13] = 9.0
    logits[5] = 10.5

out = os.environ["PROBE_OUT"]
with open(out, "wb") as f:
    f.write(struct.pack("<%df" % vocab, *logits))
with open(out + ".meta", "w") as f:
    f.write("B 1\\npos 0\\nvocab %d\\n" % vocab)
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"kv": kv, "probe_kv": os.environ.get("PROBE_KV"), "ids": ids,
                        "prefix_cache": os.environ.get("ZAKO_GEMMA4_PREFIX_CACHE")}) + "\\n")
'''


def make_fake_binary(tmp_path: Path) -> Path:
    binary = tmp_path / "fake-gemma"
    binary.write_text(FAKE_BINARY)
    binary.chmod(0o755)
    return binary


def test_parse_prompt_ids():
    assert cnk.parse_prompt_ids("1, 2 3") == [1, 2, 3]
    for bad in ("", "-1,2", "a"):
        with pytest.raises(ValueError):
            cnk.parse_prompt_ids(bad)


def test_retrieval_prompt_shape():
    ids = cnk.build_retrieval_prompt(100, needle=9999, depth=0.25)
    assert len(ids) == 102
    assert ids[0] == 2 and ids[-1] == 3
    assert ids.count(9999) == 1
    assert 20 < ids.index(9999) < 30
    assert cnk.build_retrieval_prompt(10, needle=9999, depth=1.0).index(9999) == 10
    with pytest.raises(ValueError):
        cnk.build_retrieval_prompt(0, needle=9999)
    with pytest.raises(ValueError):
        cnk.build_retrieval_prompt(10, needle=105)


def test_read_logits_validates_payload_and_meta(tmp_path):
    path = tmp_path / "logits.bin"
    path.write_bytes(struct.pack("<3f", 1.0, -2.0, 3.5))
    meta = tmp_path / "logits.bin.meta"
    meta.write_text("B 1\npos 0\nvocab 3\n")
    assert cnk.read_logits(path) == [1.0, -2.0, 3.5]
    meta.write_text("B 1\npos 0\nvocab 4\n")
    with pytest.raises(ValueError):
        cnk.read_logits(path)
    path.write_bytes(b"\x00\x00")
    with pytest.raises(ValueError):
        cnk.read_logits(path)


def test_compare_logits_metrics():
    ref = [0.0, 2.0, 1.0, 0.5]
    assert cnk.top_k(ref, 2) == [1, 2]
    assert cnk.rank_of(ref, 2) == 2
    assert cnk.compare_logits(ref, ref) == {
        "top1_match": True,
        "top5_overlap": 1.0,
        "max_abs_delta": 0.0,
        "mean_abs_delta": 0.0,
    }
    diff = cnk.compare_logits(ref, [0.0, 1.0, 3.0, 0.5])
    assert diff["top1_match"] is False
    assert diff["max_abs_delta"] == 2.0
    with pytest.raises(ValueError):
        cnk.compare_logits(ref, [1.0])


@pytest.mark.parametrize("mode", cnk.KV_MODES)
def test_build_command_uses_native_kv(mode, tmp_path, monkeypatch):
    monkeypatch.setenv("PROBE_KV", "t4")
    out = tmp_path / "o.bin"
    cmd, env = cnk.build_command(tmp_path / "bin", "m.g4fp4", [1, 2, 3], mode, out, 128)
    assert cmd[-2:] == ["--kv", mode]
    assert cmd[cmd.index("--prompt-ids") + 1] == "1,2,3"
    assert "--max-seq" in cmd
    assert env["PROBE_OUT"] == str(out)
    assert env["ZAKO_GEMMA4_PREFIX_CACHE"] == "0"
    assert "PROBE_KV" not in env


def test_build_command_max_seq_optional(tmp_path):
    cmd, _ = cnk.build_command(tmp_path / "bin", "m.g4fp4", [1], "bf16", tmp_path / "o.bin")
    assert "--max-seq" not in cmd
    with pytest.raises(ValueError):
        cnk.build_command(tmp_path / "bin", "m.g4fp4", [1], "int8", tmp_path / "o.bin")


def test_prompt_csv_rejects_argv_overflow():
    oversized = cnk.build_retrieval_prompt(32768, needle=9999)  # ~128 KiB CSV
    with pytest.raises(ValueError, match="MAX_ARG_STRLEN"):
        cnk.prompt_csv(oversized)
    assert len(cnk.prompt_csv(oversized[:16000])) < cnk.MAX_ARGV_STRING


def test_cli_rejects_argv_overflow():
    with pytest.raises(SystemExit):
        cnk.main(["--binary", "bin", "--model", "m.g4fp4",
                  "--context-len", "32768", "--needle", "9999", "--kv-modes", "bf16"])


def test_cli_end_to_end_teacher_forcing(tmp_path, monkeypatch):
    binary = make_fake_binary(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    out = tmp_path / "report.json"

    rc = cnk.main([
        "--binary", str(binary), "--model", str(tmp_path / "model.g4fp4"),
        "--context-len", "64", "--needle", "13", "--depth", "0.5",
        "--steps", "2", "--kv-modes", "bf16,turbo3,fp8",
        "--max-seq", "256", "--workdir", str(tmp_path / "work"),
        "--out", str(out),
    ])

    assert rc == 0
    report = json.loads(out.read_text())
    assert report["cache_disabled"] is True
    assert report["teacher_forcing"] == "bf16"
    assert report["probe_kv"] == "unset"
    assert report["prompt_len"] == 66
    assert report["expected"] == 13
    assert set(report["modes"]) == {"bf16", "turbo3", "fp8"}
    assert report["modes"]["bf16"]["needle"]["kind"] == "synthetic_ids"
    assert report["modes"]["bf16"]["needle"]["top1"] is True
    assert report["modes"]["bf16"]["tokens"] == [13, 13]
    assert report["modes"]["turbo3"]["top1_match_rate"] == 1.0
    assert report["modes"]["turbo3"]["max_abs_delta"] == pytest.approx(0.8)
    assert report["modes"]["fp8"]["top1_match_rate"] == 0.0
    assert report["modes"]["fp8"]["needle"]["top1"] is False
    assert report["modes"]["fp8"]["needle"]["rank"] == 2

    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == 6
    assert [call["kv"] for call in calls] == ["bf16", "bf16", "turbo3", "turbo3", "fp8", "fp8"]
    prompt = cnk.build_retrieval_prompt(64, 13)
    assert [calls[i]["ids"] for i in (0, 2, 4)] == [prompt, prompt, prompt]
    forced = prompt + [13]
    assert [calls[i]["ids"] for i in (1, 3, 5)] == [forced, forced, forced]
    assert all(call["probe_kv"] is None for call in calls)
    assert {call["prefix_cache"] for call in calls} == {"0"}


def test_cli_real_token_ids_labels_retrieval(tmp_path, monkeypatch):
    binary = make_fake_binary(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    out = tmp_path / "report.json"

    rc = cnk.main([
        "--binary", str(binary), "--model", str(tmp_path / "model.g4fp4"),
        "--prompt-ids", "1,2,3", "--expected", "13",
        "--steps", "1", "--kv-modes", "bf16",
        "--max-seq", "64", "--workdir", str(tmp_path / "work"),
        "--out", str(out),
    ])

    assert rc == 0
    entry = json.loads(out.read_text())["modes"]["bf16"]
    assert entry["needle"]["kind"] == "token_ids"
    assert entry["needle"]["top1"] is True
    assert entry["needle"]["rank"] == 1
