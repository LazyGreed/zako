"""Set ZAKO_FP4_TEST_ARGS to local zako-core model arguments to run on GPU."""
import os
import shlex
import subprocess
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("ZAKO_FP4_TEST_ARGS"), "requires local FP4 GPU engine and model")
class BatchAttentionTest(unittest.TestCase):
    def test_fp4_prefill_slot_parity(self):
        binary = Path(__file__).resolve().parents[1] / "engines/zako/zako-core"
        cmd = [str(binary), *shlex.split(os.environ["ZAKO_FP4_TEST_ARGS"]),
               "--serve-batch", "--max-slots", "2", "--max-seq", "4096",
               "--mode", "nospec", "--kv", "fp4", "--temp", "0"]
        # Swap admission order in fresh processes so each prompt has a slot-zero reference.
        prompts = {"short": [9707, 846, 7734] * 8, "long": [310, 9637, 1103] * 32}

        def generate(first, second):
            requests = "".join(
                f"ADD {name} 4 - {','.join(map(str, prompts[name]))} temp=0\n"
                for name in (first, second)
            )
            result = subprocess.run(
                cmd, input=requests, text=True, capture_output=True, timeout=300,
                env=dict(os.environ, BW_PAGED_KV="0", ZAKO_PREFIX_SCHED="0"),
            )
            assert result.returncode == 0, result.stderr
            lines = result.stdout.splitlines()
            assert "READY 2 2048" in lines, result.stdout
            tokens = {name: [] for name in prompts}
            for line in lines:
                assert not line.startswith("ERR "), line
                if line.startswith("TOK "):
                    _, name, token = line.split()
                    tokens[name].append(int(token))
            assert len(tokens[first]) == len(tokens[second]) == 4, result.stdout
            events = [line.split()[:2] for line in lines]
            self.assertLess(events.index(["TOK", second]), events.index(["DONE", first]), result.stdout)
            return tokens

        self.assertEqual(generate("short", "long"), generate("long", "short"))
