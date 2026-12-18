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
        # Keep slot order fixed and force multiple chunks at nonzero positions in slot one.
        prompts = {"short": [9707, 846, 7734, 13] * 32, "long": [310, 9637, 1103] * 128}

        def generate(*, opt_in):
            requests = "".join(
                f"ADD {name} 16 - {','.join(map(str, ids))} temp=0 think_temp=0\n"
                for name, ids in prompts.items()
            )
            env = dict(os.environ, BW_PAGED_KV="0", ZAKO_PREFIX_SCHED="0",
                       QWEN4_PF_CHUNK="128", ZAKO_BATCH_FAIR_PREFILL="0")
            env.pop("ZAKO_BATCH_FP4_GQA", None)
            if opt_in:
                env["ZAKO_BATCH_FP4_GQA"] = "1"
            result = subprocess.run(
                cmd, input=requests, text=True, capture_output=True, timeout=300,
                env=env,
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
            self.assertEqual([len(ids) for ids in tokens.values()], [16, 16], result.stdout)
            events = [line.split()[:2] for line in lines]
            self.assertLess(events.index(["TOK", "long"]), events.index(["DONE", "short"]), result.stdout)
            return tokens

        self.assertEqual(generate(opt_in=False), generate(opt_in=True))
