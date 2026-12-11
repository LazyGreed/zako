import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools"))
import serve_zako as srv


class TestEngineWorker(unittest.TestCase):
    def test_startup_timeout_kills_hung_process(self):
        cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
        with self.assertRaises(TimeoutError):
            srv.EngineWorker(cmd, startup_timeout_s=0.3)

    def test_request_deadline_and_clean_stop(self):
        script = (
            "import sys, time\n"
            "print('READY', flush=True)\n"
            "for line in sys.stdin:\n"
            "    if line.startswith('QUIT'): break\n"
            "    time.sleep(30)\n"
        )
        w = srv.EngineWorker([sys.executable, "-u", "-c", script], startup_timeout_s=3.0, request_timeout_s=0.3)
        try:
            with self.assertRaises(TimeoutError):
                list(w.stream_tokens([1, 2, 3], 10, [], timeout_s=0.3))
            self.assertIsNone(w.proc)
        finally:
            w.stop()

    def test_cancellation_aborts_cleanly(self):
        script = (
            "import sys, time\n"
            "print('READY', flush=True)\n"
            "for line in sys.stdin:\n"
            "    if line.startswith('QUIT'): break\n"
            "    print('T 42', flush=True)\n"
            "    time.sleep(30)\n"
        )
        w = srv.EngineWorker([sys.executable, "-u", "-c", script], startup_timeout_s=3.0, request_timeout_s=5.0)
        cancel = threading.Event()
        got = []
        try:
            for ev, payload in w.stream_tokens([1], 10, [], cancel_event=cancel):
                got.append((ev, payload))
                cancel.set()
            self.assertEqual(got, [("tokens", [42])])
        finally:
            w.stop()

    def test_batch_mode_deadline_and_bounded_inflight(self):
        script = (
            "import sys, time\n"
            "print('READY', flush=True)\n"
            "for line in sys.stdin:\n"
            "    if line.startswith('QUIT'): break\n"
            "    if line.startswith('ADD '):\n"
            "        rid = line.split()[1]\n"
            "        print(f'TOK {rid} 7', flush=True)\n"
            "        time.sleep(30)\n"
        )
        w = srv.EngineWorker(
            [sys.executable, "-u", "-c", script, "--serve-batch"],
            startup_timeout_s=3.0,
            request_timeout_s=0.3,
            max_inflight=1,
        )
        try:
            gen = w.stream_tokens([1], 10, [], timeout_s=0.4)
            ev, payload = next(gen)
            self.assertEqual((ev, payload), ("tokens", [7]))
            with self.assertRaises(RuntimeError):
                next(w.stream_tokens([2], 10, [], timeout_s=0.4))
            with self.assertRaises(TimeoutError):
                next(gen)
        finally:
            w.stop()


if __name__ == "__main__":
    unittest.main()
