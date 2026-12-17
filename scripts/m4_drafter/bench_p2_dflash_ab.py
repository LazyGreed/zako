#!/usr/bin/env python3
"""Run `scripts/bench_p2_matrix.py` with a custom DFLASH env var without modifying bench_p2_matrix.py."""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "engines" / "zako" / "tools"))

from zako_serving import native as srv


def main():
    dflash_override = os.environ.get("DFLASH", "").strip()
    if dflash_override:
        orig_init = srv.EngineWorker.__init__

        def patched_init(self, cmd, *args, **kwargs):
            new_cmd = list(cmd)
            for i in range(len(new_cmd) - 1):
                if new_cmd[i] == "--dflash":
                    new_cmd[i + 1] = dflash_override
            print(f"[bench_p2_dflash_ab] Using --dflash {dflash_override}", flush=True)
            return orig_init(self, new_cmd, *args, **kwargs)

        srv.EngineWorker.__init__ = patched_init

    sys.argv = [str(ROOT / "scripts" / "bench_p2_matrix.py")] + sys.argv[1:]
    runpy.run_path(str(ROOT / "scripts" / "bench_p2_matrix.py"), run_name="__main__")


if __name__ == "__main__":
    main()
