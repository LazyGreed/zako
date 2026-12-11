#!/usr/bin/env python3
"""Compatibility wrapper: delegates to unified engines/zako/tools/serve_zako.py (--track lamq14)."""
import os
import sys
from pathlib import Path

def main() -> None:
    serve_zako = Path(__file__).resolve().with_name("serve_zako.py")
    argv = [sys.executable, str(serve_zako), "--track", "lamq14"]
    raw = sys.argv[1:]
    i = 0
    while i < len(raw):
        a = raw[i]
        # Ignore legacy --binary / --pace-ms flags gracefully; forward everything else
        if a in ("--binary", "--pace-ms") and i + 1 < len(raw):
            i += 2
            continue
        argv.append(a)
        i += 1
    os.execv(sys.executable, argv)

if __name__ == "__main__":
    main()
