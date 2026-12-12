#!/usr/bin/env python3
"""Generate a deterministic JSON build manifest for zako."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_BINARIES = (
    "engines/zako/zako",
    "engines/zako/zako-core",
    "engines/zako/zako-lamq14",
)

PROFILE_CAPS: Dict[str, Dict[str, Any]] = {
    "rtx3050": {
        "profile": "rtx3050-6gb",
        "max_cpu_threads": 8,
        "max_ram_cap_mb": 10000,
        "max_vram_cap_mb": 5050,
    },
    "rtx5070ti": {
        "profile": "rtx5070ti-16gb",
        "max_cpu_threads": 12,
        "max_ram_cap_mb": 10000,
        "max_vram_cap_mb": 11412,
    },
    "gb10": {
        "profile": "gb10-unified-memory",
        "max_cpu_threads": 16,
        "max_ram_cap_mb": 98304,
        "max_vram_cap_mb": 98304,
    },
}


def _run_cmd(cmd: List[str], cwd: Optional[Path] = None) -> Optional[str]:
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode != 0:
            return None
        return res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_git(repo_root: Path) -> Dict[str, Any]:
    sha = _run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_root) or "unknown"
    short_sha = sha[:7] if sha != "unknown" else "unknown"
    branch = _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root) or "unknown"
    porcelain = _run_cmd(["git", "status", "--porcelain"], cwd=repo_root)
    dirty = bool(porcelain) if porcelain is not None else False
    return {
        "branch": branch,
        "dirty": dirty,
        "sha": sha,
        "short_sha": short_sha,
    }


def _detect_compiler_version(binary: str, flag: str = "--version") -> Optional[str]:
    resolved = shutil.which(binary)
    if not resolved and binary == "nvcc":
        for cand in ("/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                resolved = cand
                break
    if not resolved:
        return None
    out = _run_cmd([resolved, flag])
    if not out:
        return None
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if binary == "nvcc":
        for ln in lines:
            if "release" in ln.lower():
                return ln
    return lines[0] if lines else None


def _resolve_active_caps(profile_override: Optional[str] = None) -> Dict[str, Any]:
    raw = (profile_override or os.environ.get("ZAKO_PROFILE") or "").strip().lower()
    if "gb10" in raw or "121" in raw:
        return dict(PROFILE_CAPS["gb10"])
    if "5070" in raw or "blackwell" in raw or "16gb" in raw or "120" in raw:
        return dict(PROFILE_CAPS["rtx5070ti"])
    if "3050" in raw or "ampere" in raw or "6gb" in raw or "86" in raw:
        return dict(PROFILE_CAPS["rtx3050"])

    # Auto-detect from nvidia-smi if available
    gpu_info = _run_cmd(
        ["nvidia-smi", "--query-gpu=compute_cap,memory.total", "--format=csv,noheader,nounits"]
    )
    if gpu_info:
        first = gpu_info.splitlines()[0].strip()
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 2:
            cc = parts[0]
            try:
                vram_mb = int(float(parts[1]))
            except ValueError:
                vram_mb = 0
            if cc.startswith("12.1"):
                return dict(PROFILE_CAPS["gb10"])
            if cc.startswith("12.0") or vram_mb >= 12288:
                return dict(PROFILE_CAPS["rtx5070ti"])
    return dict(PROFILE_CAPS["rtx3050"])


def build_manifest(
    repo_root: Path,
    profile_override: Optional[str] = None,
    binary_relpaths: Optional[List[str]] = None,
) -> Dict[str, Any]:
    repo_root = repo_root.resolve()
    relpaths = list(binary_relpaths) if binary_relpaths is not None else list(DEFAULT_BINARIES)
    binaries: Dict[str, Any] = {}
    for rel in sorted(relpaths):
        p = repo_root / rel
        if p.is_file():
            binaries[rel] = {
                "exists": True,
                "sha256": _sha256_file(p),
                "size_bytes": p.stat().st_size,
            }
        else:
            binaries[rel] = {
                "exists": False,
                "sha256": None,
                "size_bytes": 0,
            }

    cxx = os.environ.get("CXX", "g++")
    return {
        "active_caps": _resolve_active_caps(profile_override),
        "binaries": binaries,
        "git": _detect_git(repo_root),
        "host": {
            "cpu_count": os.cpu_count() or 1,
            "machine": platform.machine(),
            "os": platform.system(),
            "python_version": platform.python_version(),
            "release": platform.release(),
        },
        "release_track": "v0.1.0-dev",
        "schema_version": "1.0",
        "toolchain": {
            "cxx": cxx,
            "cxx_version": _detect_compiler_version(cxx),
            "nvcc": "nvcc",
            "nvcc_version": _detect_compiler_version("nvcc"),
        },
    }


def render_manifest_json(manifest: Dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic zako build manifest JSON.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to zako repository root.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional hardware profile override (rtx3050|rtx5070ti|gb10).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON file path (prints to stdout if omitted).",
    )
    args = parser.parse_args(argv)
    manifest = build_manifest(args.repo_root, profile_override=args.profile)
    payload = render_manifest_json(manifest)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
