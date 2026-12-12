#!/usr/bin/env python3
"""
Zako Release Gate & Standardized Resource Accounting Protocol (v2).

Provides:
  - Per-hardware budget profiles (`rtx5070ti`, `rtx3050`) replacing obsolete 15 GiB limits.
  - Standardized engine, process, and service-wide RAM & VRAM accounting (`GpuMonitor`).
  - Fail-closed release gate evaluation (`evaluate_release_gate`) enforcing:
      * Greedy parity (0-DIFF)
      * Prefix-cache exact-repeat parity (0-DIFF)
      * Optional speculative-sampling distribution equivalence
      * Non-zero GPU & RAM telemetry sample counts
      * Hardware RAM & VRAM ceilings across all workloads and occupied-context sweeps
      * Workload fidelity gates (e.g. tool-calling / code-compile checks)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class HardwareBudget:
    name: str
    ram_cap_mib: float
    vram_cap_mib: Optional[float]
    vram_cap_pct: Optional[float]
    max_cpu_threads: int


HARDWARE_PROFILES: Dict[str, HardwareBudget] = {
    "rtx5070ti": HardwareBudget(
        name="rtx5070ti",
        ram_cap_mib=10000.0,   # <= 10,000 MiB standardized RSS ceiling (matches engine_contracts.hpp; replaces obsolete 15 GiB)
        vram_cap_mib=11412.0,  # <= 70% of 16,303 MiB NVML VRAM
        vram_cap_pct=70.0,
        max_cpu_threads=12,
    ),
    "rtx3050": HardwareBudget(
        name="rtx3050",
        ram_cap_mib=10000.0,   # <= 10,000 MiB standardized RSS ceiling
        vram_cap_mib=5050.0,   # <= 5,050 MiB NVML VRAM
        vram_cap_pct=None,
        max_cpu_threads=8,
    ),
}


def get_budget(profile: str = "rtx5070ti") -> HardwareBudget:
    key = profile.strip().lower()
    if key in ("rtx5070ti-16gb", "5070ti", "sm_120a", "blackwell"):
        key = "rtx5070ti"
    elif key in ("rtx3050-6gb", "3050", "sm_86", "ampere"):
        key = "rtx3050"
    if key not in HARDWARE_PROFILES:
        raise ValueError(f"Unsupported hardware budget profile: {profile!r} (valid: {sorted(HARDWARE_PROFILES)})")
    return HARDWARE_PROFILES[key]


def _read_proc_rss_mib(pid: int) -> Optional[float]:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _read_proc_hwm_mib(pid: int) -> Optional[float]:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _collect_descendant_pids(root_pid: int) -> List[int]:
    """Collect root_pid and all descendant PIDs via /proc/<pid>/stat PPID scan."""
    children_map: Dict[int, List[int]] = {}
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
                    stat_str = f.read()
                rparen = stat_str.rfind(")")
                if rparen < 0:
                    continue
                fields = stat_str[rparen + 2 :].split()
                if len(fields) >= 2:
                    ppid = int(fields[1])
                    children_map.setdefault(ppid, []).append(pid)
            except OSError:
                continue
    except OSError:
        return [root_pid]

    visited: List[int] = []
    stack = [root_pid]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        visited.append(cur)
        for ch in children_map.get(cur, ()):
            if ch not in seen:
                stack.append(ch)
    return visited


def _query_nvml_gpu() -> Optional[Tuple[float, float, float, float, float]]:
    """
    Returns (vram_used_mib, vram_pct, gpu_util_pct, power_w, temp_c) from nvidia-smi,
    or None if unavailable.
    """
    env = os.environ.copy()
    env["PATH"] = "/usr/lib/wsl/lib:/usr/local/cuda/bin:" + env.get("PATH", "")
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            env=env,
            text=True,
            timeout=5.0,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        used = float(parts[0])
        total = float(parts[1])
        util = float(parts[2]) if parts[2] not in ("N/A", "[N/A]") else 0.0
        pwr = float(parts[3]) if parts[3] not in ("N/A", "[N/A]") else 0.0
        temp = float(parts[4]) if parts[4] not in ("N/A", "[N/A]") else 0.0
        pct = (used / total * 100.0) if total > 0 else 0.0
        return (used, pct, util, pwr, temp)
    except Exception:
        return None


def _query_nvml_pid_vram_mib(pids: List[int]) -> Optional[float]:
    if not pids:
        return None
    pid_set = set(pids)
    env = os.environ.copy()
    env["PATH"] = "/usr/lib/wsl/lib:/usr/local/cuda/bin:" + env.get("PATH", "")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            env=env,
            text=True,
            timeout=5.0,
        ).strip()
        if not out:
            return 0.0
        total = 0.0
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) in pid_set:
                try:
                    total += float(parts[1])
                except ValueError:
                    pass
        return total
    except Exception:
        return None


class GpuMonitor:
    """
    Standardized telemetry sampler tracking:
      - GPU/VRAM: NVML system-wide used MiB & % + optional per-engine/service PID VRAM
      - RAM: engine-level RSS, process-level RSS, and service-wide tree RSS
    """

    def __init__(
        self,
        profile: str = "rtx5070ti",
        engine_pid: Optional[int] = None,
        service_root_pid: Optional[int] = None,
        interval_s: float = 0.2,
    ) -> None:
        self.budget = get_budget(profile)
        self.engine_pid = engine_pid
        self.service_root_pid = service_root_pid or engine_pid or os.getpid()
        self.interval_s = interval_s

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._gpu_samples: List[Tuple[float, float, float, float, float]] = []
        self._engine_vram_samples: List[float] = []
        self._ram_engine_samples: List[float] = []
        self._ram_process_samples: List[float] = []
        self._ram_service_samples: List[float] = []

    # Overridable hooks for deterministic unit testing
    def _query(self) -> Optional[Tuple[float, float, float, float, float]]:
        return _query_nvml_gpu()

    def _sample_ram(self) -> Optional[float]:
        """Returns service-wide RSS in MiB (or None if unreadable)."""
        pids = _collect_descendant_pids(self.service_root_pid)
        vals = [_read_proc_rss_mib(p) for p in pids]
        valid = [v for v in vals if v is not None]
        if not valid:
            return None
        return float(sum(valid))

    def _sample_engine_ram(self) -> Optional[float]:
        pid = self.engine_pid or self.service_root_pid
        return _read_proc_rss_mib(pid)

    def _sample_process_ram(self) -> Optional[float]:
        return _read_proc_rss_mib(os.getpid())

    def sample_once(self) -> None:
        g = self._query()
        if g is not None:
            self._gpu_samples.append(g)
            if self.engine_pid is not None:
                ev = _query_nvml_pid_vram_mib([self.engine_pid])
                if ev is not None:
                    self._engine_vram_samples.append(ev)

        r_svc = self._sample_ram()
        if r_svc is not None:
            self._ram_service_samples.append(r_svc)
            r_eng = self._sample_engine_ram()
            if r_eng is not None:
                self._ram_engine_samples.append(r_eng)
            r_proc = self._sample_process_ram()
            if r_proc is not None:
                self._ram_process_samples.append(r_proc)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.is_set():
                self.sample_once()
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return self.snapshot()

    def snapshot(self) -> Dict[str, Any]:
        n_gpu = len(self._gpu_samples)
        n_ram = len(self._ram_service_samples)

        if n_gpu > 0:
            vram_peak_mib = max(x[0] for x in self._gpu_samples)
            vram_peak_pct = max(x[1] for x in self._gpu_samples)
            gpu_util_mean_pct = sum(x[2] for x in self._gpu_samples) / n_gpu
        else:
            vram_peak_mib = 0.0
            vram_peak_pct = 0.0
            gpu_util_mean_pct = 0.0

        vram_ok = n_gpu > 0
        if vram_ok and self.budget.vram_cap_pct is not None:
            vram_ok = vram_ok and (vram_peak_pct <= self.budget.vram_cap_pct)
        if vram_ok and self.budget.vram_cap_mib is not None:
            vram_ok = vram_ok and (vram_peak_mib <= self.budget.vram_cap_mib)

        ram_service_peak_mib = max(self._ram_service_samples) if n_ram > 0 else 0.0
        ram_engine_peak_mib = max(self._ram_engine_samples) if self._ram_engine_samples else ram_service_peak_mib
        ram_process_peak_mib = max(self._ram_process_samples) if self._ram_process_samples else 0.0
        ram_hwm_mib = _read_proc_hwm_mib(self.engine_pid or self.service_root_pid) if n_ram > 0 else None

        # Effective peak RAM enforces the strictest of sampled service-wide RSS and engine RSS
        ram_peak_mib = max(ram_service_peak_mib, ram_engine_peak_mib) if n_ram > 0 else 0.0
        ram_ok = (n_ram > 0) and (ram_peak_mib <= self.budget.ram_cap_mib)

        engine_vram_peak_mib = max(self._engine_vram_samples) if self._engine_vram_samples else None

        return {
            "profile": self.budget.name,
            "samples": n_gpu,
            "vram_peak_mib": round(vram_peak_mib, 2),
            "vram_peak_pct": round(vram_peak_pct, 2),
            "gpu_util_mean_pct": round(gpu_util_mean_pct, 2),
            "cap_vram_pass": bool(vram_ok),
            "ram_samples": n_ram,
            "ram_peak_mib": round(ram_peak_mib, 2),
            "rss_mib": round(ram_peak_mib, 2),
            "cap_ram_peak_pass": bool(ram_ok),
            "accounting": {
                "engine": {
                    "ram_peak_mib": round(ram_engine_peak_mib, 2),
                    "ram_hwm_mib": round(ram_hwm_mib, 2) if ram_hwm_mib is not None else None,
                    "vram_peak_mib": round(engine_vram_peak_mib, 2) if engine_vram_peak_mib is not None else None,
                },
                "process": {
                    "ram_peak_mib": round(ram_process_peak_mib, 2),
                },
                "service": {
                    "ram_peak_mib": round(ram_service_peak_mib, 2),
                    "vram_peak_mib": round(vram_peak_mib, 2),
                    "vram_peak_pct": round(vram_peak_pct, 2),
                },
            },
        }


def _check_budget_entry(
    label: str,
    entry: Dict[str, Any],
    budget: HardwareBudget,
    failures: List[str],
) -> None:
    samples = int(entry.get("samples", 0) or 0)
    if samples <= 0:
        failures.append(f"{label}: zero GPU telemetry samples (fail-closed)")

    ram_samples = int(entry.get("ram_samples", 0) or 0)
    if ram_samples <= 0:
        failures.append(f"{label}: zero RAM telemetry samples (fail-closed)")

    # VRAM checks (explicit cap flag + numeric threshold enforcement)
    if entry.get("cap_vram_pass") is False or entry.get("cap_vram_70_pass") is False:
        failures.append(f"{label}: VRAM cap flag failed")
    vram_pct = entry.get("vram_peak_pct")
    if budget.vram_cap_pct is not None and vram_pct is not None and float(vram_pct) > budget.vram_cap_pct:
        failures.append(f"{label}: VRAM {vram_pct:.2f}% > {budget.vram_cap_pct:.2f}% cap ({budget.name})")
    vram_mib = entry.get("vram_peak_mib")
    if budget.vram_cap_mib is not None and vram_mib is not None and float(vram_mib) > budget.vram_cap_mib:
        failures.append(f"{label}: VRAM {vram_mib:.1f} MiB > {budget.vram_cap_mib:.1f} MiB cap ({budget.name})")

    # RAM checks across standardized engine/service accounting + legacy fields
    if entry.get("cap_ram_peak_pass") is False or entry.get("cap_ram_pass") is False:
        failures.append(f"{label}: RAM cap flag failed")

    ram_candidates: List[Tuple[str, float]] = []
    if entry.get("ram_peak_mib") is not None:
        ram_candidates.append(("ram_peak_mib", float(entry["ram_peak_mib"])))
    if entry.get("rss_mib") is not None:
        ram_candidates.append(("rss_mib", float(entry["rss_mib"])))
    acct = entry.get("accounting") or {}
    if isinstance(acct, dict):
        for scope in ("engine", "service"):
            s_obj = acct.get(scope) or {}
            if isinstance(s_obj, dict) and s_obj.get("ram_peak_mib") is not None:
                ram_candidates.append((f"accounting.{scope}.ram_peak_mib", float(s_obj["ram_peak_mib"])))

    if not ram_candidates:
        failures.append(f"{label}: missing RAM measurement")
    else:
        for field_name, val_mib in ram_candidates:
            if val_mib > budget.ram_cap_mib:
                failures.append(
                    f"{label}: {field_name}={val_mib:.1f} MiB > {budget.ram_cap_mib:.1f} MiB cap ({budget.name})"
                )


def _load_build_manifest_module():
    import importlib.util

    bm_path = Path(__file__).resolve().parent / "build_manifest.py"
    if not bm_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("zako_build_manifest", bm_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def collect_release_manifest(
    profile: Optional[str] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Collect deterministic build_manifest.py metadata and attach normalized
    top-level convenience fields (git_sha, dirty, cxx_version, nvcc_version,
    binaries_sha256) for release certificates.
    """
    root = (repo_root or Path(__file__).resolve().parent.parent).resolve()
    bm = _load_build_manifest_module()
    if bm is not None and hasattr(bm, "build_manifest"):
        raw = bm.build_manifest(root, profile_override=profile)
    else:
        raw = {
            "active_caps": {},
            "binaries": {},
            "git": {"branch": "unknown", "dirty": False, "sha": "unknown", "short_sha": "unknown"},
            "host": {},
            "release_track": "v0.1.0-dev",
            "schema_version": "1.0",
            "toolchain": {"cxx": "g++", "cxx_version": None, "nvcc": "nvcc", "nvcc_version": None},
        }
    return _normalize_manifest(raw)


def _normalize_manifest(raw: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(raw)
    git_obj = raw.get("git") if isinstance(raw.get("git"), dict) else {}
    tc_obj = raw.get("toolchain") if isinstance(raw.get("toolchain"), dict) else {}
    bins_obj = raw.get("binaries") if isinstance(raw.get("binaries"), dict) else {}

    out.setdefault("git_sha", git_obj.get("sha", "unknown"))
    out.setdefault("dirty", bool(git_obj.get("dirty", False)))
    out.setdefault("cxx_version", tc_obj.get("cxx_version"))
    out.setdefault("nvcc_version", tc_obj.get("nvcc_version"))
    if "binaries_sha256" not in out:
        out["binaries_sha256"] = {
            name: (meta.get("sha256") if isinstance(meta, dict) else None)
            for name, meta in bins_obj.items()
        }
    return out


def _load_gate_json(path_str: str, *, allow_jsonl: bool = False) -> Dict[str, Any]:
    path = Path(path_str)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        if not allow_jsonl:
            raise
    if allow_jsonl:
        records = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        total = len(records)
        passed_count = sum(1 for r in records if isinstance(r, dict) and r.get("passed") is True)
        pass_at_1 = (passed_count / total) if total > 0 else 0.0
        return {
            "source_format": "jsonl",
            "total": total,
            "passed_count": passed_count,
            "pass_at_1": round(pass_at_1, 4),
            "passed": total > 0 and passed_count > 0,
        }
    raise ValueError(f"Expected JSON object in {path_str}")


def _check_full_256k_gate(
    data: Any,
    budget: HardwareBudget,
    failures: List[str],
    min_ctx_tokens: int = 245000,
    min_gen_tokens: int = 32768,
) -> bool:
    before = len(failures)
    if not isinstance(data, dict):
        failures.append("full_256k: missing or malformed")
        return False

    if data.get("all_passed") is not True and data.get("passed") is not True:
        failures.append("full_256k: all_passed flag is not True")

    needle = data.get("needle_256k")
    if not isinstance(needle, dict):
        failures.append("full_256k: missing needle_256k block")
    else:
        if needle.get("passed") is not True:
            failures.append("full_256k.needle_256k: passed is not True")
        if needle.get("exact_match") is not True:
            failures.append("full_256k.needle_256k: exact_match is not True")
        prompt_len = int(needle.get("prompt_len") or 0)
        if prompt_len < min_ctx_tokens:
            failures.append(f"full_256k.needle_256k: prompt_len={prompt_len} < {min_ctx_tokens}")
        if needle.get("ram_cap_pass") is False:
            failures.append("full_256k.needle_256k: ram_cap_pass failed")
        if needle.get("vram_cap_pass") is False:
            failures.append("full_256k.needle_256k: vram_cap_pass failed")
        peak_ram = needle.get("peak_ram_mib")
        if peak_ram is None or float(peak_ram) <= 0.0:
            failures.append("full_256k.needle_256k: missing or zero peak_ram_mib")
        elif float(peak_ram) > budget.ram_cap_mib:
            failures.append(
                f"full_256k.needle_256k: peak_ram_mib={float(peak_ram):.1f} > {budget.ram_cap_mib:.1f} cap ({budget.name})"
            )
        peak_vram = needle.get("peak_vram_mib")
        if peak_vram is None or float(peak_vram) <= 0.0:
            failures.append("full_256k.needle_256k: missing or zero peak_vram_mib")
        elif budget.vram_cap_mib is not None and float(peak_vram) > budget.vram_cap_mib:
            failures.append(
                f"full_256k.needle_256k: peak_vram_mib={float(peak_vram):.1f} > {budget.vram_cap_mib:.1f} cap ({budget.name})"
            )

    gen32 = data.get("gen_32k")
    if not isinstance(gen32, dict):
        failures.append("full_256k: missing gen_32k block")
    else:
        if gen32.get("passed") is not True:
            failures.append("full_256k.gen_32k: passed is not True")
        actual_gen = int(gen32.get("actual_gen_len") or 0)
        if actual_gen < min_gen_tokens:
            failures.append(f"full_256k.gen_32k: actual_gen_len={actual_gen} < {min_gen_tokens}")
        if int(gen32.get("invalid_token_count") or 0) != 0:
            failures.append(f"full_256k.gen_32k: invalid_token_count={gen32.get('invalid_token_count')} != 0")
        if gen32.get("has_nan_or_cuda_err") is True:
            failures.append("full_256k.gen_32k: has_nan_or_cuda_err is True")
        if gen32.get("ram_cap_pass") is False:
            failures.append("full_256k.gen_32k: ram_cap_pass failed")
        if gen32.get("vram_cap_pass") is False:
            failures.append("full_256k.gen_32k: vram_cap_pass failed")
        peak_ram = gen32.get("peak_ram_mib")
        if peak_ram is None or float(peak_ram) <= 0.0:
            failures.append("full_256k.gen_32k: missing or zero peak_ram_mib")
        elif float(peak_ram) > budget.ram_cap_mib:
            failures.append(
                f"full_256k.gen_32k: peak_ram_mib={float(peak_ram):.1f} > {budget.ram_cap_mib:.1f} cap ({budget.name})"
            )
        peak_vram = gen32.get("peak_vram_mib")
        if peak_vram is None or float(peak_vram) <= 0.0:
            failures.append("full_256k.gen_32k: missing or zero peak_vram_mib")
        elif budget.vram_cap_mib is not None and float(peak_vram) > budget.vram_cap_mib:
            failures.append(
                f"full_256k.gen_32k: peak_vram_mib={float(peak_vram):.1f} > {budget.vram_cap_mib:.1f} cap ({budget.name})"
            )

    return len(failures) == before


def _check_heldout_gate(
    data: Any,
    failures: List[str],
    min_pass_at_1: float = 0.5,
) -> bool:
    before = len(failures)
    if not isinstance(data, dict):
        failures.append("heldout: missing or malformed")
        return False

    if data.get("passed") is False:
        failures.append("heldout: passed flag is False")

    sbm = data.get("summary_by_mode")
    if isinstance(sbm, dict) and sbm:
        for mode_name, m in sbm.items():
            if not isinstance(m, dict):
                failures.append(f"heldout[{mode_name}]: malformed summary_by_mode entry")
                continue
            m_total = int(m.get("total") or 0)
            if m_total <= 0:
                failures.append(f"heldout[{mode_name}]: zero evaluated problems (total={m_total})")
            m_score = m.get("pass_rate", m.get("pass_at_1", m.get("accuracy")))
            if m_score is None:
                failures.append(f"heldout[{mode_name}]: missing pass_rate/pass_at_1/accuracy")
            elif float(m_score) < min_pass_at_1:
                failures.append(f"heldout[{mode_name}]: pass_rate={float(m_score):.4f} < {min_pass_at_1:.4f} floor")
    else:
        total = data.get("total", data.get("scored", data.get("cases")))
        if total is not None and int(total) <= 0:
            failures.append(f"heldout: zero evaluated problems (total={total})")

        score = data.get("pass_at_1", data.get("accuracy"))
        if score is not None:
            if float(score) < min_pass_at_1:
                failures.append(f"heldout: pass@1={float(score):.4f} < {min_pass_at_1:.4f} floor")
        elif data.get("passed") is not True:
            failures.append("heldout: missing passed=True and missing pass_at_1/accuracy")

        if data.get("passed") is None and score is not None and total is None:
            failures.append("heldout: missing problem count (total/scored)")

    return len(failures) == before


def _check_quality_gate(
    data: Any,
    failures: List[str],
    min_pass_at_1: float = 0.7,
) -> bool:
    before = len(failures)
    if not isinstance(data, dict):
        failures.append("quality: missing or malformed")
        return False

    if data.get("passed") is False:
        failures.append("quality: passed flag is False")

    summary = data.get("summary")
    sbm = data.get("summary_by_mode")
    if isinstance(sbm, dict) and sbm:
        for mode_name, m in sbm.items():
            if not isinstance(m, dict):
                failures.append(f"quality[{mode_name}]: malformed summary_by_mode entry")
                continue
            m_total = int(m.get("total", m.get("scored")) or 0)
            if m_total <= 0:
                failures.append(f"quality[{mode_name}]: total={m_total} <= 0")
            m_acc = m.get("pass_at_1", m.get("accuracy"))
            if m_acc is None:
                failures.append(f"quality[{mode_name}]: missing pass_at_1/accuracy")
            elif float(m_acc) < min_pass_at_1:
                failures.append(f"quality[{mode_name}]: pass@1={float(m_acc):.4f} < {min_pass_at_1:.4f} floor")
            if m.get("quality_preserved") is False:
                failures.append(f"quality[{mode_name}]: quality_preserved is False")
    elif isinstance(summary, dict):
        scored = int(summary.get("scored") or 0)
        if scored <= 0:
            failures.append(f"quality: summary.scored={scored} <= 0")
        acc = summary.get("accuracy")
        if acc is None:
            acc = summary.get("pass_at_1")
        if acc is None:
            failures.append("quality: summary missing accuracy/pass_at_1")
        elif float(acc) < min_pass_at_1:
            failures.append(f"quality: accuracy={float(acc):.4f} < {min_pass_at_1:.4f} floor")
    else:
        if data.get("passed") is not True:
            failures.append("quality: passed is not True")
        scored = data.get("scored", data.get("total"))
        if scored is not None and int(scored) <= 0:
            failures.append(f"quality: scored={scored} <= 0")
        acc = data.get("pass_at_1", data.get("accuracy"))
        if acc is not None and float(acc) < min_pass_at_1:
            failures.append(f"quality: pass@1={float(acc):.4f} < {min_pass_at_1:.4f} floor")

    return len(failures) == before


def _check_soak_gate(data: Any, failures: List[str]) -> bool:
    before = len(failures)
    if not isinstance(data, dict):
        failures.append("soak: missing or malformed")
        return False

    if data.get("passed") is not True:
        failures.append("soak: passed flag is not True")

    counts = data.get("counts")
    if isinstance(counts, dict):
        if int(counts.get("total_requests") or 0) <= 0:
            failures.append("soak: total_requests <= 0")
        if int(counts.get("unexpected_errors") or 0) != 0:
            failures.append(f"soak: unexpected_errors={counts.get('unexpected_errors')} != 0")
        if "expected_cancels" in counts and "observed_cancels" in counts:
            if int(counts["observed_cancels"]) != int(counts["expected_cancels"]):
                failures.append(
                    f"soak: cancel mismatch observed={counts['observed_cancels']} != expected={counts['expected_cancels']}"
                )

    health = data.get("health")
    if isinstance(health, dict):
        active_end = health.get("requests_active_end")
        if active_end is None and isinstance(health.get("final"), dict):
            active_end = health["final"].get("requests_active")
        if active_end is not None and int(active_end) != 0:
            failures.append(f"soak: stuck slots at end (requests_active={active_end})")
        restarts = health.get("engine_restarts")
        if restarts is not None and int(restarts) != 0:
            failures.append(f"soak: engine_restarts={restarts} != 0")
        drift = health.get("rss_drift_mib")
        max_drift = health.get("max_rss_drift_mib")
        if drift is not None and max_drift is not None and float(drift) > float(max_drift):
            failures.append(f"soak: rss_drift_mib={float(drift):.3f} > max_rss_drift_mib={float(max_drift):.3f}")

    return len(failures) == before


def evaluate_release_gate(
    results: Dict[str, Any],
    profile: Optional[str] = None,
    require_parity: bool = True,
    require_distribution_eq: bool = False,
    require_v010_gates: bool = False,
    full_256k: Optional[Dict[str, Any]] = None,
    heldout: Optional[Dict[str, Any]] = None,
    quality: Optional[Dict[str, Any]] = None,
    soak: Optional[Dict[str, Any]] = None,
    manifest: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
    min_heldout_pass_at_1: float = 0.5,
    min_quality_pass_at_1: float = 0.7,
) -> Dict[str, Any]:
    """
    Fail-closed release gate validator for Zako benchmark & correctness runs.
    Automatically embeds deterministic build_manifest.py metadata into every
    generated release certificate.
    """
    prof_name = profile or results.get("profile") or "rtx5070ti"
    budget = get_budget(prof_name)
    failures: List[str] = []

    eff_require_parity = bool(require_parity or require_v010_gates)
    eff_require_dist_eq = bool(require_distribution_eq or require_v010_gates)

    # 0. Build manifest embedding
    raw_manifest = manifest if manifest is not None else results.get("manifest")
    if isinstance(raw_manifest, dict):
        cert_manifest = _normalize_manifest(raw_manifest)
    else:
        cert_manifest = collect_release_manifest(profile=budget.name, repo_root=repo_root)

    manifest_ok = bool(cert_manifest.get("git_sha") and cert_manifest.get("git_sha") != "unknown")
    if require_v010_gates and not manifest_ok:
        failures.append("manifest: missing valid git_sha")

    # 1. Greedy parity gate
    gp = results.get("greedy_parity")
    if eff_require_parity:
        if not isinstance(gp, dict) or gp.get("passed") is not True:
            failures.append("greedy_parity: missing or failed")
    elif isinstance(gp, dict) and gp.get("passed") is False:
        failures.append("greedy_parity: failed")

    # 2. Prefix-cache exact-repeat parity gate (if reported)
    pc = results.get("prefix_cache")
    if isinstance(pc, dict):
        for case in pc.get("cases", []):
            if case.get("case") == "turn1_exact_repeat" and int(case.get("token_diffs", 0)) != 0:
                failures.append(
                    f"prefix_cache: turn1_exact_repeat diverged ({case.get('token_diffs')}/{case.get('gen_len')} diffs)"
                )

    # 3. Speculative sampling distribution equivalence gate
    sd = results.get("spec_distribution")
    if eff_require_dist_eq:
        if not isinstance(sd, dict) or sd.get("passed") is not True:
            failures.append("spec_distribution: missing or failed")
    elif isinstance(sd, dict) and sd.get("passed") is False:
        failures.append("spec_distribution: failed")

    # 4. Workloads
    workloads = results.get("workloads")
    if not isinstance(workloads, dict) or not workloads:
        failures.append("workloads: missing or empty")
    else:
        for w_name, w_data in workloads.items():
            if not isinstance(w_data, dict):
                failures.append(f"workload[{w_name}]: malformed entry")
                continue
            _check_budget_entry(f"workload[{w_name}]", w_data, budget, failures)
            fg = w_data.get("fidelity_gate")
            if fg is not None and (not isinstance(fg, dict) or fg.get("passed") is not True):
                failures.append(f"workload[{w_name}]: fidelity_gate failed")

    # 5. Occupied-context sweep (optional)
    occ = results.get("occupied_sweep")
    if isinstance(occ, dict):
        for o_name, o_data in occ.items():
            if not isinstance(o_data, dict):
                failures.append(f"occupied_sweep[{o_name}]: malformed entry")
                continue
            if o_data.get("needle_pass") is not True:
                failures.append(f"occupied_sweep[{o_name}]: needle_pass failed")
            _check_budget_entry(f"occupied_sweep[{o_name}]", o_data, budget, failures)

    # 6. 256K/32K coding-harness stress gate (optional)
    h256 = results.get("harness_256k")
    if isinstance(h256, dict):
        if h256.get("passed") is not True:
            failures.append("harness_256k: passed flag is not True")
        if int(h256.get("max_seq") or 0) < 262144:
            failures.append(f"harness_256k: max_seq={h256.get('max_seq')} < 262144")
        if int(h256.get("orphan_processes") or 0) != 0:
            failures.append(f"harness_256k: orphan_processes={h256.get('orphan_processes')} != 0")
        tel = h256.get("telemetry")
        if isinstance(tel, dict):
            _check_budget_entry("harness_256k", tel, budget, failures)

    # 7. v0.1.0 release gates (actual 250K/32K, held-out coding, quality pass@1, prolonged soak)
    f256_data = full_256k if full_256k is not None else results.get("full_256k")
    heldout_data = heldout if heldout is not None else results.get("heldout")
    quality_data = quality if quality is not None else results.get("quality")
    soak_data = soak if soak is not None else results.get("soak")

    v010_status: Dict[str, Optional[bool]] = {
        "full_256k": None,
        "heldout": None,
        "quality": None,
        "soak": None,
        "spec_distribution": (isinstance(sd, dict) and sd.get("passed") is True) if (sd is not None or eff_require_dist_eq) else None,
        "manifest": manifest_ok,
    }

    if f256_data is not None or require_v010_gates:
        v010_status["full_256k"] = _check_full_256k_gate(f256_data, budget, failures)
    if heldout_data is not None or require_v010_gates:
        v010_status["heldout"] = _check_heldout_gate(heldout_data, failures, min_pass_at_1=min_heldout_pass_at_1)
    if quality_data is not None or require_v010_gates:
        v010_status["quality"] = _check_quality_gate(quality_data, failures, min_pass_at_1=min_quality_pass_at_1)
    if soak_data is not None or require_v010_gates:
        v010_status["soak"] = _check_soak_gate(soak_data, failures)

    cert: Dict[str, Any] = {
        "passed": len(failures) == 0,
        "profile": budget.name,
        "budget": asdict(budget),
        "manifest": cert_manifest,
        "failures": failures,
    }
    if require_v010_gates or any(x is not None for x in (f256_data, heldout_data, quality_data, soak_data)):
        cert["v010_gates"] = {
            "required": bool(require_v010_gates),
            "gates": v010_status,
        }
    return cert


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Zako v2 release gate against a results JSON.")
    parser.add_argument("--input", required=True, help="Path to benchmark results JSON")
    parser.add_argument("--profile", default=None, help="Hardware budget profile (rtx5070ti | rtx3050)")
    parser.add_argument("--no-require-parity", action="store_true", help="Do not require greedy_parity block")
    parser.add_argument("--require-dist-eq", action="store_true", help="Require spec_distribution equivalence block")
    parser.add_argument("--full-256k-json", default=None, help="Path to bench_256k_full.py JSON report")
    parser.add_argument("--heldout-json", default=None, help="Path to held-out coding eval JSON or JSONL report")
    parser.add_argument("--quality-json", default=None, help="Path to quality_check.py JSON report")
    parser.add_argument("--soak-json", default=None, help="Path to soak_serve.py JSON report")
    parser.add_argument(
        "--require-v010-gates",
        action="store_true",
        help="Fail-closed: require full 250K/32K, held-out coding, quality pass@1, soak, dist-eq, caps, and manifest",
    )
    parser.add_argument("--out", default=None, help="Optional path to write generated JSON certificate")
    args = parser.parse_args(argv)

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    full_256k = _load_gate_json(args.full_256k_json) if args.full_256k_json else None
    heldout = _load_gate_json(args.heldout_json, allow_jsonl=True) if args.heldout_json else None
    quality = _load_gate_json(args.quality_json) if args.quality_json else None
    soak = _load_gate_json(args.soak_json) if args.soak_json else None

    gate = evaluate_release_gate(
        data,
        profile=args.profile,
        require_parity=not args.no_require_parity,
        require_distribution_eq=args.require_dist_eq,
        require_v010_gates=args.require_v010_gates,
        full_256k=full_256k,
        heldout=heldout,
        quality=quality,
        soak=soak,
    )
    rendered = json.dumps(gate, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
