#!/usr/bin/env python3
"""Issue #8: Energy and Thermal Efficiency Benchmark Harness for Zako.

Measures reproducible energy and thermal efficiency per generated token across
hardware profiles (`sm86`, `sm120`, `sm121`) and decoding/residency policies
(`NOSPEC`, `HYBRID`, plus optional policies):

  - High-frequency background telemetry sampler (configurable 50-100 ms interval)
    collecting GPU power (W), GPU temperature (°C), SM/memory clocks (MHz),
    P-state and throttle reasons (NVML / nvidia-smi), plus host power where
    measurable (Intel/AMD RAPL via /sys/class/powercap/intel-rapl* and
    hwmon/ACPI power_supply sensors).
  - Explicit `measurement_scope` classification (`gpu_only`, `gpu_plus_rapl`,
    `whole_system`, `unavailable`) with fail-closed scope guard that prevents
    claiming whole-system energy from GPU-only or partial-domain measurements.
  - Pre-run idle baseline capture and both gross (J/tok) and net above-idle
    (J/tok) energy accounting via exact trapezoidal integration (J = ∫ P dt).
  - Prefill vs decode energy split at the TTFT boundary (`J`, `J/input_tok` for
    prefill; `J`, `J/output_tok` for decode).
  - Pre-run thermal stabilization check and post-run thermal throttling detector
    (temperature ceiling, SM clock droop, hardware/software throttle flags).
  - Multi-objective Pareto frontier solver over
    `(joules_per_output_token, output_tok_per_s, task_success_rate)` with
    data-backed default policy recommendations.
"""
from __future__ import annotations
import shutil

import argparse
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Constants, Units, and Hardware Profiles
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

EXPLICIT_UNITS: Dict[str, str] = {
    "energy": "J",
    "energy_per_token": "J/tok",
    "power": "W",
    "temperature": "°C",
    "clock": "MHz",
    "throughput": "tok/s",
    "duration": "s",
    "interval": "ms",
    "task_success_rate": "ratio [0,1]",
}

VALID_MEASUREMENT_SCOPES = ("gpu_only", "gpu_plus_rapl", "whole_system", "unavailable")

THERMAL_THROTTLE_FLAGS = frozenset(
    {
        "sw_thermal_slowdown",
        "hw_thermal_slowdown",
        "hw_slowdown",
        "thermal",
    }
)


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    gpu_name: str
    tdp_w: float
    idle_gpu_w_nominal: float
    idle_host_w_nominal: float
    nominal_sm_clock_mhz: float
    nominal_mem_clock_mhz: float
    temp_throttle_threshold_c: float
    max_start_temp_c: float
    max_temp_drift_c: float
    clock_drop_pct_threshold: float
    unified_memory_soc: bool = False


PROFILES: Dict[str, HardwareProfile] = {
    "sm86": HardwareProfile(
        name="sm86",
        gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU (6GB)",
        tdp_w=60.0,
        idle_gpu_w_nominal=6.5,
        idle_host_w_nominal=9.0,
        nominal_sm_clock_mhz=1500.0,
        nominal_mem_clock_mhz=6001.0,
        temp_throttle_threshold_c=82.0,
        max_start_temp_c=60.0,
        max_temp_drift_c=2.0,
        clock_drop_pct_threshold=10.0,
    ),
    "sm120": HardwareProfile(
        name="sm120",
        gpu_name="NVIDIA GeForce RTX 5070 Ti (16GB)",
        tdp_w=300.0,
        idle_gpu_w_nominal=14.0,
        idle_host_w_nominal=28.0,
        nominal_sm_clock_mhz=2450.0,
        nominal_mem_clock_mhz=14001.0,
        temp_throttle_threshold_c=83.0,
        max_start_temp_c=55.0,
        max_temp_drift_c=2.0,
        clock_drop_pct_threshold=10.0,
    ),
    "sm121": HardwareProfile(
        name="sm121",
        gpu_name="NVIDIA GB10 Grace Blackwell Superchip (sm_121a)",
        tdp_w=140.0,
        idle_gpu_w_nominal=12.0,
        idle_host_w_nominal=18.0,
        nominal_sm_clock_mhz=2400.0,
        nominal_mem_clock_mhz=4266.0,
        temp_throttle_threshold_c=85.0,
        max_start_temp_c=58.0,
        max_temp_drift_c=2.0,
        clock_drop_pct_threshold=10.0,
        unified_memory_soc=True,
    ),
}

DEFAULT_WORKLOADS: Dict[str, Dict[str, Any]] = {
    "novel_code": {
        "prompt": (
            "Implement a lock-free single-producer single-consumer (SPSC) bounded ring buffer "
            "in Rust using std::sync::atomic, MaybeUninit<T>, try_push, try_pop, and a unit test."
        ),
        "approx_input_tokens": 128,
        "target_output_tokens": 192,
    },
    "code_edit": {
        "prompt": (
            "Refactor an async Python LRU cache to add an asyncio.Lock for concurrent eviction "
            "safety and return the evicted key from put()."
        ),
        "approx_input_tokens": 256,
        "target_output_tokens": 160,
    },
    "reasoning": {
        "prompt": (
            "Directed weighted graph: 0->1(4), 0->2(2), 1->3(5), 2->1(1), 2->3(8), 2->4(10), "
            "3->4(2), 3->5(6), 4->5(3). Compute shortest path from 0 to 5 and list the node sequence."
        ),
        "approx_input_tokens": 96,
        "target_output_tokens": 128,
    },
    "long_needle": {
        "prompt": (
            "Extract the exact SECURITY_AUDIT_CODE from a 2048-token log stream and verify its status."
        ),
        "approx_input_tokens": 2048,
        "target_output_tokens": 64,
    },
}


# ---------------------------------------------------------------------------
# Exceptions & Scope Guard
# ---------------------------------------------------------------------------


class ScopeViolationError(ValueError):
    """Raised when a report or caller claims whole-system energy without whole-system sensors."""


def _find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for cand in (
        "/usr/lib/wsl/lib/nvidia-smi",
        "/usr/bin/nvidia-smi",
        "/usr/local/nvidia/bin/nvidia-smi",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None

def classify_measurement_scope(
    has_gpu_power: bool,
    has_rapl_power: bool = False,
    has_whole_system_power: bool = False,
) -> str:
    """Classify the exact measurement scope from active sensor domains."""
    if has_whole_system_power:
        return "whole_system"
    if has_gpu_power and has_rapl_power:
        return "gpu_plus_rapl"
    if has_gpu_power:
        return "gpu_only"
    if has_rapl_power:
        return "gpu_plus_rapl"
    return "unavailable"


def build_scope_metadata(
    measurement_scope: str,
    interval_ms: float,
    gpu_backend: str = "none",
    rapl_domains: Optional[List[str]] = None,
    system_sensor: Optional[str] = None,
) -> Dict[str, Any]:
    """Return explicit scope metadata, uncertainty bounds, and measurement limits."""
    if measurement_scope not in VALID_MEASUREMENT_SCOPES:
        raise ValueError(f"Invalid measurement_scope: {measurement_scope!r}")

    if measurement_scope == "gpu_only":
        measured_rails = ["gpu_board_nvml_or_smi"]
        unmeasured_rails = [
            "cpu_package",
            "system_dram",
            "nvme_ssd",
            "motherboard_chipset",
            "cooling_fans",
            "psu_ac_dc_conversion_loss",
        ]
        caveat = (
            "GPU-only telemetry: represents GPU board power only and MUST NOT be "
            "interpreted as full-system wall energy."
        )
        estimated_sensor_uncertainty_pct = 5.0
    elif measurement_scope == "gpu_plus_rapl":
        measured_rails = ["gpu_board_nvml_or_smi"] + list(rapl_domains or ["cpu_rapl"])
        unmeasured_rails = [
            "nvme_ssd",
            "motherboard_chipset",
            "cooling_fans",
            "psu_ac_dc_conversion_loss",
        ]
        caveat = (
            "GPU + host RAPL telemetry: captures GPU and CPU/DRAM RAPL domains but "
            "excludes storage, platform peripherals, and PSU AC/DC losses."
        )
        estimated_sensor_uncertainty_pct = 6.0
    elif measurement_scope == "whole_system":
        measured_rails = [system_sensor or "acpi_battery_or_platform_meter"]
        if gpu_backend != "none":
            measured_rails.append("gpu_board_nvml_or_smi")
        unmeasured_rails = ["wall_ac_dc_adapter_loss_if_dc_battery_rail"]
        caveat = (
            "Whole-system DC/platform power telemetry active; verify AC wall-meter "
            "offset if PSU/adapter conversion efficiency is required."
        )
        estimated_sensor_uncertainty_pct = 4.0
    else:
        measured_rails = []
        unmeasured_rails = ["all_power_rails_unavailable"]
        caveat = (
            "No power sensors were readable on this host; energy figures are unavailable."
        )
        estimated_sensor_uncertainty_pct = None

    return {
        "measurement_scope": measurement_scope,
        "claims_whole_system_energy": measurement_scope == "whole_system",
        "gpu_telemetry_backend": gpu_backend,
        "rapl_domains": list(rapl_domains or []),
        "system_power_sensor": system_sensor,
        "measured_rails": measured_rails,
        "unmeasured_rails": unmeasured_rails,
        "polling_interval_ms": round(float(interval_ms), 2),
        "estimated_sensor_uncertainty_pct": estimated_sensor_uncertainty_pct,
        "measurement_limits": caveat,
    }


def validate_measurement_scope(report_or_scope: Any, claims_whole_system: Optional[bool] = None) -> None:
    """Fail-closed guard preventing gpu_only / partial measurements from claiming whole-system energy."""
    if isinstance(report_or_scope, dict):
        scope_meta = report_or_scope.get("scope_metadata", report_or_scope)
        scope = scope_meta.get("measurement_scope")
        claimed = scope_meta.get("claims_whole_system_energy", False)
        if claims_whole_system is not None:
            claimed = claims_whole_system
        # Also reject any top-level whole_system_energy_j field when scope != whole_system
        has_whole_system_field = (
            report_or_scope.get("whole_system_energy_j") is not None
            and scope != "whole_system"
        )
    else:
        scope = str(report_or_scope)
        claimed = bool(claims_whole_system)
        has_whole_system_field = False

    if scope not in VALID_MEASUREMENT_SCOPES:
        raise ScopeViolationError(f"Unrecognized measurement_scope: {scope!r}")

    if (claimed or has_whole_system_field) and scope != "whole_system":
        raise ScopeViolationError(
            f"Scope violation: cannot claim whole-system energy under measurement_scope={scope!r}."
        )


# ---------------------------------------------------------------------------
# Telemetry Data Structures & Sensor Backends
# ---------------------------------------------------------------------------


@dataclass
class TelemetrySample:
    timestamp_s: float
    gpu_power_w: Optional[float] = None
    gpu_temp_c: Optional[float] = None
    sm_clock_mhz: Optional[float] = None
    mem_clock_mhz: Optional[float] = None
    pstate: Optional[str] = None
    throttle_reasons: List[str] = field(default_factory=list)
    rapl_power_w: Optional[float] = None
    system_power_w: Optional[float] = None
    measurement_scope: str = "unavailable"

    @property
    def total_power_w(self) -> Optional[float]:
        """Return total power (W) consistent with measurement_scope (never double-counting)."""
        if self.measurement_scope == "whole_system" and self.system_power_w is not None:
            return self.system_power_w
        if self.measurement_scope == "gpu_plus_rapl":
            vals = [v for v in (self.gpu_power_w, self.rapl_power_w) if v is not None]
            return sum(vals) if vals else None
        if self.gpu_power_w is not None:
            return self.gpu_power_w
        if self.rapl_power_w is not None:
            return self.rapl_power_w
        if self.system_power_w is not None:
            return self.system_power_w
        return None


def _parse_optional_float(raw: str) -> Optional[float]:
    s = raw.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "NOT SUPPORTED", "NONE"):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


class _RaplReader:
    """Reads Intel/AMD RAPL energy counters from /sys/class/powercap/intel-rapl*."""

    def __init__(self, base_path: str = "/sys/class/powercap"):
        self.base_path = base_path
        self.domains: List[Tuple[str, Path, Optional[int]]] = []
        self._prev: Dict[str, Tuple[float, int]] = {}
        self.has_psys = False
        self._discover()

    def _discover(self) -> None:
        pattern = os.path.join(self.base_path, "intel-rapl:*")
        for d in sorted(glob.glob(pattern)):
            p = Path(d)
            # Only top-level domains (intel-rapl:0, intel-rapl:1, ...) to avoid double-counting subzones
            if p.name.count(":") != 1:
                continue
            energy_file = p / "energy_uj"
            name_file = p / "name"
            max_file = p / "max_energy_range_uj"
            if not energy_file.is_file():
                continue
            try:
                _ = int(energy_file.read_text(encoding="utf-8").strip())
                name = name_file.read_text(encoding="utf-8").strip() if name_file.is_file() else p.name
                max_uj = int(max_file.read_text(encoding="utf-8").strip()) if max_file.is_file() else None
                self.domains.append((name, energy_file, max_uj))
                if name.lower() == "psys":
                    self.has_psys = True
            except OSError:
                continue

    @property
    def domain_names(self) -> List[str]:
        return [name for name, _, _ in self.domains]

    def read_power_w(self, now_s: float) -> Tuple[Optional[float], Optional[float]]:
        """Return (rapl_cpu_dram_w, psys_whole_system_w)."""
        if not self.domains:
            return (None, None)
        rapl_sum = 0.0
        rapl_valid = False
        psys_w: Optional[float] = None

        for name, energy_file, max_uj in self.domains:
            try:
                cur_uj = int(energy_file.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            prev = self._prev.get(name)
            self._prev[name] = (now_s, cur_uj)
            if prev is None:
                continue
            prev_t, prev_uj = prev
            dt = now_s - prev_t
            if dt <= 1e-6:
                continue
            delta_uj = cur_uj - prev_uj
            if delta_uj < 0 and max_uj is not None and max_uj > 0:
                delta_uj += max_uj
            if delta_uj < 0:
                continue
            watts = (delta_uj * 1e-6) / dt
            if name.lower() == "psys":
                psys_w = watts
            else:
                rapl_sum += watts
                rapl_valid = True

        return (rapl_sum if rapl_valid else None, psys_w)


class _HostPowerSupplyReader:
    """Reads whole-system DC power from ACPI battery / power_supply or hwmon if exposed."""

    def __init__(self, power_supply_root: str = "/sys/class/power_supply"):
        self.power_supply_root = power_supply_root
        self.sensor_name: Optional[str] = None
        self._bat_dir: Optional[Path] = None
        self._discover()

    def _discover(self) -> None:
        root = Path(self.power_supply_root)
        if not root.is_dir():
            return
        try:
            for entry in sorted(root.iterdir()):
                if not entry.is_dir():
                    continue
                status_file = entry / "status"
                if not status_file.is_file():
                    continue
                try:
                    status = status_file.read_text(encoding="utf-8").strip().lower()
                except OSError:
                    continue
                # Battery power_now is only whole-system draw when discharging
                if status != "discharging":
                    continue
                if (entry / "power_now").is_file() or (
                    (entry / "voltage_now").is_file() and (entry / "current_now").is_file()
                ):
                    self._bat_dir = entry
                    self.sensor_name = f"acpi:{entry.name}"
                    return
        except OSError:
            return

    def read_power_w(self) -> Optional[float]:
        if self._bat_dir is None:
            return None
        try:
            status = (self._bat_dir / "status").read_text(encoding="utf-8").strip().lower()
            if status != "discharging":
                return None
            p_file = self._bat_dir / "power_now"
            if p_file.is_file():
                uw = float(p_file.read_text(encoding="utf-8").strip())
                return abs(uw) * 1e-6
            v_file = self._bat_dir / "voltage_now"
            c_file = self._bat_dir / "current_now"
            if v_file.is_file() and c_file.is_file():
                uv = float(v_file.read_text(encoding="utf-8").strip())
                ua = float(c_file.read_text(encoding="utf-8").strip())
                return abs(uv * ua) * 1e-12
        except (OSError, ValueError):
            return None
        return None


class _GpuSensorReader:
    """Reads GPU power, temperature, clocks, P-state, and throttle flags via NVML or nvidia-smi."""

    def __init__(self, gpu_index: int = 0):
        self.gpu_index = gpu_index
        self.backend = "none"
        self._nvml = None
        self._handle = None
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self._nvml = pynvml
            self.backend = "nvml"
            return
        except Exception:
            self._nvml = None
            self._handle = None

        # Check nvidia-smi availability
        env = os.environ.copy()
        env["PATH"] = "/usr/lib/wsl/lib:/usr/local/cuda/bin:" + env.get("PATH", "")
        try:
            out = subprocess.check_output(
                [(_find_nvidia_smi() or "nvidia-smi"), f"--id={self.gpu_index}", "--query-gpu=name", "--format=csv,noheader"],
                env=env,
                text=True,
                timeout=3.0,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                self.backend = "nvidia-smi"
        except Exception:
            self.backend = "none"

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._handle = None

    def read(self) -> Dict[str, Any]:
        if self.backend == "nvml" and self._nvml is not None and self._handle is not None:
            return self._read_nvml()
        if self.backend == "nvidia-smi":
            return self._read_smi()
        return {
            "gpu_power_w": None,
            "gpu_temp_c": None,
            "sm_clock_mhz": None,
            "mem_clock_mhz": None,
            "pstate": None,
            "throttle_reasons": [],
        }

    def _read_nvml(self) -> Dict[str, Any]:
        nvml = self._nvml
        h = self._handle
        power_w = temp_c = sm_mhz = mem_mhz = None
        pstate = None
        reasons: List[str] = []

        try:
            power_w = float(nvml.nvmlDeviceGetPowerUsage(h)) / 1000.0
        except Exception:
            pass
        try:
            temp_c = float(nvml.nvmlDeviceGetTemperature(h, nvml.NVML_TEMPERATURE_GPU))
        except Exception:
            pass
        try:
            sm_mhz = float(nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_SM))
        except Exception:
            pass
        try:
            mem_mhz = float(nvml.nvmlDeviceGetClockInfo(h, nvml.NVML_CLOCK_MEM))
        except Exception:
            pass
        try:
            pstate = f"P{int(nvml.nvmlDeviceGetPerformanceState(h))}"
        except Exception:
            pass
        try:
            mask = int(nvml.nvmlDeviceGetCurrentClocksThrottleReasons(h))
            flag_map = [
                ("NVML_CLOCKS_THROTTLE_REASON_SW_POWER_CAP", "sw_power_cap"),
                ("NVML_CLOCKS_THROTTLE_REASON_HW_SLOWDOWN", "hw_slowdown"),
                ("NVML_CLOCKS_THROTTLE_REASON_SW_THERMAL_SLOWDOWN", "sw_thermal_slowdown"),
                ("NVML_CLOCKS_THROTTLE_REASON_HW_THERMAL_SLOWDOWN", "hw_thermal_slowdown"),
                ("NVML_CLOCKS_THROTTLE_REASON_HW_POWER_BRAKE_SLOWDOWN", "hw_power_brake"),
            ]
            for attr, label in flag_map:
                bit = getattr(nvml, attr, 0)
                if bit and (mask & bit):
                    reasons.append(label)
        except Exception:
            pass

        return {
            "gpu_power_w": power_w,
            "gpu_temp_c": temp_c,
            "sm_clock_mhz": sm_mhz,
            "mem_clock_mhz": mem_mhz,
            "pstate": pstate,
            "throttle_reasons": reasons,
        }

    def _read_smi(self) -> Dict[str, Any]:
        env = os.environ.copy()
        env["PATH"] = "/usr/lib/wsl/lib:/usr/local/cuda/bin:" + env.get("PATH", "")
        query = (
            "power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory,"
            "pstate,clocks_event_reasons.sw_thermal_slowdown,"
            "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_power_cap"
        )
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    f"--query-gpu={query}",
                    "--format=csv,noheader,nounits",
                ],
                env=env,
                text=True,
                timeout=3.0,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            # Fallback to minimal query if clocks_event_reasons is unsupported on older drivers
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        f"--id={self.gpu_index}",
                        "--query-gpu=power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory,pstate",
                        "--format=csv,noheader,nounits",
                    ],
                    env=env,
                    text=True,
                    timeout=3.0,
                    stderr=subprocess.DEVNULL,
                ).strip()
            except Exception:
                return {
                    "gpu_power_w": None,
                    "gpu_temp_c": None,
                    "sm_clock_mhz": None,
                    "mem_clock_mhz": None,
                    "pstate": None,
                    "throttle_reasons": [],
                }

        if not out:
            return {
                "gpu_power_w": None,
                "gpu_temp_c": None,
                "sm_clock_mhz": None,
                "mem_clock_mhz": None,
                "pstate": None,
                "throttle_reasons": [],
            }

        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        reasons: List[str] = []
        if len(parts) >= 8:
            if parts[5].lower() == "active":
                reasons.append("sw_thermal_slowdown")
            if parts[6].lower() == "active":
                reasons.append("hw_thermal_slowdown")
            if parts[7].lower() == "active":
                reasons.append("sw_power_cap")

        pstate_raw = parts[4] if len(parts) > 4 else ""
        pstate = pstate_raw if pstate_raw and pstate_raw.upper() not in ("N/A", "[N/A]") else None

        return {
            "gpu_power_w": _parse_optional_float(parts[0]) if len(parts) > 0 else None,
            "gpu_temp_c": _parse_optional_float(parts[1]) if len(parts) > 1 else None,
            "sm_clock_mhz": _parse_optional_float(parts[2]) if len(parts) > 2 else None,
            "mem_clock_mhz": _parse_optional_float(parts[3]) if len(parts) > 3 else None,
            "pstate": pstate,
            "throttle_reasons": reasons,
        }


class TelemetrySampler:
    """High-frequency background thread telemetry sampler (default 50 ms)."""

    def __init__(
        self,
        interval_ms: float = 50.0,
        gpu_index: int = 0,
        reader_fn: Optional[Callable[[float], TelemetrySample]] = None,
        clock_fn: Callable[[], float] = time.perf_counter,
    ):
        if interval_ms <= 0:
            raise ValueError("interval_ms must be positive")
        self.interval_ms = float(interval_ms)
        self.interval_s = self.interval_ms / 1000.0
        self.clock_fn = clock_fn
        self._reader_fn = reader_fn
        self._gpu_reader: Optional[_GpuSensorReader] = None
        self._rapl_reader: Optional[_RaplReader] = None
        self._psu_reader: Optional[_HostPowerSupplyReader] = None
        if reader_fn is None:
            self._gpu_reader = _GpuSensorReader(gpu_index=gpu_index)
            self._rapl_reader = _RaplReader()
            self._psu_reader = _HostPowerSupplyReader()

        self._samples: List[TelemetrySample] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def gpu_backend(self) -> str:
        if self._reader_fn is not None:
            return "injected"
        return self._gpu_reader.backend if self._gpu_reader is not None else "none"

    @property
    def rapl_domains(self) -> List[str]:
        return self._rapl_reader.domain_names if self._rapl_reader is not None else []

    @property
    def system_power_sensor(self) -> Optional[str]:
        if self._rapl_reader is not None and self._rapl_reader.has_psys:
            return "rapl:psys"
        if self._psu_reader is not None:
            return self._psu_reader.sensor_name
        return None

    def sample_once(self) -> TelemetrySample:
        now_s = self.clock_fn()
        if self._reader_fn is not None:
            return self._reader_fn(now_s)

        gpu = self._gpu_reader.read() if self._gpu_reader is not None else {}
        rapl_w, psys_w = (
            self._rapl_reader.read_power_w(now_s) if self._rapl_reader is not None else (None, None)
        )
        bat_w = self._psu_reader.read_power_w() if self._psu_reader is not None else None
        sys_w = psys_w if psys_w is not None else bat_w

        scope = classify_measurement_scope(
            has_gpu_power=gpu.get("gpu_power_w") is not None,
            has_rapl_power=rapl_w is not None,
            has_whole_system_power=sys_w is not None,
        )
        return TelemetrySample(
            timestamp_s=now_s,
            gpu_power_w=gpu.get("gpu_power_w"),
            gpu_temp_c=gpu.get("gpu_temp_c"),
            sm_clock_mhz=gpu.get("sm_clock_mhz"),
            mem_clock_mhz=gpu.get("mem_clock_mhz"),
            pstate=gpu.get("pstate"),
            throttle_reasons=list(gpu.get("throttle_reasons") or []),
            rapl_power_w=rapl_w,
            system_power_w=sys_w,
            measurement_scope=scope,
        )

    def _run(self) -> None:
        # Warm RAPL delta counter on first read if present
        while not self._stop_event.is_set():
            t0 = self.clock_fn()
            sample = self.sample_once()
            with self._lock:
                self._samples.append(sample)
            elapsed = self.clock_fn() - t0
            sleep_s = max(0.0, self.interval_s - elapsed)
            if sleep_s > 0:
                self._stop_event.wait(sleep_s)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="zako-telemetry-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> List[TelemetrySample]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_s * 10.0))
            self._thread = None
        if self._gpu_reader is not None:
            self._gpu_reader.close()
        return self.snapshot()

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()

    def snapshot(self) -> List[TelemetrySample]:
        with self._lock:
            return list(self._samples)

    def inferred_scope(self, samples: Optional[Sequence[TelemetrySample]] = None) -> str:
        seq = samples if samples is not None else self.snapshot()
        scopes = {s.measurement_scope for s in seq if s.measurement_scope != "unavailable"}
        if "whole_system" in scopes:
            return "whole_system"
        if "gpu_plus_rapl" in scopes:
            return "gpu_plus_rapl"
        if "gpu_only" in scopes:
            return "gpu_only"
        return "unavailable"


# ---------------------------------------------------------------------------
# Energy Integration, Idle Baseline, & Prefill/Decode Split
# ---------------------------------------------------------------------------


def _extract_power_series(
    samples: Sequence[TelemetrySample],
    power_field: str = "total_power_w",
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for s in samples:
        val = getattr(s, power_field, None)
        if val is not None and math.isfinite(val):
            pts.append((float(s.timestamp_s), float(val)))
    pts.sort(key=lambda x: x[0])
    return pts


def _interp_power(pts: Sequence[Tuple[float, float]], target_t: float) -> float:
    """Linearly interpolate power at target_t (clamped at endpoints)."""
    if target_t <= pts[0][0]:
        return pts[0][1]
    if target_t >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        t0, p0 = pts[i]
        t1, p1 = pts[i + 1]
        if t0 <= target_t <= t1:
            if t1 <= t0:
                return p0
            alpha = (target_t - t0) / (t1 - t0)
            return p0 + alpha * (p1 - p0)
    return pts[-1][1]


def integrate_energy_j(
    samples: Sequence[TelemetrySample],
    t_start: Optional[float] = None,
    t_end: Optional[float] = None,
    power_field: str = "total_power_w",
) -> float:
    """Integrate power over time using the trapezoidal rule: J = ∫ P(t) dt.

    When `t_start` or `t_end` falls between sample timestamps, power is linearly
    interpolated at the exact boundary so sub-interval splits (such as prefill +
    decode at the TTFT boundary) conserve total energy exactly.
    """
    pts = _extract_power_series(samples, power_field=power_field)
    if len(pts) < 2:
        if len(pts) == 1 and t_start is not None and t_end is not None and t_end > t_start:
            return pts[0][1] * (t_end - t_start)
        return 0.0

    lo = pts[0][0] if t_start is None else float(t_start)
    hi = pts[-1][0] if t_end is None else float(t_end)
    if hi <= lo:
        return 0.0

    clipped: List[Tuple[float, float]] = [(lo, _interp_power(pts, lo))]
    for t, p in pts:
        if lo < t < hi:
            clipped.append((t, p))
    clipped.append((hi, _interp_power(pts, hi)))

    energy_j = 0.0
    for i in range(len(clipped) - 1):
        t0, p0 = clipped[i]
        t1, p1 = clipped[i + 1]
        dt = t1 - t0
        if dt > 0:
            energy_j += 0.5 * (p0 + p1) * dt
    return energy_j


@dataclass
class IdleBaseline:
    duration_s: float
    sample_count: int
    measurement_scope: str
    mean_power_w: float
    median_power_w: float
    std_power_w: float
    min_power_w: float
    max_power_w: float
    mean_gpu_power_w: Optional[float]
    mean_gpu_temp_c: Optional[float]
    mean_sm_clock_mhz: Optional[float]


def compute_idle_baseline(samples: Sequence[TelemetrySample]) -> IdleBaseline:
    """Summarize idle telemetry samples into a baseline power/thermal record."""
    if not samples:
        raise ValueError("Cannot compute idle baseline from empty samples")

    ordered = sorted(samples, key=lambda s: s.timestamp_s)
    duration_s = max(0.0, ordered[-1].timestamp_s - ordered[0].timestamp_s)

    powers = [s.total_power_w for s in ordered if s.total_power_w is not None]
    if not powers:
        raise ValueError("No valid power readings available for idle baseline")

    gpu_powers = [s.gpu_power_w for s in ordered if s.gpu_power_w is not None]
    temps = [s.gpu_temp_c for s in ordered if s.gpu_temp_c is not None]
    clocks = [s.sm_clock_mhz for s in ordered if s.sm_clock_mhz is not None]

    scopes = {s.measurement_scope for s in ordered if s.measurement_scope != "unavailable"}
    scope = (
        "whole_system"
        if "whole_system" in scopes
        else "gpu_plus_rapl"
        if "gpu_plus_rapl" in scopes
        else "gpu_only"
        if "gpu_only" in scopes
        else "unavailable"
    )

    return IdleBaseline(
        duration_s=round(duration_s, 4),
        sample_count=len(ordered),
        measurement_scope=scope,
        mean_power_w=round(statistics.mean(powers), 4),
        median_power_w=round(statistics.median(powers), 4),
        std_power_w=round(statistics.stdev(powers), 4) if len(powers) >= 2 else 0.0,
        min_power_w=round(min(powers), 4),
        max_power_w=round(max(powers), 4),
        mean_gpu_power_w=round(statistics.mean(gpu_powers), 4) if gpu_powers else None,
        mean_gpu_temp_c=round(statistics.mean(temps), 2) if temps else None,
        mean_sm_clock_mhz=round(statistics.mean(clocks), 1) if clocks else None,
    )


def subtract_idle_baseline(
    gross_energy_j: float,
    duration_s: float,
    idle_power_w: float,
) -> Tuple[float, float]:
    """Return (net_energy_j_clamped, net_energy_j_raw) above idle baseline."""
    if duration_s < 0:
        raise ValueError("duration_s must be non-negative")
    if idle_power_w < 0:
        raise ValueError("idle_power_w must be non-negative")
    baseline_j = idle_power_w * duration_s
    raw_net = gross_energy_j - baseline_j
    return (max(0.0, raw_net), raw_net)


@dataclass
class PhaseEnergyBreakdown:
    t_start_s: float
    t_first_token_s: float
    t_end_s: float
    input_tokens: int
    output_tokens: int
    idle_power_w: float
    prefill_duration_s: float
    prefill_gross_j: float
    prefill_net_j: float
    prefill_gross_j_per_input_tok: float
    prefill_net_j_per_input_tok: float
    prefill_mean_power_w: float
    prefill_tok_per_s: float
    decode_duration_s: float
    decode_gross_j: float
    decode_net_j: float
    decode_gross_j_per_output_tok: float
    decode_net_j_per_output_tok: float
    decode_mean_power_w: float
    decode_tok_per_s: float
    total_duration_s: float
    total_gross_j: float
    total_net_j: float
    e2e_gross_j_per_output_tok: float
    e2e_net_j_per_output_tok: float
    e2e_tok_per_s: float


def split_prefill_decode_energy(
    samples: Sequence[TelemetrySample],
    t_start_s: float,
    t_first_token_s: float,
    t_end_s: float,
    input_tokens: int,
    output_tokens: int,
    idle_power_w: float = 0.0,
    power_field: str = "total_power_w",
) -> PhaseEnergyBreakdown:
    """Split energy between prefill [t_start_s, t_first_token_s] and decode [t_first_token_s, t_end_s]."""
    if not (t_start_s <= t_first_token_s <= t_end_s):
        raise ValueError(
            f"Timestamps must satisfy t_start_s <= t_first_token_s <= t_end_s "
            f"(got {t_start_s}, {t_first_token_s}, {t_end_s})"
        )
    if input_tokens <= 0 or output_tokens <= 0:
        raise ValueError("input_tokens and output_tokens must be positive")

    prefill_dt = t_first_token_s - t_start_s
    decode_dt = t_end_s - t_first_token_s
    total_dt = t_end_s - t_start_s

    prefill_gross_j = integrate_energy_j(samples, t_start_s, t_first_token_s, power_field=power_field)
    decode_gross_j = integrate_energy_j(samples, t_first_token_s, t_end_s, power_field=power_field)
    total_gross_j = integrate_energy_j(samples, t_start_s, t_end_s, power_field=power_field)

    prefill_net_j, _ = subtract_idle_baseline(prefill_gross_j, prefill_dt, idle_power_w)
    decode_net_j, _ = subtract_idle_baseline(decode_gross_j, decode_dt, idle_power_w)
    total_net_j, _ = subtract_idle_baseline(total_gross_j, total_dt, idle_power_w)

    return PhaseEnergyBreakdown(
        t_start_s=t_start_s,
        t_first_token_s=t_first_token_s,
        t_end_s=t_end_s,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        idle_power_w=round(idle_power_w, 4),
        prefill_duration_s=round(prefill_dt, 6),
        prefill_gross_j=round(prefill_gross_j, 6),
        prefill_net_j=round(prefill_net_j, 6),
        prefill_gross_j_per_input_tok=round(prefill_gross_j / input_tokens, 6),
        prefill_net_j_per_input_tok=round(prefill_net_j / input_tokens, 6),
        prefill_mean_power_w=round(prefill_gross_j / prefill_dt, 4) if prefill_dt > 0 else 0.0,
        prefill_tok_per_s=round(input_tokens / prefill_dt, 3) if prefill_dt > 0 else 0.0,
        decode_duration_s=round(decode_dt, 6),
        decode_gross_j=round(decode_gross_j, 6),
        decode_net_j=round(decode_net_j, 6),
        decode_gross_j_per_output_tok=round(decode_gross_j / output_tokens, 6),
        decode_net_j_per_output_tok=round(decode_net_j / output_tokens, 6),
        decode_mean_power_w=round(decode_gross_j / decode_dt, 4) if decode_dt > 0 else 0.0,
        decode_tok_per_s=round(output_tokens / decode_dt, 3) if decode_dt > 0 else 0.0,
        total_duration_s=round(total_dt, 6),
        total_gross_j=round(total_gross_j, 6),
        total_net_j=round(total_net_j, 6),
        e2e_gross_j_per_output_tok=round(total_gross_j / output_tokens, 6),
        e2e_net_j_per_output_tok=round(total_net_j / output_tokens, 6),
        e2e_tok_per_s=round(output_tokens / total_dt, 3) if total_dt > 0 else 0.0,
    )


# ---------------------------------------------------------------------------
# Thermal Stabilization & Throttling Detection
# ---------------------------------------------------------------------------


@dataclass
class ThermalStabilizationResult:
    stabilized: bool
    start_temp_c: Optional[float]
    end_temp_c: Optional[float]
    temp_drift_c: Optional[float]
    max_start_temp_c: float
    max_temp_drift_c: float
    reason: str


def check_thermal_stabilization(
    samples: Sequence[TelemetrySample],
    max_start_temp_c: float,
    max_temp_drift_c: float = 2.0,
) -> ThermalStabilizationResult:
    """Verify GPU temperature is cool and thermally steady before starting a policy run."""
    temps = [s.gpu_temp_c for s in sorted(samples, key=lambda x: x.timestamp_s) if s.gpu_temp_c is not None]
    if not temps:
        return ThermalStabilizationResult(
            stabilized=True,
            start_temp_c=None,
            end_temp_c=None,
            temp_drift_c=None,
            max_start_temp_c=max_start_temp_c,
            max_temp_drift_c=max_temp_drift_c,
            reason="gpu_temp_unavailable_proceeding_with_warning",
        )
    start_t = temps[0]
    end_t = temps[-1]
    drift = abs(end_t - start_t)
    if end_t > max_start_temp_c:
        return ThermalStabilizationResult(
            stabilized=False,
            start_temp_c=round(start_t, 2),
            end_temp_c=round(end_t, 2),
            temp_drift_c=round(drift, 2),
            max_start_temp_c=max_start_temp_c,
            max_temp_drift_c=max_temp_drift_c,
            reason=f"gpu_temp_{end_t:.1f}C_exceeds_max_start_{max_start_temp_c:.1f}C",
        )
    if drift > max_temp_drift_c:
        return ThermalStabilizationResult(
            stabilized=False,
            start_temp_c=round(start_t, 2),
            end_temp_c=round(end_t, 2),
            temp_drift_c=round(drift, 2),
            max_start_temp_c=max_start_temp_c,
            max_temp_drift_c=max_temp_drift_c,
            reason=f"gpu_temp_drift_{drift:.1f}C_exceeds_{max_temp_drift_c:.1f}C",
        )
    return ThermalStabilizationResult(
        stabilized=True,
        start_temp_c=round(start_t, 2),
        end_temp_c=round(end_t, 2),
        temp_drift_c=round(drift, 2),
        max_start_temp_c=max_start_temp_c,
        max_temp_drift_c=max_temp_drift_c,
        reason="ok",
    )


@dataclass
class ThrottleReport:
    throttled: bool
    reasons: List[str]
    peak_temp_c: Optional[float]
    mean_temp_c: Optional[float]
    min_sm_clock_mhz: Optional[float]
    max_sm_clock_mhz: Optional[float]
    clock_drop_pct: Optional[float]
    throttle_flag_samples: int


def detect_thermal_throttling(
    samples: Sequence[TelemetrySample],
    temp_threshold_c: float = 82.0,
    clock_drop_pct_threshold: float = 10.0,
    min_active_clock_mhz: float = 500.0,
) -> ThrottleReport:
    """Detect thermal throttling via temperature ceiling, SM clock droop, or NVML flags."""
    ordered = sorted(samples, key=lambda s: s.timestamp_s)
    temps = [s.gpu_temp_c for s in ordered if s.gpu_temp_c is not None]
    active_clocks = [
        s.sm_clock_mhz
        for s in ordered
        if s.sm_clock_mhz is not None and s.sm_clock_mhz >= min_active_clock_mhz
    ]

    reasons: List[str] = []
    peak_temp = max(temps) if temps else None
    mean_temp = statistics.mean(temps) if temps else None
    if peak_temp is not None and peak_temp >= temp_threshold_c:
        reasons.append(f"temp_exceeded_threshold:{peak_temp:.1f}C>={temp_threshold_c:.1f}C")

    min_clk = min(active_clocks) if active_clocks else None
    max_clk = max(active_clocks) if active_clocks else None
    clock_drop_pct: Optional[float] = None
    if len(active_clocks) >= 2 and max_clk is not None and max_clk > 0:
        # Compare peak clock seen earlier in the run against minimum clock after peak
        peak_idx = active_clocks.index(max_clk)
        tail = active_clocks[peak_idx:]
        if len(tail) >= 2:
            tail_min = min(tail)
            clock_drop_pct = ((max_clk - tail_min) / max_clk) * 100.0
            if clock_drop_pct >= clock_drop_pct_threshold:
                reasons.append(
                    f"sm_clock_drop:{clock_drop_pct:.1f}%({max_clk:.0f}->{tail_min:.0f}MHz)"
                )
        else:
            clock_drop_pct = 0.0

    flag_samples = 0
    observed_flags: set[str] = set()
    for s in ordered:
        hit = [r for r in s.throttle_reasons if r.lower() in THERMAL_THROTTLE_FLAGS]
        if hit:
            flag_samples += 1
            observed_flags.update(hit)
    if flag_samples > 0:
        reasons.append(f"hardware_throttle_flags:{','.join(sorted(observed_flags))}({flag_samples}_samples)")

    return ThrottleReport(
        throttled=len(reasons) > 0,
        reasons=reasons,
        peak_temp_c=round(peak_temp, 2) if peak_temp is not None else None,
        mean_temp_c=round(mean_temp, 2) if mean_temp is not None else None,
        min_sm_clock_mhz=round(min_clk, 1) if min_clk is not None else None,
        max_sm_clock_mhz=round(max_clk, 1) if max_clk is not None else None,
        clock_drop_pct=round(clock_drop_pct, 2) if clock_drop_pct is not None else None,
        throttle_flag_samples=flag_samples,
    )


# ---------------------------------------------------------------------------
# Pareto Frontier Solver & Policy Recommendations
# ---------------------------------------------------------------------------


@dataclass
class PolicyPoint:
    policy: str
    joules_per_output_token: float  # minimize
    output_tok_per_s: float         # maximize
    task_success_rate: float        # maximize (0.0 .. 1.0)
    net_joules_per_output_token: Optional[float] = None
    throttled: bool = False


def _dominates(a: PolicyPoint, b: PolicyPoint, eps: float = 1e-9) -> bool:
    """Return True iff policy `a` Pareto-dominates `b`:
    - lower or equal joules_per_output_token
    - higher or equal output_tok_per_s
    - higher or equal task_success_rate
    and strictly better in at least one objective.
    """
    le_j = a.joules_per_output_token <= b.joules_per_output_token + eps
    ge_tps = a.output_tok_per_s >= b.output_tok_per_s - eps
    ge_acc = a.task_success_rate >= b.task_success_rate - eps
    if not (le_j and ge_tps and ge_acc):
        return False
    strict_j = a.joules_per_output_token < b.joules_per_output_token - eps
    strict_tps = a.output_tok_per_s > b.output_tok_per_s + eps
    strict_acc = a.task_success_rate > b.task_success_rate + eps
    return strict_j or strict_tps or strict_acc


def compute_pareto_frontier(points: Sequence[PolicyPoint]) -> List[Dict[str, Any]]:
    """Compute Pareto efficiency across (joules_per_output_token, output_tok_per_s, task_success_rate)."""
    results: List[Dict[str, Any]] = []
    for i, p in enumerate(points):
        dominators = [
            other.policy
            for j, other in enumerate(points)
            if i != j and _dominates(other, p)
        ]
        results.append(
            {
                "policy": p.policy,
                "joules_per_output_token": round(p.joules_per_output_token, 6),
                "net_joules_per_output_token": (
                    round(p.net_joules_per_output_token, 6)
                    if p.net_joules_per_output_token is not None
                    else None
                ),
                "output_tok_per_s": round(p.output_tok_per_s, 3),
                "task_success_rate": round(p.task_success_rate, 4),
                "throttled": p.throttled,
                "pareto_efficient": len(dominators) == 0,
                "dominated_by": dominators,
            }
        )
    # Sort frontier policies first, then by lowest J/tok
    results.sort(key=lambda r: (not r["pareto_efficient"], r["joules_per_output_token"]))
    return results


def recommend_default_policies(
    frontier_rows: Sequence[Dict[str, Any]],
    min_success_rate: float = 0.90,
) -> Dict[str, Any]:
    """Emit data-backed policy recommendations from Pareto frontier results."""
    if not frontier_rows:
        return {
            "recommended_default": None,
            "best_energy_efficiency": None,
            "best_throughput": None,
            "rationale": "No policy observations available.",
        }

    qualified = [r for r in frontier_rows if r["task_success_rate"] >= min_success_rate]
    pool = qualified if qualified else list(frontier_rows)
    efficient_pool = [r for r in pool if r["pareto_efficient"]] or pool

    best_energy = min(efficient_pool, key=lambda r: r["joules_per_output_token"])
    best_tps = max(efficient_pool, key=lambda r: r["output_tok_per_s"])

    # Prefer unthrottled Pareto-efficient policy maximizing throughput per joule (= tok/s / (J/tok))
    unthrottled = [r for r in efficient_pool if not r.get("throttled", False)]
    default_pool = unthrottled if unthrottled else efficient_pool
    recommended = max(
        default_pool,
        key=lambda r: (
            r["task_success_rate"],
            r["output_tok_per_s"] / max(1e-9, r["joules_per_output_token"]),
        ),
    )

    return {
        "recommended_default": recommended["policy"],
        "best_energy_efficiency": best_energy["policy"],
        "best_throughput": best_tps["policy"],
        "quality_gate_min_success_rate": min_success_rate,
        "rationale": (
            f"Selected {recommended['policy']} on the Pareto frontier "
            f"({recommended['joules_per_output_token']:.4f} J/tok, "
            f"{recommended['output_tok_per_s']:.2f} tok/s, "
            f"success={recommended['task_success_rate']:.2%}, "
            f"throttled={recommended['throttled']})."
        ),
    }


# ---------------------------------------------------------------------------
# Deterministic Dry-Run Simulator & Live Execution Harness
# ---------------------------------------------------------------------------


_DRY_RUN_POLICY_SPECS: Dict[str, Dict[str, float]] = {
    "NOSPEC": {
        "prefill_tps_scale": 1.00,
        "decode_tps_scale": 1.00,
        "prefill_power_frac": 0.84,
        "decode_power_frac": 0.72,
        "temp_rise_c": 14.0,
        "success_rate": 1.0,
    },
    "HYBRID": {
        "prefill_tps_scale": 0.99,
        "decode_tps_scale": 1.55,
        "prefill_power_frac": 0.85,
        "decode_power_frac": 0.80,
        "temp_rise_c": 16.0,
        "success_rate": 1.0,
    },
    "DFLASH2": {
        "prefill_tps_scale": 0.99,
        "decode_tps_scale": 1.42,
        "prefill_power_frac": 0.85,
        "decode_power_frac": 0.78,
        "temp_rise_c": 15.5,
        "success_rate": 1.0,
    },
    "LOOKUP": {
        "prefill_tps_scale": 1.00,
        "decode_tps_scale": 1.15,
        "prefill_power_frac": 0.84,
        "decode_power_frac": 0.74,
        "temp_rise_c": 14.5,
        "success_rate": 1.0,
    },
}

_DRY_RUN_BASE_SPEEDS: Dict[str, Tuple[float, float]] = {
    # (base_prefill_tps, base_decode_tps)
    "sm86": (420.0, 26.0),
    "sm120": (1850.0, 74.0),
    "sm121": (1100.0, 48.0),
}


def _generate_synthetic_samples(
    t_start: float,
    t_first_token: float,
    t_end: float,
    interval_s: float,
    profile: HardwareProfile,
    prefill_gpu_w: float,
    decode_gpu_w: float,
    host_rapl_w: Optional[float],
    start_temp_c: float,
    temp_rise_c: float,
    measurement_scope: str,
) -> List[TelemetrySample]:
    """Generate deterministic telemetry samples across [t_start, t_end] for --dry-run."""
    samples: List[TelemetrySample] = []
    t = t_start
    total_dt = max(1e-6, t_end - t_start)
    idx = 0
    while t <= t_end + 1e-9:
        frac = min(1.0, max(0.0, (t - t_start) / total_dt))
        in_prefill = t < t_first_token
        gpu_w = prefill_gpu_w if in_prefill else decode_gpu_w
        # Slight deterministic ripple for realistic trapezoidal integration
        ripple = 0.015 * gpu_w * math.sin(idx * 0.7)
        temp_c = start_temp_c + temp_rise_c * (1.0 - math.exp(-2.5 * frac))
        sm_clk = profile.nominal_sm_clock_mhz * (0.99 if in_prefill else 0.97)
        sys_w = (gpu_w + ripple + (host_rapl_w or 0.0) + 12.0) if measurement_scope == "whole_system" else None
        samples.append(
            TelemetrySample(
                timestamp_s=t,
                gpu_power_w=round(gpu_w + ripple, 4),
                gpu_temp_c=round(temp_c, 2),
                sm_clock_mhz=round(sm_clk, 1),
                mem_clock_mhz=profile.nominal_mem_clock_mhz,
                pstate="P0",
                throttle_reasons=[],
                rapl_power_w=round(host_rapl_w, 4) if host_rapl_w is not None else None,
                system_power_w=round(sys_w, 4) if sys_w is not None else None,
                measurement_scope=measurement_scope,
            )
        )
        t += interval_s
        idx += 1
    if samples[-1].timestamp_s < t_end:
        last = samples[-1]
        samples.append(
            TelemetrySample(
                timestamp_s=t_end,
                gpu_power_w=last.gpu_power_w,
                gpu_temp_c=last.gpu_temp_c,
                sm_clock_mhz=last.sm_clock_mhz,
                mem_clock_mhz=last.mem_clock_mhz,
                pstate=last.pstate,
                throttle_reasons=[],
                rapl_power_w=last.rapl_power_w,
                system_power_w=last.system_power_w,
                measurement_scope=measurement_scope,
            )
        )
    return samples


def run_dry_run_benchmark(
    profile_name: str,
    policies: Sequence[str],
    workloads: Sequence[str],
    interval_ms: float = 50.0,
    max_new: int = 128,
    measurement_scope: str = "gpu_plus_rapl",
) -> Dict[str, Any]:
    """Run full benchmark pipeline using deterministic synthetic waveforms (no GPU load)."""
    if profile_name not in PROFILES:
        raise ValueError(f"Unsupported profile: {profile_name!r} (valid: {sorted(PROFILES)})")
    profile = PROFILES[profile_name]
    interval_s = interval_ms / 1000.0
    base_prefill_tps, base_decode_tps = _DRY_RUN_BASE_SPEEDS[profile_name]

    # 1. Synthetic idle baseline
    idle_samples: List[TelemetrySample] = []
    idle_host_w = profile.idle_host_w_nominal if measurement_scope in ("gpu_plus_rapl", "whole_system") else None
    for i in range(21):
        t = i * interval_s
        sys_w = (
            profile.idle_gpu_w_nominal + profile.idle_host_w_nominal + 12.0
            if measurement_scope == "whole_system"
            else None
        )
        idle_samples.append(
            TelemetrySample(
                timestamp_s=t,
                gpu_power_w=profile.idle_gpu_w_nominal,
                gpu_temp_c=42.0 + 0.02 * i,
                sm_clock_mhz=300.0,
                mem_clock_mhz=405.0,
                pstate="P8",
                throttle_reasons=[],
                rapl_power_w=idle_host_w,
                system_power_w=sys_w,
                measurement_scope=measurement_scope,
            )
        )
    idle_baseline = compute_idle_baseline(idle_samples)

    # 2. Policy runs across matched workloads
    policy_runs: List[Dict[str, Any]] = []
    pareto_points: List[PolicyPoint] = []
    cursor_t = 10.0

    for raw_policy in policies:
        policy = raw_policy.strip().upper()
        spec = _DRY_RUN_POLICY_SPECS.get(policy, _DRY_RUN_POLICY_SPECS["NOSPEC"])

        stab = check_thermal_stabilization(
            idle_samples,
            max_start_temp_c=profile.max_start_temp_c,
            max_temp_drift_c=profile.max_temp_drift_c,
        )

        workload_rows: List[Dict[str, Any]] = []
        policy_samples: List[TelemetrySample] = []

        for wname in workloads:
            wcfg = DEFAULT_WORKLOADS.get(
                wname,
                {"approx_input_tokens": 128, "target_output_tokens": max_new},
            )
            in_toks = int(wcfg["approx_input_tokens"])
            out_toks = min(int(max_new), int(wcfg["target_output_tokens"]))
            prefill_tps = base_prefill_tps * spec["prefill_tps_scale"]
            decode_tps = base_decode_tps * spec["decode_tps_scale"]
            prefill_dt = in_toks / prefill_tps
            decode_dt = out_toks / decode_tps

            t0 = cursor_t
            t_ttft = t0 + prefill_dt
            t1 = t_ttft + decode_dt
            cursor_t = t1 + 1.0

            prefill_gpu_w = profile.tdp_w * spec["prefill_power_frac"]
            decode_gpu_w = profile.tdp_w * spec["decode_power_frac"]
            active_rapl_w = (
                profile.idle_host_w_nominal * (2.2 if policy == "HYBRID" else 1.8)
                if measurement_scope in ("gpu_plus_rapl", "whole_system")
                else None
            )

            samples = _generate_synthetic_samples(
                t_start=t0,
                t_first_token=t_ttft,
                t_end=t1,
                interval_s=interval_s,
                profile=profile,
                prefill_gpu_w=prefill_gpu_w,
                decode_gpu_w=decode_gpu_w,
                host_rapl_w=active_rapl_w,
                start_temp_c=42.5,
                temp_rise_c=spec["temp_rise_c"],
                measurement_scope=measurement_scope,
            )
            policy_samples.extend(samples)

            phase = split_prefill_decode_energy(
                samples=samples,
                t_start_s=t0,
                t_first_token_s=t_ttft,
                t_end_s=t1,
                input_tokens=in_toks,
                output_tokens=out_toks,
                idle_power_w=idle_baseline.mean_power_w,
            )
            throttle = detect_thermal_throttling(
                samples,
                temp_threshold_c=profile.temp_throttle_threshold_c,
                clock_drop_pct_threshold=profile.clock_drop_pct_threshold,
            )
            workload_rows.append(
                {
                    "workload": wname,
                    "task_ok": spec["success_rate"] >= 0.5,
                    "energy_phase_split": asdict(phase),
                    "thermal_throttle": asdict(throttle),
                    "sample_count": len(samples),
                }
            )

        agg_throttle = detect_thermal_throttling(
            policy_samples,
            temp_threshold_c=profile.temp_throttle_threshold_c,
            clock_drop_pct_threshold=profile.clock_drop_pct_threshold,
        )
        mean_gross_j_tok = statistics.mean(
            r["energy_phase_split"]["decode_gross_j_per_output_tok"] for r in workload_rows
        )
        mean_net_j_tok = statistics.mean(
            r["energy_phase_split"]["decode_net_j_per_output_tok"] for r in workload_rows
        )
        mean_prefill_gross_j_tok = statistics.mean(
            r["energy_phase_split"]["prefill_gross_j_per_input_tok"] for r in workload_rows
        )
        mean_prefill_net_j_tok = statistics.mean(
            r["energy_phase_split"]["prefill_net_j_per_input_tok"] for r in workload_rows
        )
        mean_decode_tps = statistics.mean(
            r["energy_phase_split"]["decode_tok_per_s"] for r in workload_rows
        )
        success_rate = statistics.mean(1.0 if r["task_ok"] else 0.0 for r in workload_rows)

        policy_runs.append(
            {
                "policy": policy,
                "thermal_stabilization": asdict(stab),
                "aggregate": {
                    "mean_prefill_gross_j_per_input_tok": round(mean_prefill_gross_j_tok, 6),
                    "mean_prefill_net_j_per_input_tok": round(mean_prefill_net_j_tok, 6),
                    "mean_decode_gross_j_per_output_tok": round(mean_gross_j_tok, 6),
                    "mean_decode_net_j_per_output_tok": round(mean_net_j_tok, 6),
                    "mean_decode_tok_per_s": round(mean_decode_tps, 3),
                    "task_success_rate": round(success_rate, 4),
                    "throttled": agg_throttle.throttled,
                },
                "thermal_throttle": asdict(agg_throttle),
                "workloads": workload_rows,
            }
        )
        pareto_points.append(
            PolicyPoint(
                policy=policy,
                joules_per_output_token=mean_gross_j_tok,
                net_joules_per_output_token=mean_net_j_tok,
                output_tok_per_s=mean_decode_tps,
                task_success_rate=success_rate,
                throttled=agg_throttle.throttled,
            )
        )

    frontier = compute_pareto_frontier(pareto_points)
    recommendations = recommend_default_policies(frontier)
    scope_meta = build_scope_metadata(
        measurement_scope=measurement_scope,
        interval_ms=interval_ms,
        gpu_backend="dry_run_synthetic",
        rapl_domains=["package-0"] if measurement_scope in ("gpu_plus_rapl", "whole_system") else [],
        system_sensor="dry_run_platform_meter" if measurement_scope == "whole_system" else None,
    )

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "dry_run",
        "profile": asdict(profile),
        "units": dict(EXPLICIT_UNITS),
        "scope_metadata": scope_meta,
        "idle_baseline": asdict(idle_baseline),
        "policy_comparisons": policy_runs,
        "pareto_frontier": frontier,
        "recommendations": recommendations,
    }
    validate_measurement_scope(report)
    return report


def run_live_benchmark(
    profile_name: str,
    policies: Sequence[str],
    workloads: Sequence[str],
    interval_ms: float = 50.0,
    idle_window_s: float = 3.0,
    max_new: int = 128,
    track: str = "core",
    max_seq: int = 16384,
) -> Dict[str, Any]:
    """Run live GPU energy & thermal benchmark against zako-core / zako-lamq14."""
    if profile_name not in PROFILES:
        raise ValueError(f"Unsupported profile: {profile_name!r} (valid: {sorted(PROFILES)})")
    profile = PROFILES[profile_name]

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "engines" / "zako" / "tools"))
    sys.path.insert(0, str(repo_root / "scripts"))
    import bench_p2_matrix as p2  # type: ignore
    from zako_serving import native as srv  # type: ignore

    tok_path = repo_root / "models" / "LookAtMyQuant-5.3-13.5GB" / "tokenizer.json"
    tok = p2.PureQwen4Tokenizer(tok_path)
    cmd = p2.build_bench_engine_cmd(track=track, max_seq=max_seq)

    sampler = TelemetrySampler(interval_ms=interval_ms)
    sampler.start()
    try:
        # 1. Measure idle baseline before launching engine workload
        time.sleep(max(0.5, idle_window_s))
        idle_samples = sampler.snapshot()
        idle_baseline = compute_idle_baseline(idle_samples)
        scope = sampler.inferred_scope(idle_samples)

        os.environ["ZAKO_PREFIX_CACHE"] = "0"
        worker = srv.EngineWorker(cmd, default_mode="hybrid", startup_timeout_s=180.0, request_timeout_s=300.0)
        stop_ids = [248046, 248044]
        policy_runs: List[Dict[str, Any]] = []
        pareto_points: List[PolicyPoint] = []

        try:
            for raw_policy in policies:
                policy = raw_policy.strip().upper()
                mode_arg = policy.lower()
                sampler.clear()
                time.sleep(min(2.0, max(0.5, idle_window_s * 0.5)))
                stab = check_thermal_stabilization(
                    sampler.snapshot(),
                    max_start_temp_c=profile.max_start_temp_c,
                    max_temp_drift_c=profile.max_temp_drift_c,
                )

                workload_rows: List[Dict[str, Any]] = []
                policy_samples: List[TelemetrySample] = []

                for wname in workloads:
                    prompt_text = p2.WORKLOADS.get(wname) or DEFAULT_WORKLOADS[wname]["prompt"]
                    pids = p2.format_prompt(tok, prompt_text)
                    sampler.clear()
                    t0 = time.perf_counter()
                    t_first: Optional[float] = None
                    gen_ids: List[int] = []
                    for ev, payload in worker.stream_tokens(
                        pids, max_new, stop_ids, mode=mode_arg, sampling={"temperature": 0.0}
                    ):
                        now = time.perf_counter()
                        if ev == "tokens":
                            if t_first is None:
                                t_first = now
                            gen_ids.extend(payload)
                    t1 = time.perf_counter()
                    if t_first is None:
                        t_first = t1

                    w_samples = sampler.snapshot()
                    policy_samples.extend(w_samples)
                    text = tok.decode(gen_ids, skip_special_tokens=True)
                    task_ok = len(gen_ids) > 0
                    if wname == "long_needle":
                        task_ok = "ZAKO-86-DELTA-4091" in text
                    elif wname == "tool_call":
                        task_ok = "get_weather" in text and "Tokyo" in text
                    elif wname == "reasoning":
                        task_ok = "13" in text

                    phase = split_prefill_decode_energy(
                        samples=w_samples,
                        t_start_s=t0,
                        t_first_token_s=t_first,
                        t_end_s=t1,
                        input_tokens=max(1, len(pids)),
                        output_tokens=max(1, len(gen_ids)),
                        idle_power_w=idle_baseline.mean_power_w,
                    )
                    throttle = detect_thermal_throttling(
                        w_samples,
                        temp_threshold_c=profile.temp_throttle_threshold_c,
                        clock_drop_pct_threshold=profile.clock_drop_pct_threshold,
                    )
                    workload_rows.append(
                        {
                            "workload": wname,
                            "task_ok": task_ok,
                            "energy_phase_split": asdict(phase),
                            "thermal_throttle": asdict(throttle),
                            "sample_count": len(w_samples),
                        }
                    )

                agg_throttle = detect_thermal_throttling(
                    policy_samples,
                    temp_threshold_c=profile.temp_throttle_threshold_c,
                    clock_drop_pct_threshold=profile.clock_drop_pct_threshold,
                )
                mean_gross_j_tok = statistics.mean(
                    r["energy_phase_split"]["decode_gross_j_per_output_tok"] for r in workload_rows
                )
                mean_net_j_tok = statistics.mean(
                    r["energy_phase_split"]["decode_net_j_per_output_tok"] for r in workload_rows
                )
                mean_prefill_gross_j_tok = statistics.mean(
                    r["energy_phase_split"]["prefill_gross_j_per_input_tok"] for r in workload_rows
                )
                mean_prefill_net_j_tok = statistics.mean(
                    r["energy_phase_split"]["prefill_net_j_per_input_tok"] for r in workload_rows
                )
                mean_decode_tps = statistics.mean(
                    r["energy_phase_split"]["decode_tok_per_s"] for r in workload_rows
                )
                success_rate = statistics.mean(1.0 if r["task_ok"] else 0.0 for r in workload_rows)

                policy_runs.append(
                    {
                        "policy": policy,
                        "thermal_stabilization": asdict(stab),
                        "aggregate": {
                            "mean_prefill_gross_j_per_input_tok": round(mean_prefill_gross_j_tok, 6),
                            "mean_prefill_net_j_per_input_tok": round(mean_prefill_net_j_tok, 6),
                            "mean_decode_gross_j_per_output_tok": round(mean_gross_j_tok, 6),
                            "mean_decode_net_j_per_output_tok": round(mean_net_j_tok, 6),
                            "mean_decode_tok_per_s": round(mean_decode_tps, 3),
                            "task_success_rate": round(success_rate, 4),
                            "throttled": agg_throttle.throttled,
                        },
                        "thermal_throttle": asdict(agg_throttle),
                        "workloads": workload_rows,
                    }
                )
                pareto_points.append(
                    PolicyPoint(
                        policy=policy,
                        joules_per_output_token=mean_gross_j_tok,
                        net_joules_per_output_token=mean_net_j_tok,
                        output_tok_per_s=mean_decode_tps,
                        task_success_rate=success_rate,
                        throttled=agg_throttle.throttled,
                    )
                )
        finally:
            worker.stop()
    finally:
        sampler.stop()

    frontier = compute_pareto_frontier(pareto_points)
    recommendations = recommend_default_policies(frontier)
    scope_meta = build_scope_metadata(
        measurement_scope=scope,
        interval_ms=interval_ms,
        gpu_backend=sampler.gpu_backend,
        rapl_domains=sampler.rapl_domains,
        system_sensor=sampler.system_power_sensor,
    )
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "live",
        "profile": asdict(profile),
        "units": dict(EXPLICIT_UNITS),
        "scope_metadata": scope_meta,
        "idle_baseline": asdict(idle_baseline),
        "policy_comparisons": policy_runs,
        "pareto_frontier": frontier,
        "recommendations": recommendations,
    }
    validate_measurement_scope(report)
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Measure energy and thermal efficiency per generated token (Issue #8)."
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic synthetic telemetry simulation without GPU inference.",
    )
    ap.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="sm86",
        help="Target hardware profile (default: sm86).",
    )
    ap.add_argument(
        "--policies",
        default="NOSPEC,HYBRID",
        help="Comma-separated decoding/residency policies to compare (default: NOSPEC,HYBRID).",
    )
    ap.add_argument(
        "--workloads",
        default=",".join(DEFAULT_WORKLOADS.keys()),
        help="Comma-separated matched workload names.",
    )
    ap.add_argument(
        "--interval-ms",
        type=float,
        default=50.0,
        help="Telemetry polling interval in milliseconds (default: 50.0).",
    )
    ap.add_argument(
        "--idle-window-s",
        type=float,
        default=3.0,
        help="Pre-run idle baseline window in seconds (default: 3.0).",
    )
    ap.add_argument(
        "--max-new",
        type=int,
        default=128,
        help="Maximum generated output tokens per workload (default: 128).",
    )
    ap.add_argument(
        "--dry-run-scope",
        choices=["gpu_only", "gpu_plus_rapl", "whole_system"],
        default="gpu_plus_rapl",
        help="Simulated measurement scope in --dry-run mode (default: gpu_plus_rapl).",
    )
    ap.add_argument(
        "--track",
        choices=["core", "lamq14"],
        default="core",
        help="Engine track for live mode (default: core).",
    )
    ap.add_argument(
        "--max-seq",
        type=int,
        default=16384,
        help="Context window length for live mode (default: 16384).",
    )
    ap.add_argument(
        "--output",
        "--out",
        dest="output",
        default=None,
        help="Optional path to write JSON report (prints to stdout if omitted).",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]

    if args.dry_run:
        report = run_dry_run_benchmark(
            profile_name=args.profile,
            policies=policies,
            workloads=workloads,
            interval_ms=args.interval_ms,
            max_new=args.max_new,
            measurement_scope=args.dry_run_scope,
        )
    else:
        report = run_live_benchmark(
            profile_name=args.profile,
            policies=policies,
            workloads=workloads,
            interval_ms=args.interval_ms,
            idle_window_s=args.idle_window_s,
            max_new=args.max_new,
            track=args.track,
            max_seq=args.max_seq,
        )

    serialized = json.dumps(report, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(serialized + "\n", encoding="utf-8")
    else:
        print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
