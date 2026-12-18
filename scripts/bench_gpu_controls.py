#!/usr/bin/env python3
"""GPU controls preflight for benchmark runs.

Opt-in preflight that pins down *what* a benchmark ran on before trusting its
numbers. It records the requested and actually visible compute backend, GPU
UUID, driver, firmware revision, SM/memory clocks and temperature, then
rejects a run whose provenance is incomplete, whose backend does not match the
request, whose clocks are missing, or which is thermally throttling or
unstable.

Telemetry reuse: clocks/temperature/throttle flags come from the existing
``bench_energy_thermal`` GPU reader and thermal detectors, so this harness
does not grow a second NVML/nvidia-smi implementation.

Usage::

    python scripts/bench_gpu_controls.py --preflight
    python scripts/bench_gpu_controls.py --preflight --gpu-uuid GPU-... --json out.json
    python scripts/bench_gpu_controls.py --compare-json baseline.json candidate.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bench_energy_thermal import (  # noqa: E402
    TelemetrySample,
    _GpuSensorReader,
    _find_nvidia_smi,
    check_thermal_stabilization,
    detect_thermal_throttling,
)

KNOWN_BACKENDS = ("cuda", "rocm", "metal", "none")

SMI_QUERY_FIELDS = (
    "name",
    "uuid",
    "driver_version",
    "vbios_version",
    "clocks.current.sm",
    "clocks.current.memory",
    "temperature.gpu",
)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


@dataclass
class GpuProvenance:
    """Identity of the device a benchmark actually ran on."""

    requested_backend: str
    actual_backend: str
    gpu_name: Optional[str] = None
    gpu_uuid: Optional[str] = None
    driver_version: Optional[str] = None
    gpu_revision: Optional[str] = None
    sm_clock_mhz: Optional[float] = None
    mem_clock_mhz: Optional[float] = None
    temperature_c: Optional[float] = None
    pinned_uuid: Optional[str] = None

    def missing_fields(self) -> List[str]:
        required = {
            "gpu_name": self.gpu_name,
            "gpu_uuid": self.gpu_uuid,
            "driver_version": self.driver_version,
            "gpu_revision": self.gpu_revision,
        }
        return [name for name, value in required.items() if not value]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def classify_backend(nvidia_visible: bool, amd_visible: bool, apple_visible: bool = False) -> str:
    """Map visible devices to the compute backend they imply."""
    if nvidia_visible:
        return "cuda"
    if amd_visible:
        return "rocm"
    if apple_visible:
        return "metal"
    return "none"


_NA_TOKENS = frozenset({"", "N/A", "[N/A]", "[NOT SUPPORTED]", "NOT SUPPORTED", "NONE"})


def _parse_optional_str(raw: str) -> Optional[str]:
    s = raw.strip()
    return None if s.upper() in _NA_TOKENS else s


def _parse_optional_float(raw: str) -> Optional[float]:
    s = raw.strip()
    if s.upper() in _NA_TOKENS:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_smi_gpu_row(row: str) -> Dict[str, Any]:
    """Parse one ``nvidia-smi --format=csv,noheader,nounits`` row for SMI_QUERY_FIELDS."""
    lines = row.strip().splitlines()
    if not lines or not lines[0].strip():
        raise ValueError("empty nvidia-smi row")
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < len(SMI_QUERY_FIELDS):
        raise ValueError(f"nvidia-smi row has {len(parts)} fields, expected {len(SMI_QUERY_FIELDS)}")
    return {
        "gpu_name": _parse_optional_str(parts[0]),
        "gpu_uuid": _parse_optional_str(parts[1]),
        "driver_version": _parse_optional_str(parts[2]),
        "gpu_revision": _parse_optional_str(parts[3]),
        "sm_clock_mhz": _parse_optional_float(parts[4]),
        "mem_clock_mhz": _parse_optional_float(parts[5]),
        "temperature_c": _parse_optional_float(parts[6]),
    }


def _default_smi_runner(cmd: Sequence[str]) -> str:
    env = os.environ.copy()
    env["PATH"] = "/usr/lib/wsl/lib:/usr/local/cuda/bin:" + env.get("PATH", "")
    return subprocess.check_output(
        list(cmd), env=env, text=True, timeout=5.0, stderr=subprocess.DEVNULL
    )


def _amd_gpu_present() -> bool:
    root = "/sys/class/drm"
    try:
        for entry in os.listdir(root):
            vendor_path = os.path.join(root, entry, "device", "vendor")
            try:
                with open(vendor_path, encoding="ascii") as fh:
                    if fh.read().strip().lower() == "0x1002":
                        return True
            except OSError:
                continue
    except OSError:
        return False
    return False


def collect_gpu_provenance(
    gpu_index: int = 0,
    requested_backend: str = "cuda",
    runner: Optional[Callable[[Sequence[str]], str]] = None,
    amd_probe: Optional[Callable[[], bool]] = None,
    pinned_uuid: Optional[str] = None,
) -> GpuProvenance:
    """Read device identity; falls back to backend=none when no SMI answers.

    ``pinned_uuid`` targets the physical device by UUID instead of by index, so
    a paired run cannot silently move to a different GPU when enumeration
    order changes.
    """
    run = runner or _default_smi_runner
    smi = _find_nvidia_smi() or "nvidia-smi"
    query = ",".join(SMI_QUERY_FIELDS)
    target = pinned_uuid or str(gpu_index)
    nvidia_visible = False
    fields: Dict[str, Any] = {}
    try:
        out = run([smi, f"--id={target}", f"--query-gpu={query}", "--format=csv,noheader,nounits"])
        if out.strip():
            fields = parse_smi_gpu_row(out)
            nvidia_visible = True
    except (OSError, subprocess.SubprocessError, ValueError):
        fields = {}

    actual = classify_backend(
        nvidia_visible=nvidia_visible,
        amd_visible=bool((amd_probe or _amd_gpu_present)()) if not nvidia_visible else False,
    )
    return GpuProvenance(
        requested_backend=requested_backend,
        actual_backend=actual,
        gpu_name=fields.get("gpu_name"),
        gpu_uuid=fields.get("gpu_uuid"),
        driver_version=fields.get("driver_version"),
        gpu_revision=fields.get("gpu_revision"),
        sm_clock_mhz=fields.get("sm_clock_mhz"),
        mem_clock_mhz=fields.get("mem_clock_mhz"),
        temperature_c=fields.get("temperature_c"),
        pinned_uuid=pinned_uuid,
    )


class GpuIdentityError(RuntimeError):
    """The pinned GPU UUID does not map to exactly one visible device."""


def resolve_gpu_index(
    pinned_uuid: str,
    runner: Optional[Callable[[Sequence[str]], str]] = None,
) -> int:
    """Map a pinned GPU UUID to the physical index used by the telemetry reader.

    The index is validated against the UUID table in the same query, so a
    changed enumeration order cannot point clocks/throttle reads at a different
    device than the one whose identity was recorded.
    """
    run = runner or _default_smi_runner
    smi = _find_nvidia_smi() or "nvidia-smi"
    out = run([smi, "--query-gpu=index,uuid", "--format=csv,noheader,nounits"])
    matches: List[int] = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",", 1)]
        if len(parts) != 2:
            raise GpuIdentityError(f"malformed nvidia-smi index/uuid row: {line!r}")
        index_raw, uuid_raw = parts
        if uuid_raw != pinned_uuid:
            continue
        try:
            matches.append(int(index_raw))
        except ValueError as exc:
            raise GpuIdentityError(
                f"malformed GPU index {index_raw!r} for {pinned_uuid}"
            ) from exc
    if not matches:
        raise GpuIdentityError(f"pinned GPU UUID {pinned_uuid} is not visible")
    if len(matches) > 1:
        raise GpuIdentityError(
            f"pinned GPU UUID {pinned_uuid} maps to multiple indices {matches}"
        )
    return matches[0]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def collect_samples(
    reader: Any,
    count: int = 5,
    interval_s: float = 0.05,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> List[TelemetrySample]:
    """Sample an existing GPU reader (anything exposing ``read() -> dict``)."""
    if count <= 0:
        raise ValueError("count must be positive")
    samples: List[TelemetrySample] = []
    for i in range(count):
        if i:
            sleep(interval_s)
        reading = reader.read()
        samples.append(
            TelemetrySample(
                timestamp_s=clock(),
                gpu_temp_c=reading.get("gpu_temp_c"),
                sm_clock_mhz=reading.get("sm_clock_mhz"),
                mem_clock_mhz=reading.get("mem_clock_mhz"),
                pstate=reading.get("pstate"),
                throttle_reasons=list(reading.get("throttle_reasons") or []),
                measurement_scope="gpu_only",
            )
        )
    return samples


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass
class GpuControlPreflight:
    accepted: bool
    reasons: List[str]
    provenance: GpuProvenance
    throttle_reasons: List[str] = field(default_factory=list)
    sm_clock_spread_pct: Optional[float] = None
    temp_drift_c: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["provenance"] = self.provenance.to_dict()
        return out

    def summary(self) -> str:
        p = self.provenance
        pin = f" pinned={p.pinned_uuid}" if p.pinned_uuid else ""
        return (
            f"backend requested={p.requested_backend} actual={p.actual_backend} "
            f"gpu={p.gpu_name} uuid={p.gpu_uuid}{pin} driver={p.driver_version} "
            f"revision={p.gpu_revision} sm_clock={p.sm_clock_mhz}MHz "
            f"mem_clock={p.mem_clock_mhz}MHz temp={p.temperature_c}C "
            f"accepted={self.accepted}"
        )


def evaluate_gpu_controls(
    provenance: GpuProvenance,
    samples: Sequence[TelemetrySample],
    max_start_temp_c: float = 82.0,
    max_temp_drift_c: float = 2.0,
    max_clock_spread_pct: float = 5.0,
    min_samples: int = 3,
) -> GpuControlPreflight:
    """Fail closed unless the run is matched, fully attributed, clocked and stable."""
    reasons: List[str] = []

    if provenance.requested_backend != provenance.actual_backend:
        reasons.append(
            f"backend_mismatch:requested={provenance.requested_backend},actual={provenance.actual_backend}"
        )
    missing = provenance.missing_fields()
    if missing:
        reasons.append("missing_provenance:" + ",".join(missing))
    if (
        provenance.pinned_uuid
        and provenance.gpu_uuid
        and provenance.pinned_uuid != provenance.gpu_uuid
    ):
        reasons.append(
            f"uuid_mismatch:pinned={provenance.pinned_uuid},actual={provenance.gpu_uuid}"
        )

    if len(samples) < min_samples:
        reasons.append(f"insufficient_samples:{len(samples)}<{min_samples}")

    temps = [s.gpu_temp_c for s in samples if s.gpu_temp_c is not None]
    clocks = [s.sm_clock_mhz for s in samples if s.sm_clock_mhz is not None]
    if not temps:
        reasons.append("missing_temperature")
    if not clocks:
        reasons.append("missing_sm_clock")
    elif len(clocks) != len(samples):
        reasons.append(f"missing_sm_clock_samples:{len(samples) - len(clocks)}")

    clock_spread_pct: Optional[float] = None
    if clocks:
        lo, hi = min(clocks), max(clocks)
        if hi > 0:
            clock_spread_pct = round(((hi - lo) / hi) * 100.0, 2)
            if clock_spread_pct > max_clock_spread_pct:
                reasons.append(
                    f"unstable_sm_clock:{clock_spread_pct:.1f}%>{max_clock_spread_pct:.1f}%"
                    f"({lo:.0f}->{hi:.0f}MHz)"
                )

    temp_drift: Optional[float] = None
    if temps:
        thermal = check_thermal_stabilization(samples, max_start_temp_c, max_temp_drift_c)
        if thermal.temp_drift_c is not None:
            temp_drift = thermal.temp_drift_c
        if not thermal.stabilized:
            reasons.append(f"unstable_temperature:{thermal.reason}")

    throttle = detect_thermal_throttling(samples, temp_threshold_c=max_start_temp_c)
    if throttle.throttled:
        reasons.extend(f"throttled:{r}" for r in throttle.reasons)

    return GpuControlPreflight(
        accepted=not reasons,
        reasons=reasons,
        provenance=provenance,
        throttle_reasons=list(throttle.reasons),
        sm_clock_spread_pct=clock_spread_pct,
        temp_drift_c=temp_drift,
    )


# ---------------------------------------------------------------------------
# Paired runs
# ---------------------------------------------------------------------------


@dataclass
class GpuPairReport:
    """Whether two preflights describe the same device under the same conditions."""

    accepted: bool
    reasons: List[str]
    baseline_uuid: Optional[str]
    candidate_uuid: Optional[str]
    sm_clock_delta_pct: Optional[float] = None
    mem_clock_delta_pct: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"paired gpu baseline={self.baseline_uuid} candidate={self.candidate_uuid} "
            f"sm_clock_delta={self.sm_clock_delta_pct}% "
            f"mem_clock_delta={self.mem_clock_delta_pct}% accepted={self.accepted}"
        )


def _clock_delta_pct(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    hi = max(abs(a), abs(b))
    if hi <= 0:
        return 0.0
    return round(abs(a - b) / hi * 100.0, 2)


def compare_paired_runs(
    baseline: GpuControlPreflight,
    candidate: GpuControlPreflight,
    max_clock_delta_pct: float = 5.0,
) -> GpuPairReport:
    """Reject a baseline/candidate pair that ran on a different device or condition.

    Per-run rejections (throttling, missing telemetry, backend mismatch) are
    propagated rather than re-detected here. Identity and clock comparisons run
    only on fields both runs reported, avoiding duplicate reasons.
    """
    reasons: List[str] = []
    if not baseline.accepted:
        reasons.append("baseline_rejected:" + ";".join(baseline.reasons))
    if not candidate.accepted:
        reasons.append("candidate_rejected:" + ";".join(candidate.reasons))

    b, c = baseline.provenance, candidate.provenance
    for label, bv, cv in (
        ("uuid", b.gpu_uuid, c.gpu_uuid),
        ("driver", b.driver_version, c.driver_version),
        ("backend", b.actual_backend, c.actual_backend),
    ):
        if bv is None or cv is None:
            if baseline.accepted and candidate.accepted:
                reasons.append(f"missing_pair_{label}")
        elif bv != cv:
            reasons.append(f"{label}_mismatch:baseline={bv},candidate={cv}")

    sm_delta = _clock_delta_pct(b.sm_clock_mhz, c.sm_clock_mhz)
    mem_delta = _clock_delta_pct(b.mem_clock_mhz, c.mem_clock_mhz)
    for label, delta in (("sm", sm_delta), ("mem", mem_delta)):
        if delta is None:
            if baseline.accepted and candidate.accepted:
                reasons.append(f"missing_pair_{label}_clock")
        elif delta > max_clock_delta_pct:
            reasons.append(f"{label}_clock_delta:{delta}%>{max_clock_delta_pct}%")

    return GpuPairReport(
        accepted=not reasons,
        reasons=reasons,
        baseline_uuid=b.gpu_uuid,
        candidate_uuid=c.gpu_uuid,
        sm_clock_delta_pct=sm_delta,
        mem_clock_delta_pct=mem_delta,
    )


def load_preflight_report(path: str) -> GpuControlPreflight:
    """Load a preflight JSON report written by ``--json``."""
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return GpuControlPreflight(
        accepted=bool(payload["accepted"]),
        reasons=list(payload.get("reasons") or []),
        provenance=GpuProvenance(**payload["provenance"]),
        throttle_reasons=list(payload.get("throttle_reasons") or []),
        sm_clock_spread_pct=payload.get("sm_clock_spread_pct"),
        temp_drift_c=payload.get("temp_drift_c"),
    )


def run_preflight(
    gpu_index: int = 0,
    requested_backend: str = "cuda",
    samples: int = 5,
    interval_s: float = 0.05,
    reader: Any = None,
    provenance: Optional[GpuProvenance] = None,
    pinned_uuid: Optional[str] = None,
    runner: Optional[Callable[[Sequence[str]], str]] = None,
    **eval_kwargs: Any,
) -> GpuControlPreflight:
    """Collect live provenance/telemetry and evaluate it."""
    prov = provenance or collect_gpu_provenance(
        gpu_index=gpu_index,
        requested_backend=requested_backend,
        pinned_uuid=pinned_uuid,
        runner=runner,
    )
    sensor = reader
    if sensor is None:
        telemetry_index = gpu_index
        pin = pinned_uuid or prov.pinned_uuid
        if pin:
            try:
                telemetry_index = resolve_gpu_index(pin, runner=runner)
            except (GpuIdentityError, OSError, subprocess.SubprocessError, ValueError) as exc:
                return GpuControlPreflight(
                    accepted=False,
                    reasons=[f"pinned_uuid_unresolved:{pin}:{exc}"],
                    provenance=prov,
                )
        sensor = _GpuSensorReader(gpu_index=telemetry_index)
        try:
            observed = collect_samples(sensor, count=samples, interval_s=interval_s)
        finally:
            sensor.close()
    else:
        observed = collect_samples(sensor, count=samples, interval_s=interval_s)
    return evaluate_gpu_controls(prov, observed, **eval_kwargs)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Opt-in GPU controls preflight (backend/identity/clocks/thermal)."
    )
    ap.add_argument("--preflight", action="store_true", help="run the preflight (opt-in)")
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--gpu-uuid", default=None, help="pin the physical GPU UUID for enumeration")
    ap.add_argument("--requested-backend", default="cuda", choices=list(KNOWN_BACKENDS))
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--interval-ms", type=float, default=50.0)
    ap.add_argument("--max-start-temp-c", type=float, default=82.0)
    ap.add_argument("--max-temp-drift-c", type=float, default=2.0)
    ap.add_argument("--max-clock-spread-pct", type=float, default=5.0)
    ap.add_argument("--max-clock-delta-pct", type=float, default=5.0)
    ap.add_argument(
        "--compare-json",
        nargs=2,
        metavar=("BASELINE", "CANDIDATE"),
        default=None,
        help="compare two saved preflight reports for a paired run",
    )
    ap.add_argument("--json", dest="json_path", default=None, help="write the report JSON here")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.compare_json:
        baseline = load_preflight_report(args.compare_json[0])
        candidate = load_preflight_report(args.compare_json[1])
        pair = compare_paired_runs(
            baseline, candidate, max_clock_delta_pct=args.max_clock_delta_pct
        )
        print(pair.summary())
        for reason in pair.reasons:
            print(f"  reject: {reason}", file=sys.stderr)
        serialized = json.dumps(pair.to_dict(), indent=2)
        if args.json_path:
            with open(args.json_path, "w", encoding="utf-8") as fh:
                fh.write(serialized + "\n")
        else:
            print(serialized)
        return 0 if pair.accepted else 1

    if not args.preflight:
        print("gpu controls preflight disabled (pass --preflight to run)", file=sys.stderr)
        return 0

    result = run_preflight(
        gpu_index=args.gpu_index,
        requested_backend=args.requested_backend,
        samples=args.samples,
        interval_s=args.interval_ms / 1000.0,
        pinned_uuid=args.gpu_uuid,
        max_start_temp_c=args.max_start_temp_c,
        max_temp_drift_c=args.max_temp_drift_c,
        max_clock_spread_pct=args.max_clock_spread_pct,
    )
    print(result.summary())
    for reason in result.reasons:
        print(f"  reject: {reason}", file=sys.stderr)
    serialized = json.dumps(result.to_dict(), indent=2)
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as fh:
            fh.write(serialized + "\n")
    else:
        print(serialized)
    return 0 if result.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
