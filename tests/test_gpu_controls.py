#!/usr/bin/env python3
"""Unit tests for the GPU controls preflight harness."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import bench_gpu_controls as bgc  # noqa: E402
from bench_energy_thermal import TelemetrySample  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _provenance(**overrides):
    base = dict(
        requested_backend="cuda",
        actual_backend="cuda",
        gpu_name="NVIDIA RTX PRO 6000 Blackwell",
        gpu_uuid="GPU-12345678-1234-1234-1234-123456789abc",
        driver_version="590.48.01",
        gpu_revision="96.00.5E.00.01",
        sm_clock_mhz=1500.0,
        mem_clock_mhz=7000.0,
        temperature_c=45.0,
    )
    base.update(overrides)
    return bgc.GpuProvenance(**base)


def _samples(clocks=(1500.0, 1500.0, 1500.0), temps=(45.0, 45.0, 45.0), flags=()):
    return [
        TelemetrySample(
            timestamp_s=float(i),
            gpu_temp_c=temps[i],
            sm_clock_mhz=clocks[i],
            mem_clock_mhz=7000.0,
            pstate="P0",
            throttle_reasons=list(flags),
            measurement_scope="gpu_only",
        )
        for i in range(len(clocks))
    ]


class _FakeReader:
    def __init__(self, readings):
        self._readings = list(readings)
        self.closed = False

    def read(self):
        return self._readings.pop(0)

    def close(self):
        self.closed = True


def _reading(**overrides):
    base = {
        "gpu_power_w": 250.0,
        "gpu_temp_c": 45.0,
        "sm_clock_mhz": 1500.0,
        "mem_clock_mhz": 7000.0,
        "pstate": "P0",
        "throttle_reasons": [],
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Backend classification
# ---------------------------------------------------------------------------


def test_classify_backend_priority_and_none():
    assert bgc.classify_backend(nvidia_visible=True, amd_visible=True) == "cuda"
    assert bgc.classify_backend(nvidia_visible=False, amd_visible=True) == "rocm"
    assert bgc.classify_backend(nvidia_visible=False, amd_visible=False, apple_visible=True) == "metal"
    assert bgc.classify_backend(nvidia_visible=False, amd_visible=False) == "none"


# ---------------------------------------------------------------------------
# nvidia-smi provenance parsing
# ---------------------------------------------------------------------------

SMI_ROW = (
    "NVIDIA RTX PRO 6000 Blackwell, GPU-12345678-1234-1234-1234-123456789abc, "
    "590.48.01, 96.00.5E.00.01, 1500, 7000, 45\n"
)


def test_parse_smi_gpu_row_exact_fields():
    parsed = bgc.parse_smi_gpu_row(SMI_ROW)
    assert parsed == {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell",
        "gpu_uuid": "GPU-12345678-1234-1234-1234-123456789abc",
        "driver_version": "590.48.01",
        "gpu_revision": "96.00.5E.00.01",
        "sm_clock_mhz": 1500.0,
        "mem_clock_mhz": 7000.0,
        "temperature_c": 45.0,
    }


def test_parse_smi_gpu_row_rejects_short_row():
    with pytest.raises(ValueError):
        bgc.parse_smi_gpu_row("NVIDIA GPU, GPU-abc, 590.48.01")


def test_parse_smi_gpu_row_na_clocks_become_none():
    row = "NVIDIA GPU, GPU-abc, 590.48.01, 96.00.5E.00.01, N/A, [N/A], 45\n"
    parsed = bgc.parse_smi_gpu_row(row)
    assert parsed["sm_clock_mhz"] is None
    assert parsed["mem_clock_mhz"] is None
    assert parsed["temperature_c"] == 45.0


def test_collect_provenance_reuses_smi_and_reports_cuda():
    calls = []

    def runner(cmd):
        calls.append(list(cmd))
        return SMI_ROW

    prov = bgc.collect_gpu_provenance(runner=runner, amd_probe=lambda: True)
    assert prov.actual_backend == "cuda"
    assert prov.requested_backend == "cuda"
    assert prov.gpu_uuid == "GPU-12345678-1234-1234-1234-123456789abc"
    assert prov.driver_version == "590.48.01"
    assert prov.gpu_revision == "96.00.5E.00.01"
    assert prov.sm_clock_mhz == 1500.0
    assert prov.temperature_c == 45.0
    assert "--query-gpu=name,uuid,driver_version,vbios_version" in calls[0][2]


def test_collect_provenance_falls_back_to_rocm_then_none():
    def runner(cmd):
        raise OSError("nvidia-smi not found")

    rocm = bgc.collect_gpu_provenance(runner=runner, amd_probe=lambda: True)
    assert rocm.actual_backend == "rocm"
    assert rocm.gpu_uuid is None
    assert rocm.missing_fields() == ["gpu_name", "gpu_uuid", "driver_version", "gpu_revision"]

    none = bgc.collect_gpu_provenance(runner=runner, amd_probe=lambda: False)
    assert none.actual_backend == "none"


# ---------------------------------------------------------------------------
# Sampling reuses the existing GPU reader
# ---------------------------------------------------------------------------


def test_collect_samples_reads_existing_gpu_reader():
    reader = _FakeReader([_reading(), _reading(sm_clock_mhz=1490.0, gpu_temp_c=46.0)])
    sleeps = []
    ticks = iter([10.0, 10.05])
    samples = bgc.collect_samples(
        reader, count=2, interval_s=0.05, clock=lambda: next(ticks), sleep=sleeps.append
    )
    assert [s.timestamp_s for s in samples] == [10.0, 10.05]
    assert [s.sm_clock_mhz for s in samples] == [1500.0, 1490.0]
    assert [s.gpu_temp_c for s in samples] == [45.0, 46.0]
    assert samples[0].measurement_scope == "gpu_only"
    assert sleeps == [0.05]


def test_collect_samples_rejects_empty_request():
    with pytest.raises(ValueError):
        bgc.collect_samples(_FakeReader([]), count=0)


# ---------------------------------------------------------------------------
# Acceptance: stable matched run passes
# ---------------------------------------------------------------------------


def test_accept_stable_matched_run_with_full_provenance():
    result = bgc.evaluate_gpu_controls(_provenance(), _samples())
    assert result.accepted, result.reasons
    assert result.reasons == []
    assert result.sm_clock_spread_pct == 0.0
    assert result.temp_drift_c == 0.0
    assert result.throttle_reasons == []


def test_summary_logs_requested_actual_uuid_driver_revision_clocks_temp():
    summary = bgc.evaluate_gpu_controls(_provenance(), _samples()).summary()
    for token in (
        "requested=cuda",
        "actual=cuda",
        "uuid=GPU-12345678",
        "driver=590.48.01",
        "revision=96.00.5E.00.01",
        "sm_clock=1500.0MHz",
        "mem_clock=7000.0MHz",
        "temp=45.0C",
    ):
        assert token in summary


# ---------------------------------------------------------------------------
# Rejections
# ---------------------------------------------------------------------------


def test_reject_backend_mismatch():
    result = bgc.evaluate_gpu_controls(_provenance(actual_backend="rocm"), _samples())
    assert not result.accepted
    assert "backend_mismatch:requested=cuda,actual=rocm" in result.reasons


def test_reject_missing_sm_clocks():
    result = bgc.evaluate_gpu_controls(
        _provenance(sm_clock_mhz=None),
        _samples(clocks=(None, None, None)),
    )
    assert not result.accepted
    assert "missing_sm_clock" in result.reasons


def test_reject_partial_sm_clocks():
    result = bgc.evaluate_gpu_controls(
        _provenance(), _samples(clocks=(1500.0, None, 1500.0))
    )
    assert not result.accepted
    assert "missing_sm_clock_samples:1" in result.reasons


def test_reject_missing_temperature():
    result = bgc.evaluate_gpu_controls(
        _provenance(temperature_c=None), _samples(temps=(None, None, None))
    )
    assert not result.accepted
    assert "missing_temperature" in result.reasons


def test_reject_incomplete_provenance():
    result = bgc.evaluate_gpu_controls(
        _provenance(gpu_uuid=None, driver_version=None), _samples()
    )
    assert not result.accepted
    assert "missing_provenance:gpu_uuid,driver_version" in result.reasons


def test_reject_thermal_throttling_by_temperature():
    result = bgc.evaluate_gpu_controls(
        _provenance(temperature_c=90.0), _samples(temps=(90.0, 90.0, 90.0))
    )
    assert not result.accepted
    assert result.throttle_reasons
    assert any(r.startswith("throttled:temp_exceeded_threshold") for r in result.reasons)


def test_reject_hardware_throttle_flags():
    result = bgc.evaluate_gpu_controls(
        _provenance(), _samples(flags=("hw_thermal_slowdown",))
    )
    assert not result.accepted
    assert any("hw_thermal_slowdown" in r for r in result.reasons)


def test_reject_unstable_sm_clock():
    result = bgc.evaluate_gpu_controls(
        _provenance(), _samples(clocks=(1500.0, 1500.0, 1200.0))
    )
    assert not result.accepted
    assert result.sm_clock_spread_pct == pytest.approx(20.0)
    assert any(r.startswith("unstable_sm_clock:20.0%") for r in result.reasons)


def test_reject_temperature_drift():
    result = bgc.evaluate_gpu_controls(
        _provenance(), _samples(temps=(40.0, 45.0, 50.0))
    )
    assert not result.accepted
    assert any(r.startswith("unstable_temperature:") for r in result.reasons)


def test_reject_insufficient_samples():
    result = bgc.evaluate_gpu_controls(_provenance(), _samples(clocks=(1500.0,), temps=(45.0,)))
    assert not result.accepted
    assert "insufficient_samples:1<3" in result.reasons


def test_report_dict_round_trips_provenance():
    result = bgc.evaluate_gpu_controls(_provenance(), _samples())
    payload = result.to_dict()
    assert payload["accepted"] is True
    assert payload["provenance"]["gpu_uuid"].startswith("GPU-")


def test_cli_preflight_is_opt_in(capsys):
    assert bgc.main([]) == 0
    assert "disabled" in capsys.readouterr().err
