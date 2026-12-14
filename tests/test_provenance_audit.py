"""Tests for scripts/audit_provenance.py and generated provenance artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_provenance as ap  # noqa: E402


def _make_synthetic_repo(tmp_path: Path) -> tuple[Path, Path]:
    zako = tmp_path / "zako_repo"
    upstreams = tmp_path / "upstreams"
    (zako / "engines/zako/csrc/core").mkdir(parents=True)
    (zako / "engines/zako/tools").mkdir(parents=True)
    (zako / "scripts").mkdir(parents=True)
    (zako / "benchmarks").mkdir(parents=True)
    (zako / "models").mkdir(parents=True)
    (zako / "website/node_modules/pkg").mkdir(parents=True)
    (zako / ".venv/bin").mkdir(parents=True)
    (upstreams / "mock_up").mkdir(parents=True)

    # Excluded files that must be enumerated as excluded, never covered
    (zako / "models/weights.gguf").write_bytes(b"GGUF\x03\x00\x00\x00")
    (zako / "website/node_modules/pkg/index.js").write_text("export const x = 1;\n")
    (zako / "benchmarks/results.json").write_text('{"tok_s": 100}\n')
    (zako / "engines/zako/zako-core").write_bytes(b"\x7fELF")
    (zako / "scripts/audit_provenance.py").write_text("# self excluded\n")
    return zako, upstreams


def test_exact_token_match_detection(tmp_path: Path) -> None:
    zako, upstreams = _make_synthetic_repo(tmp_path)
    code = """
static inline void unpack_scales(int idx, const uint8_t* src, uint8_t& out_d, uint8_t& out_m) {
    if (idx < 4) {
        out_d = src[idx] & 63;
        out_m = src[idx + 4] & 63;
    } else {
        out_d = (src[idx + 4] & 0x0F) | ((src[idx - 4] >> 6) << 4);
        out_m = (src[idx + 4] >> 4) | ((src[idx] >> 6) << 4);
    }
}
"""
    (zako / "engines/zako/csrc/core/sample.hpp").write_text(code)
    (upstreams / "mock_up/upstream.hpp").write_text("// different comment\n" + code)

    report = ap.run_audit(
        repo_root=zako,
        upstreams_dir=upstreams,
        upstream_specs=[{"name": "mock_up", "repo": "org/mock_up", "license": "MIT", "url": "https://example.com"}],
        exact_k=12,
        min_exact_tokens=20,
    )
    assert report["summary"]["exact_matches"] >= 1
    m = report["matches"]["exact"][0]
    assert m["zako_file"] == "engines/zako/csrc/core/sample.hpp"
    assert m["upstream"] == "mock_up"
    assert m["upstream_file"] == "upstream.hpp"
    assert m["token_count"] >= 20


def test_normalized_identifier_match_detects_renamed_code(tmp_path: Path) -> None:
    zako, upstreams = _make_synthetic_repo(tmp_path)
    zako_code = """
def compute_weighted_score(alpha_vals, beta_vals, gamma_scale, delta_bias):
    total_acc = 0.0
    for idx_pos in range(len(alpha_vals)):
        cur_prod = alpha_vals[idx_pos] * beta_vals[idx_pos]
        if cur_prod > delta_bias:
            total_acc += cur_prod * gamma_scale - delta_bias
        else:
            total_acc += cur_prod * 0.5
    return total_acc / max(1, len(alpha_vals))
"""
    # Every variable and function name is renamed; exact match should be 0,
    # while normalized-identifier match MUST trigger!
    up_code = """
def evaluate_metric_fn(lhs_arr, rhs_arr, mul_factor, offset_val):
    running_sum = 0.0
    for step_i in range(len(lhs_arr)):
        pair_val = lhs_arr[step_i] * rhs_arr[step_i]
        if pair_val > offset_val:
            running_sum += pair_val * mul_factor - offset_val
        else:
            running_sum += pair_val * 0.5
    return running_sum / max(1, len(lhs_arr))
"""
    (zako / "engines/zako/tools/renamed.py").write_text(zako_code)
    (upstreams / "mock_up/original.py").write_text(up_code)

    report = ap.run_audit(
        repo_root=zako,
        upstreams_dir=upstreams,
        upstream_specs=[{"name": "mock_up", "repo": "org/mock_up", "license": "MIT", "url": "https://example.com"}],
        exact_k=16,
        min_exact_tokens=24,
        norm_k=16,
        min_norm_tokens=30,
        min_ast_nodes=20,
    )
    assert report["summary"]["exact_matches"] == 0
    assert report["summary"]["normalized_matches"] >= 1
    nm = report["matches"]["normalized_identifier"][0]
    assert nm["zako_file"] == "engines/zako/tools/renamed.py"
    assert nm["renamed_id_tokens"] > 0


def test_structural_ast_and_c_control_flow_matches(tmp_path: Path) -> None:
    zako, upstreams = _make_synthetic_repo(tmp_path)
    py_a = """
def py_algo_a(xs, limit):
    res = []
    acc = 0
    for item in xs:
        if item > limit:
            acc += item * 2
            res.append(acc - limit)
        elif item == 0:
            continue
        else:
            acc += item
            res.append(acc)
    return res, acc
"""
    py_b = """
def py_algo_b(values, threshold):
    out = []
    total = 0
    for elem in values:
        if elem > threshold:
            total += elem * 3
            out.append(total - threshold)
        elif elem == 1:
            continue
        else:
            total += elem
            out.append(total)
    return out, total
"""
    c_a = """
int c_kernel_a(const float* in_ptr, float* out_ptr, int count, float thresh) {
    int hits = 0;
    for (int i = 0; i < count; ++i) {
        float v = in_ptr[i];
        if (v > thresh) {
            out_ptr[i] = v * 2.0f + thresh;
            hits += 1;
        } else if (v < -thresh) {
            out_ptr[i] = -v;
        } else {
            out_ptr[i] = 0.0f;
        }
    }
    return hits;
}
"""
    c_b = """
int c_kernel_b(const float* src, float* dst, int n, float lim) {
    int matched = 0;
    for (int k = 0; k < n; ++k) {
        float x = src[k];
        if (x > lim) {
            dst[k] = x * 4.0f + lim;
            matched += 1;
        } else if (x < -lim) {
            dst[k] = -x;
        } else {
            dst[k] = 1.0f;
        }
    }
    return matched;
}
"""
    (zako / "scripts/algo_a.py").write_text(py_a)
    (upstreams / "mock_up/algo_b.py").write_text(py_b)
    (zako / "engines/zako/csrc/core/kern_a.cu").write_text(c_a)
    (upstreams / "mock_up/kern_b.cu").write_text(c_b)

    report = ap.run_audit(
        repo_root=zako,
        upstreams_dir=upstreams,
        upstream_specs=[{"name": "mock_up", "repo": "org/mock_up", "license": "MIT", "url": "https://example.com"}],
        min_ast_nodes=15,
        min_struct_jaccard=0.75,
    )
    struct = report["matches"]["structural"]
    types = {m["match_type"] for m in struct}
    assert "structural_ast" in types
    assert "structural_lexical_cf" in types


def test_exclusion_list_and_unavailable_upstream(tmp_path: Path) -> None:
    zako, upstreams = _make_synthetic_repo(tmp_path)
    (zako / "engines/zako/tools/real_tool.py").write_text("x = 1\n")

    report = ap.run_audit(
        repo_root=zako,
        upstreams_dir=upstreams,
        upstream_specs=[
            {"name": "missing_upstream", "repo": "org/missing", "license": "MIT", "url": "https://example.com/missing"},
        ],
    )
    covered_paths = {f["path"] for f in report["inventory"]["covered_files"]}
    excluded_paths = {e["path"] for e in report["inventory"]["excluded_entries"]}

    assert "engines/zako/tools/real_tool.py" in covered_paths
    assert "scripts/audit_provenance.py" not in covered_paths
    assert "scripts/audit_provenance.py" in excluded_paths
    assert "models/" in excluded_paths
    assert "website/" in excluded_paths
    assert ".venv/" in excluded_paths
    assert "benchmarks/results.json" in excluded_paths
    assert "engines/zako/zako-core" in excluded_paths

    assert report["upstreams"][0]["status"] == "unavailable"
    assert any(u["name"] == "missing_upstream" for u in report["unavailable_sources"])


def test_committed_audit_artifacts_and_schema() -> None:
    json_path = REPO_ROOT / "docs/provenance_audit.json"
    md_path = REPO_ROOT / "docs/provenance_audit.md"
    notices_path = REPO_ROOT / "THIRD_PARTY_NOTICES.md"

    assert json_path.is_file()
    assert md_path.is_file()
    assert notices_path.is_file()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    for key in (
        "schema_version",
        "generated_at_utc",
        "audited_repo",
        "methodology",
        "upstreams",
        "unavailable_sources",
        "inventory",
        "summary",
        "matches",
        "curated_substantive_findings",
    ):
        assert key in data, f"Missing top-level key: {key}"

    assert data["audited_repo"]["commit"] and len(data["audited_repo"]["commit"]) == 40
    assert "Clang" in data["methodology"]["parser_limitations"]
    assert "NEVER proves independent ancestry" in data["methodology"]["ancestry_caveat"]

    upstream_names = {u["name"] for u in data["upstreams"]}
    assert {"llama.cpp", "vllm", "tintero", "basalt", "strata", "ninfer"} <= upstream_names
    assert data["inventory"]["covered_file_count"] > 0
    assert data["inventory"]["excluded_count"] > 0

    md_text = md_path.read_text(encoding="utf-8")
    assert data["audited_repo"]["commit"] in md_text
    assert "NEVER proves independent ancestry" in md_text

    notices_text = notices_path.read_text(encoding="utf-8")
    assert "Copyright (c) 2023-2026 The ggml authors" in notices_text
    assert "engines/zako/csrc/core/ggml_iq_tables.cuh" in notices_text
    assert "engines/zako/csrc/core/ggml_iq_common.cuh" in notices_text
    assert "engines/zako/csrc/core/cpu_cold_moe.hpp" in notices_text
