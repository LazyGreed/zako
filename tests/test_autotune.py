import dataclasses
import json
import os
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import autotune_zako as at  # noqa: E402


def _make_identity(**overrides) -> at.AutotuneIdentity:
    base = dict(
        gpu_name="NVIDIA GeForce RTX 3050 Laptop GPU",
        sm_arch="sm_86",
        vram_or_unified_mib=6144,
        unified_memory=False,
        model_name="Qwen4-35B-A3B",
        weights_hash="abc123weights",
        git_sha="4a75089",
        toolchain_version="nvcc-12.8; g++-13.3",
        schema_version=at.SCHEMA_VERSION,
    )
    base.update(overrides)
    return at.AutotuneIdentity(**base)


class TestAutotuneZako(unittest.TestCase):
    def test_cache_key_invalidation_on_hw_model_build_schema(self):
        id_base = _make_identity()
        k_base = id_base.compute_cache_key()
        self.assertEqual(len(k_base), 64)
        self.assertEqual(k_base, id_base.compute_cache_key())

        with tempfile.TemporaryDirectory() as td:
            cache_path = pathlib.Path(td) / "cache.json"
            cand = at.default_candidate_for_profile("sm_86")
            m = at.EvalMetrics(45.0, 22.0, True, 4800, 7000, 8)
            at.save_cache(cache_path, id_base, cand, m, m, True, 1.25)

            loaded, status = at.load_cache(cache_path, id_base)
            self.assertIsNotNone(loaded)
            self.assertEqual(status, "hit")

            # Hardware change -> invalidated_hardware
            _, st_hw = at.load_cache(cache_path, _make_identity(sm_arch="sm_120a"))
            self.assertEqual(st_hw, "invalidated_hardware")

            # Model / weights change -> invalidated_model
            _, st_model = at.load_cache(cache_path, _make_identity(weights_hash="otherhash"))
            self.assertEqual(st_model, "invalidated_model")

            # Build SHA / toolchain change -> invalidated_build
            _, st_build = at.load_cache(cache_path, _make_identity(git_sha="9999999"))
            self.assertEqual(st_build, "invalidated_build")

            # Schema version change -> invalidated_schema
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            raw["schema_version"] = "0.9"
            cache_path.write_text(json.dumps(raw), encoding="utf-8")
            _, st_schema = at.load_cache(cache_path, id_base)
            self.assertEqual(st_schema, "invalidated_schema")

    def test_bounded_candidate_grid_and_memory_cap_filtering(self):
        for profile, expected_max_vram, expected_max_threads in [
            ("sm_86", 5050, 8),
            ("sm_120a", 11412, 12),
            ("sm_121a", 30720, 8),
            ("generic", 5050, 8),
        ]:
            grid = at.generate_bounded_search_space(profile, max_candidates=10)
            self.assertGreater(len(grid), 0)
            self.assertLessEqual(len(grid), 10)
            self.assertEqual(grid[0], at.default_candidate_for_profile(profile))
            for cand in grid:
                ok, reason = at.validate_candidate_against_contract(cand, profile)
                self.assertTrue(ok, f"{profile} candidate invalid: {reason}")
                self.assertLessEqual(cand.vram_budget_mb, expected_max_vram)
                self.assertLessEqual(cand.cpu_threads, expected_max_threads)
                if profile == "sm_86":
                    self.assertNotEqual(cand.tile_shape, "64x128")

        # Explicitly invalid candidate rejected by memory cap filter
        bad = dataclasses.replace(
            at.default_candidate_for_profile("sm_86"),
            tile_shape="64x128",
            vram_budget_mb=9000,
            cpu_threads=16,
        )
        ok, _ = at.validate_candidate_against_contract(bad, "sm_86")
        self.assertFalse(ok)

    def test_strict_train_vs_heldout_split(self):
        at.assert_disjoint_prompt_split(at.TRAIN_PROMPTS, at.HELDOUT_PROMPTS)
        train_ids = {p["id"] for p in at.TRAIN_PROMPTS}
        heldout_ids = {p["id"] for p in at.HELDOUT_PROMPTS}
        self.assertEqual(len(train_ids & heldout_ids), 0)

        # Duplicate prompt ID across train & held-out must raise
        with self.assertRaises(ValueError):
            at.assert_disjoint_prompt_split(at.TRAIN_PROMPTS, [at.TRAIN_PROMPTS[0]])

    def test_regression_rejection_reverts_to_defaults(self):
        id_base = _make_identity()

        def regressing_evaluator(cand, prompts, split_name, profile):
            # On training split, make non-default candidate look much faster
            is_default = cand == at.default_candidate_for_profile(profile)
            if split_name in ("train", "warmup"):
                return at.EvalMetrics(
                    throughput_tps=40.0 if is_default else 60.0,
                    p95_latency_ms=25.0 if is_default else 17.0,
                    correctness_ok=True,
                    peak_vram_mb=4700,
                    peak_ram_mb=7000,
                    peak_cpu_threads=8,
                )
            # On held-out split, non-default candidate regresses p95 latency by +20%
            return at.EvalMetrics(
                throughput_tps=41.0 if is_default else 43.0,
                p95_latency_ms=24.0 if is_default else 29.0,
                correctness_ok=True,
                peak_vram_mb=4700,
                peak_ram_mb=7000,
                peak_cpu_threads=8,
            )

        with tempfile.TemporaryDirectory() as td:
            cache_path = pathlib.Path(td) / "cache.json"
            report = at.run_autotune(
                identity=id_base,
                profile="sm_86",
                cache_path=cache_path,
                max_candidates=6,
                evaluator=regressing_evaluator,
            )
            self.assertFalse(report["accepted"])
            self.assertTrue(report["reverted_to_default"])
            self.assertEqual(
                report["selected_candidate"],
                at.default_candidate_for_profile("sm_86").to_dict(),
            )
            self.assertIn("p95 latency regressed", report["gate"]["reason"])
            self.assertFalse(cache_path.exists())

    def test_correctness_and_memory_cap_rejection(self):
        id_base = _make_identity()

        def oom_on_heldout(cand, prompts, split_name, profile):
            is_default = cand == at.default_candidate_for_profile(profile)
            if split_name in ("train", "warmup"):
                return at.EvalMetrics(40.0 if is_default else 55.0, 24.0, True, 4800, 7000, 8)
            return at.EvalMetrics(
                throughput_tps=40.0 if is_default else 55.0,
                p95_latency_ms=20.0,
                correctness_ok=True,
                peak_vram_mb=4800 if is_default else 5400,  # exceeds 5050 MiB cap!
                peak_ram_mb=7000,
                peak_cpu_threads=8,
            )

        with tempfile.TemporaryDirectory() as td:
            cache_path = pathlib.Path(td) / "cache.json"
            report = at.run_autotune(
                identity=id_base,
                profile="sm_86",
                cache_path=cache_path,
                max_candidates=5,
                evaluator=oom_on_heldout,
            )
            self.assertFalse(report["accepted"])
            self.assertTrue(report["reverted_to_default"])
            self.assertIn("peak_vram_mb", report["gate"]["reason"])

    def test_explicit_overrides_and_env_modes(self):
        self.assertEqual(at.parse_autotune_mode("0"), "0")
        self.assertEqual(at.parse_autotune_mode("1"), "1")
        self.assertEqual(at.parse_autotune_mode("force"), "force")
        self.assertEqual(at.parse_autotune_mode(None), "1")

        id_base = _make_identity()
        with tempfile.TemporaryDirectory() as td:
            cache_path = pathlib.Path(td) / "cache.json"
            # Populate cache first
            r1 = at.run_autotune(identity=id_base, profile="sm_86", cache_path=cache_path, max_candidates=6)
            self.assertTrue(r1["accepted"])
            self.assertTrue(cache_path.exists())

            # Cache hit + explicit override must win over cached value
            r2 = at.run_autotune(
                identity=id_base,
                profile="sm_86",
                cache_path=cache_path,
                overrides={"pf_chunk": 128, "spec_mode": "dflash", "verify_width": 4},
                mode="1",
            )
            self.assertEqual(r2["cache_status"], "hit")
            self.assertEqual(r2["selected_candidate"]["pf_chunk"], 128)
            self.assertEqual(r2["selected_candidate"]["spec_mode"], "dflash")

            # ZAKO_AUTOTUNE=0 bypasses cache
            r_off = at.run_autotune(
                identity=id_base,
                profile="sm_86",
                cache_path=cache_path,
                mode="0",
            )
            self.assertEqual(r_off["cache_status"], "disabled")
            self.assertEqual(
                r_off["selected_candidate"],
                at.default_candidate_for_profile("sm_86").to_dict(),
            )

    def test_dry_run_cli_and_invalidate(self):
        with tempfile.TemporaryDirectory() as td:
            cache_path = pathlib.Path(td) / "autotune_cache.json"
            out_path = pathlib.Path(td) / "report.json"

            old_env = os.environ.pop("ZAKO_AUTOTUNE", None)
            try:
                rc1 = at.main(
                    [
                        "--dry-run",
                        "--profile",
                        "sm_120a",
                        "--cache-path",
                        str(cache_path),
                        "--output",
                        str(out_path),
                        "--max-candidates",
                        "6",
                        "--override",
                        "pf_chunk=256",
                    ]
                )
                self.assertEqual(rc1, 0)
                self.assertTrue(cache_path.exists())
                rep1 = json.loads(out_path.read_text(encoding="utf-8"))
                self.assertTrue(rep1["dry_run"])
                self.assertTrue(rep1["accepted"])
                self.assertEqual(rep1["selected_candidate"]["pf_chunk"], 256)
                self.assertIn("heldout_comparison", rep1)
                self.assertGreater(len(rep1["train_results"]), 0)

                # Second run hits cache
                rc2 = at.main(
                    [
                        "--dry-run",
                        "--profile",
                        "sm_120a",
                        "--cache-path",
                        str(cache_path),
                        "--output",
                        str(out_path),
                    ]
                )
                self.assertEqual(rc2, 0)
                rep2 = json.loads(out_path.read_text(encoding="utf-8"))
                self.assertEqual(rep2["cache_status"], "hit")

                # --invalidate forces fresh tune
                rc3 = at.main(
                    [
                        "--dry-run",
                        "--profile",
                        "sm_120a",
                        "--cache-path",
                        str(cache_path),
                        "--output",
                        str(out_path),
                        "--invalidate",
                        "--max-candidates",
                        "5",
                    ]
                )
                self.assertEqual(rc3, 0)
                rep3 = json.loads(out_path.read_text(encoding="utf-8"))
                self.assertEqual(rep3["cache_status"], "not_found")
                self.assertGreater(len(rep3["train_results"]), 0)
            finally:
                if old_env is not None:
                    os.environ["ZAKO_AUTOTUNE"] = old_env


if __name__ == "__main__":
    unittest.main()
