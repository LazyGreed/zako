import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_manifest  # noqa: E402


class TestBuildManifest(unittest.TestCase):
    def test_deterministic_json_and_schema(self):
        m1 = build_manifest.build_manifest(ROOT, profile_override="rtx3050")
        m2 = build_manifest.build_manifest(ROOT, profile_override="rtx3050")
        s1 = build_manifest.render_manifest_json(m1)
        s2 = build_manifest.render_manifest_json(m2)
        self.assertEqual(s1, s2)
        self.assertEqual(m1["schema_version"], "1.0")
        self.assertEqual(m1["release_track"], "v0.1.0-dev")
        self.assertIn("sha", m1["git"])
        self.assertIsInstance(m1["git"]["dirty"], bool)
        self.assertEqual(m1["active_caps"]["max_vram_cap_mb"], 5050)
        self.assertEqual(m1["active_caps"]["max_cpu_threads"], 8)
        self.assertIn("os", m1["host"])
        self.assertIn("machine", m1["host"])
        self.assertIn("cxx_version", m1["toolchain"])
        self.assertIn("nvcc_version", m1["toolchain"])

    def test_binary_hashing_and_out_option(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bin_rel = "engines/zako/zako"
            bin_path = tmp / bin_rel
            bin_path.parent.mkdir(parents=True, exist_ok=True)
            data = b"zako-test-binary-payload-v0.1.0-dev"
            bin_path.write_bytes(data)
            expected_sha = hashlib.sha256(data).hexdigest()

            m = build_manifest.build_manifest(
                tmp,
                profile_override="rtx5070ti",
                binary_relpaths=[bin_rel, "engines/zako/missing-bin"],
            )
            self.assertTrue(m["binaries"][bin_rel]["exists"])
            self.assertEqual(m["binaries"][bin_rel]["sha256"], expected_sha)
            self.assertEqual(m["binaries"][bin_rel]["size_bytes"], len(data))
            self.assertFalse(m["binaries"]["engines/zako/missing-bin"]["exists"])
            self.assertIsNone(m["binaries"]["engines/zako/missing-bin"]["sha256"])
            self.assertEqual(m["active_caps"]["max_vram_cap_mb"], 11412)

            out_file = tmp / "out" / "manifest.json"
            rc = build_manifest.main(["--repo-root", str(ROOT), "--profile", "gb10", "--out", str(out_file)])
            self.assertEqual(rc, 0)
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded["active_caps"]["profile"], "gb10-unified-memory")


if __name__ == "__main__":
    unittest.main()
