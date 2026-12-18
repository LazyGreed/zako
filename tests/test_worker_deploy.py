import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEPLOY = REPO / "deploy" / "deploy-worker.sh"
ROLLBACK = REPO / "deploy" / "rollback-worker.sh"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class WorkerDeployTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.root = base / "deploy"
        self.releases = self.root / "releases"
        self.controls = base / "controls"
        self.controls.mkdir(parents=True)

        self.v1 = self.releases / "v1" / "zako-worker"
        self.v1.parent.mkdir(parents=True)
        self.v1.write_text("#!/bin/sh\necho v1\n")
        self.v1.chmod(0o755)
        (self.v1.parent / "SHA256").write_text(_sha(self.v1) + "\n")
        (self.v1.parent / "REVISION").write_text("v1\n")
        os.symlink(self.v1.parent, self.root / "current")
        (self.root / "revision").write_text("v1\n")

        self.systemctl_log = self.controls / "systemctl.log"
        self.systemctl_log.write_text("")
        self.systemctl = self.controls / "systemctl"
        self.systemctl.write_text(
            "#!/bin/sh\necho \"$@\" >> \"$SYSTEMCTL_LOG\"\nexit \"${SYSTEMCTL_EXIT:-0}\"\n"
        )
        self.systemctl.chmod(0o755)

        self.probe_log = self.controls / "probe.log"
        self.probe_log.write_text("")
        self.fail_dir = self.controls / "fail"
        self.fail_dir.mkdir()
        self.probe = self.controls / "health"
        self.probe.write_text(
            "#!/bin/sh\n"
            "echo \"$ZAKO_PROBE_REVISION $ZAKO_PROBE_BINARY\" >> \"$PROBE_LOG\"\n"
            "if [ -e \"$PROBE_FAIL_DIR/$ZAKO_PROBE_REVISION\" ]; then exit 1; fi\n"
            "exit 0\n"
        )
        self.probe.chmod(0o755)

        self.candidate = base / "candidate"
        self.candidate.write_text("#!/bin/sh\necho v2\n")

    def _env(self, **overrides):
        env = os.environ.copy()
        env.update(
            {
                "ZAKO_DEPLOY_ROOT": str(self.root),
                "SYSTEMCTL": str(self.systemctl),
                "SYSTEMCTL_LOG": str(self.systemctl_log),
                "ZAKO_HEALTH_PROBE": str(self.probe),
                "ZAKO_HEALTH_ATTEMPTS": "2",
                "ZAKO_HEALTH_INTERVAL": "0",
                "PROBE_LOG": str(self.probe_log),
                "PROBE_FAIL_DIR": str(self.fail_dir),
            }
        )
        env.update(overrides)
        return env

    def _deploy(self, revision="v2", digest=None):
        return subprocess.run(
            [
                "bash",
                str(DEPLOY),
                "--revision",
                revision,
                "--binary",
                str(self.candidate),
                "--sha256",
                digest if digest is not None else _sha(self.candidate),
            ],
            env=self._env(),
            capture_output=True,
            text=True,
        )

    def _rollback(self, *args, **env):
        return subprocess.run(
            ["bash", str(ROLLBACK), *args],
            env=self._env(**env),
            capture_output=True,
            text=True,
        )

    def _add_release(self, name):
        release = self.releases / name
        release.mkdir(parents=True)
        binary = release / "zako-worker"
        binary.write_text(f"#!/bin/sh\necho {name}\n")
        binary.chmod(0o755)
        (release / "SHA256").write_text(_sha(binary) + "\n")
        (release / "REVISION").write_text(name + "\n")
        return release

    def _current(self):
        return os.readlink(self.root / "current")

    def _probed_revisions(self):
        return [line.split(" ", 1)[0] for line in self.probe_log.read_text().splitlines()]

    def test_healthy_candidate_persists(self):
        res = self._deploy()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self._current(), str(self.releases / "v2"))
        self.assertEqual((self.root / "revision").read_text().strip(), "v2")
        self.assertEqual((self.root / "previous").read_text().strip(), str(self.releases / "v1"))
        self.assertEqual(
            (self.releases / "v2" / "zako-worker").read_bytes(), self.candidate.read_bytes()
        )
        self.assertIn("restart zako-worker.service", self.systemctl_log.read_text())
        self.assertEqual(self._probed_revisions(), ["v2"])

    def test_bad_digest_leaves_current_untouched(self):
        res = self._deploy(digest="0" * 64)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("digest mismatch", res.stderr)
        self.assertEqual(self._current(), str(self.releases / "v1"))
        self.assertEqual((self.root / "revision").read_text().strip(), "v1")
        self.assertFalse((self.releases / "v2").exists())
        self.assertEqual(self.systemctl_log.read_text(), "")
        self.assertEqual(self.probe_log.read_text(), "")

    def test_dot_revision_rejected(self):
        for revision in (".", ".."):
            res = self._deploy(revision=revision)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("invalid revision", res.stderr)
        self.assertEqual(self._current(), str(self.releases / "v1"))
        self.assertEqual(self.systemctl_log.read_text(), "")

    def test_existing_release_with_tampered_binary_rejected(self):
        release = self.releases / "v2"
        release.mkdir(parents=True)
        (release / "zako-worker").write_text("#!/bin/sh\necho evil\n")
        (release / "zako-worker").chmod(0o755)
        (release / "SHA256").write_text(_sha(self.candidate) + "\n")
        res = self._deploy()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("already exists", res.stderr)
        self.assertEqual(self._current(), str(self.releases / "v1"))
        self.assertEqual(self.systemctl_log.read_text(), "")

    def test_same_release_redeploy_keeps_previous(self):
        self.assertEqual(self._deploy().returncode, 0)
        res = self._deploy()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual((self.root / "previous").read_text().strip(), str(self.releases / "v1"))

    def test_first_deploy_failure_restores_empty_state(self):
        for name in ("current", "revision", "previous"):
            path = self.root / name
            if path.is_symlink() or path.exists():
                path.unlink()
        (self.fail_dir / "v2").touch()
        res = self._deploy()
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertFalse((self.root / "current").exists())
        self.assertFalse((self.root / "revision").exists())
        self.assertIn("no previous release", res.stderr)

    def test_rollback_failure_is_explicit(self):
        (self.fail_dir / "v2").touch()
        (self.fail_dir / "v1").touch()
        res = self._deploy()
        self.assertEqual(res.returncode, 3, res.stderr)
        self.assertIn("ROLLBACK FAILED", res.stderr)

    def test_service_prefers_staged_release_with_legacy_fallback(self):
        service = (REPO / "deploy" / "zako-worker.service").read_text()
        exec_start = next(line for line in service.splitlines() if line.startswith("ExecStart="))
        self.assertIn("current/zako-worker", exec_start)
        self.assertIn("services/target/release/zako-worker", exec_start)

    def test_failed_health_restores_previous_pointer(self):
        v0 = self._add_release("v0")
        (self.root / "previous").write_text(str(v0) + "\n")
        (self.fail_dir / "v2").touch()
        res = self._deploy()
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertEqual(self._current(), str(self.releases / "v1"))
        self.assertEqual((self.root / "previous").read_text().strip(), str(v0))

    def test_retry_after_failed_deploy_succeeds(self):
        (self.fail_dir / "v2").touch()
        self.assertEqual(self._deploy().returncode, 1)
        (self.fail_dir / "v2").unlink()
        res = self._deploy()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self._current(), str(self.releases / "v2"))
        self.assertEqual(
            (self.root / "previous").read_text().strip(), str(self.releases / "v1")
        )

    def test_rollback_rejects_tampered_release(self):
        v0 = self._add_release("v0")
        (v0 / "zako-worker").write_text("#!/bin/sh\necho tampered\n")
        (self.root / "previous").write_text(str(v0) + "\n")
        res = self._rollback()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("digest mismatch", res.stderr)
        self.assertEqual(self._current(), str(self.releases / "v1"))
        self.assertEqual((self.root / "revision").read_text().strip(), "v1")
        self.assertEqual(self.systemctl_log.read_text(), "")

    def test_rollback_missing_target_fails_safely(self):
        (self.root / "previous").write_text(str(self.releases / "missing") + "\n")
        res = self._rollback()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("missing or not executable", res.stderr)
        self.assertEqual(self._current(), str(self.releases / "v1"))
        self.assertEqual(self.systemctl_log.read_text(), "")

    def test_rollback_restart_failure_is_explicit(self):
        v0 = self._add_release("v0")
        (self.root / "previous").write_text(str(v0) + "\n")
        res = self._rollback(SYSTEMCTL_EXIT="1")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("service restart failed", res.stderr)
        self.assertNotIn("healthy", res.stderr)

    def test_failed_health_restores_and_probes_previous(self):
        (self.fail_dir / "v2").touch()
        res = self._deploy()
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("health", res.stderr)
        self.assertEqual(self._current(), str(self.releases / "v1"))
        self.assertEqual((self.root / "revision").read_text().strip(), "v1")
        self.assertEqual(len(self.systemctl_log.read_text().splitlines()), 2)
        probed = self._probed_revisions()
        self.assertEqual(probed[0], "v2")
        self.assertEqual(probed[-1], "v1")
        self.assertIn("v1", probed)


if __name__ == "__main__":
    unittest.main()
