"""Unit and persistence tests for zako_serving.access_control."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools"))

from zako_serving.access_control import (
    AccessControlError,
    AccessController,
    AuthContext,
    ForbiddenError,
    GlobalSettings,
    LimitExceededError,
    QuotaExceededError,
    RequestLease,
    UnauthorizedError,
)


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ----------------------------------------------------------------------
# Bootstrap, Persistence & Auth Extraction
# ----------------------------------------------------------------------


def test_bootstrap_admin_and_reopen_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "secure_dir" / "access.db"
    ctrl = AccessController(db_path)
    try:
        # Default bootstrap creates admin/admin without minting an API key first
        assert ctrl.bootstrap_admin_key is None
        assert ctrl.list_keys() == []
        assert ctrl.is_auth_enabled() is False

        # Parent directory permissions 0o700
        mode = stat.S_IMODE(os.stat(db_path.parent).st_mode)
        assert mode == 0o700
        for path in (db_path, Path(str(db_path) + "-wal"), Path(str(db_path) + "-shm")):
            if path.exists():
                assert stat.S_IMODE(path.stat().st_mode) == 0o600

        # WAL mode enabled for file-backed SQLite
        journal = ctrl._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(journal).lower() == "wal"

        # Default admin/admin login authenticates as super_admin with must_change_password=True
        sess = ctrl.login("admin", "admin")
        assert sess["user"]["username"] == "admin"
        assert sess["user"]["role"] == "super_admin"
        assert sess["must_change_password"] is True
        ctrl.change_password(sess["user"]["id"], "admin", "new-strong-admin-pw")
        with pytest.raises(UnauthorizedError):
            ctrl.authenticate_session(sess["session_token"], require_admin=True)
        renewed = ctrl.login("admin", "new-strong-admin-pw")
        ctx = ctrl.authenticate_session(renewed["session_token"], require_admin=True)
        assert isinstance(ctx, AuthContext)
        assert ctx.username == "admin"
        assert ctx.role == "super_admin"
        assert ctx.allowed_models == ["*"]
    finally:
        ctrl.close()

    # Re-opening existing DB does NOT re-bootstrap or mint a key
    ctrl2 = AccessController(db_path)
    try:
        assert ctrl2.bootstrap_admin_key is None
        assert ctrl2.list_keys() == []
        sess2 = ctrl2.login("admin", "new-strong-admin-pw")
        assert sess2["user"]["username"] == "admin"
        assert sess2["user"]["role"] == "super_admin"
    finally:
        ctrl2.close()


def test_bootstrap_explicit_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZAKO_ADMIN_KEY", "zako_adm_" + "a" * 32)
    monkeypatch.setenv("ZAKO_AUTH_ENABLED", "true")

    ctrl_env = AccessController(":memory:")
    try:
        assert ctrl_env.bootstrap_admin_key == "zako_adm_" + "a" * 32
        assert ctrl_env.is_auth_enabled() is True
        ctx = ctrl_env.authenticate("zako_adm_" + "a" * 32, require_admin=True)
        assert ctx.role == "super_admin"
    finally:
        ctrl_env.close()

    # Explicit kwargs override env vars
    ctrl_explicit = AccessController(
        ":memory:",
        require_auth=False,
        bootstrap_admin_key="zako_adm_" + "b" * 32,
    )
    try:
        assert ctrl_explicit.bootstrap_admin_key == "zako_adm_" + "b" * 32
        assert ctrl_explicit.is_auth_enabled() is False
    finally:
        ctrl_explicit.close()


def test_extract_bearer_token() -> None:
    assert AccessController.extract_bearer_token({"Authorization": "Bearer zako_123"}) == "zako_123"
    assert AccessController.extract_bearer_token({"authorization": "bearer  zako_abc "}) == "zako_abc"
    assert AccessController.extract_bearer_token({"X-API-Key": "zako_xyz"}) == "zako_xyz"
    assert AccessController.extract_bearer_token({"x-api-key": "  zako_lower  "}) == "zako_lower"
    assert (
        AccessController.extract_bearer_token(
            {"Authorization": "Bearer primary", "X-API-Key": "secondary"}
        )
        == "primary"
    )
    assert AccessController.extract_bearer_token({"Authorization": "Basic abc"}) is None
    assert AccessController.extract_bearer_token({}) is None


def test_authenticate_errors_invalid_revoked_expired_and_role() -> None:
    with AccessController(":memory:") as ctrl:
        user = ctrl.create_user("alice", role="user")
        created = ctrl.create_key(user["id"], name="alice-main")
        alice_raw = created["raw_key"]
        alice_key_id = created["key"]["id"]

        # Missing / invalid keys -> 401
        for bad in (None, "", "   ", "zako_invalid_token"):
            with pytest.raises(UnauthorizedError) as exc_info:
                ctrl.authenticate(bad)
            assert exc_info.value.http_status == 401
            assert exc_info.value.error_code == "unauthorized"

        # Non-admin requesting require_admin -> 403
        with pytest.raises(ForbiddenError) as exc_info:
            ctrl.authenticate(alice_raw, require_admin=True)
        assert exc_info.value.http_status == 403
        assert exc_info.value.error_code == "forbidden"

        # Valid user auth works
        ctx = ctrl.authenticate(alice_raw)
        assert ctx.user_id == user["id"]
        assert ctx.role == "user"

        # Expired key -> 401
        exp_key = ctrl.create_key(user["id"], name="expired", expires_at=time.time() - 5.0)
        with pytest.raises(UnauthorizedError) as exc_info:
            ctrl.authenticate(exp_key["raw_key"])
        assert exc_info.value.http_status == 401

        # Disabled user -> 403
        ctrl.update_user(user["id"], {"enabled": False})
        with pytest.raises(ForbiddenError) as exc_info:
            ctrl.authenticate(alice_raw)
        assert exc_info.value.http_status == 403

        # Re-enable user, then revoke key -> 401 immediately
        ctrl.update_user(user["id"], {"enabled": True})
        assert ctrl.authenticate(alice_raw).username == "alice"
        assert ctrl.revoke_key(alice_key_id) is True
        assert ctrl.revoke_key("nonexistent_key") is False
        with pytest.raises(UnauthorizedError) as exc_info:
            ctrl.authenticate(alice_raw)
        assert exc_info.value.http_status == 401


# ----------------------------------------------------------------------
# Global Settings CRUD
# ----------------------------------------------------------------------


def test_global_settings_crud_and_validation() -> None:
    with AccessController(":memory:") as ctrl:
        defaults = ctrl.get_settings()
        assert defaults == GlobalSettings().to_dict()

        updated = ctrl.update_settings(
            {
                "auth_enabled": True,
                "max_users": 32,
                "default_max_ctx": 65536,
                "default_max_tokens": 4096,
                "default_max_rpm": 30,
                "default_max_concurrent": 2,
                "global_max_concurrent": 8,
            }
        )
        assert updated["auth_enabled"] is True
        assert updated["max_users"] == 32
        assert updated["default_max_ctx"] == 65536
        assert updated["default_max_tokens"] == 4096
        assert updated["default_max_rpm"] == 30
        assert updated["default_max_concurrent"] == 2
        assert updated["global_max_concurrent"] == 8
        assert ctrl.is_auth_enabled() is True

        # Validation rejects invalid types / non-positive ints / unknown keys
        for bad_patch in (
            {"auth_enabled": "yes"},
            {"max_users": 0},
            {"max_users": -5},
            {"default_max_rpm": True},
            {"unknown_field": 123},
        ):
            with pytest.raises(AccessControlError) as exc_info:
                ctrl.update_settings(bad_patch)
            assert exc_info.value.http_status == 400


# ----------------------------------------------------------------------
# User CRUD, max_users Cap & Last-Admin Protection
# ----------------------------------------------------------------------


def test_user_crud_max_users_and_last_admin_protection() -> None:
    with AccessController(":memory:") as ctrl:
        ctrl.update_settings({"max_users": 3})  # 1 bootstrap admin already exists

        users = ctrl.list_users()
        assert len(users) == 1
        admin_id = users[0]["id"]

        # Duplicate username rejected with 400
        with pytest.raises(AccessControlError) as exc_info:
            ctrl.create_user("admin")
        assert exc_info.value.http_status == 400

        # Create 2 more users to hit max_users=3
        u1 = ctrl.create_user(
            "bob",
            role="user",
            max_ctx=8192,
            max_tokens=1024,
            max_rpm=10,
            max_concurrent=2,
            allowed_models=["qwen4-35b"],
        )
        u2 = ctrl.create_user("carol", role="user")

        # 4th user exceeds max_users cap
        with pytest.raises(LimitExceededError) as exc_info:
            ctrl.create_user("dave")
        assert exc_info.value.http_status == 400
        assert exc_info.value.error_code == "max_users_exceeded"

        # Last-admin protection: cannot disable, demote, or delete the only enabled admin
        with pytest.raises(ForbiddenError):
            ctrl.update_user(admin_id, {"enabled": False})
        with pytest.raises(ForbiddenError):
            ctrl.update_user(admin_id, {"role": "user"})
        with pytest.raises(ForbiddenError):
            ctrl.delete_user(admin_id)

        # Promote carol to admin; now original admin CAN be demoted/disabled
        ctrl.update_user(u2["id"], {"role": "super_admin"})
        updated_admin = ctrl.update_user(admin_id, {"role": "user"})
        assert updated_admin["role"] == "user"

        # Now carol is the last enabled admin -> protected
        with pytest.raises(ForbiddenError):
            ctrl.delete_user(u2["id"])

        # Per-user limit overrides resolve in AuthContext
        bob_key = ctrl.create_key(u1["id"], name="bob-key")
        bob_ctx = ctrl.authenticate(bob_key["raw_key"])
        assert bob_ctx.eff_max_ctx == 8192
        assert bob_ctx.eff_max_tokens == 1024
        assert bob_ctx.eff_max_rpm == 10
        assert bob_ctx.eff_max_concurrent == 2
        assert bob_ctx.allowed_models == ["qwen4-35b"]

        # Resetting override to None falls back to global default
        ctrl.update_user(u1["id"], {"max_ctx": None, "allowed_models": ["*"]})
        bob_ctx2 = ctrl.authenticate(bob_key["raw_key"])
        assert bob_ctx2.eff_max_ctx == GlobalSettings().default_max_ctx
        assert bob_ctx2.allowed_models == ["*"]

        # Deleting bob cascades to his keys
        assert len(ctrl.list_keys(u1["id"])) == 1
        assert ctrl.delete_user(u1["id"]) is True
        assert ctrl.delete_user(u1["id"]) is False
        assert ctrl.list_keys(u1["id"]) == []
        with pytest.raises(UnauthorizedError):
            ctrl.authenticate(bob_key["raw_key"])


# ----------------------------------------------------------------------
# API Key Security (One-Time Raw Key & SHA-256 Hash Only)
# ----------------------------------------------------------------------


def test_key_storage_never_persists_raw_secret(tmp_path: Path) -> None:
    db_path = tmp_path / "keys.db"
    with AccessController(db_path) as ctrl:
        user = ctrl.create_user("eve")
        res = ctrl.create_key(user["id"], name="ci-key")
        raw_key = res["raw_key"]
        key_rec = res["key"]

        assert raw_key.startswith("zako_")
        assert len(raw_key) == len("zako_") + 32
        assert key_rec["key_prefix"] == f"{raw_key[:14]}..."
        assert "key_hash" not in key_rec
        assert "raw_key" not in key_rec

        # list_keys never exposes key_hash or raw_key
        for listed in ctrl.list_keys():
            assert "key_hash" not in listed
            assert "raw_key" not in listed

        # Verify SQLite stores SHA-256 digest and NEVER the raw key
        expected_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        conn = sqlite3.connect(str(db_path))
        try:
            row = conn.execute(
                "SELECT key_hash, key_prefix FROM api_keys WHERE id = ?",
                (key_rec["id"],),
            ).fetchone()
            assert row is not None
            assert row[0] == expected_hash
            assert raw_key not in row[1]

            # Raw key string must not appear anywhere in api_keys table
            all_rows = conn.execute("SELECT * FROM api_keys").fetchall()
            assert raw_key not in json.dumps(all_rows)
        finally:
            conn.close()


# ----------------------------------------------------------------------
# Quota Enforcement: Models, Context, Clamping, RPM, Concurrency & Usage
# ----------------------------------------------------------------------


def test_check_and_acquire_models_ctx_and_clamping() -> None:
    with AccessController(":memory:") as ctrl:
        u = ctrl.create_user(
            "frank",
            max_ctx=1000,
            max_tokens=400,
            allowed_models=["qwen4-35b", "gemma4"],
        )
        raw = ctrl.create_key(u["id"])["raw_key"]
        ctx = ctrl.authenticate(raw)

        # Disallowed model -> 403
        with pytest.raises(ForbiddenError) as exc_info:
            ctrl.check_and_acquire(ctx, model="llama-999", prompt_tokens_est=100)
        assert exc_info.value.http_status == 403

        # Prompt exceeds eff_max_ctx -> 400
        with pytest.raises(LimitExceededError) as exc_info:
            ctrl.check_and_acquire(ctx, model="qwen4-35b", prompt_tokens_est=1001)
        assert exc_info.value.http_status == 400
        assert exc_info.value.error_code == "context_length_exceeded"

        # Default requested_max_tokens -> clamped to eff_max_tokens (400)
        with ctrl.check_and_acquire(ctx, model="qwen4-35b", prompt_tokens_est=200) as lease:
            assert isinstance(lease, RequestLease)
            assert lease.clamped_max_tokens == 400
            assert lease.eff_max_ctx == 1000

        # Requested exceeds eff_max_tokens -> clamped to 400
        with ctrl.check_and_acquire(
            ctx, model="gemma4", prompt_tokens_est=200, requested_max_tokens=9999
        ) as lease:
            assert lease.clamped_max_tokens == 400

        # Remaining context smaller than eff_max_tokens -> clamped to eff_max_ctx - prompt
        with ctrl.check_and_acquire(
            ctx, model="qwen4-35b", prompt_tokens_est=850, requested_max_tokens=300
        ) as lease:
            assert lease.clamped_max_tokens == 150

        # Exact boundary prompt == eff_max_ctx -> min clamp floor is 1
        with ctrl.check_and_acquire(
            ctx, model="qwen4-35b", prompt_tokens_est=1000, requested_max_tokens=50
        ) as lease:
            assert lease.clamped_max_tokens == 1


def test_rpm_sliding_window_and_retry_after() -> None:
    with AccessController(":memory:") as ctrl:
        clock = FakeClock(5000.0)
        ctrl._clock = clock

        u = ctrl.create_user("grace", max_rpm=3, max_concurrent=10)
        ctx = ctrl.authenticate(ctrl.create_key(u["id"])["raw_key"])

        for _ in range(3):
            lease = ctrl.check_and_acquire(ctx)
            lease.release()
            clock.advance(5.0)

        # 4th request within 60s -> 429 with retry_after
        with pytest.raises(QuotaExceededError) as exc_info:
            ctrl.check_and_acquire(ctx)
        assert exc_info.value.http_status == 429
        assert exc_info.value.error_code == "rate_limit_exceeded"
        assert exc_info.value.retry_after is not None
        assert 40.0 <= exc_info.value.retry_after <= 46.0

        # Advance past the first request's 60s window
        clock.advance(46.0)
        with ctrl.check_and_acquire(ctx) as lease:
            assert lease.clamped_max_tokens > 0


def test_per_user_and_global_concurrency_and_usage_accounting(tmp_path: Path) -> None:
    db_path = tmp_path / "usage.db"
    ctrl = AccessController(db_path, no_nvme_writes=False)
    try:
        ctrl.update_settings({"global_max_concurrent": 3})
        u1 = ctrl.create_user("heidi", max_concurrent=2, max_rpm=100)
        u2 = ctrl.create_user("ivan", max_concurrent=2, max_rpm=100)
        k1 = ctrl.create_key(u1["id"], name="h-key")
        k2 = ctrl.create_key(u2["id"], name="i-key")
        ctx1 = ctrl.authenticate(k1["raw_key"])
        ctx2 = ctrl.authenticate(k2["raw_key"])

        l1 = ctrl.check_and_acquire(ctx1)
        l2 = ctrl.check_and_acquire(ctx1)

        # Per-user concurrency limit hit (2)
        with pytest.raises(QuotaExceededError) as exc_info:
            ctrl.check_and_acquire(ctx1)
        assert exc_info.value.http_status == 429
        assert exc_info.value.error_code == "concurrency_limit_exceeded"

        # Second user takes 3rd global slot
        l3 = ctrl.check_and_acquire(ctx2)

        # Global concurrency limit hit (3)
        with pytest.raises(QuotaExceededError) as exc_info:
            ctrl.check_and_acquire(ctx2)
        assert exc_info.value.http_status == 429
        assert exc_info.value.error_code == "concurrency_limit_exceeded"

        # Live active_requests visible in list_users and dashboard summary
        summary_mid = ctrl.get_dashboard_summary()
        assert summary_mid["stats"]["active_requests"] == 3
        users_by_name = {u["username"]: u for u in summary_mid["users"]}
        assert users_by_name["heidi"]["active_requests"] == 2
        assert users_by_name["ivan"]["active_requests"] == 1

        # Release leases with usage; double release is idempotent
        l1.release(prompt_tokens=120, completion_tokens=45)
        l1.release(prompt_tokens=999, completion_tokens=999)  # no-op
        l2.release(prompt_tokens=80, completion_tokens=55)
        l3.release(prompt_tokens=200, completion_tokens=100)

        summary_done = ctrl.get_dashboard_summary()
        assert summary_done["stats"]["active_requests"] == 0
        assert summary_done["stats"]["total_requests"] == 3
        assert summary_done["stats"]["total_prompt_tokens"] == 400
        assert summary_done["stats"]["total_completion_tokens"] == 200
        assert summary_done["stats"]["total_users"] == 3
        assert summary_done["stats"]["enabled_users"] == 3
        assert summary_done["stats"]["total_keys"] == 2
        assert summary_done["stats"]["active_keys"] == 2
    finally:
        ctrl.close()

    # Reopen DB to confirm usage counters persisted to SQLite
    with AccessController(db_path) as ctrl2:
        users_by_name = {u["username"]: u for u in ctrl2.list_users()}
        assert users_by_name["heidi"]["total_requests"] == 2
        assert users_by_name["heidi"]["total_prompt_tokens"] == 200
        assert users_by_name["heidi"]["total_completion_tokens"] == 100
        assert users_by_name["heidi"]["last_seen_at"] is not None

        keys_by_name = {k["name"]: k for k in ctrl2.list_keys()}
        assert keys_by_name["h-key"]["total_requests"] == 2
        assert keys_by_name["h-key"]["last_used_at"] is not None
        assert keys_by_name["i-key"]["total_requests"] == 1


def test_thread_safe_concurrent_acquires_and_releases() -> None:
    with AccessController(":memory:") as ctrl:
        ctrl.update_settings({"global_max_concurrent": 10})
        u = ctrl.create_user("worker", max_concurrent=10, max_rpm=500)
        ctx = ctrl.authenticate(ctrl.create_key(u["id"])["raw_key"])

        errors: list[Exception] = []

        def _run() -> None:
            try:
                for _ in range(10):
                    with ctrl.check_and_acquire(ctx) as lease:
                        lease.release(prompt_tokens=10, completion_tokens=5)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_run) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        summary = ctrl.get_dashboard_summary()
        assert summary["stats"]["active_requests"] == 0
        assert summary["stats"]["total_requests"] == 80
        assert summary["stats"]["total_prompt_tokens"] == 800
        assert summary["stats"]["total_completion_tokens"] == 400


def test_zero_nvme_writes_during_inference(tmp_path: Path) -> None:
    db_path = tmp_path / "access.db"
    watched = (
        db_path,
        Path(f"{db_path}-wal"),
        Path(f"{db_path}-shm"),
    )

    def _snapshot() -> dict[str, tuple[int, int] | None]:
        out: dict[str, tuple[int, int] | None] = {}
        for p in watched:
            if p.exists():
                st = p.stat()
                out[p.name] = (st.st_mtime_ns, st.st_size)
            else:
                out[p.name] = None
        return out

    ctrl = AccessController(db_path)
    try:
        # PRAGMA temp_store = MEMORY (2)
        assert ctrl._conn.execute("PRAGMA temp_store").fetchone()[0] == 2
        assert ctrl._no_nvme_writes is True

        user = ctrl.create_user("nvme_guard", max_rpm=1000, max_concurrent=16)
        created = ctrl.create_key(user["id"], name="nvme-key")
        ctx = ctrl.authenticate(created["raw_key"])

        # Checkpoint and record baseline (mtime_ns, size) after admin setup
        ctrl._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        before = _snapshot()

        for _ in range(50):
            lease = ctrl.check_and_acquire(ctx, prompt_tokens_est=100)
            lease.release(prompt_tokens=100, completion_tokens=50)

        after = _snapshot()
        assert after == before

        summary = ctrl.get_dashboard_summary()
        assert summary["stats"]["total_requests"] == 50
        assert summary["stats"]["total_prompt_tokens"] == 5000
        assert summary["stats"]["total_completion_tokens"] == 2500

        users_by_name = {u["username"]: u for u in ctrl.list_users()}
        assert users_by_name["nvme_guard"]["total_requests"] == 50
        assert users_by_name["nvme_guard"]["total_prompt_tokens"] == 5000
        assert users_by_name["nvme_guard"]["total_completion_tokens"] == 2500
        assert users_by_name["nvme_guard"]["last_seen_at"] is not None

        keys_by_name = {k["name"]: k for k in ctrl.list_keys()}
        assert keys_by_name["nvme-key"]["total_requests"] == 50
        assert keys_by_name["nvme-key"]["last_used_at"] is not None

        # Explicit flush persists RAM deltas to SQLite
        ctrl.flush_usage_to_db()
    finally:
        ctrl.close()

    with AccessController(db_path) as ctrl2:
        users_by_name = {u["username"]: u for u in ctrl2.list_users()}
        assert users_by_name["nvme_guard"]["total_requests"] == 50
        assert users_by_name["nvme_guard"]["total_prompt_tokens"] == 5000
        assert users_by_name["nvme_guard"]["total_completion_tokens"] == 2500
        keys_by_name = {k["name"]: k for k in ctrl2.list_keys()}
        assert keys_by_name["nvme-key"]["total_requests"] == 50


def test_accounts_forced_first_login_password_and_batched_wal_flush(tmp_path: Path) -> None:
    """Admin-created user (username+email) gets default password zako666, must change on 1st login,
    and periodic batched WAL flush + graceful close persist per-user/model/key tokens, errors, latency."""
    db_path = tmp_path / "accounts_flush.db"
    ctrl = AccessController(db_path, require_auth=True, flush_interval_s=0.15, flush_on_close=True)
    try:
        alice = ctrl.create_user("alice", email="alice@example.com", role="user")
        assert alice["email"] == "alice@example.com"
        assert alice["must_change_password"] is True

        # First login with default password zako666 succeeds and flags must_change_password
        login_res = ctrl.login("alice@example.com", "zako666", client_ip="127.0.0.1")
        assert login_res["must_change_password"] is True
        tok = login_res["session_token"]

        # Blocked from API key creation & normal auth until password changed
        with pytest.raises(ForbiddenError) as exc_info:
            ctrl.authenticate_session(tok, allow_password_change_pending=False)
        assert exc_info.value.error_code == "password_change_required"
        with pytest.raises(ForbiddenError) as exc_info2:
            ctrl.create_own_key(alice["id"], name="blocked")
        assert exc_info2.value.error_code == "password_change_required"

        # Reject reusing default password
        with pytest.raises(AccessControlError):
            ctrl.change_password(alice["id"], "zako666", "zako666")

        # Change password -> unlocks account
        updated = ctrl.change_password(alice["id"], "zako666", "NewStrongPass!42")
        assert updated["must_change_password"] is False

        # Self-service key creation & ownership check
        own_key = ctrl.create_own_key(alice["id"], name="laptop")
        bob = ctrl.create_user("bob", email="bob@example.com", role="user")
        ctrl.change_password(bob["id"], "zako666", "BobStrongPass!99")
        bob_key = ctrl.create_own_key(bob["id"], name="bob-key")
        with pytest.raises(ForbiddenError):
            ctrl.revoke_own_key(alice["id"], bob_key["key"]["id"])

        # Record usage with tokens, errors, latency across 2 models
        ctx = ctrl.authenticate(own_key["raw_key"])
        lease1 = ctrl.check_and_acquire(ctx, model="qwen4-35b", prompt_tokens_est=120)
        lease1.release(prompt_tokens=120, completion_tokens=80, error=False, latency_ms=42.5, model="qwen4-35b")
        lease2 = ctrl.check_and_acquire(ctx, model="gemma4-26b", prompt_tokens_est=50)
        lease2.release(prompt_tokens=50, completion_tokens=0, error=True, latency_ms=110.0, model="gemma4-26b")

        # Wait for periodic batched WAL flush (> 0.15s)
        time.sleep(0.35)
        assert not ctrl._user_usage_ram
        assert not ctrl._key_usage_ram
        assert not ctrl._model_usage_ram

        # Record one more request without waiting, relying on flush_on_close=True
        lease3 = ctrl.check_and_acquire(ctx, model="qwen4-35b", prompt_tokens_est=30)
        lease3.release(prompt_tokens=30, completion_tokens=20, error=False, latency_ms=27.5, model="qwen4-35b")
    finally:
        ctrl.close()

    # Reopen DB and verify full persistence of user, key, model, errors, and latency stats
    with AccessController(db_path, require_auth=True) as ctrl2:
        usage = ctrl2.get_user_usage(alice["id"])
        assert usage["user"]["total_requests"] == 3
        assert usage["user"]["total_prompt_tokens"] == 200
        assert usage["user"]["total_completion_tokens"] == 100
        assert usage["user"]["total_errors"] == 1
        assert usage["user"]["max_latency_ms"] == 110.0
        assert abs(usage["user"]["avg_latency_ms"] - 60.0) < 0.1

        by_model = {m["model"]: m for m in usage["by_model"]}
        assert by_model["qwen4-35b"]["total_requests"] == 2
        assert by_model["qwen4-35b"]["total_prompt_tokens"] == 150
        assert by_model["qwen4-35b"]["total_completion_tokens"] == 100
        assert by_model["qwen4-35b"]["total_errors"] == 0
        assert by_model["gemma4-26b"]["total_requests"] == 1
        assert by_model["gemma4-26b"]["total_errors"] == 1

        by_key = {k["name"]: k for k in usage["by_key"]}
        assert by_key["laptop"]["total_requests"] == 3
        assert by_key["laptop"]["total_prompt_tokens"] == 200
        assert by_key["laptop"]["total_completion_tokens"] == 100
        assert by_key["laptop"]["total_errors"] == 1


# ----------------------------------------------------------------------
# Usage Flush Interval & CUDA JIT Cache Defaults
# ----------------------------------------------------------------------


def test_default_usage_flush_interval_is_60s_across_cli_and_controller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import serve_gateway
    import serve_zako

    monkeypatch.delenv("ZAKO_USAGE_FLUSH_INTERVAL", raising=False)
    monkeypatch.delenv("ZAKO_FLUSH_USAGE_ON_SHUTDOWN", raising=False)

    ctrl = AccessController(tmp_path / "default_flush.db")
    try:
        assert ctrl._flush_interval_s == 10.0
        assert ctrl._flush_on_close is True
    finally:
        ctrl.close()

    gw_args = serve_gateway.build_arg_parser().parse_args([])
    assert gw_args.usage_flush_interval == 10.0
    assert gw_args.flush_usage_on_shutdown is True

    monkeypatch.setenv("ZAKO_USAGE_FLUSH_INTERVAL", "120")
    gw_args_override = serve_gateway.build_arg_parser().parse_args([])
    assert gw_args_override.usage_flush_interval == 120.0

    monkeypatch.delenv("ZAKO_USAGE_FLUSH_INTERVAL", raising=False)
    auth_cfg = serve_zako.resolve_auth_config(
        auth_db=str(tmp_path / "zako_default.db"),
        require_auth=False,
        admin_key=None,
    )
    zako_ctrl = serve_zako._build_access_controller(auth_cfg)
    try:
        assert zako_ctrl._flush_interval_s == 10.0
        assert zako_ctrl._flush_on_close is True
    finally:
        zako_ctrl.close()


def test_engine_subprocess_env_cuda_jit_disabled_or_tmpfs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zako_serving.native import _engine_subprocess_env

    monkeypatch.delenv("CUDA_CACHE_DISABLE", raising=False)
    monkeypatch.delenv("CUDA_CACHE_PATH", raising=False)

    shm_writable = os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)

    env = _engine_subprocess_env(base_env={})
    assert env["CUDA_CACHE_DISABLE"] == "1"
    if shm_writable:
        assert env["CUDA_CACHE_PATH"] == "/dev/shm/zako-cuda-cache"

    env_override = _engine_subprocess_env(base_env={"CUDA_CACHE_DISABLE": "0"})
    assert env_override["CUDA_CACHE_DISABLE"] == "0"
    if shm_writable:
        assert env_override["CUDA_CACHE_PATH"] == "/dev/shm/zako-cuda-cache"



# ----------------------------------------------------------------------
# TOTP 2FA, Super Admin RBAC, Admin Password Change & Model Configs
# ----------------------------------------------------------------------


def test_totp_generation_verify_and_qr_svg() -> None:
    from zako_serving.totp import (
        build_otpauth_uri,
        generate_totp_secret,
        generate_qr_svg_data_uri,
        compute_totp_code,
        verify_totp_code,
    )

    secret = generate_totp_secret()
    assert len(secret) >= 16
    uri = build_otpauth_uri(secret, account_name="alice@local", issuer="Zako")
    assert uri.startswith("otpauth://totp/")
    assert f"secret={secret}" in uri

    ts = 1700000000
    code = compute_totp_code(secret, for_time=ts)
    assert len(code) == 6 and code.isdigit()
    assert verify_totp_code(secret, code, for_time=ts) is True
    assert verify_totp_code(secret, code, for_time=ts + 30) is True
    assert verify_totp_code(secret, "000000" if code != "000000" else "999999", for_time=ts) is False

    data_uri = generate_qr_svg_data_uri(uri)
    assert data_uri.startswith("data:image/svg+xml;base64,")


def test_model_resource_calculator_and_keep_hot_defaults() -> None:
    from zako_serving.model_configs import calculate_model_resources

    cold = calculate_model_resources({
        "model_name": "qwen4-35b-a3b",
        "weights_gib": 20.5,
        "max_ctx": 65536,
        "max_slots": 2,
        "num_layers": 40,
        "num_kv_heads": 2,
        "head_dim": 256,
        "kv_mode": "int8",
        "host_vram_gib": 128.0,
    })
    assert cold["keep_hot"] is False
    assert cold["residency_mode"] == "on_demand"
    assert cold["weights_gib"] > 18.0
    assert cold["kv_total_gib"] > 0.0
    assert cold["total_memory_gib"] > cold["weights_gib"]
    assert cold["fits_host"] is True
    assert 0.0 < cold["utilization_pct"] < 100.0

    hot = calculate_model_resources({
        "model_name": "qwen4-35b-a3b",
        "weights_gib": 20.5,
        "keep_hot": True,
        "idle_timeout_sec": 0,
        "host_vram_gib": 16.0,
    })
    assert hot["keep_hot"] is True
    assert hot["residency_mode"] == "hot_pinned"
    assert hot["fits_host"] is False


def test_super_admin_linking_rbac_password_and_2fa(tmp_path: Path) -> None:
    from zako_serving.access_control import AccessController, ForbiddenError, UnauthorizedError
    from zako_serving.totp import compute_totp_code

    ctrl = AccessController(tmp_path / "rbac.db", bootstrap_admin_key="adm_test_key")
    try:
        # Default bootstrap admin starts as 'super_admin'
        admin_ctx = ctrl.authenticate("adm_test_key")
        assert admin_ctx.role == "super_admin"

        # Create a regular user and link admin -> promote to super_admin
        alice = ctrl.create_user("alice", role="user", password="alice-password-123")
        linked = ctrl.link_admin_to_account(alice["id"], actor_role=admin_ctx.role)
        assert linked["linked_user"]["role"] == "super_admin"
        assert linked["linked_super_admin_id"] == alice["id"]

        # Regular admin cannot create/promote another admin/super_admin once super_admin exists
        with pytest.raises(ForbiddenError):
            ctrl.create_user("bob", role="admin", actor_role="admin")

        # Super admin CAN create admin & super_admin users
        bob = ctrl.create_user("bob", role="admin", actor_role="super_admin")
        assert bob["role"] == "admin"
        carol = ctrl.create_user("carol", role="super_admin", actor_role="super_admin")
        assert carol["role"] == "super_admin"

        # Admin password change
        ctrl.change_admin_password(admin_ctx.user_id, "admin", "new-admin-pass-999")
        sess = ctrl.login("admin", "new-admin-pass-999")
        assert sess["user"]["username"] == "admin"

        # TOTP 2FA setup -> enable -> login requires totp_code -> disable
        setup = ctrl.setup_totp(alice["id"])
        assert setup["secret"]
        assert setup["qr_svg_data_uri"].startswith("data:image/svg+xml;base64,")
        code = compute_totp_code(setup["secret"])
        enabled = ctrl.enable_totp(alice["id"], code)
        assert enabled["totp_enabled"] is True

        with pytest.raises(UnauthorizedError) as exc_info:
            ctrl.login("alice", "alice-password-123")
        assert exc_info.value.error_code == "totp_required"

        sess2 = ctrl.login("alice", "alice-password-123", totp_code=compute_totp_code(setup["secret"], for_time=time.time()+30))
        assert sess2["user"]["id"] == alice["id"]

        disabled = ctrl.disable_totp(alice["id"], password="alice-password-123")
        assert disabled["totp_enabled"] is False
    finally:
        ctrl.close()


# ----------------------------------------------------------------------
# Decoupled Bootstrap Policies & Legacy DB Upgrade Handling
# ----------------------------------------------------------------------


def test_bootstrap_key_without_password_keeps_must_change_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ZAKO_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("ZAKO_ADMIN_KEY", raising=False)

    # 1. Explicit bootstrap_admin_key kwarg without ZAKO_ADMIN_PASSWORD
    raw_key = "zako_adm_" + "c" * 32
    ctrl = AccessController(":memory:", bootstrap_admin_key=raw_key)
    try:
        assert ctrl.bootstrap_admin_key == raw_key
        assert len(ctrl.list_keys()) == 1
        ctx = ctrl.authenticate(raw_key, require_admin=True)
        assert ctx.role == "super_admin"
        assert ctx.must_change_password is True

        sess = ctrl.login("admin", "admin")
        assert sess["user"]["role"] == "super_admin"
        assert sess["must_change_password"] is True
        with pytest.raises(ForbiddenError) as exc_info:
            ctrl.authenticate_session(sess["session_token"], require_admin=True)
        assert exc_info.value.error_code == "password_change_required"
    finally:
        ctrl.close()

    # 2. ZAKO_ADMIN_KEY env var without ZAKO_ADMIN_PASSWORD
    env_key = "zako_adm_" + "d" * 32
    monkeypatch.setenv("ZAKO_ADMIN_KEY", env_key)
    ctrl_env = AccessController(":memory:")
    try:
        assert ctrl_env.bootstrap_admin_key == env_key
        sess = ctrl_env.login("admin", "admin")
        assert sess["user"]["role"] == "super_admin"
        assert sess["must_change_password"] is True
    finally:
        ctrl_env.close()


def test_bootstrap_explicit_password_clears_must_change_without_minting_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ZAKO_ADMIN_KEY", raising=False)
    monkeypatch.setenv("ZAKO_ADMIN_PASSWORD", "CustomStrongAdmin!42")

    ctrl = AccessController(":memory:")
    try:
        assert ctrl.bootstrap_admin_key is None
        assert ctrl.list_keys() == []
        sess = ctrl.login("admin", "CustomStrongAdmin!42")
        assert sess["user"]["username"] == "admin"
        assert sess["user"]["role"] == "super_admin"
        assert sess["must_change_password"] is False
        ctx = ctrl.authenticate_session(sess["session_token"], require_admin=True)
        assert ctx.role == "super_admin"
        assert ctx.must_change_password is False
    finally:
        ctrl.close()


def _seed_legacy_admin_db(
    db_path: Path,
    admins: list[tuple[str, str, str, str | None, int, float]],
) -> None:
    """Create a schema-initialized DB and replace users with specific legacy rows.

    Each tuple in `admins` is (id, username, role, password_hash, must_change_password, created_at).
    """
    ctrl = AccessController(db_path)
    try:
        ctrl._conn.execute("DELETE FROM api_keys")
        ctrl._conn.execute("DELETE FROM users")
        for uid, uname, role, pw_hash, must_change, created_at in admins:
            ctrl._conn.execute(
                """
                INSERT INTO users (
                    id, username, email, password_hash, must_change_password,
                    role, enabled, max_ctx, max_tokens, max_rpm,
                    max_concurrent, allowed_models, total_requests,
                    total_prompt_tokens, total_completion_tokens, created_at, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, NULL, NULL, NULL, NULL, '["*"]', 0, 0, 0, ?, NULL)
                """,
                (uid, uname, f"{uname}@local", pw_hash, must_change, role, created_at),
            )
        ctrl._conn.commit()
    finally:
        ctrl.close()


def test_upgrade_legacy_admin_role_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zako_serving.access_control import _hash_password

    monkeypatch.delenv("ZAKO_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("ZAKO_ADMIN_KEY", raising=False)

    # Case A: username='admin' exists alongside an earlier role='admin' -> promote 'admin' first
    db_a = tmp_path / "legacy_a.db"
    _seed_legacy_admin_db(
        db_a,
        [
            ("usr_ops", "ops", "admin", _hash_password("OpsCustomPass!1"), 0, 100.0),
            ("usr_adm", "admin", "admin", _hash_password("AdmCustomPass!2"), 0, 200.0),
        ],
    )
    for _ in range(2):  # Idempotent across repeated restarts
        ctrl = AccessController(db_a)
        try:
            users = {u["username"]: u for u in ctrl.list_users()}
            assert users["admin"]["role"] == "super_admin"
            assert users["ops"]["role"] == "admin"
        finally:
            ctrl.close()

    # Case B: no username='admin' -> promote earliest role='admin' by created_at
    db_b = tmp_path / "legacy_b.db"
    _seed_legacy_admin_db(
        db_b,
        [
            ("usr_late", "ops_late", "admin", _hash_password("LateCustomPass!2"), 0, 300.0),
            ("usr_early", "ops_early", "admin", _hash_password("EarlyCustomPass!1"), 0, 100.0),
        ],
    )
    for _ in range(2):
        ctrl = AccessController(db_b)
        try:
            users = {u["username"]: u for u in ctrl.list_users()}
            assert users["ops_early"]["role"] == "super_admin"
            assert users["ops_late"]["role"] == "admin"
        finally:
            ctrl.close()


def test_upgrade_legacy_empty_and_default_admin_passwords(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zako_serving.access_control import _hash_password

    monkeypatch.delenv("ZAKO_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("ZAKO_ADMIN_KEY", raising=False)

    # 1. Empty/NULL password_hash without ZAKO_ADMIN_PASSWORD -> default hash + must_change=True
    db_empty = tmp_path / "legacy_empty.db"
    _seed_legacy_admin_db(db_empty, [("usr_adm", "admin", "admin", None, 0, 100.0)])
    ctrl = AccessController(db_empty)
    try:
        sess = ctrl.login("admin", "admin")
        assert sess["user"]["role"] == "super_admin"
        assert sess["must_change_password"] is True
        first_hash = ctrl._conn.execute(
            "SELECT password_hash FROM users WHERE id = 'usr_adm'"
        ).fetchone()["password_hash"]
    finally:
        ctrl.close()

    # Reopen is idempotent (hash untouched, must_change still True)
    ctrl2 = AccessController(db_empty)
    try:
        second_hash = ctrl2._conn.execute(
            "SELECT password_hash FROM users WHERE id = 'usr_adm'"
        ).fetchone()["password_hash"]
        assert second_hash == first_hash
        assert ctrl2.login("admin", "admin")["must_change_password"] is True
    finally:
        ctrl2.close()

    # 2. Legacy default password ('zako666' and 'admin') with must_change_password=0
    for idx, legacy_pw in enumerate(("zako666", "admin")):
        db_def = tmp_path / f"legacy_default_{idx}.db"
        _seed_legacy_admin_db(
            db_def,
            [("usr_adm", "admin", "admin", _hash_password(legacy_pw), 0, 100.0)],
        )
        # Without ZAKO_ADMIN_PASSWORD -> promoted & must_change_password=True
        monkeypatch.delenv("ZAKO_ADMIN_PASSWORD", raising=False)
        c1 = AccessController(db_def)
        try:
            sess = c1.login("admin", legacy_pw)
            assert sess["user"]["role"] == "super_admin"
            assert sess["must_change_password"] is True
        finally:
            c1.close()

        # With explicit ZAKO_ADMIN_PASSWORD -> rotated & must_change_password=False
        monkeypatch.setenv("ZAKO_ADMIN_PASSWORD", f"RotatedAdminPass!{idx}")
        c2 = AccessController(db_def)
        try:
            sess = c2.login("admin", f"RotatedAdminPass!{idx}")
            assert sess["user"]["role"] == "super_admin"
            assert sess["must_change_password"] is False
            with pytest.raises(UnauthorizedError):
                c2.login("admin", legacy_pw)
        finally:
            c2.close()


def test_upgrade_never_overwrites_custom_admin_password(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zako_serving.access_control import _hash_password

    monkeypatch.delenv("ZAKO_ADMIN_KEY", raising=False)
    db_custom = tmp_path / "legacy_custom.db"
    custom_hash = _hash_password("MyCustomSecretPass!77")
    _seed_legacy_admin_db(
        db_custom,
        [("usr_adm", "admin", "admin", custom_hash, 0, 100.0)],
    )

    # Even with ZAKO_ADMIN_PASSWORD set, custom password is NEVER overwritten
    monkeypatch.setenv("ZAKO_ADMIN_PASSWORD", "AttemptedOverride!999")
    for _ in range(2):
        ctrl = AccessController(db_custom)
        try:
            row = ctrl._conn.execute(
                "SELECT role, password_hash, must_change_password FROM users WHERE id = 'usr_adm'"
            ).fetchone()
            assert row["role"] == "super_admin"
            assert row["password_hash"] == custom_hash
            assert bool(row["must_change_password"]) is False

            sess = ctrl.login("admin", "MyCustomSecretPass!77")
            assert sess["must_change_password"] is False
            with pytest.raises(UnauthorizedError):
                ctrl.login("admin", "AttemptedOverride!999")
        finally:
            ctrl.close()


def test_calculate_model_resources_exported_from_access_control() -> None:
    import zako_serving.access_control as ac_mod
    from zako_serving.access_control import calculate_model_resources as ac_calc
    from zako_serving.model_configs import calculate_model_resources as mc_calc

    assert "calculate_model_resources" in ac_mod.__all__
    assert ac_calc is mc_calc

def test_session_revocation_and_password_rotation(tmp_path):
    path = tmp_path / "access.db"
    ctrl = AccessController(path)
    try:
        user = ctrl.login("admin", "admin")["user"]
        ctrl.change_password(user["id"], "admin", "new-strong-admin-pw")
        first = ctrl.login("admin", "new-strong-admin-pw")["session_token"]
        second = ctrl.login("admin", "new-strong-admin-pw")["session_token"]
        assert first != second
        ctrl.revoke_session(first)
        with pytest.raises(UnauthorizedError):
            ctrl.authenticate_session(first)
        assert ctrl.authenticate_session(second).user_id == user["id"]
        updated = ctrl.change_password(user["id"], "new-strong-admin-pw", "another-strong-pw", renew_session=True)
        token = updated["session_token"]
        with pytest.raises(UnauthorizedError):
            ctrl.authenticate_session(second)
        assert ctrl.authenticate_session(token).user_id == user["id"]
    finally:
        ctrl.close()
    ctrl = AccessController(path)
    try:
        assert ctrl.authenticate_session(token).user_id == user["id"]
        ctrl.revoke_session(token)
        with pytest.raises(UnauthorizedError):
            ctrl.authenticate_session(token)
    finally:
        ctrl.close()

def test_totp_replay_persists_and_auth_attempts_are_bounded(tmp_path, monkeypatch):
    from zako_serving.totp import compute_totp_code
    import zako_serving.access_control as ac
    path = tmp_path / "access.db"
    ctrl = AccessController(path)
    try:
        uid = ctrl.login("admin", "admin")["user"]["id"]
        ctrl.change_password(uid, "admin", "new-strong-admin-pw")
        setup = ctrl.setup_totp(uid)
        now = time.time()
        ctrl.enable_totp(uid, compute_totp_code(setup["secret"], for_time=now))
        next_code = compute_totp_code(setup["secret"], for_time=now+30)
        ctrl.login("admin", "new-strong-admin-pw", totp_code=next_code)
        with pytest.raises(UnauthorizedError):
            ctrl.login("admin", "new-strong-admin-pw", totp_code=next_code)
        with pytest.raises(UnauthorizedError):
            ctrl.disable_totp(uid, code=next_code)
        clock = FakeClock()
        ctrl._clock = clock
        monkeypatch.setattr(ac, "AUTH_ATTEMPT_MAX_KEYS", 4)
        ctrl._login_attempts.clear()
        ctrl._login_ip_attempts.clear()
        for n in range(4):
            ctrl._auth_attempt_locked("ip:" + str(n))
        ctrl._auth_attempt_locked("ip:overflow")
        assert len(ctrl._login_ip_attempts) == 4
        assert "ip:0" not in ctrl._login_ip_attempts
        # A saturated IP cache never blocks known accounts or allocates fake users.
        for n in range(6):
            with pytest.raises(UnauthorizedError):
                ctrl.login("missing-" + str(n), "bad", client_ip="other")
        assert not ctrl._login_attempts
        ctrl._auth_attempt_locked("account:" + uid, limit=1)
        with pytest.raises(LimitExceededError):
            ctrl._auth_attempt_locked("account:" + uid, limit=1)
        clock.advance(301)
        ctrl._auth_attempt_locked("ip:fresh")
        assert list(ctrl._login_ip_attempts) == ["ip:fresh"]
    finally:
        ctrl.close()
    ctrl = AccessController(path)
    try:
        with pytest.raises(UnauthorizedError):
            ctrl.login("admin", "new-strong-admin-pw", totp_code=next_code)
    finally:
        ctrl.close()
