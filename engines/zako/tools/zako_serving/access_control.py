"""User-Based Access Control (RBAC, API keys, quotas, rate limits, SQLite persistence) for zako_serving."""
from __future__ import annotations

import base64
import collections
import dataclasses
import hashlib
import hmac
import importlib
import json
import math
import os
import pathlib
import secrets
import sqlite3
import threading
import time
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from .model_configs import (
    DEFAULT_MODEL_PRESETS,
    KV_BYTES_PER_ELEM,
    calculate_model_resources,
)
from zako_serving.totp import (
    build_otpauth_uri,
    generate_qr_svg_data_uri,
    generate_totp_secret,
    compute_totp_code,
)

_key_policies = importlib.import_module(".key_policies", __package__ or "zako_serving")

__all__ = [
    "DEFAULT_USER_PASSWORD",
    "DEFAULT_ADMIN_PASSWORD",
    "SESSION_COOKIE_NAME",
    "DEFAULT_USAGE_FLUSH_INTERVAL_S",
    "calculate_model_resources",
    "AccessControlError",
    "UnauthorizedError",
    "ForbiddenError",
    "QuotaExceededError",
    "LimitExceededError",
    "GlobalSettings",
    "AuthContext",
    "RequestLease",
    "AccessController",
]

DEFAULT_USER_PASSWORD = "zako666"
DEFAULT_ADMIN_PASSWORD = "admin"
_LEGACY_DEFAULT_ADMIN_PASSWORDS: tuple[str, ...] = (
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_USER_PASSWORD,
)
SESSION_COOKIE_NAME = "zako_session"
DEFAULT_SESSION_TTL_S = 86400 * 7
DEFAULT_USAGE_FLUSH_INTERVAL_S: float = 10.0
DEFAULT_MAX_KEYS_PER_USER = 10
LOGIN_RATE_LIMIT_MAX = 10
LOGIN_RATE_LIMIT_WINDOW_S = 300.0
AUTH_ATTEMPT_MAX_KEYS = 4096  # Maximum tracked source addresses; not a global admission gate.
_SESSION_SECRET_KEY = "_session_secret"

_VALID_ROLES = frozenset({"super_admin", "admin", "user"})
_ADMIN_ROLES = frozenset({"super_admin", "admin"})
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV = frozenset({"0", "false", "no", "off"})

_SETTINGS_INT_FIELDS = frozenset(
    {
        "max_users",
        "default_max_ctx",
        "default_max_tokens",
        "default_max_rpm",
        "default_max_concurrent",
        "global_max_concurrent",
    }
)
_SETTINGS_BOOL_FIELDS = frozenset({"auth_enabled"})
_SETTINGS_ALL_FIELDS = _SETTINGS_INT_FIELDS | _SETTINGS_BOOL_FIELDS

_USER_LIMIT_FIELDS = frozenset({"max_ctx", "max_tokens", "max_rpm", "max_concurrent"})
_USER_PATCH_FIELDS = _USER_LIMIT_FIELDS | frozenset({"username", "email", "role", "enabled", "allowed_models", "must_change_password"})


class AccessControlError(Exception):
    """Base exception for access control, quota, and RBAC errors."""

    http_status: int = 500
    error_code: str = "access_control_error"

    def __init__(
        self,
        message: str,
        *,
        http_status: int | None = None,
        error_code: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        if http_status is not None:
            self.http_status = http_status
        if error_code is not None:
            self.error_code = error_code
        self.message = message
        self.retry_after = retry_after

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "message": self.message,
            "type": self.error_code,
            "code": self.error_code,
        }
        if self.retry_after is not None:
            payload["retry_after"] = round(self.retry_after, 3)
        return {"error": payload}


class UnauthorizedError(AccessControlError):
    """Raised when credentials are missing, invalid, revoked, or expired (HTTP 401)."""

    http_status: int = 401
    error_code: str = "unauthorized"


class ForbiddenError(AccessControlError):
    """Raised when an authenticated principal lacks permission (HTTP 403)."""

    http_status: int = 403
    error_code: str = "forbidden"


class QuotaExceededError(AccessControlError):
    """Raised when RPM or concurrency quotas are exceeded (HTTP 429)."""

    http_status: int = 429
    error_code: str = "rate_limit_exceeded"


class LimitExceededError(AccessControlError):
    """Raised when hard capacity or context limits are exceeded (HTTP 400)."""

    http_status: int = 400
    error_code: str = "context_length_exceeded"


@dataclasses.dataclass
class GlobalSettings:
    """Global access-control defaults and limits."""

    auth_enabled: bool = False
    max_users: int = 64
    default_max_ctx: int = 131072
    default_max_tokens: int = 32768
    default_max_rpm: int = 60
    default_max_concurrent: int = 4
    global_max_concurrent: int = 16

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class AuthContext:
    """Resolved identity and effective per-request limits for an authenticated call."""

    user_id: str
    username: str
    role: str
    key_id: str
    eff_max_ctx: int
    eff_max_tokens: int
    eff_max_rpm: int
    eff_max_concurrent: int
    allowed_models: list[str]
    email: str | None = None
    must_change_password: bool = False
    auth_method: str = "api_key"
    policy: dict[str, Any] | None = None
    total_tokens_used: int = 0


@dataclasses.dataclass
class RequestLease:
    """Active request concurrency lease; idempotently releases slot and records token usage."""

    ctx: AuthContext
    clamped_max_tokens: int
    eff_max_ctx: int
    model: str = ""
    _on_release: Callable[[int, int, bool, float, str], None] | None = dataclasses.field(
        default=None, repr=False, compare=False
    )
    _released: bool = dataclasses.field(default=False, init=False, repr=False, compare=False)
    _lock: threading.Lock = dataclasses.field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def release(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        *,
        error: bool = False,
        latency_ms: float = 0.0,
        model: str | None = None,
    ) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        if self._on_release is not None:
            eff_model = (model if model is not None else self.model) or ""
            self._on_release(
                max(0, int(prompt_tokens)),
                max(0, int(completion_tokens)),
                bool(error),
                max(0.0, float(latency_ms)),
                eff_model,
            )

    def __enter__(self) -> RequestLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def _hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _make_key_prefix(raw_key: str) -> str:
    return f"{raw_key[:14]}..."


def _generate_raw_key(prefix: str = "zako_") -> str:
    return f"{prefix}{secrets.token_hex(16)}"


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise AccessControlError(
            f"Field '{name}' must be a positive integer",
            http_status=400,
            error_code="invalid_request",
        )
    return value


def _validate_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise AccessControlError(
            f"Field '{name}' must be a boolean",
            http_status=400,
            error_code="invalid_request",
        )
    return value


def _validate_allowed_models(value: Any) -> list[str]:
    if value is None:
        return ["*"]
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise AccessControlError(
            "Field 'allowed_models' must be a list of non-empty strings",
            http_status=400,
            error_code="invalid_request",
        )
    return [item.strip() for item in value]



def _hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored: str | None) -> bool:
    if not stored or not isinstance(stored, str):
        return False
    parts = stored.split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    try:
        salt = bytes.fromhex(parts[1])
        expected = bytes.fromhex(parts[2])
    except ValueError:
        return False
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=len(expected))
    return hmac.compare_digest(dk, expected)


def _is_default_admin_password(stored_hash: str | None) -> bool:
    if not stored_hash:
        return False
    return any(
        _verify_password(candidate, stored_hash)
        for candidate in _LEGACY_DEFAULT_ADMIN_PASSWORDS
    )


def _validate_email(email: Any) -> str | None:
    if email is None:
        return None
    if not isinstance(email, str):
        raise AccessControlError(
            "email must be a string",
            http_status=400,
            error_code="invalid_request",
        )
    cleaned = email.strip().lower()
    if not cleaned:
        return None
    if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1] or len(cleaned) > 254:
        raise AccessControlError(
            "Invalid email address",
            http_status=400,
            error_code="invalid_request",
        )
    return cleaned


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _sign_session_token(secret: bytes, payload: dict[str, Any]) -> str:
    body = _b64u_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = _b64u_encode(hmac.new(secret, body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def _verify_session_token(secret: bytes, token: str | None) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    parts = token.split(".", 1)
    if len(parts) != 2:
        return None
    body, sig = parts
    expected_sig = _b64u_encode(hmac.new(secret, body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected_sig):
        return None
    try:
        data = json.loads(_b64u_decode(body).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    exp = data.get("exp")
    if not isinstance(exp, (int, float)) or time.time() >= float(exp):
        return None
    return data


class AccessController:
    """Thread-safe RBAC, API key manager, quota enforcer, and SQLite persistence layer."""

    def __init__(
        self,
        db_path: str | pathlib.Path | None = None,
        *,
        require_auth: bool | None = None,
        bootstrap_admin_key: str | None = None,
        no_nvme_writes: bool | None = None,
        flush_interval_s: float = DEFAULT_USAGE_FLUSH_INTERVAL_S,
        flush_on_close: bool = True,
        session_ttl_s: int = DEFAULT_SESSION_TTL_S,
        max_keys_per_user: int = DEFAULT_MAX_KEYS_PER_USER,
    ) -> None:
        self._lock = threading.RLock()
        self._clock: Callable[[], float] = time.monotonic
        self._active_per_user: dict[str, int] = {}
        self._active_global: int = 0
        self._rpm_windows: dict[str, collections.deque[float]] = {}
        self._login_attempts: dict[str, collections.deque[float]] = {}
        self._login_ip_attempts: collections.OrderedDict[str, collections.deque[float]] = collections.OrderedDict()
        self._user_usage_ram: dict[str, dict[str, Any]] = {}
        self._key_usage_ram: dict[str, dict[str, Any]] = {}
        self._model_usage_ram: dict[tuple[str, str], dict[str, Any]] = {}
        self._flush_interval_s = max(0.0, float(flush_interval_s))
        self._flush_on_close = bool(flush_on_close)
        self._session_ttl_s = max(60, int(session_ttl_s))
        self._max_keys_per_user = max(1, int(max_keys_per_user))
        self._flush_stop = threading.Event()
        self._flush_thread: threading.Thread | None = None
        self._closed = False
        if no_nvme_writes is not None:
            self._no_nvme_writes = bool(no_nvme_writes)
        else:
            env_nvme = os.environ.get("ZAKO_NO_NVME_WRITES")
            self._no_nvme_writes = not (
                env_nvme is not None and env_nvme.strip().lower() in _FALSY_ENV
            )
        self.bootstrap_admin_key: str | None = None
        self._session_secret: bytes = b""

        if db_path is None:
            resolved = pathlib.Path.home() / ".config" / "zako" / "access.db"
            self._is_memory = False
            self._db_target = str(resolved)
        elif str(db_path) == ":memory:":
            self._is_memory = True
            self._db_target = ":memory:"
        else:
            resolved = pathlib.Path(db_path).expanduser()
            self._is_memory = False
            self._db_target = str(resolved)

        if not self._is_memory:
            db_file = pathlib.Path(self._db_target)
            parent = db_file.parent
            parent_existed = parent.exists()
            parent.mkdir(parents=True, exist_ok=True)
            if not parent_existed:
                try:
                    os.chmod(parent, 0o700)
                except OSError:
                    pass

        if not self._is_memory:
            # SQLite derives WAL/SHM mode from the database; create it privately before opening.
            fd = os.open(self._db_target, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
            for suffix in ("-wal", "-shm"):
                sidecar = pathlib.Path(self._db_target + suffix)
                if sidecar.exists():
                    os.chmod(sidecar, 0o600)

        self._conn = sqlite3.connect(self._db_target, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA temp_store = MEMORY")

        with self._lock:
            self._init_db()
            self._apply_init_auth_override(require_auth)
            self._bootstrap_admin(bootstrap_admin_key)

        if self._flush_interval_s > 0.0:
            self._start_flush_thread()

    def _start_flush_thread(self) -> None:
        def _loop() -> None:
            while not self._flush_stop.wait(self._flush_interval_s):
                try:
                    self.flush_usage_to_db()
                except Exception:
                    pass

        self._flush_thread = threading.Thread(
            target=_loop, name="zako-usage-flusher", daemon=True
        )
        self._flush_thread.start()

    def close(self) -> None:
        self._flush_stop.set()
        t = self._flush_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        with self._lock:
            if self._closed:
                return
            if self._flush_on_close:
                try:
                    self.flush_usage_to_db()
                except Exception:
                    pass
            self._closed = True
            self._conn.close()

    def __enter__(self) -> AccessController:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _init_db(self) -> None:
        self._conn.execute("PRAGMA foreign_keys = ON")
        if not self._is_memory:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")

        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL DEFAULT 'user',
                enabled INTEGER NOT NULL DEFAULT 1,
                max_ctx INTEGER,
                max_tokens INTEGER,
                max_rpm INTEGER,
                max_concurrent INTEGER,
                allowed_models TEXT NOT NULL DEFAULT '["*"]',
                total_requests INTEGER NOT NULL DEFAULT 0,
                total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                total_completion_tokens INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                last_seen_at REAL
            );

            CREATE TABLE IF NOT EXISTS api_keys (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name TEXT NOT NULL DEFAULT 'default',
                key_hash TEXT NOT NULL UNIQUE,
                key_prefix TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at REAL NOT NULL,
                expires_at REAL,
                last_used_at REAL,
                total_requests INTEGER NOT NULL DEFAULT 0,
                policy_json TEXT
            );

            CREATE TABLE IF NOT EXISTS usage_by_model (
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                model TEXT NOT NULL,
                total_requests INTEGER NOT NULL DEFAULT 0,
                total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                total_completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_errors INTEGER NOT NULL DEFAULT 0,
                total_latency_ms REAL NOT NULL DEFAULT 0.0,
                max_latency_ms REAL NOT NULL DEFAULT 0.0,
                last_used_at REAL,
                PRIMARY KEY (user_id, model)
            );

            CREATE INDEX IF NOT EXISTS idx_api_keys_user_id ON api_keys(user_id);
            CREATE INDEX IF NOT EXISTS idx_api_keys_key_hash ON api_keys(key_hash);
            CREATE INDEX IF NOT EXISTS idx_usage_by_model_user_id ON usage_by_model(user_id);

            CREATE TABLE IF NOT EXISTS model_configs (
                model_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                track TEXT NOT NULL DEFAULT 'auto',
                quant TEXT NOT NULL DEFAULT 'q4_k_xl',
                tier TEXT NOT NULL DEFAULT 'auto',
                max_ctx INTEGER NOT NULL DEFAULT 32768,
                max_tokens INTEGER NOT NULL DEFAULT 32768,
                max_slots INTEGER NOT NULL DEFAULT 1,
                kv_mode TEXT NOT NULL DEFAULT 'int8',
                weights_gib REAL NOT NULL DEFAULT 18.0,
                num_layers INTEGER NOT NULL DEFAULT 40,
                num_kv_heads INTEGER NOT NULL DEFAULT 4,
                head_dim INTEGER NOT NULL DEFAULT 256,
                dflash_gib REAL NOT NULL DEFAULT 0.45,
                runtime_overhead_gib REAL NOT NULL DEFAULT 1.2,
                rpm_limit INTEGER,
                tpm_limit INTEGER,
                enabled INTEGER NOT NULL DEFAULT 1,
                keep_hot INTEGER NOT NULL DEFAULT 0,
                idle_timeout_sec INTEGER NOT NULL DEFAULT 300,
                notes TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL
            );
            """
        )

        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS sessions_user_idx ON sessions(user_id);
            CREATE INDEX IF NOT EXISTS sessions_expiry_idx ON sessions(expires_at);
        """)

        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS operator_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                actor_id TEXT NOT NULL,
                actor_name TEXT NOT NULL,
                method TEXT NOT NULL,
                route TEXT NOT NULL,
                status INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS node_policies (
                node_name TEXT PRIMARY KEY,
                hold INTEGER NOT NULL DEFAULT 0,
                weight REAL,
                concurrency_cap INTEGER,
                max_memory_gib REAL,
                url TEXT,
                tier TEXT,
                max_ctx INTEGER,
                max_concurrent INTEGER,
                draining INTEGER,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                event_type TEXT NOT NULL,
                actor_id TEXT NOT NULL DEFAULT '',
                actor_name TEXT NOT NULL DEFAULT '',
                target_type TEXT NOT NULL DEFAULT '',
                target_id TEXT NOT NULL DEFAULT '',
                details TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS audit_events_type_idx ON audit_events(event_type);
            CREATE TABLE IF NOT EXISTS routing_groups (
                name TEXT PRIMARY KEY,
                members_json TEXT NOT NULL,
                strategy TEXT NOT NULL DEFAULT 'priority',
                description TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL
            );
        """)

        np_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(node_policies)").fetchall()}
        for col_name, col_def in (
            ("max_memory_gib", "REAL"),
            ("url", "TEXT"),
            ("tier", "TEXT"),
            ("max_ctx", "INTEGER"),
            ("max_concurrent", "INTEGER"),
            ("draining", "INTEGER"),
        ):
            if col_name not in np_cols:
                self._conn.execute(f"ALTER TABLE node_policies ADD COLUMN {col_name} {col_def}")

        # Safe additive schema migrations for existing SQLite WAL databases.
        user_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(users)").fetchall()}
        for col_name, col_def in (
            ("email", "TEXT"),
            ("password_hash", "TEXT"),
            ("must_change_password", "INTEGER NOT NULL DEFAULT 0"),
            ("total_errors", "INTEGER NOT NULL DEFAULT 0"),
            ("total_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
            ("max_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
            ("totp_secret", "TEXT"),
            ("totp_enabled", "INTEGER NOT NULL DEFAULT 0"),
            ("totp_pending_secret", "TEXT"),
            ("totp_last_step", "INTEGER NOT NULL DEFAULT -1"),
        ):
            if col_name not in user_cols:
                self._conn.execute(f"ALTER TABLE users ADD COLUMN {col_name} {col_def}")
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_unique ON users(email) WHERE email IS NOT NULL"
        )


        key_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(api_keys)").fetchall()}
        for col_name, col_def in (
            ("total_prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("total_completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
            ("total_errors", "INTEGER NOT NULL DEFAULT 0"),
            ("total_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
            ("max_latency_ms", "REAL NOT NULL DEFAULT 0.0"),
            ("policy_json", "TEXT"),
        ):
            if col_name not in key_cols:
                self._conn.execute(f"ALTER TABLE api_keys ADD COLUMN {col_name} {col_def}")

        sec_row = self._conn.execute(
            "SELECT value FROM settings WHERE key = ?", (_SESSION_SECRET_KEY,)
        ).fetchone()
        if sec_row is None or not sec_row["value"]:
            env_sec = (os.environ.get("ZAKO_SESSION_SECRET") or "").strip()
            sec_hex = env_sec if env_sec else secrets.token_hex(32)
            self._conn.execute(
                "INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)",
                (_SESSION_SECRET_KEY, sec_hex),
            )
            self._session_secret = sec_hex.encode("utf-8")
        else:
            self._session_secret = str(sec_row["value"]).encode("utf-8")

        # Ensure default settings keys exist without overwriting existing values.
        defaults = GlobalSettings().to_dict()
        for key, value in defaults.items():
            self._conn.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                (key, json.dumps(value)),
            )

        # Seed default model configs only if the table is empty.
        mc_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(model_configs)").fetchall()}
        for col_name, col_def in (
            ("keep_hot", "INTEGER NOT NULL DEFAULT 0"),
            ("idle_timeout_sec", "INTEGER NOT NULL DEFAULT 300"),
        ):
            if col_name not in mc_cols:
                self._conn.execute(f"ALTER TABLE model_configs ADD COLUMN {col_name} {col_def}")

        mc_count = int(self._conn.execute("SELECT COUNT(*) FROM model_configs").fetchone()[0])
        if mc_count == 0:
            now_ts = time.time()
            presets_iter = (
                DEFAULT_MODEL_PRESETS.values()
                if isinstance(DEFAULT_MODEL_PRESETS, Mapping)
                else DEFAULT_MODEL_PRESETS
            )
            for preset in presets_iter:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO model_configs (
                        model_id, display_name, track, quant, tier,
                        max_ctx, max_tokens, max_slots, kv_mode,
                        weights_gib, num_layers, num_kv_heads, head_dim,
                        dflash_gib, runtime_overhead_gib, rpm_limit, tpm_limit,
                        enabled, keep_hot, idle_timeout_sec, notes, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        preset["model_id"],
                        preset.get("display_name", preset["model_id"]),
                        preset.get("track", "auto"),
                        preset.get("quant", "q4_k_xl"),
                        preset.get("tier", "auto"),
                        int(preset.get("max_ctx", 32768)),
                        int(preset.get("max_tokens", 32768)),
                        int(preset.get("max_slots", 1)),
                        preset.get("kv_mode", "int8"),
                        float(preset.get("weights_gib", 18.0)),
                        int(preset.get("num_layers", 40)),
                        int(preset.get("num_kv_heads", 4)),
                        int(preset.get("head_dim", 256)),
                        float(preset.get("dflash_gib", 0.45)),
                        float(preset.get("runtime_overhead_gib", 1.2)),
                        preset.get("rpm_limit"),
                        preset.get("tpm_limit"),
                        1 if preset.get("enabled", True) else 0,
                        1 if preset.get("keep_hot", False) else 0,
                        int(preset.get("idle_timeout_sec", 300)),
                        str(preset.get("notes", "")),
                        float(preset.get("updated_at", now_ts)),
                    ),
                )
        self._conn.commit()

    def _apply_init_auth_override(self, require_auth: bool | None) -> None:
        if require_auth is not None:
            self._set_setting_value("auth_enabled", bool(require_auth))
            return
        env_val = os.environ.get("ZAKO_AUTH_ENABLED")
        if env_val is not None:
            normalized = env_val.strip().lower()
            if normalized in _TRUTHY_ENV:
                self._set_setting_value("auth_enabled", True)
            elif normalized in _FALSY_ENV:
                self._set_setting_value("auth_enabled", False)

    def _set_setting_value(self, key: str, value: Any) -> None:
        self._conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)),
        )
        self._conn.commit()

    def _bootstrap_admin(self, bootstrap_admin_key: str | None) -> None:
        env_pw = (os.environ.get("ZAKO_ADMIN_PASSWORD") or "").strip()
        raw_key = (bootstrap_admin_key or os.environ.get("ZAKO_ADMIN_KEY") or "").strip()
        admin_pw = env_pw or DEFAULT_ADMIN_PASSWORD
        must_change = 0 if env_pw else 1
        row = self._conn.execute(
            """
            SELECT id, username, role, password_hash, must_change_password
            FROM users
            WHERE role IN ('super_admin', 'admin')
            ORDER BY
                CASE WHEN role = 'super_admin' THEN 0 ELSE 1 END,
                CASE WHEN LOWER(username) = 'admin' THEN 0 ELSE 1 END,
                created_at ASC,
                id ASC
            LIMIT 1
            """
        ).fetchone()
        if row is not None:
            updates: dict[str, Any] = {}
            if row["role"] != "super_admin":
                updates["role"] = "super_admin"
            pw_hash = row["password_hash"]
            if not pw_hash:
                updates["password_hash"] = _hash_password(admin_pw)
                updates["must_change_password"] = must_change
            elif _is_default_admin_password(pw_hash):
                if env_pw:
                    if not _verify_password(env_pw, pw_hash) or bool(row["must_change_password"]):
                        updates["password_hash"] = _hash_password(env_pw)
                        updates["must_change_password"] = 0
                elif not bool(row["must_change_password"]):
                    updates["must_change_password"] = 1
            if updates:
                set_clause = ", ".join(f"{col} = ?" for col in updates)
                self._conn.execute(
                    f"UPDATE users SET {set_clause} WHERE id = ?",
                    (*updates.values(), row["id"]),
                )
                self._conn.commit()
            self.bootstrap_admin_key = None
            return

        now = time.time()
        user_id = f"usr_{secrets.token_hex(8)}"
        self._conn.execute(
            """
            INSERT INTO users (
                id, username, email, password_hash, must_change_password,
                role, enabled, max_ctx, max_tokens, max_rpm,
                max_concurrent, allowed_models, total_requests,
                total_prompt_tokens, total_completion_tokens, created_at, last_seen_at
            ) VALUES (?, 'admin', 'admin@local', ?, ?, 'super_admin', 1, NULL, NULL, NULL, NULL, '["*"]', 0, 0, 0, ?, NULL)
            """,
            (user_id, _hash_password(admin_pw), must_change, now),
        )

        if raw_key:
            key_id = f"key_{secrets.token_hex(8)}"
            self._conn.execute(
                """
                INSERT INTO api_keys (
                    id, user_id, name, key_hash, key_prefix, enabled,
                    created_at, expires_at, last_used_at, total_requests
                ) VALUES (?, ?, 'bootstrap-admin', ?, ?, 1, ?, NULL, NULL, 0)
                """,
                (key_id, user_id, _hash_api_key(raw_key), _make_key_prefix(raw_key), now),
            )
            self.bootstrap_admin_key = raw_key
        else:
            self.bootstrap_admin_key = None
        self._conn.commit()

    def _load_settings(self) -> GlobalSettings:
        rows = self._conn.execute("SELECT key, value FROM settings").fetchall()
        data = GlobalSettings().to_dict()
        for row in rows:
            key = row["key"]
            if key in data:
                try:
                    data[key] = json.loads(row["value"])
                except json.JSONDecodeError:
                    pass
        return GlobalSettings(**data)

    # ------------------------------------------------------------------
    # Authentication & Enforcement
    # ------------------------------------------------------------------

    def is_auth_enabled(self) -> bool:
        with self._lock:
            return self._load_settings().auth_enabled

    @staticmethod
    def extract_bearer_token(headers: Mapping[str, str]) -> str | None:
        auth_header: str | None = None
        api_key_header: str | None = None
        for name, value in headers.items():
            lower = name.lower()
            if lower == "authorization":
                auth_header = value
            elif lower == "x-api-key":
                api_key_header = value

        if auth_header:
            stripped = auth_header.strip()
            if len(stripped) > 7 and stripped[:7].lower() == "bearer ":
                token = stripped[7:].strip()
                if token:
                    return token
        if api_key_header:
            token = api_key_header.strip()
            if token:
                return token
        return None

    @staticmethod
    def extract_session_cookie(headers: Mapping[str, str]) -> str | None:
        raw_cookie = None
        for k, v in headers.items():
            if k.lower() == "cookie":
                raw_cookie = v
                break
        if not raw_cookie:
            return None
        for part in raw_cookie.split(";"):
            item = part.strip()
            if "=" in item:
                cname, cval = item.split("=", 1)
                if cname.strip() == SESSION_COOKIE_NAME:
                    val = cval.strip()
                    return val or None
        return None

    def build_session_cookie_header(self, token: str, *, secure: bool = False) -> str:
        parts = [
            f"{SESSION_COOKIE_NAME}={token}",
            "Path=/",
            "HttpOnly",
            "SameSite=Strict",
            f"Max-Age={self._session_ttl_s}",
        ]
        if secure:
            parts.append("Secure")
        return "; ".join(parts)

    @staticmethod
    def build_clear_session_cookie_header(*, secure: bool = False) -> str:
        parts = [
            f"{SESSION_COOKIE_NAME}=",
            "Path=/",
            "HttpOnly",
            "SameSite=Strict",
            "Max-Age=0",
        ]
        if secure:
            parts.append("Secure")
        return "; ".join(parts)

    def _build_auth_context_from_user_row(
        self,
        row: sqlite3.Row,
        *,
        key_id: str,
        auth_method: str,
        policy: dict[str, Any] | None = None,
        total_tokens_used: int = 0,
    ) -> AuthContext:
        settings = self._load_settings()
        eff_max_ctx = row["max_ctx"] if row["max_ctx"] is not None else settings.default_max_ctx
        eff_max_tokens = (
            row["max_tokens"] if row["max_tokens"] is not None else settings.default_max_tokens
        )
        eff_max_rpm = row["max_rpm"] if row["max_rpm"] is not None else settings.default_max_rpm
        eff_max_concurrent = (
            row["max_concurrent"]
            if row["max_concurrent"] is not None
            else settings.default_max_concurrent
        )
        try:
            allowed_models = json.loads(row["allowed_models"])
        except (TypeError, json.JSONDecodeError):
            allowed_models = ["*"]
        return AuthContext(
            user_id=row["user_id"],
            username=row["username"],
            email=row["email"],
            role=row["role"],
            key_id=key_id,
            eff_max_ctx=eff_max_ctx,
            eff_max_tokens=eff_max_tokens,
            eff_max_rpm=eff_max_rpm,
            eff_max_concurrent=eff_max_concurrent,
            allowed_models=list(allowed_models),
            must_change_password=bool(row["must_change_password"]),
            auth_method=auth_method,
            policy=policy,
            total_tokens_used=max(0, int(total_tokens_used)),
        )

    @staticmethod
    def _parse_policy_json(raw: Any) -> dict[str, Any] | None:
        if raw is None or not isinstance(raw, str) or not raw.strip():
            return None
        try:
            parsed = _key_policies.policy_from_json(raw)
            return _key_policies.policy_to_dict(parsed)
        except ValueError:
            return None

    def authenticate(
        self,
        token: str | None,
        *,
        require_admin: bool = False,
        require_super_admin: bool = False,
        allow_password_change_pending: bool = False,
    ) -> AuthContext:
        if not token or not isinstance(token, str) or not token.strip():
            raise UnauthorizedError("Missing API key")

        candidate_hash = _hash_api_key(token.strip())
        now = time.time()

        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    k.id AS key_id,
                    k.name AS key_name,
                    k.key_hash AS key_hash,
                    k.enabled AS key_enabled,
                    k.expires_at AS key_expires_at,
                    k.policy_json AS key_policy_json,
                    k.total_prompt_tokens AS key_prompt_tokens,
                    k.total_completion_tokens AS key_completion_tokens,
                    u.id AS user_id,
                    u.username AS username,
                    u.email AS email,
                    u.must_change_password AS must_change_password,
                    u.role AS role,
                    u.enabled AS user_enabled,
                    u.max_ctx AS max_ctx,
                    u.max_tokens AS max_tokens,
                    u.max_rpm AS max_rpm,
                    u.max_concurrent AS max_concurrent,
                    u.allowed_models AS allowed_models
                FROM api_keys k
                JOIN users u ON u.id = k.user_id
                WHERE k.key_hash = ?
                """,
                (candidate_hash,),
            ).fetchone()

            if row is None or not hmac.compare_digest(row["key_hash"], candidate_hash):
                raise UnauthorizedError("Invalid API key")

            if not bool(row["key_enabled"]):
                raise UnauthorizedError("API key has been revoked or disabled")

            expires_at = row["key_expires_at"]
            if expires_at is not None and now >= float(expires_at):
                raise UnauthorizedError("API key has expired")

            if not bool(row["user_enabled"]):
                raise ForbiddenError("User account is disabled")

            if require_super_admin and row["role"] != "super_admin":
                raise ForbiddenError("Super admin role required", error_code="super_admin_required")

            if require_admin and row["role"] not in _ADMIN_ROLES:
                raise ForbiddenError("Admin role required")

            is_bootstrap_key = (
                row["key_name"] == "bootstrap-admin" and row["role"] in _ADMIN_ROLES
            )
            if (
                bool(row["must_change_password"])
                and not allow_password_change_pending
                and not is_bootstrap_key
            ):
                raise ForbiddenError(
                    "Password change required before using this account",
                    error_code="password_change_required",
                )

            key_id = row["key_id"]
            parsed_policy = self._parse_policy_json(row["key_policy_json"])
            total_tokens_used = int(row["key_prompt_tokens"] or 0) + int(
                row["key_completion_tokens"] or 0
            )
            ram = self._key_usage_ram.get(key_id)
            if ram is not None:
                total_tokens_used += int(ram.get("total_prompt_tokens", 0)) + int(
                    ram.get("total_completion_tokens", 0)
                )

            return self._build_auth_context_from_user_row(
                row,
                key_id=key_id,
                auth_method="api_key",
                policy=parsed_policy,
                total_tokens_used=total_tokens_used,
            )

    verify_api_key = authenticate

    def authenticate_session(
        self,
        token: str | None,
        *,
        require_admin: bool = False,
        require_super_admin: bool = False,
        allow_password_change_pending: bool = False,
    ) -> AuthContext:
        if not token:
            raise UnauthorizedError("Missing session")
        payload = _verify_session_token(self._session_secret, token)
        if payload is None or not payload.get("uid"):
            raise UnauthorizedError("Invalid or expired session")

        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    id AS user_id,
                    username,
                    email,
                    must_change_password,
                    role,
                    enabled AS user_enabled,
                    max_ctx,
                    max_tokens,
                    max_rpm,
                    max_concurrent,
                    allowed_models
                FROM users
                WHERE id = ?
                """,
                (payload["uid"],),
            ).fetchone()
            if row is None:
                raise UnauthorizedError("Session user not found")
            sid = payload.get("sid")
            if not isinstance(sid, str) or not self._conn.execute(
                "SELECT 1 FROM sessions WHERE id = ? AND user_id = ? AND expires_at > ?",
                (sid, payload["uid"], int(time.time())),
            ).fetchone():
                raise UnauthorizedError("Session revoked or expired")
            if not bool(row["user_enabled"]):
                raise ForbiddenError("User account is disabled")
            if require_super_admin and row["role"] != "super_admin":
                raise ForbiddenError("Super admin role required", error_code="super_admin_required")
            if require_admin and row["role"] not in _ADMIN_ROLES:
                raise ForbiddenError("Admin role required")
            if bool(row["must_change_password"]) and not allow_password_change_pending:
                raise ForbiddenError(
                    "Password change required before using this account",
                    error_code="password_change_required",
                )
            return self._build_auth_context_from_user_row(
                row, key_id="", auth_method="session"
            )

    def authenticate_request(
        self,
        headers: Mapping[str, str],
        *,
        require_admin: bool = False,
        require_super_admin: bool = False,
        allow_password_change_pending: bool = False,
    ) -> AuthContext:
        bearer = self.extract_bearer_token(headers)
        if bearer:
            return self.authenticate(
                bearer,
                require_admin=require_admin,
                require_super_admin=require_super_admin,
                allow_password_change_pending=allow_password_change_pending,
            )
        cookie_tok = self.extract_session_cookie(headers)
        if cookie_tok:
            return self.authenticate_session(
                cookie_tok,
                require_admin=require_admin,
                require_super_admin=require_super_admin,
                allow_password_change_pending=allow_password_change_pending,
            )
        raise UnauthorizedError("Authentication required")

    @staticmethod
    def require_super_admin(
        actor: str | AuthContext | None,
        message: str = "Super admin role required",
    ) -> None:
        role = actor.role if isinstance(actor, AuthContext) else actor
        if role is not None and role != "super_admin":
            raise ForbiddenError(message, error_code="super_admin_required")

    def _issue_session_locked(self, user_id: str, role: str) -> str:
        now = int(time.time())
        sid = secrets.token_hex(32)
        expires = now + self._session_ttl_s
        self._conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        self._conn.execute(
            "INSERT INTO sessions(id, user_id, expires_at) VALUES (?, ?, ?)",
            (sid, user_id, expires),
        )
        return _sign_session_token(
            self._session_secret,
            {"uid": user_id, "role": role, "sid": sid, "iat": now, "exp": expires},
        )

    def revoke_session(self, token: str | None) -> None:
        payload = _verify_session_token(self._session_secret, token)
        if not payload or not isinstance(payload.get("sid"), str):
            return
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE id = ? AND user_id = ?",
                               (payload["sid"], payload.get("uid")))
            self._record_audit_locked(
                "auth.logout",
                actor_id=str(payload.get("uid") or ""),
                target_type="session",
                target_id=str(payload["sid"]),
            )
            self._conn.commit()

    def list_sessions(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            sql = """SELECT s.id, s.user_id, s.expires_at, u.username, u.role
                     FROM sessions s JOIN users u ON u.id = s.user_id
                     WHERE s.expires_at > ?"""
            args: list[Any] = [int(time.time())]
            if user_id is not None:
                sql += " AND s.user_id = ?"
                args.append(user_id)
            return [dict(r) for r in self._conn.execute(sql + " ORDER BY s.expires_at DESC", args)]

    def revoke_user_sessions(self, user_id: str) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            self._conn.commit()
            return cur.rowcount

    def revoke_session_by_id(self, session_id: str, user_id: str | None = None) -> bool:
        with self._lock:
            if user_id is None:
                cur = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            else:
                cur = self._conn.execute("DELETE FROM sessions WHERE id = ? AND user_id = ?",
                                         (session_id, user_id))
            self._conn.commit()
            return bool(cur.rowcount)

    def record_operator_event(self, actor: AuthContext, method: str, route: str, status: int) -> None:
        # Never persist request bodies, authorization headers, query strings, or credentials.
        with self._lock:
            self._conn.execute(
                "INSERT INTO operator_events(timestamp,actor_id,actor_name,method,route,status) VALUES (?,?,?,?,?,?)",
                (time.time(), actor.user_id, actor.username, method[:12], route[:512], status),
            )
            self._conn.execute("DELETE FROM operator_events WHERE id <= "
                               "(SELECT COALESCE(MAX(id),0)-10000 FROM operator_events)")
            self._conn.commit()

    def list_operator_events(self, limit: int = 100, before: int | None = None) -> list[dict[str, Any]]:
        limit = max(1, min(500, int(limit)))
        with self._lock:
            sql = "SELECT id,timestamp,actor_id,actor_name,method,route,status FROM operator_events"
            if before is None:
                rows = self._conn.execute(sql + " ORDER BY id DESC LIMIT ?", (limit,))
            else:
                rows = self._conn.execute(sql + " WHERE id < ? ORDER BY id DESC LIMIT ?", (before, limit))
            return [dict(r) for r in rows]

    def _record_audit_locked(
        self,
        event_type: str,
        *,
        actor_id: str = "",
        actor_name: str = "",
        target_type: str = "",
        target_id: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        self._conn.execute(
            """INSERT INTO audit_events(timestamp, event_type, actor_id, actor_name, target_type, target_id, details)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                time.time(),
                str(event_type),
                str(actor_id or ""),
                str(actor_name or ""),
                str(target_type or ""),
                str(target_id or ""),
                json.dumps(details or {}, ensure_ascii=False),
            ),
        )

    def record_audit_event(
        self,
        event_type: str,
        *,
        actor_id: str = "",
        actor_name: str = "",
        target_type: str = "",
        target_id: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._record_audit_locked(
                event_type,
                actor_id=actor_id,
                actor_name=actor_name,
                target_type=target_type,
                target_id=target_id,
                details=details,
            )
            self._conn.commit()

    def list_audit_events(
        self,
        limit: int = 100,
        before: int | None = None,
        event_type: str | None = None,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(500, int(limit)))
        with self._lock:
            clauses: list[str] = []
            args: list[Any] = []
            if before is not None:
                clauses.append("id < ?")
                args.append(int(before))
            if event_type:
                clauses.append("event_type = ?")
                args.append(str(event_type).strip())
            sql = (
                "SELECT id, timestamp, event_type, actor_id, actor_name, target_type, target_id, details "
                "FROM audit_events"
            )
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY id DESC LIMIT ?"
            args.append(limit)
            out: list[dict[str, Any]] = []
            for row in self._conn.execute(sql, args):
                item = dict(row)
                try:
                    item["details"] = json.loads(item["details"]) if item["details"] else {}
                except (TypeError, json.JSONDecodeError):
                    item["details"] = {}
                out.append(item)
            return out

    def list_node_policies(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                r["node_name"]: {
                    "hold": bool(r["hold"]),
                    "weight": r["weight"],
                    "concurrency_cap": r["concurrency_cap"],
                    "max_memory_gib": r["max_memory_gib"],
                    "url": r["url"],
                    "tier": r["tier"],
                    "max_ctx": r["max_ctx"],
                    "max_concurrent": r["max_concurrent"],
                    "draining": None if r["draining"] is None else bool(r["draining"]),
                    "updated_at": r["updated_at"],
                }
                for r in self._conn.execute("SELECT * FROM node_policies")
            }

    def set_node_policy(
        self,
        name: str,
        patch: dict[str, Any],
        *,
        strict_policy_bounds: bool = True,
        actor_id: str = "",
        actor_name: str = "",
        event_type: str = "policy.updated",
    ) -> dict[str, Any]:
        allowed_keys = {
            "hold",
            "weight",
            "concurrency_cap",
            "max_memory_gib",
            "url",
            "tier",
            "max_ctx",
            "max_concurrent",
            "draining",
        }
        if not patch or set(patch) - allowed_keys:
            raise AccessControlError(
                "Expected hold, weight, concurrency_cap, max_memory_gib, url, tier, max_ctx, max_concurrent or draining",
                http_status=400,
                error_code="invalid_node_policy",
            )
        normalized = dict(patch)
        if "hold" in normalized and not isinstance(normalized["hold"], bool):
            raise AccessControlError("hold must be boolean", http_status=400, error_code="invalid_node_policy")
        if "draining" in normalized and normalized["draining"] is not None and not isinstance(normalized["draining"], bool):
            raise AccessControlError("draining must be null or boolean", http_status=400, error_code="invalid_node_policy")
        if "weight" in normalized and normalized["weight"] is not None:
            raw_w = normalized["weight"]
            if strict_policy_bounds:
                if type(raw_w) is not int or not 1 <= raw_w <= 100:
                    raise AccessControlError(
                        "weight must be null or an integer 1..100",
                        http_status=400,
                        error_code="invalid_node_policy",
                    )
            else:
                if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)) or not math.isfinite(raw_w) or float(raw_w) <= 0.0:
                    raise AccessControlError(
                        "weight must be null or a positive number",
                        http_status=400,
                        error_code="invalid_node_policy",
                    )
                normalized["weight"] = int(raw_w) if type(raw_w) is int else float(raw_w)
        if "concurrency_cap" in normalized and normalized["concurrency_cap"] is not None:
            raw_cap = normalized["concurrency_cap"]
            if type(raw_cap) is not int or not 1 <= raw_cap <= 4096:
                raise AccessControlError(
                    "concurrency_cap must be null or an integer 1..4096",
                    http_status=400,
                    error_code="invalid_node_policy",
                )
        if "max_ctx" in normalized and normalized["max_ctx"] is not None:
            raw_ctx = normalized["max_ctx"]
            if isinstance(raw_ctx, bool) or not isinstance(raw_ctx, int) or raw_ctx <= 0:
                raise AccessControlError(
                    "max_ctx must be null or a positive integer",
                    http_status=400,
                    error_code="invalid_node_policy",
                )
        if "max_concurrent" in normalized and normalized["max_concurrent"] is not None:
            raw_mc = normalized["max_concurrent"]
            if isinstance(raw_mc, bool) or not isinstance(raw_mc, int) or raw_mc <= 0:
                raise AccessControlError(
                    "max_concurrent must be null or a positive integer",
                    http_status=400,
                    error_code="invalid_node_policy",
                )
        if "max_memory_gib" in normalized and normalized["max_memory_gib"] is not None:
            raw_mem = normalized["max_memory_gib"]
            if (
                isinstance(raw_mem, bool)
                or not isinstance(raw_mem, (int, float))
                or not math.isfinite(raw_mem)
                or float(raw_mem) < 0.0
                or (strict_policy_bounds and float(raw_mem) > 65536.0)
            ):
                raise AccessControlError(
                    "max_memory_gib must be null or a number 0..65536"
                    if strict_policy_bounds
                    else "max_memory_gib must be null or a non-negative number",
                    http_status=400,
                    error_code="invalid_node_policy",
                )
            normalized["max_memory_gib"] = float(raw_mem)
        if "url" in normalized and normalized["url"] is not None:
            raw_url = normalized["url"]
            if not isinstance(raw_url, str):
                raise AccessControlError("url must be null or a valid http/https URL", http_status=400, error_code="invalid_node_policy")
            clean_url = raw_url.strip().rstrip("/")
            parsed = urlsplit(clean_url)
            if not clean_url or any(ch.isspace() for ch in clean_url) or parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise AccessControlError("url must be null or a valid http/https URL", http_status=400, error_code="invalid_node_policy")
            normalized["url"] = clean_url
        if "tier" in normalized and normalized["tier"] is not None:
            raw_tier = normalized["tier"]
            if not isinstance(raw_tier, str) or raw_tier.strip().lower() not in ("fast", "capacity", "auto"):
                raise AccessControlError("tier must be null or one of fast, capacity, auto", http_status=400, error_code="invalid_node_policy")
            normalized["tier"] = raw_tier.strip().lower()
        with self._lock:
            old = self.list_node_policies().get(
                name,
                {
                    "hold": False,
                    "weight": None,
                    "concurrency_cap": None,
                    "max_memory_gib": None,
                    "url": None,
                    "tier": None,
                    "max_ctx": None,
                    "max_concurrent": None,
                    "draining": None,
                },
            )
            result = {**old, **normalized, "updated_at": time.time()}
            draining_db = None if result["draining"] is None else int(bool(result["draining"]))
            self._conn.execute(
                """INSERT INTO node_policies(
                    node_name,hold,weight,concurrency_cap,max_memory_gib,url,tier,max_ctx,max_concurrent,draining,updated_at
                )
                VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(node_name) DO UPDATE SET
                    hold=excluded.hold,
                    weight=excluded.weight,
                    concurrency_cap=excluded.concurrency_cap,
                    max_memory_gib=excluded.max_memory_gib,
                    url=excluded.url,
                    tier=excluded.tier,
                    max_ctx=excluded.max_ctx,
                    max_concurrent=excluded.max_concurrent,
                    draining=excluded.draining,
                    updated_at=excluded.updated_at""",
                (
                    name,
                    int(result["hold"]),
                    result["weight"],
                    result["concurrency_cap"],
                    result["max_memory_gib"],
                    result["url"],
                    result["tier"],
                    result["max_ctx"],
                    result["max_concurrent"],
                    draining_db,
                    result["updated_at"],
                ),
            )
            self._record_audit_locked(
                event_type,
                actor_id=actor_id,
                actor_name=actor_name,
                target_type="node",
                target_id=name,
                details=normalized,
            )
            self._conn.commit()
            return result

    def _auth_attempt_locked(self, key: str, *, limit: int = LOGIN_RATE_LIMIT_MAX) -> None:
        now = self._clock()
        cutoff = now - LOGIN_RATE_LIMIT_WINDOW_S
        # Only IP addresses have untrusted cardinality. Evict least-recently-used
        # sources rather than denying every new source or existing account.
        is_ip = key.startswith("ip:")
        windows = self._login_ip_attempts if is_ip else self._login_attempts
        for stale in [k for k, q in windows.items() if not q or q[-1] <= cutoff]:
            del windows[stale]
        if is_ip and key not in windows:
            while len(windows) >= AUTH_ATTEMPT_MAX_KEYS:
                self._login_ip_attempts.popitem(last=False)
        dq = windows.setdefault(key, collections.deque())
        if is_ip:
            self._login_ip_attempts.move_to_end(key)
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if len(dq) >= limit:
            raise LimitExceededError("Too many authentication attempts; try again later",
                                     error_code="login_rate_limited",
                                     retry_after=max(1.0, dq[0] + LOGIN_RATE_LIMIT_WINDOW_S - now))
        dq.append(now)

    @staticmethod
    def _matching_totp_step(secret: str, code: str) -> int | None:
        candidate = str(code).strip()
        if len(candidate) != 6 or not candidate.isascii() or not candidate.isdigit():
            return None
        current = int(time.time()) // 30
        match = None
        for step in range(current - 1, current + 2):
            if hmac.compare_digest(candidate, compute_totp_code(secret, for_time=step * 30)):
                match = step
        return match

    def _consume_totp_locked(self, user_id: str, secret: str | None, code: str) -> bool:
        step = self._matching_totp_step(secret, code) if secret else None
        if step is None:
            return False
        cur = self._conn.execute(
            "UPDATE users SET totp_last_step = ? WHERE id = ? AND totp_last_step < ?",
            (step, user_id, step),
        )
        if cur.rowcount:
            return True
        return False

    def login(
        self,
        identifier: str,
        password: str,
        *,
        client_ip: str = "",
        totp_code: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(identifier, str) or not identifier.strip():
            raise AccessControlError(
                "Username or email is required",
                http_status=400,
                error_code="invalid_request",
            )
        if not isinstance(password, str) or not password:
            raise AccessControlError(
                "Password is required",
                http_status=400,
                error_code="invalid_request",
            )
        clean_id = identifier.strip()
        if len(clean_id) > 320:
            raise UnauthorizedError("Invalid username/email or password")

        with self._lock:
            self._auth_attempt_locked("ip:" + str(client_ip or "local"), limit=60)
            row = self._conn.execute(
                """
                SELECT id, username, email, password_hash, must_change_password,
                       role, enabled, totp_secret, totp_enabled
                FROM users
                WHERE username = ? OR LOWER(email) = LOWER(?)
                LIMIT 1
                """,
                (clean_id, clean_id),
            ).fetchone()

            # Unknown usernames cannot allocate account limiter state.
            if row is None:
                raise UnauthorizedError("Invalid username/email or password")
            rate_key = "account:" + row["id"]
            self._auth_attempt_locked(rate_key)
            if not _verify_password(password, row["password_hash"]):
                raise UnauthorizedError("Invalid username/email or password")

            if not bool(row["enabled"]):
                raise ForbiddenError("User account is disabled")

            if bool(row["totp_enabled"]):
                if not totp_code or not str(totp_code).strip():
                    raise UnauthorizedError(
                        "TOTP 2FA code required",
                        error_code="totp_required",
                    )
                if not self._consume_totp_locked(row["id"], row["totp_secret"], str(totp_code)):
                    self._conn.rollback()
                    raise UnauthorizedError(
                        "Invalid TOTP 2FA code",
                        error_code="invalid_totp",
                    )

            self._login_attempts.pop(rate_key, None)
            session_token = self._issue_session_locked(row["id"], row["role"])
            self._record_audit_locked(
                "auth.login",
                actor_id=row["id"],
                actor_name=row["username"],
                target_type="user",
                target_id=row["id"],
                details={"client_ip": str(client_ip or "")},
            )
            self._conn.commit()
            user_dict = self._fetch_user_dict(row["id"])
            assert user_dict is not None
            return {
                "user": user_dict,
                "session_token": session_token,
                "must_change_password": bool(row["must_change_password"]),
            }

    def change_password(
        self,
        user_id: str,
        current_password: str,
        new_password: str,
        *,
        renew_session: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(current_password, str) or not current_password:
            raise AccessControlError(
                "current_password is required",
                http_status=400,
                error_code="invalid_request",
            )
        if not isinstance(new_password, str) or len(new_password) < 6:
            raise AccessControlError(
                "new_password must be at least 6 characters",
                http_status=400,
                error_code="invalid_request",
            )
        with self._lock:
            row = self._conn.execute(
                "SELECT id, role, password_hash, must_change_password FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )
            self._auth_attempt_locked("password:" + user_id)
            if not _verify_password(current_password, row["password_hash"]):
                raise UnauthorizedError("Current password is incorrect")
            if new_password == current_password or (
                bool(row["must_change_password"]) and new_password == DEFAULT_USER_PASSWORD
            ):
                raise AccessControlError(
                    "New password must differ from the current/default password",
                    http_status=400,
                    error_code="invalid_request",
                )
            self._conn.execute(
                "UPDATE users SET password_hash = ?, must_change_password = 0 WHERE id = ?",
                (_hash_password(new_password), user_id),
            )
            self._conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            token = self._issue_session_locked(user_id, row["role"]) if renew_session else None
            self._conn.commit()
            user_dict = self._fetch_user_dict(user_id)
            assert user_dict is not None
            if token is not None:
                user_dict["session_token"] = token
            return user_dict

    def change_admin_password(
        self,
        user_id: str,
        current_password: str,
        new_password: str,
        *,
        renew_session: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, role FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )
            if row["role"] not in _ADMIN_ROLES:
                raise ForbiddenError(
                    "Admin or super_admin role required",
                    error_code="admin_required",
                )
            return self.change_password(user_id, current_password, new_password, renew_session=renew_session)

    def setup_totp(self, user_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, username, email, totp_enabled FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )
            secret = generate_totp_secret()
            self._conn.execute(
                "UPDATE users SET totp_pending_secret = ? WHERE id = ?",
                (secret, user_id),
            )
            self._conn.commit()
            account_name = row["email"] or row["username"]
            uri = build_otpauth_uri(secret, account_name)
            qr_uri = generate_qr_svg_data_uri(uri)
            return {
                "secret": secret,
                "otpauth_uri": uri,
                "qr_svg_data_uri": qr_uri,
                "totp_enabled": bool(row["totp_enabled"]),
            }

    def enable_totp(self, user_id: str, code: str) -> dict[str, Any]:
        if not isinstance(code, str) or not code.strip():
            raise AccessControlError(
                "TOTP verification code is required",
                http_status=400,
                error_code="invalid_request",
            )
        with self._lock:
            row = self._conn.execute(
                "SELECT id, totp_pending_secret FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )
            self._auth_attempt_locked("2fa:" + user_id)
            pending = row["totp_pending_secret"]
            if not pending:
                raise AccessControlError(
                    "No pending TOTP setup found; call setup_totp first",
                    http_status=400,
                    error_code="totp_not_setup",
                )
            step = self._matching_totp_step(pending, code)
            if step is None:
                raise UnauthorizedError(
                    "Invalid TOTP verification code",
                    error_code="invalid_totp",
                )
            self._conn.execute(
                "UPDATE users SET totp_secret = totp_pending_secret, totp_pending_secret = NULL, totp_enabled = 1, totp_last_step = ? WHERE id = ?",
                (step, user_id),
            )
            self._conn.commit()
            user_dict = self._fetch_user_dict(user_id)
            assert user_dict is not None
            return user_dict

    def disable_totp(
        self,
        user_id: str,
        *,
        code: str | None = None,
        password: str | None = None,
        by_admin: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, password_hash, totp_secret, totp_enabled FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )
            if not by_admin:
                self._auth_attempt_locked("2fa:" + user_id)
                if code is not None:
                    if not self._consume_totp_locked(user_id, row["totp_secret"], str(code)):
                        self._conn.rollback()
                        raise UnauthorizedError(
                            "Invalid TOTP verification code",
                            error_code="invalid_totp",
                        )
                elif password is not None:
                    if not _verify_password(password, row["password_hash"]):
                        raise UnauthorizedError("Current password is incorrect")
                else:
                    raise AccessControlError(
                        "Either TOTP code or password is required to disable 2FA",
                        http_status=400,
                        error_code="invalid_request",
                    )
            self._conn.execute(
                "UPDATE users SET totp_secret = NULL, totp_pending_secret = NULL, totp_enabled = 0, totp_last_step = -1 WHERE id = ?",
                (user_id,),
            )
            self._conn.commit()
            user_dict = self._fetch_user_dict(user_id)
            assert user_dict is not None
            return user_dict

    def reset_user_password(
        self,
        user_id: str,
        new_password: str = DEFAULT_USER_PASSWORD,
        *,
        must_change_password: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(new_password, str) or len(new_password) < 6:
            raise AccessControlError(
                "new_password must be at least 6 characters",
                http_status=400,
                error_code="invalid_request",
            )
        with self._lock:
            cur = self._conn.execute(
                "UPDATE users SET password_hash = ?, must_change_password = ? WHERE id = ?",
                (_hash_password(new_password), 1 if must_change_password else 0, user_id),
            )
            self._conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            self._conn.commit()
            if cur.rowcount == 0:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )
            user_dict = self._fetch_user_dict(user_id)
            assert user_dict is not None
            return user_dict

    def _lookup_model_limits_locked(self, model: str) -> tuple[int | None, int | None]:
        raw = str(model or "").strip()
        if not raw:
            return None, None
        candidates = [raw]
        low = raw.lower()
        if "gemma" in low and "26b" in low:
            candidates.append("gemma-4-26b-a4b-it")
        elif "qwen4" in low and "35b" in low:
            candidates.append("qwen4-35b-a3b")
        for cand in candidates:
            row = self._conn.execute(
                "SELECT max_ctx, max_tokens FROM model_configs WHERE LOWER(model_id) = LOWER(?) LIMIT 1",
                (cand,),
            ).fetchone()
            if row is not None:
                return int(row["max_ctx"]), int(row["max_tokens"])
        return None, None

    def check_and_acquire(
        self,
        ctx: AuthContext,
        *,
        model: str = "",
        prompt_tokens_est: int = 0,
        requested_max_tokens: int | None = None,
    ) -> RequestLease:
        prompt_est = max(0, int(prompt_tokens_est))

        with self._lock:
            # 1. Model access check
            if "*" not in ctx.allowed_models:
                if not ctx.allowed_models or (model and model not in ctx.allowed_models):
                    raise ForbiddenError(
                        f"Model '{model}' is not permitted for user '{ctx.username}'"
                    )

            model_max_ctx, model_max_tokens = self._lookup_model_limits_locked(model)
            eff_max_ctx = min(ctx.eff_max_ctx, model_max_ctx) if model_max_ctx else ctx.eff_max_ctx
            eff_max_tokens = min(ctx.eff_max_tokens, model_max_tokens) if model_max_tokens else ctx.eff_max_tokens

            # 2. Context length check
            if prompt_est > eff_max_ctx:
                raise LimitExceededError(
                    f"Prompt tokens ({prompt_est}) exceed maximum context ({eff_max_ctx})",
                    error_code="context_length_exceeded",
                )

            # 3. Sliding-60s per-user RPM check
            now = self._clock()
            window = self._rpm_windows.setdefault(ctx.user_id, collections.deque())
            cutoff = now - 60.0
            while window and window[0] <= cutoff:
                window.popleft()

            if len(window) >= ctx.eff_max_rpm:
                retry_after = max(0.01, (window[0] + 60.0) - now)
                raise QuotaExceededError(
                    f"Rate limit exceeded ({ctx.eff_max_rpm} requests/min)",
                    error_code="rate_limit_exceeded",
                    retry_after=retry_after,
                )

            # 4. Concurrency limits (per-user & global)
            user_active = self._active_per_user.get(ctx.user_id, 0)
            if user_active >= ctx.eff_max_concurrent:
                raise QuotaExceededError(
                    f"Per-user concurrency limit exceeded ({ctx.eff_max_concurrent})",
                    error_code="concurrency_limit_exceeded",
                    retry_after=1.0,
                )

            settings = self._load_settings()
            if self._active_global >= settings.global_max_concurrent:
                raise QuotaExceededError(
                    f"Global concurrency limit exceeded ({settings.global_max_concurrent})",
                    error_code="concurrency_limit_exceeded",
                    retry_after=1.0,
                )

            # 5. Clamp max_tokens
            base_tokens = (
                eff_max_tokens
                if requested_max_tokens is None
                else max(1, int(requested_max_tokens))
            )
            remaining_ctx = max(1, eff_max_ctx - prompt_est)
            clamped_max_tokens = min(base_tokens, eff_max_tokens, remaining_ctx)

            # 6. Acquire counters
            window.append(now)
            self._active_per_user[ctx.user_id] = user_active + 1
            self._active_global += 1

        lease_model = (model or "").strip()

        def _release_callback(
            prompt_tokens: int,
            completion_tokens: int,
            error: bool,
            latency_ms: float,
            rel_model: str,
        ) -> None:
            self._release_lease(
                user_id=ctx.user_id,
                key_id=ctx.key_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                error=error,
                latency_ms=latency_ms,
                model=rel_model or lease_model,
            )

        return RequestLease(
            ctx=ctx,
            clamped_max_tokens=clamped_max_tokens,
            eff_max_ctx=eff_max_ctx,
            model=lease_model,
            _on_release=_release_callback,
        )

    def _release_lease(
        self,
        *,
        user_id: str,
        key_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        error: bool = False,
        latency_ms: float = 0.0,
        model: str = "",
    ) -> None:
        now = time.time()
        err_inc = 1 if error else 0
        lat = max(0.0, float(latency_ms))
        clean_model = (model or "").strip() or "unknown"

        with self._lock:
            current = self._active_per_user.get(user_id, 0)
            if current <= 1:
                self._active_per_user.pop(user_id, None)
            else:
                self._active_per_user[user_id] = current - 1
            self._active_global = max(0, self._active_global - 1)

            if self._no_nvme_writes:
                u_ram = self._user_usage_ram.get(user_id)
                if u_ram is None:
                    self._user_usage_ram[user_id] = {
                        "total_requests": 1,
                        "total_prompt_tokens": prompt_tokens,
                        "total_completion_tokens": completion_tokens,
                        "total_errors": err_inc,
                        "total_latency_ms": lat,
                        "max_latency_ms": lat,
                        "last_seen_at": now,
                    }
                else:
                    u_ram["total_requests"] += 1
                    u_ram["total_prompt_tokens"] += prompt_tokens
                    u_ram["total_completion_tokens"] += completion_tokens
                    u_ram["total_errors"] += err_inc
                    u_ram["total_latency_ms"] += lat
                    if lat > u_ram["max_latency_ms"]:
                        u_ram["max_latency_ms"] = lat
                    prev_seen = u_ram["last_seen_at"]
                    u_ram["last_seen_at"] = now if prev_seen is None else max(prev_seen, now)

                if key_id:
                    k_ram = self._key_usage_ram.get(key_id)
                    if k_ram is None:
                        self._key_usage_ram[key_id] = {
                            "total_requests": 1,
                            "total_prompt_tokens": prompt_tokens,
                            "total_completion_tokens": completion_tokens,
                            "total_errors": err_inc,
                            "total_latency_ms": lat,
                            "max_latency_ms": lat,
                            "last_used_at": now,
                        }
                    else:
                        k_ram["total_requests"] += 1
                        k_ram["total_prompt_tokens"] += prompt_tokens
                        k_ram["total_completion_tokens"] += completion_tokens
                        k_ram["total_errors"] += err_inc
                        k_ram["total_latency_ms"] += lat
                        if lat > k_ram["max_latency_ms"]:
                            k_ram["max_latency_ms"] = lat
                        prev_used = k_ram["last_used_at"]
                        k_ram["last_used_at"] = now if prev_used is None else max(prev_used, now)

                m_key = (user_id, clean_model)
                m_ram = self._model_usage_ram.get(m_key)
                if m_ram is None:
                    self._model_usage_ram[m_key] = {
                        "total_requests": 1,
                        "total_prompt_tokens": prompt_tokens,
                        "total_completion_tokens": completion_tokens,
                        "total_errors": err_inc,
                        "total_latency_ms": lat,
                        "max_latency_ms": lat,
                        "last_used_at": now,
                    }
                else:
                    m_ram["total_requests"] += 1
                    m_ram["total_prompt_tokens"] += prompt_tokens
                    m_ram["total_completion_tokens"] += completion_tokens
                    m_ram["total_errors"] += err_inc
                    m_ram["total_latency_ms"] += lat
                    if lat > m_ram["max_latency_ms"]:
                        m_ram["max_latency_ms"] = lat
                    prev_m = m_ram["last_used_at"]
                    m_ram["last_used_at"] = now if prev_m is None else max(prev_m, now)
                return

            self._conn.execute(
                """
                UPDATE users
                SET total_requests = total_requests + 1,
                    total_prompt_tokens = total_prompt_tokens + ?,
                    total_completion_tokens = total_completion_tokens + ?,
                    total_errors = total_errors + ?,
                    total_latency_ms = total_latency_ms + ?,
                    max_latency_ms = MAX(max_latency_ms, ?),
                    last_seen_at = ?
                WHERE id = ?
                """,
                (prompt_tokens, completion_tokens, err_inc, lat, lat, now, user_id),
            )
            if key_id:
                self._conn.execute(
                    """
                    UPDATE api_keys
                    SET total_requests = total_requests + 1,
                        total_prompt_tokens = total_prompt_tokens + ?,
                        total_completion_tokens = total_completion_tokens + ?,
                        total_errors = total_errors + ?,
                        total_latency_ms = total_latency_ms + ?,
                        max_latency_ms = MAX(max_latency_ms, ?),
                        last_used_at = ?
                    WHERE id = ?
                    """,
                    (prompt_tokens, completion_tokens, err_inc, lat, lat, now, key_id),
                )
            self._conn.execute(
                """
                INSERT INTO usage_by_model (
                    user_id, model, total_requests, total_prompt_tokens,
                    total_completion_tokens, total_errors, total_latency_ms,
                    max_latency_ms, last_used_at
                ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id, model) DO UPDATE SET
                    total_requests = total_requests + 1,
                    total_prompt_tokens = total_prompt_tokens + excluded.total_prompt_tokens,
                    total_completion_tokens = total_completion_tokens + excluded.total_completion_tokens,
                    total_errors = total_errors + excluded.total_errors,
                    total_latency_ms = total_latency_ms + excluded.total_latency_ms,
                    max_latency_ms = MAX(max_latency_ms, excluded.max_latency_ms),
                    last_used_at = excluded.last_used_at
                """,
                (user_id, clean_model, prompt_tokens, completion_tokens, err_inc, lat, lat, now),
            )
            self._conn.commit()

    def flush_usage_to_db(self) -> None:
        """Flush accumulated in-RAM usage deltas to SQLite in a single batched WAL transaction."""
        with self._lock:
            if self._closed:
                return
            if not self._user_usage_ram and not self._key_usage_ram and not self._model_usage_ram:
                return
            for user_id, delta in self._user_usage_ram.items():
                seen = delta["last_seen_at"]
                self._conn.execute(
                    """
                    UPDATE users
                    SET total_requests = total_requests + ?,
                        total_prompt_tokens = total_prompt_tokens + ?,
                        total_completion_tokens = total_completion_tokens + ?,
                        total_errors = total_errors + ?,
                        total_latency_ms = total_latency_ms + ?,
                        max_latency_ms = MAX(max_latency_ms, ?),
                        last_seen_at = CASE
                            WHEN ? IS NULL THEN last_seen_at
                            WHEN last_seen_at IS NULL THEN ?
                            WHEN ? > last_seen_at THEN ?
                            ELSE last_seen_at
                        END
                    WHERE id = ?
                    """,
                    (
                        delta["total_requests"],
                        delta["total_prompt_tokens"],
                        delta["total_completion_tokens"],
                        delta["total_errors"],
                        delta["total_latency_ms"],
                        delta["max_latency_ms"],
                        seen,
                        seen,
                        seen,
                        seen,
                        user_id,
                    ),
                )
            for key_id, delta in self._key_usage_ram.items():
                used = delta["last_used_at"]
                self._conn.execute(
                    """
                    UPDATE api_keys
                    SET total_requests = total_requests + ?,
                        total_prompt_tokens = total_prompt_tokens + ?,
                        total_completion_tokens = total_completion_tokens + ?,
                        total_errors = total_errors + ?,
                        total_latency_ms = total_latency_ms + ?,
                        max_latency_ms = MAX(max_latency_ms, ?),
                        last_used_at = CASE
                            WHEN ? IS NULL THEN last_used_at
                            WHEN last_used_at IS NULL THEN ?
                            WHEN ? > last_used_at THEN ?
                            ELSE last_used_at
                        END
                    WHERE id = ?
                    """,
                    (
                        delta["total_requests"],
                        delta["total_prompt_tokens"],
                        delta["total_completion_tokens"],
                        delta["total_errors"],
                        delta["total_latency_ms"],
                        delta["max_latency_ms"],
                        used,
                        used,
                        used,
                        used,
                        key_id,
                    ),
                )
            for (user_id, model), delta in self._model_usage_ram.items():
                used = delta["last_used_at"]
                self._conn.execute(
                    """
                    INSERT INTO usage_by_model (
                        user_id, model, total_requests, total_prompt_tokens,
                        total_completion_tokens, total_errors, total_latency_ms,
                        max_latency_ms, last_used_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(user_id, model) DO UPDATE SET
                        total_requests = total_requests + excluded.total_requests,
                        total_prompt_tokens = total_prompt_tokens + excluded.total_prompt_tokens,
                        total_completion_tokens = total_completion_tokens + excluded.total_completion_tokens,
                        total_errors = total_errors + excluded.total_errors,
                        total_latency_ms = total_latency_ms + excluded.total_latency_ms,
                        max_latency_ms = MAX(max_latency_ms, excluded.max_latency_ms),
                        last_used_at = CASE
                            WHEN excluded.last_used_at IS NULL THEN last_used_at
                            WHEN last_used_at IS NULL THEN excluded.last_used_at
                            WHEN excluded.last_used_at > last_used_at THEN excluded.last_used_at
                            ELSE last_used_at
                        END
                    """,
                    (
                        user_id,
                        model,
                        delta["total_requests"],
                        delta["total_prompt_tokens"],
                        delta["total_completion_tokens"],
                        delta["total_errors"],
                        delta["total_latency_ms"],
                        delta["max_latency_ms"],
                        used,
                    ),
                )
            self._conn.commit()
            self._user_usage_ram.clear()
            self._key_usage_ram.clear()
            self._model_usage_ram.clear()

    # ------------------------------------------------------------------
    # Admin CRUD API
    # ------------------------------------------------------------------

    def get_settings(self) -> dict[str, Any]:
        with self._lock:
            return self._load_settings().to_dict()

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise AccessControlError(
                "Settings patch must be a JSON object",
                http_status=400,
                error_code="invalid_request",
            )
        unknown = set(patch.keys()) - _SETTINGS_ALL_FIELDS
        if unknown:
            raise AccessControlError(
                f"Unknown setting field(s): {', '.join(sorted(unknown))}",
                http_status=400,
                error_code="invalid_request",
            )

        validated: dict[str, Any] = {}
        for key, value in patch.items():
            if key in _SETTINGS_BOOL_FIELDS:
                validated[key] = _validate_bool(key, value)
            else:
                validated[key] = _validate_positive_int(key, value)

        with self._lock:
            for key, value in validated.items():
                self._conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, json.dumps(value)),
                )
            self._record_audit_locked(
                "settings.updated",
                target_type="settings",
                details=validated,
            )
            self._conn.commit()
            return self._load_settings().to_dict()

    def _serialize_user_row(self, row: sqlite3.Row) -> dict[str, Any]:
        user_id = row["id"]
        try:
            allowed_models = json.loads(row["allowed_models"])
        except (TypeError, json.JSONDecodeError):
            allowed_models = ["*"]
        total_requests = int(row["total_requests"])
        total_prompt_tokens = int(row["total_prompt_tokens"])
        total_completion_tokens = int(row["total_completion_tokens"])
        total_errors = int(row["total_errors"])
        total_latency_ms = float(row["total_latency_ms"])
        max_latency_ms = float(row["max_latency_ms"])
        last_seen_at = row["last_seen_at"]
        ram = self._user_usage_ram.get(user_id)
        if ram is not None:
            total_requests += int(ram["total_requests"])
            total_prompt_tokens += int(ram["total_prompt_tokens"])
            total_completion_tokens += int(ram["total_completion_tokens"])
            total_errors += int(ram["total_errors"])
            total_latency_ms += float(ram["total_latency_ms"])
            max_latency_ms = max(max_latency_ms, float(ram["max_latency_ms"]))
            ram_seen = ram["last_seen_at"]
            if ram_seen is not None:
                last_seen_at = ram_seen if last_seen_at is None else max(last_seen_at, ram_seen)
        avg_latency_ms = round(total_latency_ms / total_requests, 2) if total_requests > 0 else 0.0
        return {
            "id": user_id,
            "username": row["username"],
            "email": row["email"],
            "role": row["role"],
            "enabled": bool(row["enabled"]),
            "must_change_password": bool(row["must_change_password"]),
            "totp_enabled": bool(row["totp_enabled"]),
            "max_ctx": row["max_ctx"],
            "max_tokens": row["max_tokens"],
            "max_rpm": row["max_rpm"],
            "max_concurrent": row["max_concurrent"],
            "allowed_models": allowed_models,
            "total_requests": total_requests,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "total_errors": total_errors,
            "total_latency_ms": round(total_latency_ms, 2),
            "avg_latency_ms": avg_latency_ms,
            "max_latency_ms": round(max_latency_ms, 2),
            "created_at": row["created_at"],
            "last_seen_at": last_seen_at,
            "active_requests": self._active_per_user.get(user_id, 0),
        }

    def _fetch_user_dict(self, user_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT id, username, email, must_change_password, totp_enabled, role, enabled,
                   max_ctx, max_tokens, max_rpm, max_concurrent, allowed_models,
                   total_requests, total_prompt_tokens, total_completion_tokens,
                   total_errors, total_latency_ms, max_latency_ms,
                   created_at, last_seen_at
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()
        if row is None:
            return None
        return self._serialize_user_row(row)

    def list_users(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, username, email, must_change_password, totp_enabled, role, enabled,
                       max_ctx, max_tokens, max_rpm, max_concurrent, allowed_models,
                       total_requests, total_prompt_tokens, total_completion_tokens,
                       total_errors, total_latency_ms, max_latency_ms,
                       created_at, last_seen_at
                FROM users
                ORDER BY created_at ASC
                """
            ).fetchall()
            return [self._serialize_user_row(row) for row in rows]

    def create_user(
        self,
        username: str,
        role: str = "user",
        max_ctx: int | None = None,
        max_tokens: int | None = None,
        max_rpm: int | None = None,
        max_concurrent: int | None = None,
        allowed_models: list[str] | None = None,
        enabled: bool = True,
        *,
        email: str | None = None,
        password: str | None = None,
        must_change_password: bool | None = None,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(username, str) or not username.strip():
            raise AccessControlError(
                "Username must be a non-empty string",
                http_status=400,
                error_code="invalid_request",
            )
        clean_username = username.strip()
        clean_email = _validate_email(email)
        if role not in _VALID_ROLES:
            raise AccessControlError(
                f"Invalid role '{role}'; expected 'super_admin', 'admin', or 'user'",
                http_status=400,
                error_code="invalid_request",
            )
        if role in _ADMIN_ROLES and actor_role is not None and actor_role != "super_admin":
            raise ForbiddenError(
                "Only super_admin can create admin or super_admin users",
                error_code="super_admin_required",
            )
        clean_enabled = _validate_bool("enabled", enabled)
        clean_models = _validate_allowed_models(allowed_models)

        if password is not None:
            if not isinstance(password, str) or len(password) < 6:
                raise AccessControlError(
                    "password must be at least 6 characters",
                    http_status=400,
                    error_code="invalid_request",
                )
            raw_pw = password
        else:
            raw_pw = DEFAULT_USER_PASSWORD

        if must_change_password is not None:
            force_pw_change = _validate_bool("must_change_password", must_change_password)
        else:
            # Accounts created with an email (or explicit default password) must change password on first login.
            force_pw_change = bool(clean_email is not None and password is None)

        limits = {
            "max_ctx": None if max_ctx is None else _validate_positive_int("max_ctx", max_ctx),
            "max_tokens": (
                None if max_tokens is None else _validate_positive_int("max_tokens", max_tokens)
            ),
            "max_rpm": None if max_rpm is None else _validate_positive_int("max_rpm", max_rpm),
            "max_concurrent": (
                None
                if max_concurrent is None
                else _validate_positive_int("max_concurrent", max_concurrent)
            ),
        }

        with self._lock:
            settings = self._load_settings()
            total_users = self._conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if total_users >= settings.max_users:
                raise LimitExceededError(
                    f"Maximum user limit ({settings.max_users}) reached",
                    error_code="max_users_exceeded",
                )

            user_id = f"usr_{secrets.token_hex(8)}"
            now = time.time()
            try:
                self._conn.execute(
                    """
                    INSERT INTO users (
                        id, username, email, password_hash, must_change_password,
                        role, enabled, max_ctx, max_tokens, max_rpm,
                        max_concurrent, allowed_models, total_requests,
                        total_prompt_tokens, total_completion_tokens,
                        total_errors, total_latency_ms, max_latency_ms,
                        created_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, 0.0, 0.0, ?, NULL)
                    """,
                    (
                        user_id,
                        clean_username,
                        clean_email,
                        _hash_password(raw_pw),
                        1 if force_pw_change else 0,
                        role,
                        1 if clean_enabled else 0,
                        limits["max_ctx"],
                        limits["max_tokens"],
                        limits["max_rpm"],
                        limits["max_concurrent"],
                        json.dumps(clean_models),
                        now,
                    ),
                )
                self._record_audit_locked(
                    "user.created",
                    target_type="user",
                    target_id=user_id,
                    details={"username": clean_username, "role": role},
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                msg = str(exc).lower()
                if "email" in msg:
                    raise AccessControlError(
                        f"Email '{clean_email}' already exists",
                        http_status=400,
                        error_code="duplicate_email",
                    ) from exc
                raise AccessControlError(
                    f"Username '{clean_username}' already exists",
                    http_status=400,
                    error_code="duplicate_username",
                ) from exc

            user_dict = self._fetch_user_dict(user_id)
            assert user_dict is not None
            return user_dict

    def _count_enabled_admins(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM users WHERE role IN ('super_admin', 'admin') AND enabled = 1"
        ).fetchone()
        return int(row[0])

    def _count_enabled_super_admins(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'super_admin' AND enabled = 1"
        ).fetchone()
        return int(row[0])

    def update_user(
        self,
        user_id: str,
        patch: dict[str, Any],
        *,
        actor_role: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(patch, dict):
            raise AccessControlError(
                "User patch must be a JSON object",
                http_status=400,
                error_code="invalid_request",
            )
        unknown = set(patch.keys()) - _USER_PATCH_FIELDS
        if unknown:
            raise AccessControlError(
                f"Unknown user field(s): {', '.join(sorted(unknown))}",
                http_status=400,
                error_code="invalid_request",
            )

        updates: dict[str, Any] = {}
        if "username" in patch:
            raw_u = patch["username"]
            if not isinstance(raw_u, str) or not raw_u.strip():
                raise AccessControlError(
                    "username must be a non-empty string",
                    http_status=400,
                    error_code="invalid_request",
                )
            updates["username"] = raw_u.strip()
        if "email" in patch:
            updates["email"] = _validate_email(patch["email"])
        if "role" in patch:
            raw_r = patch["role"]
            if raw_r not in _VALID_ROLES:
                raise AccessControlError(
                    f"Invalid role '{raw_r}'; expected 'super_admin', 'admin', or 'user'",
                    http_status=400,
                    error_code="invalid_request",
                )
            updates["role"] = raw_r
        if "enabled" in patch:
            updates["enabled"] = 1 if _validate_bool("enabled", patch["enabled"]) else 0
        if "must_change_password" in patch:
            updates["must_change_password"] = (
                1 if _validate_bool("must_change_password", patch["must_change_password"]) else 0
            )
        if "allowed_models" in patch:
            updates["allowed_models"] = json.dumps(_validate_allowed_models(patch["allowed_models"]))
        for field in _USER_LIMIT_FIELDS:
            if field in patch:
                val = patch[field]
                updates[field] = None if val is None else _validate_positive_int(field, val)

        with self._lock:
            existing = self._conn.execute(
                "SELECT id, role, enabled FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if existing is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )

            if actor_role is not None and actor_role != "super_admin" and (
                existing["role"] in _ADMIN_ROLES or patch.get("role") in _ADMIN_ROLES
            ):
                raise ForbiddenError(
                    "Only super_admin can modify admin or super_admin users",
                    error_code="super_admin_required",
                )

            was_enabled_super_admin = existing["role"] == "super_admin" and bool(existing["enabled"])
            was_enabled_admin = existing["role"] in _ADMIN_ROLES and bool(existing["enabled"])
            new_role = updates.get("role", existing["role"])
            new_enabled = bool(updates.get("enabled", existing["enabled"]))
            if was_enabled_super_admin and (new_role != "super_admin" or not new_enabled):
                if self._count_enabled_super_admins() <= 1:
                    raise ForbiddenError(
                        "Cannot demote or disable the last enabled super_admin user",
                        error_code="last_super_admin_protected",
                    )
            if was_enabled_admin and (new_role not in _ADMIN_ROLES or not new_enabled):
                if self._count_enabled_admins() <= 1:
                    raise ForbiddenError(
                        "Cannot demote or disable the last enabled admin user",
                        error_code="last_admin_protected",
                    )

            if updates:
                assignments = ", ".join(f"{col} = ?" for col in updates.keys())
                params = list(updates.values()) + [user_id]
                try:
                    self._conn.execute(f"UPDATE users SET {assignments} WHERE id = ?", params)
                    self._record_audit_locked(
                        "user.updated",
                        target_type="user",
                        target_id=user_id,
                        details={"fields": sorted(updates.keys())},
                    )
                    self._conn.commit()
                except sqlite3.IntegrityError as exc:
                    msg = str(exc).lower()
                    if "email" in msg:
                        raise AccessControlError(
                            f"Email '{updates.get('email')}' already exists",
                            http_status=400,
                            error_code="duplicate_email",
                        ) from exc
                    raise AccessControlError(
                        f"Username '{updates.get('username')}' already exists",
                        http_status=400,
                        error_code="duplicate_username",
                    ) from exc

            user_dict = self._fetch_user_dict(user_id)
            assert user_dict is not None
            return user_dict

    def delete_user(self, user_id: str, *, actor_role: str | None = None) -> bool:
        with self._lock:
            existing = self._conn.execute(
                "SELECT id, role, enabled FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if existing is None:
                return False
            if actor_role is not None and actor_role != "super_admin" and existing["role"] in _ADMIN_ROLES:
                raise ForbiddenError(
                    "Only super_admin can delete admin or super_admin users",
                    error_code="super_admin_required",
                )
            if existing["role"] == "super_admin" and bool(existing["enabled"]):
                if self._count_enabled_super_admins() <= 1:
                    raise ForbiddenError(
                        "Cannot delete the last enabled super_admin user",
                        error_code="last_super_admin_protected",
                    )
            if existing["role"] in _ADMIN_ROLES and bool(existing["enabled"]):
                if self._count_enabled_admins() <= 1:
                    raise ForbiddenError(
                        "Cannot delete the last enabled admin user",
                        error_code="last_admin_protected",
                    )
            key_rows = self._conn.execute(
                "SELECT id FROM api_keys WHERE user_id = ?", (user_id,)
            ).fetchall()
            self._conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            self._record_audit_locked(
                "user.deleted",
                target_type="user",
                target_id=user_id,
            )
            self._conn.commit()
            self._rpm_windows.pop(user_id, None)
            self._user_usage_ram.pop(user_id, None)
            for krow in key_rows:
                self._key_usage_ram.pop(krow["id"], None)
            for mk in [k for k in self._model_usage_ram if k[0] == user_id]:
                self._model_usage_ram.pop(mk, None)
            return True

    def link_admin_to_account(
        self,
        target_user_id: str,
        *,
        actor_role: str | None = None,
        transfer_bootstrap_key: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if actor_role is not None and actor_role != "super_admin":
                if not (actor_role == "admin" and self._count_enabled_super_admins() == 0):
                    raise ForbiddenError(
                        "Only super_admin can link admin account",
                        error_code="super_admin_required",
                    )
            target = self._conn.execute(
                "SELECT id, role, enabled FROM users WHERE id = ?",
                (target_user_id,),
            ).fetchone()
            if target is None:
                raise AccessControlError(
                    f"User '{target_user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )
            if not bool(target["enabled"]):
                raise ForbiddenError(
                    "Cannot link super_admin to a disabled user",
                    error_code="user_disabled",
                )
            if target["role"] != "super_admin":
                self._conn.execute(
                    "UPDATE users SET role = 'super_admin' WHERE id = ?",
                    (target_user_id,),
                )
            if transfer_bootstrap_key:
                admin_row = self._conn.execute(
                    "SELECT id FROM users WHERE username = 'admin' LIMIT 1"
                ).fetchone()
                if admin_row is not None and admin_row["id"] != target_user_id:
                    self._conn.execute(
                        "UPDATE api_keys SET user_id = ? WHERE user_id = ? AND name = 'bootstrap-admin'",
                        (target_user_id, admin_row["id"]),
                    )
            self._set_setting_value("linked_super_admin_id", target_user_id)
            user_dict = self._fetch_user_dict(target_user_id)
            assert user_dict is not None
            return {
                "linked_user": user_dict,
                "linked_super_admin_id": target_user_id,
            }

    def _serialize_key_row(self, row: sqlite3.Row) -> dict[str, Any]:
        key_id = row["id"]
        total_requests = int(row["total_requests"])
        total_prompt_tokens = int(row["total_prompt_tokens"])
        total_completion_tokens = int(row["total_completion_tokens"])
        total_errors = int(row["total_errors"])
        total_latency_ms = float(row["total_latency_ms"])
        max_latency_ms = float(row["max_latency_ms"])
        last_used_at = row["last_used_at"]
        ram = self._key_usage_ram.get(key_id)
        if ram is not None:
            total_requests += int(ram["total_requests"])
            total_prompt_tokens += int(ram["total_prompt_tokens"])
            total_completion_tokens += int(ram["total_completion_tokens"])
            total_errors += int(ram["total_errors"])
            total_latency_ms += float(ram["total_latency_ms"])
            max_latency_ms = max(max_latency_ms, float(ram["max_latency_ms"]))
            ram_used = ram["last_used_at"]
            if ram_used is not None:
                last_used_at = ram_used if last_used_at is None else max(last_used_at, ram_used)
        avg_latency_ms = round(total_latency_ms / total_requests, 2) if total_requests > 0 else 0.0
        raw_policy = row["policy_json"] if "policy_json" in row.keys() else None
        return {
            "id": key_id,
            "user_id": row["user_id"],
            "username": row["username"],
            "name": row["name"],
            "key_prefix": row["key_prefix"],
            "enabled": bool(row["enabled"]),
            "created_at": row["created_at"],
            "expires_at": row["expires_at"],
            "last_used_at": last_used_at,
            "total_requests": total_requests,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
            "total_errors": total_errors,
            "total_latency_ms": round(total_latency_ms, 2),
            "avg_latency_ms": avg_latency_ms,
            "max_latency_ms": round(max_latency_ms, 2),
            "policy": self._parse_policy_json(raw_policy),
        }

    def list_keys(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if user_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT k.id, k.user_id, u.username, k.name, k.key_prefix,
                           k.enabled, k.created_at, k.expires_at, k.last_used_at,
                           k.total_requests, k.total_prompt_tokens, k.total_completion_tokens,
                           k.total_errors, k.total_latency_ms, k.max_latency_ms, k.policy_json
                    FROM api_keys k
                    JOIN users u ON u.id = k.user_id
                    WHERE k.user_id = ?
                    ORDER BY k.created_at ASC
                    """,
                    (user_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT k.id, k.user_id, u.username, k.name, k.key_prefix,
                           k.enabled, k.created_at, k.expires_at, k.last_used_at,
                           k.total_requests, k.total_prompt_tokens, k.total_completion_tokens,
                           k.total_errors, k.total_latency_ms, k.max_latency_ms, k.policy_json
                    FROM api_keys k
                    JOIN users u ON u.id = k.user_id
                    ORDER BY k.created_at ASC
                    """
                ).fetchall()
            return [self._serialize_key_row(row) for row in rows]

    list_api_keys = list_keys

    def create_key(
        self,
        user_id: str,
        name: str = "default",
        expires_at: float | None = None,
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip():
            raise AccessControlError(
                "Key name must be a non-empty string",
                http_status=400,
                error_code="invalid_request",
            )
        clean_name = name.strip()
        if expires_at is not None:
            if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)):
                raise AccessControlError(
                    "expires_at must be a numeric unix timestamp or null",
                    http_status=400,
                    error_code="invalid_request",
                )
        policy_json: str | None = None
        if policy is not None:
            try:
                validated_policy = _key_policies.validate_key_policy(policy)
            except ValueError as exc:
                raise AccessControlError(
                    str(exc),
                    http_status=400,
                    error_code="invalid_request",
                ) from exc
            policy_json = _key_policies.policy_to_json(validated_policy)

        with self._lock:
            user = self._conn.execute(
                "SELECT id, username, role FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if user is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )

            raw_key = f"zako_{secrets.token_hex(16)}"
            key_id = f"key_{secrets.token_hex(8)}"
            now = time.time()
            self._conn.execute(
                """
                INSERT INTO api_keys (
                    id, user_id, name, key_hash, key_prefix, enabled,
                    created_at, expires_at, last_used_at, total_requests,
                    total_prompt_tokens, total_completion_tokens,
                    total_errors, total_latency_ms, max_latency_ms, policy_json
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, NULL, 0, 0, 0, 0, 0.0, 0.0, ?)
                """,
                (
                    key_id,
                    user_id,
                    clean_name,
                    _hash_api_key(raw_key),
                    _make_key_prefix(raw_key),
                    now,
                    None if expires_at is None else float(expires_at),
                    policy_json,
                ),
            )
            self._conn.commit()

            row = self._conn.execute(
                """
                SELECT k.id, k.user_id, u.username, k.name, k.key_prefix,
                       k.enabled, k.created_at, k.expires_at, k.last_used_at,
                       k.total_requests, k.total_prompt_tokens, k.total_completion_tokens,
                       k.total_errors, k.total_latency_ms, k.max_latency_ms, k.policy_json
                FROM api_keys k
                JOIN users u ON u.id = k.user_id
                WHERE k.id = ?
                """,
                (key_id,),
            ).fetchone()
            assert row is not None
            self._record_audit_locked(
                "key.created",
                target_type="api_key",
                target_id=str(row["id"]),
                details={"user_id": str(row["user_id"]), "name": str(row["name"])},
            )
            self._conn.commit()
            return {
                "key": self._serialize_key_row(row),
                "raw_key": raw_key,
            }

    create_api_key = create_key

    def update_api_key_policy(
        self,
        key_id: str,
        policy: dict[str, Any] | None,
    ) -> bool:
        if not isinstance(key_id, str) or not key_id.strip():
            return False
        policy_json: str | None = None
        if policy is not None:
            try:
                validated_policy = _key_policies.validate_key_policy(policy)
            except ValueError as exc:
                raise AccessControlError(
                    str(exc),
                    http_status=400,
                    error_code="invalid_request",
                ) from exc
            policy_json = _key_policies.policy_to_json(validated_policy)
        clean_id = key_id.strip()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE api_keys SET policy_json = ? WHERE id = ?",
                (policy_json, clean_id),
            )
            if cur.rowcount > 0:
                self._record_audit_locked(
                    "key.policy_updated",
                    target_type="api_key",
                    target_id=clean_id,
                    details={"has_policy": policy is not None},
                )
            self._conn.commit()
            return cur.rowcount > 0

    def create_own_key(
        self,
        user_id: str,
        *,
        name: str = "default",
        expires_at: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, enabled, must_change_password FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )
            if not bool(row["enabled"]):
                raise ForbiddenError("User account is disabled")
            if bool(row["must_change_password"]):
                raise ForbiddenError(
                    "Password change required before creating API keys",
                    error_code="password_change_required",
                )
            active_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM api_keys WHERE user_id = ? AND enabled = 1",
                    (user_id,),
                ).fetchone()[0]
            )
            if active_count >= self._max_keys_per_user:
                raise LimitExceededError(
                    f"Maximum active API keys per user ({self._max_keys_per_user}) reached",
                    error_code="max_keys_exceeded",
                )
            return self.create_key(user_id, name=name, expires_at=expires_at)

    def revoke_own_key(self, user_id: str, key_id: str) -> bool:
        with self._lock:
            urow = self._conn.execute(
                "SELECT must_change_password FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if urow is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )
            if bool(urow["must_change_password"]):
                raise ForbiddenError(
                    "Password change required before managing API keys",
                    error_code="password_change_required",
                )
            krow = self._conn.execute(
                "SELECT user_id FROM api_keys WHERE id = ?",
                (key_id,),
            ).fetchone()
            if krow is None:
                return False
            if krow["user_id"] != user_id:
                raise ForbiddenError("Cannot revoke another user's API key")
            return self.revoke_key(key_id)

    def revoke_key(self, key_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE api_keys SET enabled = 0 WHERE id = ?",
                (key_id,),
            )
            if cur.rowcount > 0:
                self._record_audit_locked(
                    "key.revoked",
                    target_type="api_key",
                    target_id=key_id,
                )
            self._conn.commit()
            self._key_usage_ram.pop(key_id, None)
            return cur.rowcount > 0

    def list_model_usage(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            merged: dict[tuple[str, str], dict[str, Any]] = {}
            if user_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT m.user_id, u.username, m.model, m.total_requests,
                           m.total_prompt_tokens, m.total_completion_tokens,
                           m.total_errors, m.total_latency_ms, m.max_latency_ms, m.last_used_at
                    FROM usage_by_model m
                    JOIN users u ON u.id = m.user_id
                    WHERE m.user_id = ?
                    """,
                    (user_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT m.user_id, u.username, m.model, m.total_requests,
                           m.total_prompt_tokens, m.total_completion_tokens,
                           m.total_errors, m.total_latency_ms, m.max_latency_ms, m.last_used_at
                    FROM usage_by_model m
                    JOIN users u ON u.id = m.user_id
                    """
                ).fetchall()

            for r in rows:
                mk = (r["user_id"], r["model"])
                merged[mk] = {
                    "user_id": r["user_id"],
                    "username": r["username"],
                    "model": r["model"],
                    "total_requests": int(r["total_requests"]),
                    "total_prompt_tokens": int(r["total_prompt_tokens"]),
                    "total_completion_tokens": int(r["total_completion_tokens"]),
                    "total_errors": int(r["total_errors"]),
                    "total_latency_ms": float(r["total_latency_ms"]),
                    "max_latency_ms": float(r["max_latency_ms"]),
                    "last_used_at": r["last_used_at"],
                }

            for (uid, model_name), delta in self._model_usage_ram.items():
                if user_id is not None and uid != user_id:
                    continue
                mk = (uid, model_name)
                if mk not in merged:
                    urow = self._conn.execute(
                        "SELECT username FROM users WHERE id = ?", (uid,)
                    ).fetchone()
                    uname = urow["username"] if urow is not None else uid
                    merged[mk] = {
                        "user_id": uid,
                        "username": uname,
                        "model": model_name,
                        "total_requests": 0,
                        "total_prompt_tokens": 0,
                        "total_completion_tokens": 0,
                        "total_errors": 0,
                        "total_latency_ms": 0.0,
                        "max_latency_ms": 0.0,
                        "last_used_at": None,
                    }
                item = merged[mk]
                item["total_requests"] += int(delta["total_requests"])
                item["total_prompt_tokens"] += int(delta["total_prompt_tokens"])
                item["total_completion_tokens"] += int(delta["total_completion_tokens"])
                item["total_errors"] += int(delta["total_errors"])
                item["total_latency_ms"] += float(delta["total_latency_ms"])
                item["max_latency_ms"] = max(item["max_latency_ms"], float(delta["max_latency_ms"]))
                if delta["last_used_at"] is not None:
                    prev = item["last_used_at"]
                    item["last_used_at"] = (
                        delta["last_used_at"] if prev is None else max(prev, delta["last_used_at"])
                    )

            result: list[dict[str, Any]] = []
            for item in merged.values():
                reqs = item["total_requests"]
                item["total_tokens"] = item["total_prompt_tokens"] + item["total_completion_tokens"]
                item["avg_latency_ms"] = round(item["total_latency_ms"] / reqs, 2) if reqs > 0 else 0.0
                item["total_latency_ms"] = round(item["total_latency_ms"], 2)
                item["max_latency_ms"] = round(item["max_latency_ms"], 2)
                result.append(item)
            result.sort(key=lambda x: (-x["total_requests"], x["model"]))
            return result

    def get_user_usage(self, user_id: str) -> dict[str, Any]:
        with self._lock:
            user = self._fetch_user_dict(user_id)
            if user is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="not_found",
                )
            settings = self._load_settings()
            now_mono = self._clock()
            dq = self._rpm_windows.get(user_id)
            rpm_used = 0
            if dq is not None:
                cutoff = now_mono - 60.0
                rpm_used = sum(1 for ts in dq if ts > cutoff)
            keys = self.list_keys(user_id=user_id)
            by_model = self.list_model_usage(user_id=user_id)
            return {
                "user": user,
                "quotas": {
                    "max_ctx": user["max_ctx"] if user["max_ctx"] is not None else settings.default_max_ctx,
                    "max_tokens": (
                        user["max_tokens"] if user["max_tokens"] is not None else settings.default_max_tokens
                    ),
                    "max_rpm": user["max_rpm"] if user["max_rpm"] is not None else settings.default_max_rpm,
                    "max_concurrent": (
                        user["max_concurrent"]
                        if user["max_concurrent"] is not None
                        else settings.default_max_concurrent
                    ),
                    "allowed_models": user["allowed_models"],
                    "max_keys_per_user": self._max_keys_per_user,
                },
                "live": {
                    "active_requests": self._active_per_user.get(user_id, 0),
                    "rpm_used": rpm_used,
                },
                "by_model": by_model,
                "by_key": keys,
            }

    def get_dashboard_summary(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            settings = self._load_settings()
            users = self.list_users()
            keys = self.list_keys()
            by_model = self.list_model_usage()

            enabled_users = sum(1 for u in users if u["enabled"])
            active_keys = sum(
                1
                for k in keys
                if k["enabled"] and (k["expires_at"] is None or k["expires_at"] > now)
            )
            total_reqs = sum(u["total_requests"] for u in users)
            total_lat = sum(u["total_latency_ms"] for u in users)

            return {
                "settings": settings.to_dict(),
                "stats": {
                    "total_users": len(users),
                    "enabled_users": enabled_users,
                    "max_users": settings.max_users,
                    "total_keys": len(keys),
                    "active_keys": active_keys,
                    "active_requests": self._active_global,
                    "global_max_concurrent": settings.global_max_concurrent,
                    "total_requests": total_reqs,
                    "total_prompt_tokens": sum(u["total_prompt_tokens"] for u in users),
                    "total_completion_tokens": sum(u["total_completion_tokens"] for u in users),
                    "total_errors": sum(u["total_errors"] for u in users),
                    "avg_latency_ms": round(total_lat / total_reqs, 2) if total_reqs > 0 else 0.0,
                    "max_latency_ms": max((u["max_latency_ms"] for u in users), default=0.0),
                },
                "users": users,
                "keys": keys,
                "usage_by_model": by_model,
            }

    # ------------------------------------------------------------------
    # Per-Model Configs
    # ------------------------------------------------------------------

    @staticmethod
    def _serialize_model_config_row(row: sqlite3.Row) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "model_id": row["model_id"],
            "display_name": row["display_name"],
            "track": row["track"],
            "quant": row["quant"],
            "tier": row["tier"],
            "max_ctx": int(row["max_ctx"]),
            "max_tokens": int(row["max_tokens"]),
            "max_slots": int(row["max_slots"]),
            "kv_mode": row["kv_mode"],
            "weights_gib": float(row["weights_gib"]),
            "num_layers": int(row["num_layers"]),
            "num_kv_heads": int(row["num_kv_heads"]),
            "head_dim": int(row["head_dim"]),
            "dflash_gib": float(row["dflash_gib"]),
            "runtime_overhead_gib": float(row["runtime_overhead_gib"]),
            "rpm_limit": row["rpm_limit"],
            "tpm_limit": row["tpm_limit"],
            "enabled": bool(row["enabled"]),
            "keep_hot": bool(row["keep_hot"]),
            "idle_timeout_sec": int(row["idle_timeout_sec"]),
            "notes": row["notes"],
            "updated_at": float(row["updated_at"]),
        }
        cfg["resources"] = calculate_model_resources(cfg)
        return cfg

    def list_model_configs(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM model_configs ORDER BY model_id ASC"
            ).fetchall()
            return [self._serialize_model_config_row(row) for row in rows]

    def get_model_config(self, model_id: str) -> dict[str, Any] | None:
        if not isinstance(model_id, str) or not model_id.strip():
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM model_configs WHERE model_id = ?",
                (model_id.strip(),),
            ).fetchone()
            if row is None:
                return None
            return self._serialize_model_config_row(row)

    def upsert_model_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise AccessControlError(
                "Model config payload must be a JSON object",
                http_status=400,
                error_code="invalid_request",
            )
        raw_id = payload.get("model_id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise AccessControlError(
                "Field 'model_id' must be a non-empty string",
                http_status=400,
                error_code="invalid_request",
            )
        model_id = raw_id.strip()

        with self._lock:
            existing = self.get_model_config(model_id)
            base: dict[str, Any] = existing if existing is not None else {
                "model_id": model_id,
                "display_name": model_id,
                "track": "auto",
                "quant": "q4_k_xl",
                "tier": "auto",
                "max_ctx": 32768,
                "max_tokens": 32768,
                "max_slots": 1,
                "kv_mode": "int8",
                "weights_gib": 18.0,
                "num_layers": 40,
                "num_kv_heads": 4,
                "head_dim": 256,
                "dflash_gib": 0.45,
                "runtime_overhead_gib": 1.2,
                "rpm_limit": None,
                "tpm_limit": None,
                "enabled": True,
                "keep_hot": False,
                "idle_timeout_sec": 300,
                "notes": "",
            }
            merged = dict(base)
            for key in (
                "display_name",
                "track",
                "quant",
                "tier",
                "max_ctx",
                "max_tokens",
                "max_slots",
                "kv_mode",
                "weights_gib",
                "num_layers",
                "num_kv_heads",
                "head_dim",
                "dflash_gib",
                "runtime_overhead_gib",
                "rpm_limit",
                "tpm_limit",
                "enabled",
                "keep_hot",
                "idle_timeout_sec",
                "notes",
            ):
                if key in payload:
                    merged[key] = payload[key]

            kv_mode = str(merged["kv_mode"]).strip()
            if kv_mode not in KV_BYTES_PER_ELEM:
                raise AccessControlError(
                    f"Invalid kv_mode '{kv_mode}'; expected one of {sorted(KV_BYTES_PER_ELEM)}",
                    http_status=400,
                    error_code="invalid_request",
                )
            merged["kv_mode"] = kv_mode
            now = time.time()

            self._conn.execute(
                """
                INSERT INTO model_configs (
                    model_id, display_name, track, quant, tier,
                    max_ctx, max_tokens, max_slots, kv_mode,
                    weights_gib, num_layers, num_kv_heads, head_dim,
                    dflash_gib, runtime_overhead_gib, rpm_limit, tpm_limit,
                    enabled, keep_hot, idle_timeout_sec, notes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    track = excluded.track,
                    quant = excluded.quant,
                    tier = excluded.tier,
                    max_ctx = excluded.max_ctx,
                    max_tokens = excluded.max_tokens,
                    max_slots = excluded.max_slots,
                    kv_mode = excluded.kv_mode,
                    weights_gib = excluded.weights_gib,
                    num_layers = excluded.num_layers,
                    num_kv_heads = excluded.num_kv_heads,
                    head_dim = excluded.head_dim,
                    dflash_gib = excluded.dflash_gib,
                    runtime_overhead_gib = excluded.runtime_overhead_gib,
                    rpm_limit = excluded.rpm_limit,
                    tpm_limit = excluded.tpm_limit,
                    enabled = excluded.enabled,
                    keep_hot = excluded.keep_hot,
                    idle_timeout_sec = excluded.idle_timeout_sec,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (
                    model_id,
                    str(merged["display_name"]).strip() or model_id,
                    str(merged["track"]).strip() or "auto",
                    str(merged["quant"]).strip() or "q4_k_xl",
                    str(merged["tier"]).strip() or "auto",
                    _validate_positive_int("max_ctx", int(merged["max_ctx"])),
                    _validate_positive_int("max_tokens", int(merged["max_tokens"])),
                    _validate_positive_int("max_slots", int(merged["max_slots"])),
                    kv_mode,
                    float(merged["weights_gib"]),
                    _validate_positive_int("num_layers", int(merged["num_layers"])),
                    _validate_positive_int("num_kv_heads", int(merged["num_kv_heads"])),
                    _validate_positive_int("head_dim", int(merged["head_dim"])),
                    float(merged["dflash_gib"]),
                    float(merged["runtime_overhead_gib"]),
                    None if merged["rpm_limit"] is None else _validate_positive_int("rpm_limit", int(merged["rpm_limit"])),
                    None if merged["tpm_limit"] is None else _validate_positive_int("tpm_limit", int(merged["tpm_limit"])),
                    1 if (merged["enabled"].strip().lower() not in ("0", "false", "no", "off", "") if isinstance(merged["enabled"], str) else bool(merged["enabled"])) else 0,
                    1 if (merged["keep_hot"].strip().lower() not in ("0", "false", "no", "off", "") if isinstance(merged["keep_hot"], str) else bool(merged["keep_hot"])) else 0,
                    max(0, int(merged["idle_timeout_sec"])),
                    str(merged["notes"] or ""),
                    now,
                ),
            )
            self._record_audit_locked(
                "model.upserted",
                target_type="model",
                target_id=model_id,
                details={
                    "max_ctx": int(merged["max_ctx"]),
                    "max_tokens": int(merged["max_tokens"]),
                    "max_slots": int(merged["max_slots"]),
                },
            )
            self._conn.commit()
            result = self.get_model_config(model_id)
            assert result is not None
            return result

    def delete_model_config(self, model_id: str) -> bool:
        if not isinstance(model_id, str) or not model_id.strip():
            return False
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM model_configs WHERE model_id = ?",
                (model_id.strip(),),
            )
            if cur.rowcount > 0:
                self._record_audit_locked(
                    "model.deleted",
                    target_type="model",
                    target_id=model_id.strip(),
                )
            self._conn.commit()
            return cur.rowcount > 0

    def list_routing_groups(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT name, members_json, strategy, description, updated_at
                FROM routing_groups
                ORDER BY name ASC
                """
            ).fetchall()
            out: dict[str, dict[str, Any]] = {}
            for row in rows:
                try:
                    members = json.loads(row["members_json"])
                    if not isinstance(members, list):
                        members = []
                except (TypeError, json.JSONDecodeError):
                    members = []
                out[row["name"]] = {
                    "name": row["name"],
                    "members": [str(m).strip() for m in members if str(m).strip()],
                    "strategy": str(row["strategy"] or "priority"),
                    "description": str(row["description"] or ""),
                    "updated_at": float(row["updated_at"]),
                }
            return out

    def upsert_routing_group(
        self,
        name: str,
        members: Any,
        strategy: str = "priority",
        description: str = "",
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip():
            raise AccessControlError(
                "Routing group name must be a non-empty string",
                http_status=400,
                error_code="invalid_request",
            )
        clean_name = name.strip()
        if isinstance(members, (str, bytes)) or not isinstance(members, (list, tuple)):
            raise AccessControlError(
                "Field 'members' must be a list of model names",
                http_status=400,
                error_code="invalid_request",
            )
        cleaned_members: list[str] = []
        seen: set[str] = set()
        for raw in members:
            item = str(raw).strip()
            if item and item not in seen:
                seen.add(item)
                cleaned_members.append(item)
        strat = str(strategy or "priority").strip().lower()
        if strat not in ("priority", "round_robin"):
            raise AccessControlError(
                f"Invalid routing strategy '{strategy}'; expected 'priority' or 'round_robin'",
                http_status=400,
                error_code="invalid_request",
            )
        desc = str(description or "")
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO routing_groups (name, members_json, strategy, description, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    members_json = excluded.members_json,
                    strategy = excluded.strategy,
                    description = excluded.description,
                    updated_at = excluded.updated_at
                """,
                (clean_name, json.dumps(cleaned_members), strat, desc, now),
            )
            self._record_audit_locked(
                "routing_group.upserted",
                target_type="routing_group",
                target_id=clean_name,
                details={"members": cleaned_members, "strategy": strat},
            )
            self._conn.commit()
            return {
                "name": clean_name,
                "members": cleaned_members,
                "strategy": strat,
                "description": desc,
                "updated_at": now,
            }

    def delete_routing_group(self, name: str) -> bool:
        if not isinstance(name, str) or not name.strip():
            return False
        clean_name = name.strip()
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM routing_groups WHERE name = ?",
                (clean_name,),
            )
            if cur.rowcount > 0:
                self._record_audit_locked(
                    "routing_group.deleted",
                    target_type="routing_group",
                    target_id=clean_name,
                )
            self._conn.commit()
            return cur.rowcount > 0
