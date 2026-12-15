"""User-Based Access Control (RBAC, API keys, quotas, rate limits, SQLite persistence) for zako_serving."""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import hmac
import json
import os
import pathlib
import secrets
import sqlite3
import threading
import time
from typing import Any, Callable, Mapping

__all__ = [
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

_VALID_ROLES = frozenset({"admin", "user"})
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
_USER_PATCH_FIELDS = _USER_LIMIT_FIELDS | frozenset({"username", "role", "enabled", "allowed_models"})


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
    default_max_ctx: int = 262144
    default_max_tokens: int = 8192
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


@dataclasses.dataclass
class RequestLease:
    """Active request concurrency lease; idempotently releases slot and records token usage."""

    ctx: AuthContext
    clamped_max_tokens: int
    eff_max_ctx: int
    _on_release: Callable[[int, int], None] | None = dataclasses.field(
        default=None, repr=False, compare=False
    )
    _released: bool = dataclasses.field(default=False, init=False, repr=False, compare=False)
    _lock: threading.Lock = dataclasses.field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def release(self, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        if self._on_release is not None:
            self._on_release(max(0, int(prompt_tokens)), max(0, int(completion_tokens)))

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


class AccessController:
    """Thread-safe RBAC, API key manager, quota enforcer, and SQLite persistence layer."""

    def __init__(
        self,
        db_path: str | pathlib.Path | None = None,
        *,
        require_auth: bool | None = None,
        bootstrap_admin_key: str | None = None,
        no_nvme_writes: bool | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._clock: Callable[[], float] = time.monotonic
        self._active_per_user: dict[str, int] = {}
        self._active_global: int = 0
        self._rpm_windows: dict[str, collections.deque[float]] = {}
        self._user_usage_ram: dict[str, dict[str, Any]] = {}
        self._key_usage_ram: dict[str, dict[str, Any]] = {}
        if no_nvme_writes is not None:
            self._no_nvme_writes = bool(no_nvme_writes)
        else:
            env_nvme = os.environ.get("ZAKO_NO_NVME_WRITES")
            self._no_nvme_writes = not (
                env_nvme is not None and env_nvme.strip().lower() in _FALSY_ENV
            )
        self.bootstrap_admin_key: str | None = None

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

        self._conn = sqlite3.connect(self._db_target, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA temp_store = MEMORY")

        with self._lock:
            self._init_db()
            self._apply_init_auth_override(require_auth)
            self._bootstrap_admin(bootstrap_admin_key)

    def close(self) -> None:
        with self._lock:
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
                total_requests INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_api_keys_user_id ON api_keys(user_id);
            CREATE INDEX IF NOT EXISTS idx_api_keys_key_hash ON api_keys(key_hash);
            """
        )

        # Ensure default settings keys exist without overwriting existing values.
        defaults = GlobalSettings().to_dict()
        for key, value in defaults.items():
            self._conn.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                (key, json.dumps(value)),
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
        row = self._conn.execute(
            "SELECT id FROM users WHERE role = 'admin' LIMIT 1"
        ).fetchone()
        if row is not None:
            self.bootstrap_admin_key = None
            return

        now = time.time()
        user_id = f"usr_{secrets.token_hex(8)}"
        self._conn.execute(
            """
            INSERT INTO users (
                id, username, role, enabled, max_ctx, max_tokens, max_rpm,
                max_concurrent, allowed_models, total_requests,
                total_prompt_tokens, total_completion_tokens, created_at, last_seen_at
            ) VALUES (?, 'admin', 'admin', 1, NULL, NULL, NULL, NULL, '["*"]', 0, 0, 0, ?, NULL)
            """,
            (user_id, now),
        )

        raw_key = bootstrap_admin_key or os.environ.get("ZAKO_ADMIN_KEY") or _generate_raw_key("zako_adm_")
        raw_key = raw_key.strip()
        if not raw_key:
            raw_key = _generate_raw_key("zako_adm_")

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
        self._conn.commit()
        self.bootstrap_admin_key = raw_key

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

    def authenticate(self, token: str | None, *, require_admin: bool = False) -> AuthContext:
        if not token or not isinstance(token, str) or not token.strip():
            raise UnauthorizedError("Missing API key")

        candidate_hash = _hash_api_key(token.strip())
        now = time.time()

        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    k.id AS key_id,
                    k.key_hash AS key_hash,
                    k.enabled AS key_enabled,
                    k.expires_at AS key_expires_at,
                    u.id AS user_id,
                    u.username AS username,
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

            if require_admin and row["role"] != "admin":
                raise ForbiddenError("Admin role required")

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
                role=row["role"],
                key_id=row["key_id"],
                eff_max_ctx=eff_max_ctx,
                eff_max_tokens=eff_max_tokens,
                eff_max_rpm=eff_max_rpm,
                eff_max_concurrent=eff_max_concurrent,
                allowed_models=list(allowed_models),
            )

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

            # 2. Context length check
            if prompt_est > ctx.eff_max_ctx:
                raise LimitExceededError(
                    f"Prompt tokens ({prompt_est}) exceed maximum context ({ctx.eff_max_ctx})",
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
                ctx.eff_max_tokens
                if requested_max_tokens is None
                else max(1, int(requested_max_tokens))
            )
            remaining_ctx = max(1, ctx.eff_max_ctx - prompt_est)
            clamped_max_tokens = min(base_tokens, ctx.eff_max_tokens, remaining_ctx)

            # 6. Acquire counters
            window.append(now)
            self._active_per_user[ctx.user_id] = user_active + 1
            self._active_global += 1

        def _release_callback(prompt_tokens: int, completion_tokens: int) -> None:
            self._release_lease(
                user_id=ctx.user_id,
                key_id=ctx.key_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        return RequestLease(
            ctx=ctx,
            clamped_max_tokens=clamped_max_tokens,
            eff_max_ctx=ctx.eff_max_ctx,
            _on_release=_release_callback,
        )

    def _release_lease(
        self,
        *,
        user_id: str,
        key_id: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        now = time.time()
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
                        "last_seen_at": now,
                    }
                else:
                    u_ram["total_requests"] += 1
                    u_ram["total_prompt_tokens"] += prompt_tokens
                    u_ram["total_completion_tokens"] += completion_tokens
                    prev_seen = u_ram["last_seen_at"]
                    u_ram["last_seen_at"] = now if prev_seen is None else max(prev_seen, now)

                k_ram = self._key_usage_ram.get(key_id)
                if k_ram is None:
                    self._key_usage_ram[key_id] = {
                        "total_requests": 1,
                        "last_used_at": now,
                    }
                else:
                    k_ram["total_requests"] += 1
                    prev_used = k_ram["last_used_at"]
                    k_ram["last_used_at"] = now if prev_used is None else max(prev_used, now)
                return

            self._conn.execute(
                """
                UPDATE users
                SET total_requests = total_requests + 1,
                    total_prompt_tokens = total_prompt_tokens + ?,
                    total_completion_tokens = total_completion_tokens + ?,
                    last_seen_at = ?
                WHERE id = ?
                """,
                (prompt_tokens, completion_tokens, now, user_id),
            )
            self._conn.execute(
                """
                UPDATE api_keys
                SET total_requests = total_requests + 1,
                    last_used_at = ?
                WHERE id = ?
                """,
                (now, key_id),
            )
            self._conn.commit()

    def flush_usage_to_db(self) -> None:
        """Explicitly flush accumulated in-RAM usage deltas to SQLite."""
        with self._lock:
            if not self._user_usage_ram and not self._key_usage_ram:
                return
            for user_id, delta in self._user_usage_ram.items():
                seen = delta["last_seen_at"]
                self._conn.execute(
                    """
                    UPDATE users
                    SET total_requests = total_requests + ?,
                        total_prompt_tokens = total_prompt_tokens + ?,
                        total_completion_tokens = total_completion_tokens + ?,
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
                        used,
                        used,
                        used,
                        used,
                        key_id,
                    ),
                )
            self._conn.commit()
            self._user_usage_ram.clear()
            self._key_usage_ram.clear()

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
            self._conn.commit()
            return self._load_settings().to_dict()

    def _serialize_user_row(self, row: sqlite3.Row) -> dict[str, Any]:
        user_id = row["id"]
        try:
            allowed_models = json.loads(row["allowed_models"])
        except (TypeError, json.JSONDecodeError):
            allowed_models = ["*"]
        total_requests = row["total_requests"]
        total_prompt_tokens = row["total_prompt_tokens"]
        total_completion_tokens = row["total_completion_tokens"]
        last_seen_at = row["last_seen_at"]
        ram = self._user_usage_ram.get(user_id)
        if ram is not None:
            total_requests += ram["total_requests"]
            total_prompt_tokens += ram["total_prompt_tokens"]
            total_completion_tokens += ram["total_completion_tokens"]
            ram_seen = ram["last_seen_at"]
            if ram_seen is not None:
                last_seen_at = ram_seen if last_seen_at is None else max(last_seen_at, ram_seen)
        return {
            "id": user_id,
            "username": row["username"],
            "role": row["role"],
            "enabled": bool(row["enabled"]),
            "max_ctx": row["max_ctx"],
            "max_tokens": row["max_tokens"],
            "max_rpm": row["max_rpm"],
            "max_concurrent": row["max_concurrent"],
            "allowed_models": allowed_models,
            "total_requests": total_requests,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "created_at": row["created_at"],
            "last_seen_at": last_seen_at,
            "key_count": row["key_count"],
            "active_requests": self._active_per_user.get(user_id, 0),
        }

    def _fetch_user_dict(self, user_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT u.*, COUNT(k.id) AS key_count
            FROM users u
            LEFT JOIN api_keys k ON k.user_id = u.id
            WHERE u.id = ?
            GROUP BY u.id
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
                SELECT u.*, COUNT(k.id) AS key_count
                FROM users u
                LEFT JOIN api_keys k ON k.user_id = u.id
                GROUP BY u.id
                ORDER BY u.created_at ASC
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
    ) -> dict[str, Any]:
        if not isinstance(username, str) or not username.strip():
            raise AccessControlError(
                "Username must be a non-empty string",
                http_status=400,
                error_code="invalid_request",
            )
        clean_username = username.strip()
        if role not in _VALID_ROLES:
            raise AccessControlError(
                f"Invalid role '{role}'; expected 'admin' or 'user'",
                http_status=400,
                error_code="invalid_request",
            )
        clean_enabled = _validate_bool("enabled", enabled)
        clean_models = _validate_allowed_models(allowed_models)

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
                        id, username, role, enabled, max_ctx, max_tokens, max_rpm,
                        max_concurrent, allowed_models, total_requests,
                        total_prompt_tokens, total_completion_tokens, created_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?, NULL)
                    """,
                    (
                        user_id,
                        clean_username,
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
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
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
            "SELECT COUNT(*) FROM users WHERE role = 'admin' AND enabled = 1"
        ).fetchone()
        return int(row[0])

    def update_user(self, user_id: str, patch: dict[str, Any]) -> dict[str, Any]:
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
        for key, value in patch.items():
            if key == "username":
                if not isinstance(value, str) or not value.strip():
                    raise AccessControlError(
                        "Username must be a non-empty string",
                        http_status=400,
                        error_code="invalid_request",
                    )
                updates["username"] = value.strip()
            elif key == "role":
                if value not in _VALID_ROLES:
                    raise AccessControlError(
                        f"Invalid role '{value}'; expected 'admin' or 'user'",
                        http_status=400,
                        error_code="invalid_request",
                    )
                updates["role"] = value
            elif key == "enabled":
                updates["enabled"] = 1 if _validate_bool("enabled", value) else 0
            elif key == "allowed_models":
                updates["allowed_models"] = json.dumps(_validate_allowed_models(value))
            elif key in _USER_LIMIT_FIELDS:
                updates[key] = None if value is None else _validate_positive_int(key, value)

        with self._lock:
            existing = self._conn.execute(
                "SELECT id, role, enabled FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if existing is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="user_not_found",
                )

            currently_enabled_admin = existing["role"] == "admin" and bool(existing["enabled"])
            new_role = updates.get("role", existing["role"])
            new_enabled = bool(updates.get("enabled", existing["enabled"]))
            if currently_enabled_admin and (new_role != "admin" or not new_enabled):
                if self._count_enabled_admins() <= 1:
                    raise ForbiddenError("Cannot disable or demote the last enabled admin")

            if updates:
                assignments = ", ".join(f"{col} = ?" for col in updates)
                params = list(updates.values()) + [user_id]
                try:
                    self._conn.execute(
                        f"UPDATE users SET {assignments} WHERE id = ?",
                        params,
                    )
                    self._conn.commit()
                except sqlite3.IntegrityError as exc:
                    raise AccessControlError(
                        f"Username '{updates.get('username')}' already exists",
                        http_status=400,
                        error_code="duplicate_username",
                    ) from exc

            updated = self._fetch_user_dict(user_id)
            assert updated is not None
            return updated

    def delete_user(self, user_id: str) -> bool:
        with self._lock:
            existing = self._conn.execute(
                "SELECT id, role, enabled FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if existing is None:
                return False

            if existing["role"] == "admin" and bool(existing["enabled"]):
                if self._count_enabled_admins() <= 1:
                    raise ForbiddenError("Cannot delete the last enabled admin")

            key_rows = self._conn.execute(
                "SELECT id FROM api_keys WHERE user_id = ?", (user_id,)
            ).fetchall()
            self._conn.execute("DELETE FROM api_keys WHERE user_id = ?", (user_id,))
            self._conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            self._conn.commit()
            self._rpm_windows.pop(user_id, None)
            self._user_usage_ram.pop(user_id, None)
            for krow in key_rows:
                self._key_usage_ram.pop(krow["id"], None)
            return True

    def _serialize_key_row(self, row: sqlite3.Row) -> dict[str, Any]:
        key_id = row["id"]
        total_requests = row["total_requests"]
        last_used_at = row["last_used_at"]
        ram = self._key_usage_ram.get(key_id)
        if ram is not None:
            total_requests += ram["total_requests"]
            ram_used = ram["last_used_at"]
            if ram_used is not None:
                last_used_at = ram_used if last_used_at is None else max(last_used_at, ram_used)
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
        }

    def list_keys(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if user_id is not None:
                rows = self._conn.execute(
                    """
                    SELECT k.id, k.user_id, u.username, k.name, k.key_prefix,
                           k.enabled, k.created_at, k.expires_at, k.last_used_at, k.total_requests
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
                           k.enabled, k.created_at, k.expires_at, k.last_used_at, k.total_requests
                    FROM api_keys k
                    JOIN users u ON u.id = k.user_id
                    ORDER BY k.created_at ASC
                    """
                ).fetchall()
            return [self._serialize_key_row(row) for row in rows]

    def create_key(
        self,
        user_id: str,
        name: str = "default",
        expires_at: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name.strip():
            raise AccessControlError(
                "Key name must be a non-empty string",
                http_status=400,
                error_code="invalid_request",
            )
        if expires_at is not None and (
            isinstance(expires_at, bool) or not isinstance(expires_at, (int, float))
        ):
            raise AccessControlError(
                "expires_at must be a Unix timestamp or None",
                http_status=400,
                error_code="invalid_request",
            )

        with self._lock:
            user = self._conn.execute(
                "SELECT id, username FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if user is None:
                raise AccessControlError(
                    f"User '{user_id}' not found",
                    http_status=404,
                    error_code="user_not_found",
                )

            raw_key = _generate_raw_key("zako_")
            key_id = f"key_{secrets.token_hex(8)}"
            now = time.time()
            self._conn.execute(
                """
                INSERT INTO api_keys (
                    id, user_id, name, key_hash, key_prefix, enabled,
                    created_at, expires_at, last_used_at, total_requests
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, NULL, 0)
                """,
                (
                    key_id,
                    user_id,
                    name.strip(),
                    _hash_api_key(raw_key),
                    _make_key_prefix(raw_key),
                    now,
                    None if expires_at is None else float(expires_at),
                ),
            )
            self._conn.commit()

            row = self._conn.execute(
                """
                SELECT k.id, k.user_id, u.username, k.name, k.key_prefix,
                       k.enabled, k.created_at, k.expires_at, k.last_used_at, k.total_requests
                FROM api_keys k
                JOIN users u ON u.id = k.user_id
                WHERE k.id = ?
                """,
                (key_id,),
            ).fetchone()
            assert row is not None
            return {
                "key": self._serialize_key_row(row),
                "raw_key": raw_key,
            }

    def revoke_key(self, key_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE api_keys SET enabled = 0 WHERE id = ?",
                (key_id,),
            )
            self._conn.commit()
            self._key_usage_ram.pop(key_id, None)
            return cur.rowcount > 0

    def get_dashboard_summary(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            settings = self._load_settings()
            users = self.list_users()
            keys = self.list_keys()

            enabled_users = sum(1 for u in users if u["enabled"])
            active_keys = sum(
                1
                for k in keys
                if k["enabled"] and (k["expires_at"] is None or k["expires_at"] > now)
            )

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
                    "total_requests": sum(u["total_requests"] for u in users),
                    "total_prompt_tokens": sum(u["total_prompt_tokens"] for u in users),
                    "total_completion_tokens": sum(u["total_completion_tokens"] for u in users),
                },
                "users": users,
                "keys": keys,
            }
