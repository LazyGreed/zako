"""User-Based Access Control (RBAC, API keys, quotas, rate limits, SQLite persistence) for zako_serving."""
from __future__ import annotations

import collections
import importlib
import os
import pathlib
import sqlite3
import threading
import time
from typing import Any, Callable

from .model_configs import (
    DEFAULT_MODEL_PRESETS,
    KV_BYTES_PER_ELEM,
    calculate_model_resources,
)
from zako_serving.totp import (
    build_otpauth_uri,
    compute_totp_code,
    generate_qr_svg_data_uri,
    generate_totp_secret,
)

_pkg = __package__ or "zako_serving"
_key_policies = importlib.import_module(".key_policies", _pkg)
_access_types = importlib.import_module(".access_types", _pkg)
_access_db = importlib.import_module(".access_db", _pkg)
_access_auth = importlib.import_module(".access_auth", _pkg)
_access_users = importlib.import_module(".access_users", _pkg)
_access_keys = importlib.import_module(".access_keys", _pkg)
_access_usage = importlib.import_module(".access_usage", _pkg)
_access_catalog = importlib.import_module(".access_catalog", _pkg)

# Re-export public & internal symbols for 100% backward compatibility.
DEFAULT_USER_PASSWORD = _access_types.DEFAULT_USER_PASSWORD
DEFAULT_ADMIN_PASSWORD = _access_types.DEFAULT_ADMIN_PASSWORD
_LEGACY_DEFAULT_ADMIN_PASSWORDS = _access_types._LEGACY_DEFAULT_ADMIN_PASSWORDS
SESSION_COOKIE_NAME = _access_types.SESSION_COOKIE_NAME
DEFAULT_SESSION_TTL_S = _access_types.DEFAULT_SESSION_TTL_S
DEFAULT_USAGE_FLUSH_INTERVAL_S = _access_types.DEFAULT_USAGE_FLUSH_INTERVAL_S
DEFAULT_MAX_KEYS_PER_USER = _access_types.DEFAULT_MAX_KEYS_PER_USER
LOGIN_RATE_LIMIT_MAX = _access_types.LOGIN_RATE_LIMIT_MAX
LOGIN_RATE_LIMIT_WINDOW_S = _access_types.LOGIN_RATE_LIMIT_WINDOW_S
AUTH_ATTEMPT_MAX_KEYS = _access_types.AUTH_ATTEMPT_MAX_KEYS
_SESSION_SECRET_KEY = _access_types._SESSION_SECRET_KEY
_VALID_ROLES = _access_types._VALID_ROLES
_ADMIN_ROLES = _access_types._ADMIN_ROLES
_TRUTHY_ENV = _access_types._TRUTHY_ENV
_FALSY_ENV = _access_types._FALSY_ENV
_SETTINGS_INT_FIELDS = _access_types._SETTINGS_INT_FIELDS
_SETTINGS_BOOL_FIELDS = _access_types._SETTINGS_BOOL_FIELDS
_SETTINGS_ALL_FIELDS = _access_types._SETTINGS_ALL_FIELDS
_USER_LIMIT_FIELDS = _access_types._USER_LIMIT_FIELDS
_USER_PATCH_FIELDS = _access_types._USER_PATCH_FIELDS

AccessControlError = _access_types.AccessControlError
UnauthorizedError = _access_types.UnauthorizedError
ForbiddenError = _access_types.ForbiddenError
QuotaExceededError = _access_types.QuotaExceededError
LimitExceededError = _access_types.LimitExceededError
GlobalSettings = _access_types.GlobalSettings
AuthContext = _access_types.AuthContext
RequestLease = _access_types.RequestLease
SQLitePool = _access_db.SQLitePool

_hash_api_key = _access_types._hash_api_key
_make_key_prefix = _access_types._make_key_prefix
_generate_raw_key = _access_types._generate_raw_key
_validate_positive_int = _access_types._validate_positive_int
_validate_bool = _access_types._validate_bool
_validate_allowed_models = _access_types._validate_allowed_models
_hash_password = _access_types._hash_password
_verify_password = _access_types._verify_password
_is_default_admin_password = _access_types._is_default_admin_password
_validate_email = _access_types._validate_email
_b64u_encode = _access_types._b64u_encode
_b64u_decode = _access_types._b64u_decode
_sign_session_token = _access_types._sign_session_token
_verify_session_token = _access_types._verify_session_token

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
    "SQLitePool",
    "AccessController",
]


class AccessController(
    _access_db.AccessDBMixin,
    _access_auth.AccessAuthMixin,
    _access_users.AccessUsersMixin,
    _access_keys.AccessKeysMixin,
    _access_usage.AccessUsageMixin,
    _access_catalog.AccessCatalogMixin,
):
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
        self._db = SQLitePool(db_path)
        self._lock = self._db.write_lock
        self._mem_lock = threading.RLock()
        self._is_memory = self._db.is_memory
        self._db_target = self._db.db_target
        self._clock: Callable[[], float] = time.monotonic
        self._active_per_user: dict[str, int] = {}
        self._active_global: int = 0
        self._rpm_windows: dict[str, collections.deque[float]] = {}
        self._login_attempts: dict[str, collections.deque[float]] = {}
        self._login_ip_attempts: collections.OrderedDict[str, collections.deque[float]] = (
            collections.OrderedDict()
        )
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

        with self._db.write_conn():
            self._init_db()
            self._apply_init_auth_override(require_auth)
            self._bootstrap_admin(bootstrap_admin_key)

        if self._flush_interval_s > 0.0:
            self._start_flush_thread()

    @property
    def _conn(self) -> sqlite3.Connection:
        """Return the current thread's pooled SQLite connection (or shared :memory: conn)."""
        return self._db.conn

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
        with self._db.write_conn():
            if self._closed:
                return
            if self._flush_on_close:
                try:
                    self.flush_usage_to_db()
                except Exception:
                    pass
            self._closed = True
            self._db.close()

    def __enter__(self) -> AccessController:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
