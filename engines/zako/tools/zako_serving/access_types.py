"""Shared types, constants, exceptions, and crypto/validation helpers for access control."""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from typing import Any, Callable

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

