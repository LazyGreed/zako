"""Authentication, sessions, login rate-limiting, passwords, and TOTP for access control."""
from __future__ import annotations

import collections
import hmac
import importlib
import json
import secrets
import sqlite3
import sys
import time
from typing import Any, Mapping
from urllib.parse import urlsplit

from .access_types import (
    AUTH_ATTEMPT_MAX_KEYS,
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_USER_PASSWORD,
    LOGIN_RATE_LIMIT_MAX,
    LOGIN_RATE_LIMIT_WINDOW_S,
    SESSION_COOKIE_NAME,
    _ADMIN_ROLES,
    AccessControlError,
    AuthContext,
    ForbiddenError,
    LimitExceededError,
    UnauthorizedError,
    _hash_api_key,
    _hash_password,
    _sign_session_token,
    _verify_password,
    _verify_session_token,
)
from .totp import (
    build_otpauth_uri,
    compute_totp_code,
    generate_qr_svg_data_uri,
    generate_totp_secret,
)

_key_policies = importlib.import_module(".key_policies", __package__ or "zako_serving")


def _get_auth_attempt_max_keys() -> int:
    ac_mod = sys.modules.get((__package__ or "zako_serving") + ".access_control")
    if ac_mod is not None and hasattr(ac_mod, "AUTH_ATTEMPT_MAX_KEYS"):
        return int(ac_mod.AUTH_ATTEMPT_MAX_KEYS)
    return AUTH_ATTEMPT_MAX_KEYS


class AccessAuthMixin:
    """API key / session authentication, login, password management, and TOTP."""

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

        with self._db.read_conn():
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
            with self._mem_lock:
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

        with self._db.read_conn():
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
        with self._db.read_conn():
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
        with self._db.read_conn():
            sql = """SELECT s.id, s.user_id, s.expires_at, u.username, u.role
                     FROM sessions s JOIN users u ON u.id = s.user_id
                     WHERE s.expires_at > ?"""
            args: list[Any] = [int(time.time())]
            if user_id is not None:
                sql += " AND s.user_id = ?"
                args.append(user_id)
            return [dict(r) for r in self._conn.execute(sql + " ORDER BY s.expires_at DESC", args)]

    def revoke_user_sessions(self, user_id: str) -> int:
        with self._db.write_conn():
            cur = self._conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            self._conn.commit()
            return cur.rowcount

    def revoke_session_by_id(self, session_id: str, user_id: str | None = None) -> bool:
        with self._db.write_conn():
            if user_id is None:
                cur = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            else:
                cur = self._conn.execute("DELETE FROM sessions WHERE id = ? AND user_id = ?",
                                         (session_id, user_id))
            self._conn.commit()
            return bool(cur.rowcount)

    def _auth_attempt_locked(self, key: str, *, limit: int = LOGIN_RATE_LIMIT_MAX) -> None:
        with self._mem_lock:
            now = self._clock()
            cutoff = now - LOGIN_RATE_LIMIT_WINDOW_S
            # Only IP addresses have untrusted cardinality. Evict least-recently-used
            # sources rather than denying every new source or existing account.
            is_ip = key.startswith("ip:")
            windows = self._login_ip_attempts if is_ip else self._login_attempts
            for stale in [k for k, q in windows.items() if not q or q[-1] <= cutoff]:
                del windows[stale]
            if is_ip and key not in windows:
                while len(windows) >= _get_auth_attempt_max_keys():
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

        with self._db.write_conn():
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
        with self._db.write_conn():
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
        with self._db.write_conn():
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
        with self._db.write_conn():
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
        with self._db.write_conn():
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
        with self._db.write_conn():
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
        with self._db.write_conn():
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
