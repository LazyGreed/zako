"""User CRUD, role guards, and admin account linking for access control."""
from __future__ import annotations

import json
import secrets
import sqlite3
import time
from typing import Any

from .access_types import (
    DEFAULT_USER_PASSWORD,
    _ADMIN_ROLES,
    _USER_LIMIT_FIELDS,
    _USER_PATCH_FIELDS,
    _VALID_ROLES,
    AccessControlError,
    ForbiddenError,
    LimitExceededError,
    UnauthorizedError,
    _hash_password,
    _validate_allowed_models,
    _validate_bool,
    _validate_email,
    _validate_positive_int,
)


class AccessUsersMixin:
    """User management, serialization with RAM deltas, and role enforcement."""

    def _serialize_user_row(self, row: sqlite3.Row) -> dict[str, Any]:
        with self._mem_lock:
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
        with self._db.read_conn():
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

        with self._db.write_conn():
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

        with self._db.write_conn():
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
        with self._db.write_conn():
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
            with self._mem_lock:
                self._active_per_user.pop(user_id, None)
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
        with self._db.write_conn():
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
