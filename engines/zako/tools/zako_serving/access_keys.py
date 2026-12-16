"""API key lifecycle, policy management, and self-service keys for access control."""
from __future__ import annotations

import importlib
import json
import secrets
import sqlite3
import time
from typing import Any

from .access_types import (
    AccessControlError,
    ForbiddenError,
    LimitExceededError,
    _generate_raw_key,
    _hash_api_key,
    _make_key_prefix,
)

_key_policies = importlib.import_module(".key_policies", __package__ or "zako_serving")


class AccessKeysMixin:
    """API key creation, listing, policy updates, and revocation."""

    def _serialize_key_row(self, row: sqlite3.Row) -> dict[str, Any]:
        with self._mem_lock:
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
        with self._db.read_conn():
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

        with self._db.write_conn():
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
        with self._db.write_conn():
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
        with self._db.write_conn():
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
        with self._db.write_conn():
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
        with self._db.write_conn():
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
            with self._mem_lock:
                self._key_usage_ram.pop(key_id, None)
            return cur.rowcount > 0

    list_api_keys = list_keys

    create_api_key = create_key
