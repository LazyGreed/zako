"""Quota enforcement, request leases, RAM usage buffering, and usage analytics."""
from __future__ import annotations

import collections
import time
from typing import Any

from .access_types import (
    AccessControlError,
    AuthContext,
    ForbiddenError,
    LimitExceededError,
    QuotaExceededError,
    RequestLease,
)


class AccessUsageMixin:
    """Rate limits, concurrency leases, RAM usage deltas, flushing, and summaries."""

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

        # 1. Model access check (pure CPU)
        if "*" not in ctx.allowed_models:
            if not ctx.allowed_models or (model and model not in ctx.allowed_models):
                raise ForbiddenError(
                    f"Model '{model}' is not permitted for user '{ctx.username}'"
                )

        # Lock-free SQLite reads on WAL file DBs (serialized on :memory:)
        with self._db.read_conn():
            model_max_ctx, model_max_tokens = self._lookup_model_limits_locked(model)
            settings = self._load_settings()

        eff_max_ctx = min(ctx.eff_max_ctx, model_max_ctx) if model_max_ctx else ctx.eff_max_ctx
        eff_max_tokens = min(ctx.eff_max_tokens, model_max_tokens) if model_max_tokens else ctx.eff_max_tokens

        # 2. Context length check
        if prompt_est > eff_max_ctx:
            raise LimitExceededError(
                f"Prompt tokens ({prompt_est}) exceed maximum context ({eff_max_ctx})",
                error_code="context_length_exceeded",
            )

        with self._mem_lock:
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

        with self._mem_lock:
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

        with self._db.write_conn():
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
        with self._db.write_conn():
            with self._mem_lock:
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

    def list_model_usage(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._db.read_conn():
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
        with self._db.read_conn():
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
        with self._db.read_conn():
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
