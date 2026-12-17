"""Audit/operator logs, node policies, model configs, and routing groups for access control."""
from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .access_types import AccessControlError, AuthContext, _validate_positive_int
from .model_configs import KV_BYTES_PER_ELEM, calculate_model_resources

_VALID_SCHEDULE_DAYS: tuple[str, ...] = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_VALID_SCHEDULE_DAYS_SET = frozenset(_VALID_SCHEDULE_DAYS)
_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_FIXED_OFFSET_RE = re.compile(r"^([+-])(\d{2}):(\d{2})$")


def _validate_schedule_hhmm(field: str, raw: Any) -> str:
    if not isinstance(raw, str):
        raise AccessControlError(
            f"Field '{field}' must be an HH:MM 24-hour string",
            http_status=400,
            error_code="invalid_schedule",
        )
    s = raw.strip()
    if not _HHMM_RE.match(s):
        raise AccessControlError(
            f"Invalid {field} '{raw}'; expected HH:MM (00:00-23:59)",
            http_status=400,
            error_code="invalid_schedule",
        )
    return s


def _validate_schedule_timezone(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise AccessControlError(
            "Field 'timezone' must be a non-empty string (e.g. '+07:00', 'UTC', or 'Asia/Phnom_Penh')",
            http_status=400,
            error_code="invalid_schedule",
        )
    tz_str = raw.strip()
    if tz_str.upper() in ("UTC", "Z"):
        return "UTC"
    m = _FIXED_OFFSET_RE.match(tz_str)
    if m:
        hh = int(m.group(2))
        mm = int(m.group(3))
        if hh > 23 or mm > 59:
            raise AccessControlError(
                f"Invalid timezone offset '{tz_str}'; expected ±HH:MM within ±23:59",
                http_status=400,
                error_code="invalid_schedule",
            )
        return tz_str
    try:
        ZoneInfo(tz_str)
    except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
        raise AccessControlError(
            f"Invalid timezone '{tz_str}': {exc}",
            http_status=400,
            error_code="invalid_schedule",
        ) from exc
    return tz_str


def _validate_schedule_days(raw: Any) -> list[str]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (list, tuple)):
        raise AccessControlError(
            "Field 'days' must be a list of day abbreviations (mon..sun)",
            http_status=400,
            error_code="invalid_schedule",
        )
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise AccessControlError(
                f"Invalid day '{item}'; expected one of {', '.join(_VALID_SCHEDULE_DAYS)}",
                http_status=400,
                error_code="invalid_schedule",
            )
        day = item.strip().lower()
        if day not in _VALID_SCHEDULE_DAYS_SET:
            raise AccessControlError(
                f"Invalid day '{item}'; expected one of {', '.join(_VALID_SCHEDULE_DAYS)}",
                http_status=400,
                error_code="invalid_schedule",
            )
        seen.add(day)
    return [d for d in _VALID_SCHEDULE_DAYS if d in seen]


def _validate_schedule_bool(field: str, raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    raise AccessControlError(
        f"Field '{field}' must be a boolean",
        http_status=400,
        error_code="invalid_schedule",
    )


def _validate_schedule_non_negative_int(field: str, raw: Any) -> int:
    if isinstance(raw, bool):
        raise AccessControlError(
            f"Field '{field}' must be a non-negative integer",
            http_status=400,
            error_code="invalid_schedule",
        )
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise AccessControlError(
            f"Field '{field}' must be a non-negative integer",
            http_status=400,
            error_code="invalid_schedule",
        ) from exc
    if val < 0:
        raise AccessControlError(
            f"Field '{field}' must be >= 0",
            http_status=400,
            error_code="invalid_schedule",
        )
    return val


class AccessCatalogMixin:
    """Operator/audit events, node policies, model catalog configs, and routing groups."""

    def record_operator_event(self, actor: AuthContext, method: str, route: str, status: int) -> None:
        # Never persist request bodies, authorization headers, query strings, or credentials.
        with self._db.write_conn():
            self._conn.execute(
                "INSERT INTO operator_events(timestamp,actor_id,actor_name,method,route,status) VALUES (?,?,?,?,?,?)",
                (time.time(), actor.user_id, actor.username, method[:12], route[:512], status),
            )
            self._conn.execute("DELETE FROM operator_events WHERE id <= "
                               "(SELECT COALESCE(MAX(id),0)-10000 FROM operator_events)")
            self._conn.commit()

    def list_operator_events(self, limit: int = 100, before: int | None = None) -> list[dict[str, Any]]:
        limit = max(1, min(500, int(limit)))
        with self._db.read_conn():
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
        with self._db.write_conn():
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
        with self._db.read_conn():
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
        with self._db.read_conn():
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
        with self._db.write_conn():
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
        with self._db.read_conn():
            rows = self._conn.execute(
                "SELECT * FROM model_configs ORDER BY model_id ASC"
            ).fetchall()
            return [self._serialize_model_config_row(row) for row in rows]

    def get_model_config(self, model_id: str) -> dict[str, Any] | None:
        if not isinstance(model_id, str) or not model_id.strip():
            return None
        with self._db.read_conn():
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

        with self._db.write_conn():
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
            if "idle_timeout_sec" not in payload and "idle_timeout_s" in payload:
                merged["idle_timeout_sec"] = payload["idle_timeout_s"]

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
        with self._db.write_conn():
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
        with self._db.read_conn():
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
        with self._db.write_conn():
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
        with self._db.write_conn():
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

    @staticmethod
    def _warm_schedule_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        try:
            days_raw = json.loads(row["days_json"])
            days = (
                [
                    str(d).strip().lower()
                    for d in days_raw
                    if isinstance(d, str) and str(d).strip().lower() in _VALID_SCHEDULE_DAYS_SET
                ]
                if isinstance(days_raw, list)
                else list(_VALID_SCHEDULE_DAYS)
            )
        except (TypeError, json.JSONDecodeError):
            days = list(_VALID_SCHEDULE_DAYS)
        return {
            "node_name": str(row["node_name"]),
            "model_id": str(row["model_id"]),
            "enabled": bool(row["enabled"]),
            "timezone": str(row["timezone"]),
            "days": days,
            "warm_start": str(row["warm_start"]),
            "warm_end": str(row["warm_end"]),
            "cold_idle_timeout_sec": int(row["cold_idle_timeout_sec"]),
            "unload_on_cold": bool(row["unload_on_cold"]),
            "updated_at": float(row["updated_at"]),
        }

    def list_warm_schedules(self) -> list[dict[str, Any]]:
        with self._db.read_conn():
            rows = self._conn.execute(
                """
                SELECT node_name, model_id, enabled, timezone, days_json,
                       warm_start, warm_end, cold_idle_timeout_sec,
                       unload_on_cold, updated_at
                FROM warm_schedules
                ORDER BY node_name ASC, model_id ASC
                """
            ).fetchall()
            return [self._warm_schedule_row_to_dict(r) for r in rows]

    def get_warm_schedule(self, node_name: str, model_id: str) -> dict[str, Any] | None:
        if not isinstance(node_name, str) or not node_name.strip():
            return None
        if not isinstance(model_id, str) or not model_id.strip():
            return None
        with self._db.read_conn():
            row = self._conn.execute(
                """
                SELECT node_name, model_id, enabled, timezone, days_json,
                       warm_start, warm_end, cold_idle_timeout_sec,
                       unload_on_cold, updated_at
                FROM warm_schedules
                WHERE node_name = ? AND model_id = ?
                """,
                (node_name.strip(), model_id.strip()),
            ).fetchone()
            return self._warm_schedule_row_to_dict(row) if row is not None else None

    def upsert_warm_schedule(
        self,
        node_name: str,
        model_id: str,
        payload: dict[str, Any] | None = None,
        *,
        enabled: Any = None,
        timezone: Any = None,
        days: Any = None,
        warm_start: Any = None,
        warm_end: Any = None,
        cold_idle_timeout_sec: Any = None,
        unload_on_cold: Any = None,
    ) -> dict[str, Any]:
        if not isinstance(node_name, str) or not node_name.strip():
            raise AccessControlError(
                "Field 'node_name' must be a non-empty string",
                http_status=400,
                error_code="invalid_schedule",
            )
        if not isinstance(model_id, str) or not model_id.strip():
            raise AccessControlError(
                "Field 'model_id' must be a non-empty string",
                http_status=400,
                error_code="invalid_schedule",
            )
        clean_node = node_name.strip()
        clean_model = model_id.strip()

        merged_in: dict[str, Any] = {}
        if payload is not None:
            if not isinstance(payload, dict):
                raise AccessControlError(
                    "Schedule payload must be a JSON object",
                    http_status=400,
                    error_code="invalid_schedule",
                )
            merged_in.update(payload)
        for k, v in (
            ("enabled", enabled),
            ("timezone", timezone),
            ("days", days),
            ("warm_start", warm_start),
            ("warm_end", warm_end),
            ("cold_idle_timeout_sec", cold_idle_timeout_sec),
            ("unload_on_cold", unload_on_cold),
        ):
            if v is not None:
                merged_in[k] = v

        with self._db.write_conn():
            existing_row = self._conn.execute(
                """
                SELECT node_name, model_id, enabled, timezone, days_json,
                       warm_start, warm_end, cold_idle_timeout_sec,
                       unload_on_cold, updated_at
                FROM warm_schedules
                WHERE node_name = ? AND model_id = ?
                """,
                (clean_node, clean_model),
            ).fetchone()
            base: dict[str, Any] = (
                self._warm_schedule_row_to_dict(existing_row)
                if existing_row is not None
                else {
                    "enabled": True,
                    "timezone": "+07:00",
                    "days": list(_VALID_SCHEDULE_DAYS),
                    "warm_start": "08:00",
                    "warm_end": "23:00",
                    "cold_idle_timeout_sec": 300,
                    "unload_on_cold": False,
                }
            )
            if "days" not in merged_in and "days_json" in merged_in:
                raw_dj = merged_in["days_json"]
                if isinstance(raw_dj, str):
                    try:
                        merged_in["days"] = json.loads(raw_dj)
                    except json.JSONDecodeError as exc:
                        raise AccessControlError(
                            "Field 'days_json' must be valid JSON array",
                            http_status=400,
                            error_code="invalid_schedule",
                        ) from exc
                else:
                    merged_in["days"] = raw_dj

            eff_enabled = _validate_schedule_bool(
                "enabled", merged_in["enabled"] if "enabled" in merged_in else base["enabled"]
            )
            eff_tz = _validate_schedule_timezone(
                merged_in["timezone"] if "timezone" in merged_in else base["timezone"]
            )
            eff_days = _validate_schedule_days(
                merged_in["days"] if "days" in merged_in else base["days"]
            )
            eff_start = _validate_schedule_hhmm(
                "warm_start",
                merged_in["warm_start"] if "warm_start" in merged_in else base["warm_start"],
            )
            eff_end = _validate_schedule_hhmm(
                "warm_end",
                merged_in["warm_end"] if "warm_end" in merged_in else base["warm_end"],
            )
            eff_timeout = _validate_schedule_non_negative_int(
                "cold_idle_timeout_sec",
                merged_in["cold_idle_timeout_sec"]
                if "cold_idle_timeout_sec" in merged_in
                else base["cold_idle_timeout_sec"],
            )
            eff_unload = _validate_schedule_bool(
                "unload_on_cold",
                merged_in["unload_on_cold"]
                if "unload_on_cold" in merged_in
                else base["unload_on_cold"],
            )
            now = time.time()

            self._conn.execute(
                """
                INSERT INTO warm_schedules (
                    node_name, model_id, enabled, timezone, days_json,
                    warm_start, warm_end, cold_idle_timeout_sec,
                    unload_on_cold, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_name, model_id) DO UPDATE SET
                    enabled = excluded.enabled,
                    timezone = excluded.timezone,
                    days_json = excluded.days_json,
                    warm_start = excluded.warm_start,
                    warm_end = excluded.warm_end,
                    cold_idle_timeout_sec = excluded.cold_idle_timeout_sec,
                    unload_on_cold = excluded.unload_on_cold,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_node,
                    clean_model,
                    1 if eff_enabled else 0,
                    eff_tz,
                    json.dumps(eff_days),
                    eff_start,
                    eff_end,
                    eff_timeout,
                    1 if eff_unload else 0,
                    now,
                ),
            )
            self._record_audit_locked(
                "warm_schedule.upserted",
                target_type="warm_schedule",
                target_id=f"{clean_node}/{clean_model}",
                details={
                    "enabled": eff_enabled,
                    "timezone": eff_tz,
                    "days": eff_days,
                    "warm_start": eff_start,
                    "warm_end": eff_end,
                    "cold_idle_timeout_sec": eff_timeout,
                    "unload_on_cold": eff_unload,
                },
            )
            self._conn.commit()
            return {
                "node_name": clean_node,
                "model_id": clean_model,
                "enabled": eff_enabled,
                "timezone": eff_tz,
                "days": eff_days,
                "warm_start": eff_start,
                "warm_end": eff_end,
                "cold_idle_timeout_sec": eff_timeout,
                "unload_on_cold": eff_unload,
                "updated_at": now,
            }

    def delete_warm_schedule(self, node_name: str, model_id: str) -> bool:
        if not isinstance(node_name, str) or not node_name.strip():
            return False
        if not isinstance(model_id, str) or not model_id.strip():
            return False
        clean_node = node_name.strip()
        clean_model = model_id.strip()
        with self._db.write_conn():
            cur = self._conn.execute(
                "DELETE FROM warm_schedules WHERE node_name = ? AND model_id = ?",
                (clean_node, clean_model),
            )
            if cur.rowcount > 0:
                self._record_audit_locked(
                    "warm_schedule.deleted",
                    target_type="warm_schedule",
                    target_id=f"{clean_node}/{clean_model}",
                )
            self._conn.commit()
            return cur.rowcount > 0
