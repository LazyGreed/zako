"""Shared read-only reporting and privileged session controls."""
from __future__ import annotations

from urllib.parse import parse_qs
from .access_control import AccessController, AccessControlError

ROOT = "/admin/api/operations/"


def handle_operator_read(handler, access: AccessController | None, path: str, query: str,
                         router=None) -> bool:
    suffix = path.removeprefix(ROOT)
    if not path.startswith(ROOT) or suffix not in {"overview", "sessions", "audit", "export"}:
        return False
    actor = handler._require_admin()
    if actor is None:
        return True
    assert access is not None
    if suffix in {"sessions", "audit", "export"} and actor.role != "super_admin":
        handler._send_error(403, "Super-admin privileges required", "invalid_request_error", "super_admin_required")
        return True
    if suffix == "overview":
        policies = access.list_node_policies() if router is not None else {}
        handler._send_json(200, {"role": actor.role, "cluster_supported": router is not None,
                                 "node_policies": policies,
                                 "nodes": router.list_nodes() if router is not None else []})
    elif suffix == "sessions":
        handler._send_json(200, {"sessions": access.list_sessions()})
    elif suffix == "audit":
        qs = parse_qs(query)
        try:
            limit = int(qs.get("limit", ["100"])[0])
            before = int(qs["before"][0]) if "before" in qs else None
        except (ValueError, TypeError):
            raise AccessControlError("Invalid audit cursor", http_status=400, error_code="invalid_cursor")
        rows = access.list_operator_events(limit, before)
        handler._send_json(200, {"events": rows, "next_before": rows[-1]["id"] if rows else None})
    else:
        # Sanitized snapshot; deliberately not a credential or database backup.
        users = access.list_users()
        keys = access.list_keys()
        handler._send_json(200, {"schema_version": 1, "settings": access.get_settings(),
                                 "users": users, "keys": keys, "models": access.list_model_configs(),
                                 "usage": access.list_model_usage(), "node_policies": access.list_node_policies(),
                                 "cluster": router.get_cluster_status() if router is not None else None},
                           extra_headers={"Cache-Control": "no-store",
                                          "Content-Disposition": "attachment; filename=zako-operations.json"})
    return True


def handle_operator_write(handler, access: AccessController | None, path: str) -> bool:
    if path not in {ROOT + "sessions/revoke", ROOT + "sessions/revoke-user"}:
        return False
    actor = handler._require_admin()
    if actor is None:
        return True
    if actor.role != "super_admin":
        handler._send_error(403, "Super-admin privileges required", "invalid_request_error", "super_admin_required")
        return True
    assert access is not None
    body = handler._read_json_object()
    if body is None:
        return True
    if path.endswith("/revoke-user"):
        uid = body.get("user_id")
        if not isinstance(uid, str) or not uid or len(uid) > 128:
            raise AccessControlError("user_id required", http_status=400, error_code="invalid_request")
        handler._send_json(200, {"revoked": access.revoke_user_sessions(uid)})
    else:
        sid = body.get("id")
        if not isinstance(sid, str) or len(sid) != 64 or any(c not in "0123456789abcdef" for c in sid):
            raise AccessControlError("Valid session ID required", http_status=400, error_code="invalid_request")
        handler._send_json(200, {"revoked": access.revoke_session_by_id(sid)})
    return True
