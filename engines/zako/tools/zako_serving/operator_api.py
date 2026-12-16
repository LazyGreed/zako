"""Shared operator, auth, asset, and management HTTP handlers for gateway and standalone."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import parse_qs, unquote

from .access_control import AccessController, AccessControlError, AuthContext
from .model_configs import calculate_model_resources
from .model_discovery import reconcile_model_catalog
from .web_access import authorize_page, filter_documentation

ROOT = "/admin/api/operations/"
WEB_DIR = Path(__file__).resolve().parent / "web"

UI_ASSETS: Dict[str, Tuple[str, str]] = {
    "/": ("chat_ui.html", "text/html; charset=utf-8"),
    "/index.html": ("chat_ui.html", "text/html; charset=utf-8"),
    "/chat": ("chat_ui.html", "text/html; charset=utf-8"),
    "/chat.css": ("chat_ui.css", "text/css; charset=utf-8"),
    "/chat_ui.css": ("chat_ui.css", "text/css; charset=utf-8"),
    "/chat.js": ("chat_ui.js", "application/javascript; charset=utf-8"),
    "/chat_ui.js": ("chat_ui.js", "application/javascript; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
    "/favicon.ico": ("favicon.svg", "image/svg+xml"),
    "/admin": ("admin_ui.html", "text/html; charset=utf-8"),
    "/admin/": ("admin_ui.html", "text/html; charset=utf-8"),
    "/admin/admin_ui.css": ("admin_ui.css", "text/css; charset=utf-8"),
    "/admin/admin_ui.js": ("admin_ui.js", "application/javascript; charset=utf-8"),
    "/admin/admin/core.js": ("admin/core.js", "application/javascript; charset=utf-8"),
    "/admin/admin/workers.js": ("admin/workers.js", "application/javascript; charset=utf-8"),
    "/admin/admin/models.js": ("admin/models.js", "application/javascript; charset=utf-8"),
    "/admin/admin/keys.js": ("admin/keys.js", "application/javascript; charset=utf-8"),
    "/admin/admin/users.js": ("admin/users.js", "application/javascript; charset=utf-8"),
    "/admin/admin/operations.js": ("admin/operations.js", "application/javascript; charset=utf-8"),
    "/admin/admin/overview.js": ("admin/overview.js", "application/javascript; charset=utf-8"),
    "/admin/admin/leaderboard.js": ("admin/leaderboard.js", "application/javascript; charset=utf-8"),
    "/admin/admin/pi_setup.js": ("admin/pi_setup.js", "application/javascript; charset=utf-8"),
    "/account": ("account_ui.html", "text/html; charset=utf-8"),
    "/account/": ("account_ui.html", "text/html; charset=utf-8"),
    "/account/account_ui.css": ("account_ui.css", "text/css; charset=utf-8"),
    "/account/account_ui.js": ("account_ui.js", "application/javascript; charset=utf-8"),
    "/theme_init.js": ("theme_init.js", "application/javascript; charset=utf-8"),
    "/docs": ("docs/index.html", "text/html; charset=utf-8"),
    "/docs/": ("docs/index.html", "text/html; charset=utf-8"),
    "/docs/user": ("docs/user.html", "text/html; charset=utf-8"),
    "/docs/admin": ("docs/admin.html", "text/html; charset=utf-8"),
    "/docs/super-admin": ("docs/super-admin.html", "text/html; charset=utf-8"),
    "/docs/operations": ("docs/operations.html", "text/html; charset=utf-8"),
    "/docs/serving": ("docs/serving.html", "text/html; charset=utf-8"),
    "/docs/api": ("docs/api.html", "text/html; charset=utf-8"),
    "/docs/cli": ("docs/cli.html", "text/html; charset=utf-8"),
    "/docs/architecture": ("docs/architecture.html", "text/html; charset=utf-8"),
    "/docs/models": ("docs/models.html", "text/html; charset=utf-8"),
    "/docs/benchmarks": ("docs/benchmarks.html", "text/html; charset=utf-8"),
    "/docs/research": ("docs/research.html", "text/html; charset=utf-8"),
    "/docs/provenance": ("docs/provenance.html", "text/html; charset=utf-8"),
    "/docs/docs.css": ("docs/docs.css", "text/css; charset=utf-8"),
    "/docs/docs.js": ("docs/docs.js", "application/javascript; charset=utf-8"),
    "/console.css": ("console.css", "text/css; charset=utf-8"),
}

CSP_HEADER = (
    "default-src 'none'; script-src 'self' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "connect-src 'self'; img-src 'self' data:; "
    "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


def send_access_error(handler: Any, exc: AccessControlError) -> bool:
    extra_headers: Optional[Dict[str, str]] = None
    if exc.retry_after is not None:
        extra_headers = {"Retry-After": str(max(1, math.ceil(exc.retry_after)))}
    return handler._send_json(exc.http_status, exc.to_dict(), extra_headers=extra_headers)


def require_admin(
    handler: Any,
    access: AccessController | None,
    *,
    server_label: str = "server",
) -> Optional[AuthContext]:
    if access is None:
        handler._send_error(
            503,
            f"Access control is not configured on this {server_label}",
            "server_error",
            "service_unavailable",
        )
        return None
    try:
        auth_ctx = access.authenticate_request(handler.headers, require_admin=True)
        if auth_ctx.role not in ("admin", "super_admin"):
            handler._send_error(
                403,
                "Admin privileges required",
                "invalid_request_error",
                "admin_required",
            )
            return None
        handler._operator_actor = auth_ctx
        return auth_ctx
    except AccessControlError as exc:
        send_access_error(handler, exc)
        return None


def require_super_admin(
    handler: Any,
    access: AccessController | None,
    *,
    server_label: str = "server",
) -> Optional[AuthContext]:
    auth_ctx = require_admin(handler, access, server_label=server_label)
    if auth_ctx is None:
        return None
    if auth_ctx.role != "super_admin":
        handler._send_error(
            403,
            "Super-admin privileges required",
            "invalid_request_error",
            "super_admin_required",
        )
        return None
    return auth_ctx


def require_user(
    handler: Any,
    access: AccessController | None,
    *,
    allow_password_change_pending: bool = False,
    server_label: str = "server",
) -> Optional[AuthContext]:
    if access is None:
        handler._send_error(
            503,
            f"Access control is not configured on this {server_label}",
            "server_error",
            "service_unavailable",
        )
        return None
    try:
        return access.authenticate_request(
            handler.headers,
            require_admin=False,
            allow_password_change_pending=allow_password_change_pending,
        )
    except AccessControlError as exc:
        send_access_error(handler, exc)
        return None


def parse_expires_at(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise AccessControlError(
            "expires_at must be a Unix timestamp, ISO-8601 string, or null",
            http_status=400,
            error_code="invalid_request",
        )
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError as exc:
            raise AccessControlError(
                f"Invalid expires_at timestamp: {raw!r}",
                http_status=400,
                error_code="invalid_request",
            ) from exc
    raise AccessControlError(
        "expires_at must be a Unix timestamp, ISO-8601 string, or null",
        http_status=400,
        error_code="invalid_request",
    )


def serve_ui_asset(
    handler: Any,
    access: AccessController | None,
    path: str,
    *,
    web_dir: Optional[Path] = None,
) -> bool:
    if path not in UI_ASSETS:
        return False
    role = authorize_page(handler, access, path)
    if role is None:
        return True
    name, content_type = UI_ASSETS[path]
    if path in ("/docs", "/docs/"):
        name = (
            "docs/"
            + {"user": "user", "admin": "admin", "super_admin": "super-admin"}.get(role, "user")
            + ".html"
        )
    ui_path = (web_dir or WEB_DIR) / name
    if not ui_path.is_file():
        handler._send_error(404, "UI asset not installed", code="not_found")
        return True
    raw = ui_path.read_bytes()
    if path == "/admin/admin_ui.js" and "bootstrap=1" not in str(getattr(handler, "path", "")):
        base_dir = web_dir or WEB_DIR
        parts = []
        for mod in ("core.js", "workers.js", "models.js", "keys.js", "users.js", "operations.js", "leaderboard.js", "pi_setup.js", "overview.js"):
            mod_path = base_dir / "admin" / mod
            if mod_path.is_file():
                parts.append(mod_path.read_bytes())
        parts.append(raw)
        raw = b"\n".join(parts)
    if name.startswith("docs/") and name.endswith(".html"):
        raw = filter_documentation(raw, role)
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Referrer-Policy", "no-referrer")
    handler.send_header("Content-Security-Policy", CSP_HEADER)
    handler.end_headers()
    handler.wfile.write(raw)
    return True


def handle_operator_read(
    handler: Any,
    access: AccessController | None,
    path: str,
    query: str,
    router: Any = None,
) -> bool:
    suffix = path.removeprefix(ROOT)
    if not path.startswith(ROOT) or suffix not in {"overview", "sessions", "audit", "export"}:
        return False
    actor = (
        handler._require_super_admin()
        if suffix in {"sessions", "audit", "export"}
        else handler._require_admin()
    )
    if actor is None:
        return True
    assert access is not None
    if suffix == "overview":
        policies = access.list_node_policies() if router is not None else {}
        handler._send_json(
            200,
            {
                "role": actor.role,
                "cluster_supported": router is not None,
                "node_policies": policies,
                "nodes": router.list_nodes() if router is not None else [],
            },
        )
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
        handler._send_json(
            200,
            {
                "schema_version": 1,
                "settings": access.get_settings(),
                "users": users,
                "keys": keys,
                "models": access.list_model_configs(),
                "usage": access.list_model_usage(),
                "node_policies": access.list_node_policies(),
                "cluster": router.get_cluster_status() if router is not None else None,
            },
            extra_headers={
                "Cache-Control": "no-store",
                "Content-Disposition": "attachment; filename=zako-operations.json",
            },
        )
    return True


def handle_operator_write(handler: Any, access: AccessController | None, path: str) -> bool:
    if path not in {ROOT + "sessions/revoke", ROOT + "sessions/revoke-user"}:
        return False
    actor = handler._require_super_admin()
    if actor is None:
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


def handle_management_get(
    handler: Any,
    access: AccessController | None,
    path: str,
    query_str: str,
    *,
    observed_models_fn: Callable[[], Dict[str, Dict[str, Any]]],
    system_resources_fn: Callable[[], Dict[str, Any]],
    router: Any = None,
    web_dir: Optional[Path] = None,
) -> bool:
    if handle_operator_read(handler, access, path, query_str, router):
        return True
    if serve_ui_asset(handler, access, path, web_dir=web_dir):
        return True
    if path == "/api/me":
        auth_ctx = handler._require_user(allow_password_change_pending=True)
        if auth_ctx is None:
            return True
        assert access is not None
        handler._send_json(200, access.get_user_usage(auth_ctx.user_id))
        return True
    if path == "/api/me/keys":
        auth_ctx = handler._require_user(allow_password_change_pending=False)
        if auth_ctx is None:
            return True
        assert access is not None
        handler._send_json(200, {"keys": access.list_keys(user_id=auth_ctx.user_id)})
        return True
    if path in ("/admin/api/summary", "/admin/api/overview"):
        auth_ctx = handler._require_admin()
        if auth_ctx is None:
            return True
        assert access is not None
        summary = dict(access.get_dashboard_summary())
        summary["current_user"] = {
            "id": auth_ctx.user_id,
            "username": auth_ctx.username,
            "role": auth_ctx.role,
            "totp_enabled": bool(getattr(auth_ctx, "totp_enabled", False)),
        }
        reconciled = reconcile_model_catalog(
            access.list_model_configs(),
            observed_models_fn(),
        )
        summary["models"] = reconciled["models"]
        summary["planned_models"] = reconciled["planned_models"]
        summary["observed_models"] = reconciled["observed_models"]
        summary["unplanned_models"] = reconciled["unplanned_models"]
        summary["config_drift"] = reconciled["config_drift"]
        summary["system_resources"] = system_resources_fn()
        handler._send_json(200, summary)
        return True
    if path in ("/admin/api/models", "/model/info"):
        if handler._require_admin() is None:
            return True
        assert access is not None
        reconciled = reconcile_model_catalog(
            access.list_model_configs(),
            observed_models_fn(),
        )
        handler._send_json(200, reconciled)
        return True
    if path == "/admin/api/users":
        if handler._require_admin() is None:
            return True
        assert access is not None
        handler._send_json(200, {"users": access.list_users()})
        return True
    if path == "/admin/api/keys":
        if handler._require_admin() is None:
            return True
        assert access is not None
        qs = parse_qs(query_str) if query_str else {}
        uid_list = qs.get("user_id")
        filter_uid = uid_list[0] if uid_list else None
        handler._send_json(200, {"keys": access.list_keys(user_id=filter_uid)})
        return True
    if path == "/admin/api/audit":
        if handler._require_admin() is None:
            return True
        assert access is not None
        qs = parse_qs(query_str) if query_str else {}
        raw_limit = (qs.get("limit") or ["100"])[0]
        raw_before = (qs.get("before") or [None])[0]
        event_type = (qs.get("event_type") or [None])[0]
        try:
            limit = int(raw_limit)
        except (TypeError, ValueError):
            limit = 100
        try:
            before = int(raw_before) if raw_before is not None else None
        except (TypeError, ValueError):
            before = None
        handler._send_json(
            200,
            {"events": access.list_audit_events(limit=limit, before=before, event_type=event_type)},
        )
        return True
    return False


def handle_management_patch(
    handler: Any,
    access: AccessController | None,
    path: str,
    *,
    on_model_config_updated: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> bool:
    if path == "/admin/api/settings":
        if handler._require_admin() is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        handler._send_json(200, access.update_settings(body))
        return True
    if path.startswith("/admin/api/users/"):
        raw_uid = path[len("/admin/api/users/"):]
        if raw_uid and "/" not in raw_uid:
            auth_ctx = handler._require_admin()
            if auth_ctx is None:
                return True
            body = handler._read_json_object()
            if body is None:
                return True
            assert access is not None
            updated = access.update_user(unquote(raw_uid), body, actor_role=auth_ctx.role)
            handler._send_json(200, updated)
            return True
    if path.startswith("/admin/api/models/"):
        raw_mid = path[len("/admin/api/models/"):]
        if raw_mid and "/" not in raw_mid:
            if handler._require_admin() is None:
                return True
            body = handler._read_json_object()
            if body is None:
                return True
            assert access is not None
            model_id = unquote(raw_mid)
            saved = access.upsert_model_config({**body, "model_id": model_id})
            if on_model_config_updated is not None:
                on_model_config_updated(saved)
            handler._send_json(200, saved)
            return True
    return False


def handle_management_delete(
    handler: Any,
    access: AccessController | None,
    path: str,
) -> bool:
    if path.startswith("/admin/api/users/"):
        raw_uid = path[len("/admin/api/users/"):]
        if raw_uid and "/" not in raw_uid:
            auth_ctx = handler._require_admin()
            if auth_ctx is None:
                return True
            assert access is not None
            user_id = unquote(raw_uid)
            if not access.delete_user(user_id, actor_role=auth_ctx.role):
                handler._send_error(
                    404,
                    f"User '{user_id}' not found",
                    "invalid_request_error",
                    "user_not_found",
                )
                return True
            handler._send_json(200, {"deleted": True})
            return True
    if path.startswith("/admin/api/models/"):
        raw_mid = path[len("/admin/api/models/"):]
        if raw_mid and "/" not in raw_mid:
            if handler._require_admin() is None:
                return True
            assert access is not None
            model_id = unquote(raw_mid)
            deleted = access.delete_model_config(model_id)
            if deleted is False:
                handler._send_error(
                    404,
                    f"Model '{model_id}' not found",
                    "invalid_request_error",
                    "model_not_found",
                )
                return True
            handler._send_json(
                200,
                deleted if isinstance(deleted, dict) else {"deleted": True, "model_id": model_id},
            )
            return True
    if path.startswith("/api/me/keys/"):
        raw_kid = path[len("/api/me/keys/"):]
        if raw_kid and "/" not in raw_kid:
            auth_ctx = handler._require_user(allow_password_change_pending=False)
            if auth_ctx is None:
                return True
            assert access is not None
            key_id = unquote(raw_kid)
            if not access.revoke_own_key(auth_ctx.user_id, key_id):
                handler._send_error(
                    404,
                    f"API key '{key_id}' not found",
                    "invalid_request_error",
                    "key_not_found",
                )
                return True
            handler._send_json(200, {"revoked": True})
            return True
    if path.startswith("/admin/api/keys/"):
        raw_kid = path[len("/admin/api/keys/"):]
        if raw_kid and "/" not in raw_kid:
            if handler._require_admin() is None:
                return True
            assert access is not None
            key_id = unquote(raw_kid)
            if not access.revoke_key(key_id):
                handler._send_error(
                    404,
                    f"API key '{key_id}' not found",
                    "invalid_request_error",
                    "key_not_found",
                )
                return True
            handler._send_json(200, {"revoked": True})
            return True
    return False


def handle_management_post(
    handler: Any,
    access: AccessController | None,
    path: str,
    *,
    server_label: str = "server",
    on_model_config_updated: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> bool:
    if handle_operator_write(handler, access, path):
        return True
    if path == "/auth/login":
        if access is None:
            handler._send_error(
                503,
                f"Access control is not configured on this {server_label}",
                "server_error",
                "service_unavailable",
            )
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        identifier = body.get("identifier") or body.get("username") or body.get("email") or ""
        client_ip = handler.client_address[0] if handler.client_address else ""
        totp_raw = body.get("totp_code") or body.get("code")
        res = access.login(
            str(identifier),
            str(body.get("password") or ""),
            client_ip=client_ip,
            totp_code=str(totp_raw).strip() if totp_raw is not None else None,
        )
        is_https = (handler.headers.get("X-Forwarded-Proto") or "").lower() == "https"
        cookie_hdr = access.build_session_cookie_header(res["session_token"], secure=is_https)
        handler._send_json(
            200,
            {"user": res["user"], "must_change_password": res["must_change_password"]},
            extra_headers={"Set-Cookie": cookie_hdr},
        )
        return True
    if path == "/auth/logout":
        handler._drain_request_body()
        if access is not None:
            access.revoke_session(access.extract_session_cookie(handler.headers))
        is_https = (handler.headers.get("X-Forwarded-Proto") or "").lower() == "https"
        clear_hdr = AccessController.build_clear_session_cookie_header(secure=is_https)
        handler._send_json(200, {"logged_out": True}, extra_headers={"Set-Cookie": clear_hdr})
        return True
    if path == "/auth/password":
        auth_ctx = handler._require_user(allow_password_change_pending=True)
        if auth_ctx is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        updated_u = access.change_password(
            auth_ctx.user_id,
            str(body.get("current_password") or ""),
            str(body.get("new_password") or ""),
            renew_session=auth_ctx.auth_method == "session",
        )
        token = updated_u.pop("session_token", None)
        headers = None
        if token:
            secure = (handler.headers.get("X-Forwarded-Proto") or "").lower() == "https"
            headers = {"Set-Cookie": access.build_session_cookie_header(token, secure=secure)}
        handler._send_json(
            200,
            {"user": updated_u, "must_change_password": bool(updated_u["must_change_password"])},
            extra_headers=headers,
        )
        return True
    if path == "/api/me/keys":
        auth_ctx = handler._require_user(allow_password_change_pending=False)
        if auth_ctx is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        expires_at = parse_expires_at(body.get("expires_at"))
        created_key = access.create_own_key(
            auth_ctx.user_id,
            name=body.get("name", "default"),
            expires_at=expires_at,
        )
        handler._send_json(201, created_key)
        return True
    if path == "/api/me/2fa/setup":
        auth_ctx = handler._require_user(allow_password_change_pending=True)
        if auth_ctx is None:
            return True
        assert access is not None
        handler._send_json(200, access.setup_totp(auth_ctx.user_id))
        return True
    if path == "/api/me/2fa/enable":
        auth_ctx = handler._require_user(allow_password_change_pending=True)
        if auth_ctx is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        handler._send_json(200, access.enable_totp(auth_ctx.user_id, str(body.get("code") or "")))
        return True
    if path == "/api/me/2fa/disable":
        auth_ctx = handler._require_user(allow_password_change_pending=False)
        if auth_ctx is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        handler._send_json(
            200,
            access.disable_totp(
                auth_ctx.user_id,
                code=body.get("code"),
                password=body.get("password"),
            ),
        )
        return True
    if path.startswith("/admin/api/users/") and path.endswith("/reset-password"):
        if handler._require_admin() is None:
            return True
        raw_uid = path[len("/admin/api/users/"): -len("/reset-password")]
        if raw_uid and "/" not in raw_uid:
            body = (
                handler._read_json_object()
                if int(handler.headers.get("Content-Length") or "0") > 0
                else {}
            )
            if body is None:
                return True
            assert access is not None
            kwargs: Dict[str, Any] = {}
            if body.get("password") is not None:
                kwargs["new_password"] = str(body["password"])
            if body.get("must_change_password") is not None:
                kwargs["must_change_password"] = bool(body["must_change_password"])
            updated_u = access.reset_user_password(unquote(raw_uid), **kwargs)
            handler._send_json(200, updated_u)
            return True
    if path == "/admin/api/users":
        auth_ctx = handler._require_admin()
        if auth_ctx is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        created_user = access.create_user(
            username=body.get("username"),  # type: ignore[arg-type]
            email=body.get("email"),
            password=body.get("password"),
            must_change_password=body.get("must_change_password"),
            role=body.get("role", "user"),
            max_ctx=body.get("max_ctx"),
            max_tokens=body.get("max_tokens"),
            max_rpm=body.get("max_rpm"),
            max_concurrent=body.get("max_concurrent"),
            allowed_models=body.get("allowed_models"),
            enabled=body.get("enabled", True),
            actor_role=auth_ctx.role,
        )
        handler._send_json(201, created_user)
        return True
    if path == "/admin/api/password":
        auth_ctx = handler._require_admin()
        if auth_ctx is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        res = access.change_admin_password(
            auth_ctx.user_id,
            str(body.get("current_password") or ""),
            str(body.get("new_password") or ""),
            renew_session=auth_ctx.auth_method == "session",
        )
        token = res.pop("session_token", None)
        headers = None
        if token:
            secure = (handler.headers.get("X-Forwarded-Proto") or "").lower() == "https"
            headers = {"Set-Cookie": access.build_session_cookie_header(token, secure=secure)}
        handler._send_json(200, res, extra_headers=headers)
        return True
    if path == "/admin/api/super-admin/link":
        auth_ctx = handler._require_admin()
        if auth_ctx is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        res = access.link_admin_to_account(
            str(body.get("user_id") or ""),
            actor_role=auth_ctx.role,
        )
        handler._send_json(200, res)
        return True
    if path in ("/admin/api/models", "/model/new"):
        if handler._require_admin() is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        saved = access.upsert_model_config(body)
        if on_model_config_updated is not None:
            on_model_config_updated(saved)
        handler._send_json(201, saved)
        return True
    if path == "/model/update":
        if handler._require_admin() is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        model_id = str(
            body.get("model_id") or body.get("model_name") or body.get("id") or ""
        ).strip()
        if not model_id:
            handler._send_error(
                400,
                "Field 'model_id' is required",
                "invalid_request_error",
                "invalid_request",
            )
            return True
        saved = access.upsert_model_config({**body, "model_id": model_id})
        if on_model_config_updated is not None:
            on_model_config_updated(saved)
        handler._send_json(200, saved)
        return True
    if path == "/model/delete":
        if handler._require_admin() is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        model_id = str(
            body.get("model_id") or body.get("id") or body.get("model_name") or ""
        ).strip()
        if not model_id:
            handler._send_error(
                400,
                "Field 'model_id' is required",
                "invalid_request_error",
                "invalid_request",
            )
            return True
        deleted = access.delete_model_config(model_id)
        if deleted is False:
            handler._send_error(
                404,
                f"Model '{model_id}' not found",
                "invalid_request_error",
                "model_not_found",
            )
            return True
        handler._send_json(
            200,
            deleted if isinstance(deleted, dict) else {"deleted": True, "model_id": model_id},
        )
        return True
    if path == "/admin/api/models/calculate":
        if handler._require_admin() is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        try:
            resources = calculate_model_resources(body)
        except (ValueError, TypeError) as exc:
            handler._send_error(400, str(exc), "invalid_request_error", "invalid_request")
            return True
        handler._send_json(200, {"resources": resources})
        return True
    if path == "/admin/api/keys":
        if handler._require_admin() is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        assert access is not None
        raw_uid = body.get("user_id")
        if not isinstance(raw_uid, str) or not raw_uid.strip():
            handler._send_error(
                400,
                "Field 'user_id' must be a non-empty string",
                "invalid_request_error",
                "invalid_request",
            )
            return True
        expires_at = parse_expires_at(body.get("expires_at"))
        created_key = access.create_key(
            user_id=raw_uid.strip(),
            name=body.get("name", "default"),
            expires_at=expires_at,
        )
        handler._send_json(201, created_key)
        return True
    if path == "/admin/api/flush":
        if handler._require_admin() is None:
            return True
        assert access is not None
        access.flush_usage_to_db()
        handler._send_json(200, {"flushed": True})
        return True
    return False
