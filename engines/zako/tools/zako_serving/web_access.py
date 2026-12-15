"""Session-only browser pages and hierarchical documentation access."""
from __future__ import annotations
import re
from urllib.parse import quote
from .access_control import AccessControlError

ROLES = {"user": 0, "admin": 1, "super_admin": 2}
DOC_ROLES = {"operations": "super_admin", "super-admin": "super_admin",
             "serving": "admin", "api": "admin", "cli": "admin", "admin": "admin"}
CHAT_PAGES = {"/", "/index.html", "/chat"}


def authorize_page(handler, access, path: str) -> str | None:
    """Return role (or public marker), or send redirect/denial and return None."""
    docs = path in ("/docs", "/docs/") or (path.startswith("/docs/") and "." not in path)
    if path not in CHAT_PAGES and not docs:
        return "public"
    if access is None:
        handler.send_error(503, "Account service is not configured")
        return None
    try:
        auth = access.authenticate_session(access.extract_session_cookie(handler.headers))
    except AccessControlError:
        target = "/chat" if path in CHAT_PAGES else path
        handler.send_response(302)
        handler.send_header("Location", "/account?next=" + quote(target, safe=""))
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return None
    minimum = DOC_ROLES.get(path.removeprefix("/docs/").strip("/"), "user") if docs else "user"
    if ROLES.get(auth.role, -1) < ROLES[minimum]:
        handler.send_error(403, "This documentation requires a higher account role")
        return None
    return auth.role


def filter_documentation(raw: bytes, role: str) -> bytes:
    text = raw.decode("utf-8")
    text = re.sub(r'<a data-doc-role="(user|admin|super_admin)"[^>]*>.*?</a>',
        lambda m: m.group(0) if ROLES.get(role,-1) >= ROLES[m.group(1)] else "", text, flags=re.S)
    return text.encode("utf-8")
