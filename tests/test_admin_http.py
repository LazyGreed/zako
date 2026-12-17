"""HTTP integration tests for AccessController and Admin Dashboard endpoints."""
from __future__ import annotations

import http.client
import json
import sys
import time
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from zako_serving.access_control import AccessController
from zako_serving.configuration import resolve_auth_config
from zako_serving.http_adapter import ZakoHTTPServer, make_handler


class _StubTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [ord(ch) % 251 + 1 for ch in text] or [1]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "ok " * max(1, len(ids))


class _StubWorker:
    def __init__(self) -> None:
        self.last_max_tokens: Optional[int] = None

    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        stop_ids: Any,
        cancel_event: Optional[threading.Event] = None,
        sampling: Optional[Dict[str, Any]] = None,
    ) -> Iterable[Tuple[str, Any]]:
        self.last_max_tokens = max_tokens
        out_count = min(max_tokens, 3)
        yield ("tokens", [10] * out_count)
        yield (
            "done",
            {
                "completion_tokens": out_count,
                "prefill_tps": 100.0,
                "decode_tps": 50.0,
                "avg_accept": 1.0,
            },
        )


class _StubPrefixCache:
    enabled: bool = False


class _StubServiceContext:
    def __init__(self) -> None:
        self.worker = _StubWorker()
        self.tokenizer = _StubTokenizer()
        self.model_id = "zako-test-model"
        self.max_seq = 8192
        self.default_max_tokens = 256
        self.default_reasoning_effort = "off"
        self.model_aliases: List[str] = []
        self.resolved_track = "core"
        self.resolved_family = "qwen4"
        self.resolved_weight_format = "q4iq_core"
        self.stop_ids = frozenset({999})
        self.id_think_start = -1
        self.id_think_end = -2
        self.id_tc_start = -3
        self.id_tc_end = -4
        self._is_gemma4 = False
        self.prefix_cache = _StubPrefixCache()
        self.slot_acquires = 0
        self.slot_releases = 0

    def health_snapshot(self) -> Tuple[int, Dict[str, Any]]:
        return 200, {"status": "ok", "model": self.model_id}

    def encode_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Any,
        body: Dict[str, Any],
    ) -> Tuple[List[int], bool]:
        joined = " ".join(str(m.get("content", "")) for m in messages)
        return self.tokenizer.encode(joined), False

    def resolve_sampling(self, body: Dict[str, Any], *, is_thinking: bool = False) -> Dict[str, Any]:
        return {"temperature": 0.0}

    def validate_prompt_bounds(
        self,
        prompt_len: int,
        max_tokens: int,
        *,
        param: str = "messages",
    ) -> int:
        if prompt_len >= self.max_seq:
            raise ValueError("Prompt exceeds max_seq")
        return min(max_tokens, self.max_seq - prompt_len)

    def acquire_slot(self) -> None:
        self.slot_acquires += 1

    def release_slot(self) -> None:
        self.slot_releases += 1

    def record_prefix_cache(self, prompt_ids: List[int], stats: Dict[str, Any]) -> int:
        return 0

    def record_cancelled(self) -> None:
        pass


ADMIN_KEY = "zako_adm_test1234"


@pytest.fixture()
def admin_server():
    ctx = _StubServiceContext()
    ac = AccessController(
        ":memory:",
        require_auth=True,
        bootstrap_admin_key=ADMIN_KEY,
    )
    httpd = ZakoHTTPServer(
        ("127.0.0.1", 0),
        make_handler(ctx, access_controller=ac),
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield port, ctx, ac
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
        ac.close()


def _request(
    port: int,
    method: str,
    path: str,
    *,
    body: Optional[Dict[str, Any]] = None,
    token: Optional[str] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        headers: Dict[str, str] = {}
        payload: Optional[bytes] = None
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


def _request_json(
    port: int,
    method: str,
    path: str,
    *,
    body: Optional[Dict[str, Any]] = None,
    token: Optional[str] = None,
) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
    status, headers, raw = _request(port, method, path, body=body, token=token)
    return status, headers, json.loads(raw.decode("utf-8"))


def test_admin_static_assets_and_public_routes(admin_server):
    port, _ctx, _ac = admin_server

    for path, expected_ct in (
        ("/admin", "text/html"),
        ("/admin/", "text/html"),
        ("/admin/admin_ui.css", "text/css"),
        ("/admin/admin_ui.js", "application/javascript"),
    ):
        status, headers, raw = _request(port, "GET", path)
        assert status == 200, f"{path} returned {status}"
        assert expected_ct in headers.get("content-type", "")
        assert len(raw) > 0

    # Health remains public; chat requires a signed-in browser session
    status, _hdrs, html_raw = _request(port, "GET", "/admin")
    assert status == 200
    html_text = html_raw.decode("utf-8")
    for elem_id in (
        'id="node-modal-overlay"',
        'id="node-modal-form"',
        'id="n-name"',
        'id="n-url"',
        'id="n-tier"',
        'id="n-max-ctx"',
        'id="n-max-concurrent"',
        'id="n-max-memory-gib"',
        'id="n-weight"',
        'id="n-draining"',
        'id="node-modal-error"',
        'id="ops-routing-groups-section"',
        'id="routing-group-form"',
        'id="rg-name-input"',
        'id="rg-members-input"',
        'id="rg-strategy-select"',
        'id="rg-description-input"',
        'id="routing-groups-table"',
        'id="ops-routing-inspector-section"',
        'id="routing-decisions-table"',
        'id="ops-decisions-refresh"',
        'id="key-policy-disclosure"',
        'id="key-policy-models-box"',
        'id="key-policy-models-all"',
        'id="key-policy-models-list"',
        'id="key-policy-rpm-input"',
        'id="key-policy-tpm-input"',
        'id="key-policy-max-tokens-input"',
    ):
        assert elem_id in html_text, f"Missing admin UI element {elem_id}"

    # Account security belongs exclusively in /account, not /admin
    assert 'id="panel-security"' not in html_text
    assert 'href="/account#security"' not in html_text
    assert "Account security" not in html_text

    # Header User Menu dropdown (My Account + Playground + icon-only Appearance + Sign Out); sidebar footer removed
    assert 'id="theme-preference"' not in html_text
    assert 'id="user-menu-trigger"' in html_text
    assert 'id="user-menu-dropdown"' in html_text
    assert 'id="topbar-admin-badge"' in html_text
    assert 'id="user-menu-account-link"' in html_text
    assert 'id="user-menu-playground"' in html_text
    assert 'href="/account"' in html_text
    assert 'href="/chat"' in html_text
    assert 'data-theme-value="system"' in html_text
    assert 'data-theme-value="light"' in html_text
    assert 'data-theme-value="dark"' in html_text
    assert 'id="sign-out-btn"' in html_text
    assert 'id="sidebar-admin-user"' not in html_text

    # Overview drops duplicated Host resources; Workers owns Worker routing policies (#ops-nodes)
    assert 'id="overview-sysres-grid"' not in html_text
    cluster_section = html_text.split('id="panel-cluster"', 1)[1].split('id="panel-models"', 1)[0]
    ops_section = html_text.split('id="panel-operations"', 1)[1]
    assert 'id="ops-nodes"' in cluster_section
    assert 'id="ops-nodes"' not in ops_section

    status, _hdrs, js_raw = _request(port, "GET", "/admin/admin_ui.js")
    assert status == 200
    js_text = js_raw.decode("utf-8")
    assert "function openNodeModal(" in js_text
    assert "function handleNodeModalSubmit(" in js_text
    assert '"/admin/api/cluster/nodes/" + encodeURIComponent(name)' in js_text
    assert '"PATCH"' in js_text
    assert '"/admin/api/routing/groups"' in js_text
    assert '"/admin/api/routing/decisions"' in js_text
    assert '"/cooldown/clear"' in js_text
    assert "function handleClearNodeCooldown(" in js_text
    assert "function loadRoutingGroups(" in js_text
    assert "function loadRoutingDecisions(" in js_text
    assert "function buildKeyPolicyBadges(" in js_text
    assert "function enhanceSelect(" in js_text
    assert "function renderKeyPolicyModelsPicker(" in js_text
    assert "ops-node-inputs" in js_text
    assert "ops-node-actions" in js_text
    assert "ops-node-metrics" in js_text
    assert "ops-model-chip" in js_text
    assert "quota-cell-wrap" in js_text
    assert "function refreshWorkerPolicies(" in js_text
    assert "cell-stack-row" in js_text
    assert '"panel-security"' not in js_text

    status, _hdrs, health = _request_json(port, "GET", "/health")
    assert status == 200
    assert health["status"] == "ok"

    status, hdrs, raw = _request(port, "GET", "/")
    assert status == 302
    assert hdrs["location"].startswith("/account?next=")

    # Cross-origin administrative preflights never grant access
    status, headers, _raw = _request(port, "OPTIONS", "/admin/api/settings")
    assert status == 204
    assert "access-control-allow-origin" not in headers
    assert "access-control-allow-methods" not in headers


def test_admin_api_auth_guards(admin_server):
    port, _ctx, ac = admin_server

    # Missing key -> 401
    status, _hdrs, err = _request_json(port, "GET", "/admin/api/summary")
    assert status == 401
    assert err["error"]["code"] == "unauthorized"

    # Non-admin user key -> 403
    user = ac.create_user("alice", role="user")
    user_key = ac.create_key(user["id"], name="alice-key")["raw_key"]
    status, _hdrs, err = _request_json(port, "GET", "/admin/api/summary", token=user_key)
    assert status == 403
    assert err["error"]["code"] == "forbidden"

    # Valid admin key -> 200
    status, _hdrs, summary = _request_json(port, "GET", "/admin/api/summary", token=ADMIN_KEY)
    assert status == 200
    assert summary["settings"]["auth_enabled"] is True
    assert summary["stats"]["total_users"] == 2
    assert len(summary["users"]) == 2
    assert len(summary["keys"]) >= 2


def test_admin_http_full_crud(admin_server):
    port, _ctx, _ac = admin_server

    # PATCH /admin/api/settings
    status, _hdrs, updated_settings = _request_json(
        port,
        "PATCH",
        "/admin/api/settings",
        body={"default_max_rpm": 30, "global_max_concurrent": 8},
        token=ADMIN_KEY,
    )
    assert status == 200
    assert updated_settings["default_max_rpm"] == 30
    assert updated_settings["global_max_concurrent"] == 8

    # POST /admin/api/users
    status, _hdrs, created_user = _request_json(
        port,
        "POST",
        "/admin/api/users",
        body={
            "username": "bob",
            "role": "user",
            "max_tokens": 128,
            "max_rpm": 10,
            "allowed_models": ["zako-test-model"],
        },
        token=ADMIN_KEY,
    )
    assert status == 201
    user_id = created_user["id"]
    assert created_user["username"] == "bob"
    assert created_user["max_tokens"] == 128

    # GET /admin/api/users
    status, _hdrs, users_resp = _request_json(port, "GET", "/admin/api/users", token=ADMIN_KEY)
    assert status == 200
    assert any(u["id"] == user_id for u in users_resp["users"])

    # PATCH /admin/api/users/<id>
    status, _hdrs, patched_user = _request_json(
        port,
        "PATCH",
        f"/admin/api/users/{user_id}",
        body={"max_tokens": 64, "enabled": True},
        token=ADMIN_KEY,
    )
    assert status == 200
    assert patched_user["max_tokens"] == 64

    # POST /admin/api/keys (including ISO-8601 expires_at as sent by admin_ui.js)
    status, _hdrs, created_key = _request_json(
        port,
        "POST",
        "/admin/api/keys",
        body={
            "user_id": user_id,
            "name": "bob-cli",
            "expires_at": "2035-01-01T00:00:00.000Z",
        },
        token=ADMIN_KEY,
    )
    assert status == 201
    key_id = created_key["key"]["id"]
    raw_key = created_key["raw_key"]
    assert raw_key.startswith("zako_")
    assert created_key["key"]["expires_at"] is not None

    # GET /admin/api/keys?user_id=<id>
    status, _hdrs, keys_resp = _request_json(
        port,
        "GET",
        f"/admin/api/keys?user_id={user_id}",
        token=ADMIN_KEY,
    )
    assert status == 200
    assert len(keys_resp["keys"]) == 1
    assert keys_resp["keys"][0]["id"] == key_id

    # DELETE /admin/api/keys/<id>
    status, _hdrs, revoke_resp = _request_json(
        port,
        "DELETE",
        f"/admin/api/keys/{key_id}",
        token=ADMIN_KEY,
    )
    assert status == 200
    assert revoke_resp == {"revoked": True}

    # Revoked key is rejected on /v1/models
    status, _hdrs, _err = _request_json(port, "GET", "/v1/models", token=raw_key)
    assert status == 401

    # DELETE unknown key -> 404
    status, _hdrs, _err = _request_json(port, "DELETE", "/admin/api/keys/key_nonexistent", token=ADMIN_KEY)
    assert status == 404

    # DELETE /admin/api/users/<id>
    status, _hdrs, del_resp = _request_json(
        port,
        "DELETE",
        f"/admin/api/users/{user_id}",
        token=ADMIN_KEY,
    )
    assert status == 200
    assert del_resp == {"deleted": True}

    # DELETE unknown user -> 404
    status, _hdrs, _err = _request_json(port, "DELETE", f"/admin/api/users/{user_id}", token=ADMIN_KEY)
    assert status == 404


def test_models_auth_toggle_and_inference_enforcement(admin_server):
    port, ctx, ac = admin_server

    # Create a normal user with tight max_tokens=2 and max_rpm=2
    user = ac.create_user("carol", role="user", max_tokens=2, max_rpm=2)
    user_key = ac.create_key(user["id"], name="carol-key")["raw_key"]

    # /v1/models requires key while auth_enabled=True
    status, _hdrs, _err = _request_json(port, "GET", "/v1/models")
    assert status == 401

    status, _hdrs, models = _request_json(port, "GET", "/v1/models", token=user_key)
    assert status == 200
    assert models["data"][0]["id"] == "zako-test-model"

    # /v1/chat/completions enforces auth, clamps max_tokens, and records usage
    status, _hdrs, _err = _request_json(
        port,
        "POST",
        "/v1/chat/completions",
        body={"model": "zako-test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50},
    )
    assert status == 401

    status, _hdrs, resp = _request_json(
        port,
        "POST",
        "/v1/chat/completions",
        body={"model": "zako-test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50},
        token=user_key,
    )
    assert status == 200
    assert ctx.worker.last_max_tokens == 2
    assert resp["usage"]["completion_tokens"] == 2

    # Streaming chat completion also releases lease cleanly
    status, _hdrs, raw_sse = _request(
        port,
        "POST",
        "/v1/chat/completions",
        body={"model": "zako-test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50, "stream": True},
        token=user_key,
    )
    assert status == 200
    assert b"data: [DONE]" in raw_sse

    # 3rd request within 60s exceeds max_rpm=2 -> 429 with Retry-After
    status, headers, err = _request_json(
        port,
        "POST",
        "/v1/chat/completions",
        body={"model": "zako-test-model", "messages": [{"role": "user", "content": "hi"}]},
        token=user_key,
    )
    assert status == 429
    assert "retry-after" in headers
    assert err["error"]["code"] == "rate_limit_exceeded"

    # Active requests counter returned to 0 after both sync + stream leases released
    status, _hdrs, summary = _request_json(port, "GET", "/admin/api/summary", token=ADMIN_KEY)
    assert status == 200
    assert summary["stats"]["active_requests"] == 0
    carol_row = next(u for u in summary["users"] if u["username"] == "carol")
    assert carol_row["total_requests"] == 2
    assert carol_row["total_completion_tokens"] == 4

    # Toggle auth_enabled=False via PATCH /admin/api/settings -> /v1/models open without key
    status, _hdrs, updated = _request_json(
        port,
        "PATCH",
        "/admin/api/settings",
        body={"auth_enabled": False},
        token=ADMIN_KEY,
    )
    assert status == 200
    assert updated["auth_enabled"] is False

    status, _hdrs, models = _request_json(port, "GET", "/v1/models")
    assert status == 200
    assert models["data"][0]["id"] == "zako-test-model"

    # Admin API stays protected even when auth_enabled=False!
    status, _hdrs, _err = _request_json(port, "GET", "/admin/api/summary")
    assert status == 401


def test_resolve_auth_config_precedence():
    cfg = resolve_auth_config(
        env={
            "ZAKO_AUTH_DB": "/tmp/env.db",
            "ZAKO_AUTH_ENABLED": "1",
            "ZAKO_ADMIN_KEY": "env_adm_key",
        }
    )
    assert cfg.db_path == "/tmp/env.db"
    assert cfg.require_auth is True
    assert cfg.bootstrap_admin_key == "env_adm_key"

    cfg_cli = resolve_auth_config(
        auth_db="/tmp/cli.db",
        require_auth=False,
        admin_key="cli_adm_key",
        env={
            "ZAKO_AUTH_DB": "/tmp/env.db",
            "ZAKO_AUTH_ENABLED": "1",
            "ZAKO_ADMIN_KEY": "env_adm_key",
        },
    )
    assert cfg_cli.db_path == "/tmp/cli.db"
    assert cfg_cli.require_auth is False
    assert cfg_cli.bootstrap_admin_key == "cli_adm_key"

    cfg_default = resolve_auth_config(env={})
    assert cfg_default.db_path is None
    assert cfg_default.require_auth is None
    assert cfg_default.bootstrap_admin_key is None


def test_admin_api_flush(admin_server):
    port, _ctx, ac = admin_server

    # Missing key -> 401
    status, _hdrs, err = _request_json(port, "POST", "/admin/api/flush")
    assert status == 401
    assert err["error"]["code"] == "unauthorized"

    # Non-admin user key -> 403
    user = ac.create_user("flush_user", role="user")
    user_key = ac.create_key(user["id"], name="flush-user-key")["raw_key"]
    status, _hdrs, err = _request_json(port, "POST", "/admin/api/flush", token=user_key)
    assert status == 403
    assert err["error"]["code"] == "forbidden"

    # Valid admin key -> 200 {"flushed": True}
    status, _hdrs, resp = _request_json(port, "POST", "/admin/api/flush", token=ADMIN_KEY)
    assert status == 200
    assert resp == {"flushed": True}


def test_admin_http_2fa_lifecycle_and_admin_parity(admin_server):
    from zako_serving.totp import compute_totp_code

    port, _ctx, ac = admin_server
    user = ac.create_user(
        "totp_user",
        password="totp-password-123",
        must_change_password=False,
        role="user",
    )

    def _raw_req(
        method: str,
        path: str,
        *,
        body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
        try:
            hdrs = dict(headers or {})
            payload: Optional[bytes] = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
                hdrs["Content-Type"] = "application/json"
                hdrs["Content-Length"] = str(len(payload))
            conn.request(method, path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read()
            resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_hdrs, json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    # Login -> session cookie
    st, hdrs, data = _raw_req(
        "POST",
        "/auth/login",
        body={"username": "totp_user", "password": "totp-password-123"},
    )
    assert st == 200
    assert data["user"]["id"] == user["id"]
    cookie = hdrs["set-cookie"].split(";")[0]

    # POST /api/me/2fa/setup with empty body (no Content-Length)
    st, _, setup1 = _raw_req("POST", "/api/me/2fa/setup", headers={"Cookie": cookie})
    assert st == 200
    assert setup1["secret"]

    # POST /api/me/2fa/setup with explicit Content-Length: 0
    st, _, setup2 = _raw_req(
        "POST",
        "/api/me/2fa/setup",
        headers={"Cookie": cookie, "Content-Length": "0"},
    )
    assert st == 200
    secret = setup2["secret"]
    assert secret

    # POST /api/me/2fa/enable
    st, _, en = _raw_req(
        "POST",
        "/api/me/2fa/enable",
        headers={"Cookie": cookie},
        body={"code": compute_totp_code(secret)},
    )
    assert st == 200
    assert en["totp_enabled"] is True

    # Login without TOTP -> 401 totp_required; with TOTP -> 200
    st, _, err = _raw_req(
        "POST",
        "/auth/login",
        body={"username": "totp_user", "password": "totp-password-123"},
    )
    assert st == 401
    assert err["error"]["code"] == "totp_required"

    st, hdrs, _ = _raw_req(
        "POST",
        "/auth/login",
        body={
            "username": "totp_user",
            "password": "totp-password-123",
            "totp_code": compute_totp_code(secret, for_time=time.time()+30),
        },
    )
    assert st == 200
    cookie = hdrs["set-cookie"].split(";")[0]

    # POST /api/me/2fa/disable
    st, _, dis = _raw_req(
        "POST",
        "/api/me/2fa/disable",
        headers={"Cookie": cookie},
        body={"password": "totp-password-123"},
    )
    assert st == 200
    assert dis["totp_enabled"] is False

    # Login without TOTP succeeds again
    st, _, _ = _raw_req(
        "POST",
        "/auth/login",
        body={"username": "totp_user", "password": "totp-password-123"},
    )
    assert st == 200

    # Admin model config + calculator + summary parity on standalone http_adapter
    st, _, created = _request_json(
        port,
        "POST",
        "/admin/api/models",
        body={"model_id": "qwen4-standalone", "weights_gib": 16.0, "max_ctx": 32768},
        token=ADMIN_KEY,
    )
    assert st == 201
    assert created["model_id"] == "qwen4-standalone"

    st, _, listed = _request_json(port, "GET", "/admin/api/models", token=ADMIN_KEY)
    assert st == 200
    assert any(m["model_id"] == "qwen4-standalone" for m in listed["models"])

    st, _, calc = _request_json(
        port,
        "POST",
        "/admin/api/models/calculate",
        body={"weights_gib": 16.0, "max_ctx": 32768},
        token=ADMIN_KEY,
    )
    assert st == 200
    assert "resources" in calc

    st, _, deleted = _request_json(
        port, "DELETE", "/admin/api/models/qwen4-standalone", token=ADMIN_KEY
    )
    assert st == 200
    assert deleted["deleted"] is True


def test_admin_http_system_resources_and_health(admin_server):
    port, _ctx, ctrl = admin_server

    # /health includes realtime system_resources
    status, _hdrs, health = _request_json(port, "GET", "/health")
    assert status == 200
    assert isinstance(health.get("system_resources"), dict)
    for key in ("cpu", "memory", "disk", "gpus"):
        assert key in health["system_resources"]

    # /admin/api/system-resources requires admin auth
    status, _hdrs, _err = _request_json(port, "GET", "/admin/api/system-resources")
    assert status == 401

    user = ctrl.create_user("res_viewer", role="user")
    user_key = ctrl.create_key(user["id"], name="viewer")["raw_key"]
    status, _hdrs, _err = _request_json(
        port, "GET", "/admin/api/system-resources", token=user_key
    )
    assert status == 403

    # Admin gets valid host + standalone local node payload
    status, _hdrs, data = _request_json(
        port, "GET", "/admin/api/system-resources", token=ADMIN_KEY
    )
    assert status == 200
    assert isinstance(data.get("timestamp"), (int, float))
    assert isinstance(data.get("host"), dict)
    for key in ("cpu", "memory", "disk", "gpus"):
        assert key in data["host"]
    nodes = data.get("nodes")
    assert isinstance(nodes, list) and len(nodes) == 1
    local = nodes[0]
    assert local["name"] == "local"
    assert local["tier"] == "standalone"
    assert local["status"] == "healthy"
    assert local["url"] == ""
    assert isinstance(local["active_requests"], int)
    assert isinstance(local["models"], list)
    assert isinstance(local["system_resources"], dict)

    # Both /admin/api/summary and /admin/api/overview include system_resources
    for ep in ("/admin/api/summary", "/admin/api/overview"):
        st, _hdrs, payload = _request_json(port, "GET", ep, token=ADMIN_KEY)
        assert st == 200
        assert isinstance(payload.get("system_resources"), dict)
        assert "cpu" in payload["system_resources"]


def test_admin_http_keepalive_drain_regression(admin_server):
    port, _ctx, _ctrl = admin_server
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        # Unread body on /auth/logout must be drained via shared drain_request_body
        conn.request(
            "POST",
            "/auth/logout",
            body="{}",
            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
        )
        resp1 = conn.getresponse()
        raw1 = resp1.read()
        assert resp1.status == 200
        assert json.loads(raw1)["logged_out"] is True

        # Next request on the same keep-alive socket must succeed cleanly
        conn.request(
            "GET",
            "/health",
            headers={"Connection": "keep-alive"},
        )
        resp2 = conn.getresponse()
        raw2 = resp2.read()
        assert resp2.status == 200
        assert json.loads(raw2)["status"] == "ok"

        # Early-return 401 with unread POST body must also keep socket aligned
        conn.request(
            "POST",
            "/admin/api/flush",
            body='{"unused": true}',
            headers={"Content-Type": "application/json", "Connection": "keep-alive"},
        )
        resp3 = conn.getresponse()
        resp3.read()
        assert resp3.status in (401, 403)

        conn.request("GET", "/health", headers={"Connection": "keep-alive"})
        resp4 = conn.getresponse()
        raw4 = resp4.read()
        assert resp4.status == 200
        assert json.loads(raw4)["status"] == "ok"
    finally:
        conn.close()


def test_standalone_rbac_parity_with_gateway(admin_server):
    """Standalone http_adapter enforces identical RBAC to gateway via operator_api."""
    port, _ctx, ac = admin_server

    # Bootstrap ADMIN_KEY is super_admin; create a regular admin and another admin
    reg_admin = ac.create_user("ops-admin", role="admin")
    reg_admin_key = ac.create_key(reg_admin["id"], name="ops-admin-key")["raw_key"]
    peer_admin = ac.create_user("peer-admin", role="admin")
    normal_user = ac.create_user("plain-user", role="user")

    # Regular admin CANNOT create admin or super_admin users
    for forbidden_role in ("admin", "super_admin"):
        st, _h, err = _request_json(
            port,
            "POST",
            "/admin/api/users",
            body={"username": f"escalate-{forbidden_role}", "role": forbidden_role},
            token=reg_admin_key,
        )
        assert st == 403, f"Expected 403 for creating {forbidden_role}, got {st}: {err}"

    # Regular admin CAN create a normal user
    st, _h, created = _request_json(
        port,
        "POST",
        "/admin/api/users",
        body={"username": "regular-newbie", "role": "user"},
        token=reg_admin_key,
    )
    assert st == 201
    assert created["role"] == "user"

    # Regular admin CANNOT promote a user to admin or modify another admin
    st, _h, _err = _request_json(
        port,
        "PATCH",
        f"/admin/api/users/{normal_user['id']}",
        body={"role": "admin"},
        token=reg_admin_key,
    )
    assert st == 403

    st, _h, _err = _request_json(
        port,
        "PATCH",
        f"/admin/api/users/{peer_admin['id']}",
        body={"enabled": False},
        token=reg_admin_key,
    )
    assert st == 403

    # Regular admin CANNOT delete another admin
    st, _h, _err = _request_json(
        port,
        "DELETE",
        f"/admin/api/users/{peer_admin['id']}",
        token=reg_admin_key,
    )
    assert st == 403

    # Regular admin CANNOT access super-admin operator endpoints
    st, _h, _err = _request_json(
        port,
        "GET",
        "/admin/api/operations/sessions",
        token=reg_admin_key,
    )
    assert st == 403

    # Super-admin CAN access super-admin operator endpoints
    st, _h, sessions_payload = _request_json(
        port,
        "GET",
        "/admin/api/operations/sessions",
        token=ADMIN_KEY,
    )
    assert st == 200
    assert "sessions" in sessions_payload
