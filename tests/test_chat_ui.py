"""CPU-only integration coverage for the built-in browser client and opt-in metrics."""

import http.client
import json

from test_serve_zako import _http_json, _start_test_server, _stop_test_server, srv


def get(port, path, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), resp.read()
    finally:
        conn.close()


def chat(port, options):
    body = {
        "model": "zako-test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": True,
        "temperature": 0.0,
        "stream_options": options,
    }
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        lines = [line[6:] for line in resp.read().decode().splitlines() if line.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        return [json.loads(line) for line in lines[:-1]]
    finally:
        conn.close()


def test_chat_static_routes_and_model_metadata():
    from zako_serving.access_control import AccessController
    ac = AccessController(":memory:", require_auth=True)
    uid = ac.login("admin", "admin")["user"]["id"]
    ac.change_password(uid,"admin","fixture-browser-password")
    session = ac.login("admin","fixture-browser-password")["session_token"]
    headers = {"Cookie":"zako_session="+session}
    server, ctx, thread, port = _start_test_server(max_seq=128,access_controller=ac)
    try:
        assert get(port,"/chat")[0] == 302
        for path, mime, marker in [
            ("/", "text/html", b'id="composer"'),
            ("/", "text/html", b'id="model-menu"'),
            ("/", "text/html", b'id="thinking-menu"'),
            ("/chat", "text/html", b'data-theme-choice="system"'),
            ("/chat.css", "text/css", b"prefers-color-scheme"),
            ("/chat.css", "text/css", b".dropdown-menu"),
            ("/chat.js", "application/javascript", b"include_zako_metrics"),
            ("/chat.js", "application/javascript", b"reasoning_effort"),
        ]:
            code, response_headers, raw = get(port, path, headers)
            assert code == 200
            assert response_headers["Content-Type"].startswith(mime)
            assert response_headers["X-Content-Type-Options"] == "nosniff"
            assert "frame-ancestors 'none'" in response_headers["Content-Security-Policy"]
            assert marker in raw
        assert get(port, "/../serve_zako.py")[0] == 404
        code, _, raw = get(port, "/v1/models", headers)
        models = json.loads(raw)
        assert code == 200
        assert models["data"][0]["context_window"] == 128
        assert models["data"][0]["max_output_tokens"] == 32
        assert models["data"][0]["default_reasoning_effort"] in ("off", "low", "high", "xhigh")
    finally:
        _stop_test_server(server, ctx, thread)
        ac.close()


def test_opt_in_stream_metrics_and_legacy_sse():
    server, ctx, thread, port = _start_test_server(max_seq=128)
    try:
        events = chat(port, {"include_usage": True, "include_zako_metrics": True})
        metrics = [event["zako_metrics"] for event in events if "zako_metrics" in event]
        assert metrics[0]["phase"] == "prefill"
        assert metrics[0]["context_window"] == 128
        assert metrics[0]["context_used"] == metrics[0]["prompt_tokens"]
        generating = [m for m in metrics if m["phase"] == "generating"]
        assert generating and generating[0]["output_tokens"] > 0
        final = metrics[-1]
        assert final["phase"] == "complete"
        assert final["engine_done"] is True
        assert final["prefill_tps"] == 500
        assert final["decode_tps"] == 100
        assert final["output_tokens"] == 4
        assert 0 <= final["ttft_ms"] <= final["elapsed_ms"]
        assert final["context_used"] == final["prompt_tokens"] + 4
        assert final["cache_source"] in ("estimated", "unavailable")
        assert events[-1]["usage"]["total_tokens"] == final["context_used"]
        legacy = chat(port, {"include_usage": True})
        assert all("zako_metrics" not in event for event in legacy)
        assert legacy[-1]["usage"]["completion_tokens"] == 4
    finally:
        _stop_test_server(server, ctx, thread)


def test_cache_source_and_missing_engine_stats():
    args = dict(prompt_tokens=100, completion_tokens=5, cached_tokens=20,
                context_window=128, max_output_tokens=20, ttft_ms=10, elapsed_ms=50,
                done_reported=True, cache_tracker_enabled=True)
    actual = srv.build_chat_metrics({"cached_tokens": 20, "prefill_tps": 1000}, **args)
    assert actual["cache_source"] == "engine"
    assert actual["cache_read_tokens"] == 20
    assert actual["cache_hit_rate"] == 0.2
    assert actual["decode_tps"] is None
    estimated = srv.build_chat_metrics({}, **args)
    assert estimated["cache_source"] == "estimated"
    unavailable = srv.build_chat_metrics({}, **{**args, "done_reported": False})
    assert unavailable["cache_source"] == "unavailable"
    assert unavailable["cache_hit_rate"] is None
    assert unavailable["prefill_tps"] is None


def test_gb10_nvidia_smi_na_and_auto_pool_discovery(tmp_path, monkeypatch):
    import types
    from zako_serving import configuration as cfg

    monkeypatch.setattr(
        cfg.subprocess,
        "check_output",
        lambda *a, **kw: "NVIDIA GB10, [N/A], 12.1\n",
    )
    assert cfg.detect_nvidia_gpu() == ("NVIDIA GB10", 0, 12)
    assert cfg.detect_gpu_profile() == "gb10"

    repo_root = tmp_path / "engine"
    repo_root.mkdir()
    (repo_root / "zako-core").write_text("#!/bin/sh\n")
    (repo_root / "zako-gemma4").write_text("#!/bin/sh\n")

    models_dir = tmp_path / "models"
    qwen_dir = models_dir / "Swift-Qwen4-35B-A3B-Q4_K_XL"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "swift_q4kxl.q4iq").write_bytes(b"q4iq")
    (qwen_dir / "tokenizer.json").write_text("{}")

    gemma_dir = models_dir / "Gemma-4-26B-A4B-IT-NVFP4"
    gemma_dir.mkdir(parents=True)
    (gemma_dir / "gemma4_26b_a4b.g4fp4").write_bytes(b"g4fp4")
    (gemma_dir / "tokenizer.json").write_text("{}")

    ns = types.SimpleNamespace(
        lazy_load=True,
        idle_timeout=300.0,
        pin=False,
        kv="int8",
        mode="hybrid",
        max_slots=1,
        max_queue=16,
        max_tokens=32768,
        max_seq=None,
        fp4=False,
        router_mode="stock",
        vram_target_mib=12350.0,
        sampling_preset="qwen4",
        reasoning_effort=None,
        tokenizer=None,
        dflash=None,
        expert_profile=None,
        ple_gguf=None,
        lamq_experts=None,
        lamq_meta=None,
    )
    entries = srv.discover_auto_pool_entries(
        repo_root=repo_root,
        models_dir=models_dir,
        gpu_profile="gb10",
        args=ns,
    )
    ids = [e["model_id"] for e in entries]
    assert "swift-qwen4-35b-a3b-q4iq" in ids
    assert "gemma-4-26b-a4b-it-nvfp4" in ids
    by_id = {e["model_id"]: e for e in entries}
    assert by_id["gemma-4-26b-a4b-it-nvfp4"]["sampling_preset"] == "gemma4"
    assert by_id["gemma-4-26b-a4b-it-nvfp4"]["lazy_load"] is True
    assert by_id["gemma-4-26b-a4b-it-nvfp4"]["idle_timeout_sec"] == 300.0
    assert by_id["swift-qwen4-35b-a3b-q4iq"]["sampling_preset"] == "qwen4"

    # If zako-gemma4 binary is absent, it is cleanly skipped rather than crashing.
    (repo_root / "zako-gemma4").unlink()
    entries_single = srv.discover_auto_pool_entries(
        repo_root=repo_root,
        models_dir=models_dir,
        gpu_profile="gb10",
        args=ns,
    )
    assert [e["model_id"] for e in entries_single] == ["swift-qwen4-35b-a3b-q4iq"]


def test_context_inspect_endpoint_and_table_ui_assets():
    from zako_serving.access_control import AccessController
    ac = AccessController(":memory:", require_auth=False)
    uid = ac.login("admin","admin")["user"]["id"]
    ac.change_password(uid,"admin","fixture-ui-password")
    cookie = {"Cookie":"zako_session="+ac.login("admin","fixture-ui-password")["session_token"]}
    server, ctx, thread, port = _start_test_server(max_seq=256,access_controller=ac)
    try:
        code, _, data = _http_json(
            port,
            "POST",
            "/v1/context/inspect",
            {
                "model": "zako-test-model",
                "messages": [
                    {"role": "user", "content": "Hello world"},
                    {"role": "assistant", "content": "Hi there"},
                ],
                "draft": "Follow up question",
            },
        )
        assert code == 200
        assert data["exact"] is True
        assert data["context_window"] == 256
        assert data["total_prompt_tokens"] >= data["categories"]["user"] + data["categories"]["assistant"]
        assert data["categories"]["user"] > 0
        assert data["categories"]["assistant"] > 0
        assert data["draft_tokens"] > 0
        assert len(data["messages"]) == 2
        assert data["messages"][0]["role"] == "user"
        assert data["messages"][1]["role"] == "assistant"

        _, _, html = get(port, "/", cookie)
        _, _, css = get(port, "/chat.css")
        _, _, js = get(port, "/chat.js")
        assert b'id="context-panel"' in html
        assert b".table-wrap" in css
        assert b"splitTableRow" in js
        assert b"/v1/context/inspect" in js
    finally:
        _stop_test_server(server, ctx, thread)
        ac.close()


def test_chat_ui_favicon_served():
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.html").read_text(encoding="utf-8")
    fav = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "favicon.svg").read_text(encoding="utf-8")
    http_py = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "http_adapter.py").read_text(encoding="utf-8") + "\n" + (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "operator_api.py").read_text(encoding="utf-8")
    assert 'href="/favicon.svg"' in html
    assert 'id="confirm-overlay"' in html
    js = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.js").read_text(encoding="utf-8")
    assert "execCommand(\"copy\")" in js and "window.confirm" not in js
    assert "<svg" in fav and "<style" not in fav
    assert '"/favicon.svg"' in http_py and '"/favicon.ico"' in http_py


def test_chat_ui_loose_ordered_list_numbering():
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    js = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.js").read_text(encoding="utf-8")
    assert "list.start = startNum" in js
    assert "while (next < lines.length && !lines[next].trim()) next++;" in js


def test_chat_ui_mermaid_rendering_and_csp():
    from zako_serving.access_control import AccessController
    ac = AccessController(":memory:", require_auth=False)
    uid = ac.login("admin","admin")["user"]["id"]
    ac.change_password(uid,"admin","fixture-ui-password")
    cookie = {"Cookie":"zako_session="+ac.login("admin","fixture-ui-password")["session_token"]}
    server, ctx, thread, port = _start_test_server(max_seq=128,access_controller=ac)
    try:
        status, headers, html = get(port, "/", cookie)
        assert status == 200
        csp = headers["Content-Security-Policy"]
        assert "https://cdn.jsdelivr.net" in csp
        assert "'unsafe-inline'" in csp
        assert "frame-ancestors 'none'" in csp

        js_status, _, js_bytes = get(port, "/chat.js")
        assert js_status == 200
        js = js_bytes.decode("utf-8")
        assert "mermaid-block" in js
        assert 'securityLevel: "strict"' in js
        assert "renderMermaidBlock" in js
        assert "rerenderMermaidBlocks" in js
        assert "mermaid-toggle" in js

        css_status, _, css_bytes = get(port, "/chat.css")
        assert css_status == 200
        css = css_bytes.decode("utf-8")
        assert ".mermaid-block" in css
        assert ".mermaid-stage" in css
    finally:
        _stop_test_server(server, ctx, thread)
        ac.close()


def test_chat_ui_sidebar_collapse_toggle_in_sidebar():
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    web_dir = repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web"
    html = (web_dir / "chat_ui.html").read_text(encoding="utf-8")
    css = (web_dir / "chat_ui.css").read_text(encoding="utf-8")
    js = (web_dir / "chat_ui.js").read_text(encoding="utf-8")

    aside_start = html.index('<aside class="sidebar" id="sidebar"')
    aside_end = html.index("</aside>", aside_start)
    sidebar_html = html[aside_start:aside_end]
    topbar_start = html.index('<header class="topbar">')
    topbar_end = html.index("</header>", topbar_start)
    topbar_html = html[topbar_start:topbar_end]

    assert 'class="brand sidebar-head"' in sidebar_html
    assert 'id="desktop-sidebar-toggle"' in sidebar_html
    assert 'class="icon-btn desktop-sidebar-toggle"' in sidebar_html
    assert 'aria-label="Collapse sidebar"' in sidebar_html
    assert '<rect x="2" y="3" width="12" height="10"/>' in sidebar_html
    assert 'id="desktop-sidebar-toggle"' not in topbar_html
    assert 'id="menu"' in topbar_html

    assert ".desktop-sidebar-toggle" in css
    assert ".app.chat-sidebar-collapsed { grid-template-columns:64px minmax(0,1fr); }" in css
    assert ".app.chat-sidebar-collapsed .sidebar { display:none; }" not in css

    assert 'sidebarToggle: $("desktop-sidebar-toggle")' in js
    assert 'elements.sidebarToggle?.addEventListener("click"' in js
    assert '"Expand sidebar" : "Collapse sidebar"' in js
    assert 'localStorage.setItem("zako.chat.sidebar"' in js
    assert 'elements.sidebar.classList.toggle("is-open")' in js
def test_chat_ui_user_menu_and_native_control_scrub():
    import re
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    web_dir = repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web"
    html = (web_dir / "chat_ui.html").read_text(encoding="utf-8")
    css = (web_dir / "chat_ui.css").read_text(encoding="utf-8")
    js = (web_dir / "chat_ui.js").read_text(encoding="utf-8")

    aside_start = html.index('<aside class="sidebar" id="sidebar"')
    aside_end = html.index("</aside>", aside_start)
    sidebar_html = html[aside_start:aside_end]
    topbar_start = html.index('<header class="topbar">')
    topbar_end = html.index("</header>", topbar_start)
    topbar_html = html[topbar_start:topbar_end]

    # Sidebar theme switch removed; no standalone Account/Docs links or Settings in topbar
    assert "theme-switch" not in sidebar_html
    assert 'data-theme-choice=' not in sidebar_html
    assert '<a class="quiet account-link" href="/account">Account</a>' not in topbar_html
    assert '<a class="quiet account-link" href="/docs">Docs</a>' not in topbar_html
    assert 'id="settings"' not in topbar_html
    assert 'id="max-output"' not in html

    # User Menu Dropdown present in topbar and positioned rightmost (after refresh & connection)
    assert 'id="user-menu"' in topbar_html
    assert 'id="user-menu-trigger"' in topbar_html
    assert 'id="user-menu-label"' in topbar_html
    assert 'id="user-menu-panel"' in topbar_html
    assert topbar_html.index('id="refresh"') < topbar_html.index('id="connection"') < topbar_html.index('id="user-menu"')

    # User Menu panel items: My Account, Admin (role-gated, hidden by default), Docs, Appearance, Sign Out
    panel_start = topbar_html.index('id="user-menu-panel"')
    panel_html = topbar_html[panel_start:]
    assert 'href="/account"' in panel_html and "My Account" in panel_html
    assert 'id="user-menu-admin"' in panel_html and 'href="/admin"' in panel_html
    admin_tag = re.search(r'<a[^>]*id="user-menu-admin"[^>]*>', panel_html)
    assert admin_tag is not None and "hidden" in admin_tag.group(0)
    assert 'href="/docs"' in panel_html and "Docs" in panel_html
    assert "Appearance" in panel_html
    assert 'id="user-menu-logout"' in panel_html and "Sign Out" in panel_html
    assert 'id="user-menu-signin"' in panel_html
    assert (
        panel_html.index("My Account")
        < panel_html.index('id="user-menu-admin"')
        < panel_html.index('href="/docs"')
        < panel_html.index("Appearance")
        < panel_html.index('id="user-menu-logout"')
    )

    # 3 icon-only theme buttons (no visible text inside buttons)
    for choice in ("system", "light", "dark"):
        m = re.search(
            rf'<button[^>]*data-theme-choice="{choice}"[^>]*>(.*?)</button>',
            topbar_html,
            re.DOTALL,
        )
        assert m is not None, f"missing theme button {choice}"
        btn_tag = m.group(0)
        inner = m.group(1)
        assert 'title="' in btn_tag and 'aria-label="' in btn_tag
        stripped_text = re.sub(r"<[^>]+>", "", inner).strip()
        assert stripped_text == "", f"theme button {choice} must be icon-only, got {stripped_text!r}"

    # Zero native <select>, checkbox, radio, or range inputs
    assert "<select" not in html.lower()
    for bad_type in ('type="checkbox"', 'type="radio"', 'type="range"'):
        assert bad_type not in html.lower()

    # CSS scrubs native number spin buttons & native progress bar, styles user menu
    assert "::-webkit-inner-spin-button" in css
    assert "::-webkit-outer-spin-button" in css
    assert "-moz-appearance:textfield" in css
    assert "::-webkit-progress-bar" in css
    assert "::-webkit-progress-value" in css
    assert ".user-menu-panel" in css
    assert '.user-menu-theme-btn[aria-pressed="true"]' in css

    # JS wires user menu state (including role-gated Admin), dismissal, and logout
    assert "setUserMenuState" in js
    assert "userMenuAdmin" in js
    assert '"super_admin"' in js
    assert "closeUserMenu" in js
    assert '"/auth/logout"' in js


def test_chat_ui_me_shape_normalization_and_no_redirect_loop():
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    js = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.js").read_text(encoding="utf-8")

    # Supports both nested {user:{id,role,...}} and flat {user_id,role,...} /api/me payloads
    assert "function normalizeMeUser(data)" in js
    assert "raw.id ?? raw.user_id" in js
    assert "user?.id ?? user?.user_id" in js
    assert "Boolean(user?.is_admin)" in js
    assert "user = normalizeMeUser(data);" in js

    # Avoids redirect loop on 403 or post-auth errors and avoids Connecting flicker on refresh
    assert 'fetch("/v1/models", {cache: "no-store", credentials: "same-origin"' in js
    assert "if (response.status === 401) {" in js
    assert "if (response.status === 401 || response.status === 403) {\n          location.replace" not in js
    assert "const hadModels = models.length > 0;" in js
    assert "if (!hadModels) {\n      elements.connection.textContent = \"Connecting\";" in js


def test_chat_ui_thinking_efforts_and_model_capabilities():
    from pathlib import Path
    from types import SimpleNamespace
    from zako_serving.model_discovery import context_model, public_model

    repo_root = Path(__file__).resolve().parents[1]
    js = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.js").read_text(encoding="utf-8")

    # Supports model-advertised reasoning_efforts including medium + dynamic clamping
    assert 'const THINKING_MODES = ["auto", "off", "low", "medium", "high", "xhigh"];' in js
    assert "info?.reasoning_efforts" in js
    assert "info?.supports_thinking === false" in js
    assert 'if (model.supports_vision) parts.push("vision");' in js
    assert 'if (model.supports_audio) parts.push("audio");' in js

    # model_discovery publishes full capability metadata
    qwen_ctx = SimpleNamespace(
        model_id="qwen4-35b-a3b",
        max_seq=131072,
        default_max_tokens=32768,
        default_reasoning_effort="high",
        supports_vision=False,
        supports_audio=False,
        resolved_family="qwen4",
    )
    qm = public_model(context_model(qwen_ctx))
    assert qm["supports_thinking"] is True
    assert qm["reasoning_efforts"] == ["off", "low", "medium", "high", "xhigh"]
    assert qm["supports_vision"] is False
    assert qm["supports_audio"] is False

    gemma_ctx = SimpleNamespace(
        model_id="gemma-4-26b-a4b-it",
        max_seq=65536,
        default_max_tokens=32768,
        default_reasoning_effort="high",
        supports_vision=True,
        supports_audio=False,
        resolved_family="gemma4-26b-a4b",
    )
    gm = public_model(context_model(gemma_ctx))
    assert gm["supports_thinking"] is True
    assert gm["reasoning_efforts"] == ["off", "low", "medium", "high", "xhigh"]
    assert gm["supports_vision"] is True
    assert gm["supports_audio"] is False



def test_chat_ui_accepts_universal_audio_extensions():
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    html = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.html").read_text(encoding="utf-8")
    js = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.js").read_text(encoding="utf-8")

    # File input accept covers audio/* plus broad audio extensions
    for token in (
        "image/*,audio/*",
        ".wav",
        ".mp3",
        ".m4a",
        ".aac",
        ".ogg",
        ".opus",
        ".flac",
        ".webm",
        ".amr",
        ".caf",
        ".wma",
        ".3gp",
    ):
        assert token in html, f"missing {token} in chat_ui.html"

    # Client-side validation accepts any audio extension or octet-stream non-image audio
    assert "AUDIO_EXTENSIONS" in js
    assert "function isAudioFile(" in js
    assert "application/octet-stream" in js
    assert "AUDIO_ACCEPT" in js
