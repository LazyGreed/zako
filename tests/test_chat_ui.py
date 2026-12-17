"""Static UI asset and capability guards for the Zako Chat Playground."""
from __future__ import annotations

import re
from pathlib import Path


def test_chat_ui_loose_ordered_list_numbering():
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[1]
    js = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.js").read_text(encoding="utf-8")
    assert "list.start = startNum" in js
    assert "while (next < lines.length && !lines[next].trim()) next++;" in js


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
    assert ".app.chat-sidebar-collapsed { grid-template-columns:65px minmax(0,1fr); }" in css
    assert ".app.chat-sidebar-collapsed .sidebar { width:65px;" in css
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

    repo_root = Path(__file__).resolve().parents[1]
    js = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.js").read_text(encoding="utf-8")

    # Supports model-advertised reasoning_efforts + per-model persistence + payload clamping
    assert 'const THINKING_MODES = ["auto", "off", "low", "medium", "high", "xhigh"];' in js
    assert 'const THINKING_BY_MODEL_KEY = "zako.chat.thinkingByModel";' in js
    assert "info?.reasoning_efforts" in js
    assert "info?.supports_thinking === false" in js
    assert "resolvedThinkingMode(chat, info)" in js
    assert "resolvedThinkingMode(chat, modelInfo(chat))" in js
    assert 'if (model.supports_vision) parts.push("vision");' in js
    assert 'if (model.supports_audio) parts.push("audio");' in js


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


def test_chat_ui_sidebar_delete_streaming_and_collapsed_rail_css():
    import re
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    css = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.css").read_text(encoding="utf-8")

    # Delete button stays in flex flow (position:static), never overlapping truncated title
    delete_rules = re.findall(r"\.history-item\s+\.history-delete\s*\{[^}]*\}", css)
    assert any("position:static" in r for r in delete_rules)
    assert all("position:absolute" not in r for r in delete_rules)

    # .history-select shrinks cleanly in flex row and is not clobbered by padding:9px 10px
    select_rules = re.findall(r"\.history-item\s+\.history-select\s*\{[^}]*\}", css)
    assert any("min-width:0" in r for r in select_rules)
    assert all("padding:9px 10px" not in r for r in select_rules)

    # Streaming indicator styling for active background/foreground chats
    assert ".history-item.is-streaming {" in css
    assert ".history-item.is-streaming::before {" in css
    assert "@keyframes history-stream-pulse" in css

    # Collapsed sidebar rail centers .new-chat via inline-grid and 65px rail width
    collapsed_new_chat = re.findall(r"\.app\.chat-sidebar-collapsed\s+\.new-chat\s*\{[^}]*\}", css)
    assert any("display:inline-grid" in r and "place-items:center" in r and "place-content:center" in r for r in collapsed_new_chat)
    assert ".app.chat-sidebar-collapsed { grid-template-columns:65px minmax(0,1fr); }" in css
    assert ".app.chat-sidebar-collapsed .sidebar { width:65px;" in css
    assert ".new-chat span:last-child { display:inline-flex; align-items:center; justify-content:center; }" in css
    assert ".app.chat-sidebar-collapsed .new-chat span:last-child { display:inline-flex; align-items:center; justify-content:center; }" in css
    assert ".new-chat svg, .icon-btn svg { display:block; }" in css

    # #new-chat uses inline 16x16 SVG plus icon instead of U+FF0B fullwidth plus
    html = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.html").read_text(encoding="utf-8")
    new_chat_match = re.search(r'<button[^>]*id="new-chat"[^>]*>(.*?)</button>', html, re.DOTALL)
    assert new_chat_match is not None
    new_chat_inner = new_chat_match.group(1)
    assert "<span>New chat</span>" in new_chat_inner
    assert "<svg " in new_chat_inner and '<path d="M8 3v10M3 8h10"/>' in new_chat_inner
    assert "\uff0b" not in new_chat_inner


def test_chat_ui_per_chat_background_streaming():
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    js = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.js").read_text(encoding="utf-8")

    for token in (
        "const activeStreams = new Map()",
        "activeStreams.set(chatId",
        "activeStreams.delete(chatId)",
        "const isSelected = () => selected === chatId",
        "findLiveArticle",
        "activeStreams.has(b.dataset.chatId)",
    ):
        assert token in js, f"missing {token!r} in chat_ui.js"


def test_chat_ui_http_mic_capture_fallback():
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    js = (repo_root / "engines" / "zako" / "tools" / "zako_serving" / "web" / "chat_ui.js").read_text(encoding="utf-8")

    for token in (
        "!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia",
        'picker.setAttribute("capture", "user")',
        "picker.accept = AUDIO_ACCEPT",
    ):
        assert token in js, f"missing {token!r} in chat_ui.js"
