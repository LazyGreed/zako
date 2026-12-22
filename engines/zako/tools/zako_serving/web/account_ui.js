(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const fmt = (n) => Number(n || 0).toLocaleString();

  let cachedKeys = [];
  let accountRequest = 0;
  let loggingOut = false;

  const VIEW_META = {
    overview: "Overview",
    keys: "API keys",
    usage: "Usage",
    security: "Security",
    password: "Password",
  };

  const LEGACY_HASH_MAP = {
    "sec-overview": "overview",
    "sec-quotas": "overview",
    "sec-keys": "keys",
    "sec-models": "usage",
    "card-2fa": "security",
    "card-change-pw": "security",
  };

  function resolveViewName(raw) {
    const cleaned = String(raw || "").replace(/^#/, "").trim().toLowerCase();
    if (cleaned === "password") return "security";
    if (VIEW_META[cleaned]) return cleaned;
    if (LEGACY_HASH_MAP[cleaned]) return LEGACY_HASH_MAP[cleaned];
    return "overview";
  }

  function openMobileSidebar() {
    const sb = $("dash-sidebar");
    const bd = $("sidebar-backdrop");
    const btn = $("mobile-nav-toggle");
    if (sb) sb.classList.add("is-open");
    if (bd) bd.hidden = false;
    if (btn) btn.setAttribute("aria-expanded", "true");
  }

  function closeMobileSidebar() {
    const sb = $("dash-sidebar");
    const bd = $("sidebar-backdrop");
    const btn = $("mobile-nav-toggle");
    if (sb) sb.classList.remove("is-open");
    if (bd) bd.hidden = true;
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  function setActiveDashboardView(viewName, opts = {}) {
    const { updateHash = false, scrollTop = false } = opts;
    const target = resolveViewName(viewName);
    const panelTarget = target === "password" ? "security" : target;

    document.querySelectorAll("[data-view-panel]").forEach((panel) => {
      panel.hidden = panel.dataset.viewPanel !== panelTarget;
    });

    document.querySelectorAll(".sidebar-nav .side-link[data-view]").forEach((link) => {
      const active = link.dataset.view === target;
      link.classList.toggle("is-active", active);
      if (active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    closeMobileSidebar();
    if (target === "password" && $("cpw-current")) {
      window.setTimeout(() => { try { $("cpw-current").focus(); } catch {} }, 0);
    }

    const titleEl = $("account-view-title");
    if (titleEl) {
      titleEl.textContent = VIEW_META[target];
    }

    if (updateHash) {
      const nextHash = `#${target}`;
      if (window.location.hash !== nextHash) {
        window.location.hash = nextHash;
      }
    }

    if (scrollTop) {
      window.scrollTo({ top: 0 });
    }
  }

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.hidden = false;
    setTimeout(() => { el.hidden = true; }, 3500);
  }

  function fallbackCopyText(text) {
    const previous = document.activeElement;
    const input = document.createElement("textarea");
    input.value = text;
    input.setAttribute("aria-hidden", "true");
    input.tabIndex = -1;
    input.style.position = "fixed";
    input.style.top = "0";
    input.style.left = "0";
    input.style.width = "2em";
    input.style.height = "2em";
    input.style.padding = "0";
    input.style.border = "0";
    input.style.outline = "0";
    input.style.background = "transparent";
    input.style.opacity = "0";
    input.style.fontSize = "16px";
    input.style.pointerEvents = "none";
    document.body.appendChild(input);
    let copied = false;
    try {
      input.contentEditable = "true";
      input.readOnly = false;
      input.focus({ preventScroll: true });
      input.select();
      input.setSelectionRange(0, text.length);
      copied = document.execCommand("copy");
      if (!copied && window.getSelection) {
        const range = document.createRange();
        range.selectNodeContents(input);
        const sel = window.getSelection();
        if (sel) {
          sel.removeAllRanges();
          sel.addRange(range);
        }
        input.setSelectionRange(0, text.length);
        copied = document.execCommand("copy");
      }
    } catch {
      copied = false;
    } finally {
      input.remove();
      if (previous && typeof previous.focus === "function") {
        try { previous.focus({ preventScroll: true }); } catch { previous.focus(); }
      }
    }
    return copied;
  }

  function selectNodeText(node) {
    if (!node || !window.getSelection) return;
    try {
      const range = document.createRange();
      range.selectNodeContents(node);
      const sel = window.getSelection();
      if (sel) {
        sel.removeAllRanges();
        sel.addRange(range);
      }
    } catch { /* ignore */ }
  }

  async function copyText(value) {
    const text = value == null ? "" : String(value);
    if (!text) return false;
    if (window.isSecureContext && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch { /* fall back to execCommand */ }
    }
    return fallbackCopyText(text);
  }

  function updatePiQuickstart(modelList) {
    const piEl = $("pi-quickstart");
    if (!piEl) return;
    const url = window.location.origin + "/v1";
    const items = Array.isArray(modelList) && modelList.length > 0
      ? modelList.map((m) => ({
          id: m.id,
          input: ["text"],
          contextWindow: Number(m.context_window) || 131072,
          maxTokens: Number(m.max_output_tokens || m.default_max_tokens) || 32768,
        }))
      : [{ id: "REPLACE_WITH_MODEL_ID", input: ["text"], contextWindow: 131072, maxTokens: 32768 }];
    piEl.textContent = JSON.stringify({ providers: { zako: {
      baseUrl: url, apiKey: "OPENAI_API_KEY", api: "openai-completions",
      models: items,
    } } }, null, 2);
  }

  function renderAvailableModels(modelList) {
    const list = Array.isArray(modelList) ? modelList : [];
    const countEl = $("available-models-count");
    if (countEl) countEl.textContent = `${list.length} ${list.length === 1 ? "model" : "models"}`;
    updatePiQuickstart(list);
    const tbody = $("available-models-tbody");
    if (!tbody) return;
    tbody.innerHTML = "";
    if (list.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted">No models currently available for your account.</td></tr>';
      return;
    }
    for (const m of list) {
      const tr = document.createElement("tr");
      const cId = document.createElement("td");
      const code = document.createElement("code");
      code.className = "mono-code";
      code.textContent = m.id || "Unknown";
      cId.appendChild(code);

      const cCtx = document.createElement("td");
      cCtx.className = "num";
      cCtx.textContent = m.context_window ? fmt(m.context_window) : "—";

      const cOut = document.createElement("td");
      cOut.className = "num";
      const outVal = m.max_output_tokens || m.default_max_tokens;
      cOut.textContent = outVal ? fmt(outVal) : "—";

      const cRes = document.createElement("td");
      const badge = document.createElement("span");
      const engine = String(m.engine_state || "").toLowerCase();
      const transient = { loading: "Loading", evicting: "Unloading", unloading: "Unloading",
        failed: "Failed", error: "Failed", parked: "Parked" };
      const loaded = m.engine_loaded ?? (["ready", "loaded", "warm"].includes(engine) ? true
        : ["unloaded", "cold"].includes(engine) ? false : null);
      badge.textContent = Object.hasOwn(transient, engine) ? transient[engine]
        : loaded === true ? "Loaded" : loaded === false ? "Unloaded" : "Unknown";
      badge.className = "badge " + (badge.textContent === "Loaded" ? "badge-ok" : "badge-muted");
      cRes.appendChild(badge);
      if (m.pin === true || m.resident === true) cRes.append(" · Pinned");

      const cAct = document.createElement("td");
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "btn btn-xs";
      copyBtn.textContent = "Copy ID";
      copyBtn.addEventListener("click", async () => {
        const ok = await copyText(m.id || "");
        showToast(ok ? `Copied ${m.id}` : "Clipboard unavailable; copy manually.");
      });
      cAct.appendChild(copyBtn);

      tr.append(cId, cCtx, cOut, cRes, cAct);
      tbody.appendChild(tr);
    }
  }

  function initClientGuide() {
    const url = window.location.origin + "/v1";
    $("client-base-url").value = url;
    $("python-quickstart").textContent = [
      "from openai import OpenAI",
      "client = OpenAI(base_url=" + JSON.stringify(url) + ")",
      "models = client.models.list().data",
      "print([m.id for m in models])",
      "# Replace with your preferred model ID.",
      "reply = client.chat.completions.create(",
      "    model=models[0].id,",
      '    messages=[{"role": "user", "content": "Hello"}],',
      ")",
      "print(reply.choices[0].message.content)",
    ].join("\n");
    updatePiQuickstart([]);
    for (const [button, source] of [["copy-base-url", "client-base-url"], ["copy-python-quickstart", "python-quickstart"], ["copy-pi-quickstart", "pi-quickstart"]]) {
      $(button).addEventListener("click", async () => {
        const node = $(source);
        const copied = await copyText(node.value || node.textContent);
        showToast(copied ? "Copied to clipboard" : "Clipboard unavailable; select and copy manually.");
      });
    }
  }

  async function api(url, opts = {}) {
    const headers = { Accept: "application/json", ...(opts.headers || {}) };
    if (opts.body !== undefined && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch(url, {
      credentials: "same-origin",
      ...(typeof AbortSignal.timeout === "function" && url === "/api/me" ? {signal: AbortSignal.timeout(15000)} : {}),
      ...opts,
      headers,
    });
    const ct = res.headers.get("content-type") || "";
    let data = {};
    if (ct.includes("application/json")) {
      data = await res.json().catch(() => ({}));
    } else {
      const txt = await res.text().catch(() => "");
      if (txt) {
        const isHtml = /<!doctype\b|<html\b/i.test(txt);
        data = { detail: !res.ok && isHtml ? `Server error (${res.status}). Please retry.` : txt };
      }
    }
    if (!res.ok) {
      const msg = (data && data.error && data.error.message) || data.detail || data.message || `HTTP ${res.status}`;
      const err = new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
      err.status = res.status;
      err.code = data && data.error && data.error.code;
      throw err;
    }
    return data;
  }

  function closeUserMenu() {
    const trigger = $("user-menu-trigger");
    const dropdown = $("user-menu-dropdown");
    if (dropdown) dropdown.hidden = true;
    if (trigger) trigger.setAttribute("aria-expanded", "false");
  }

  function setView(name) {
    closeUserMenu();
    $("session-check").hidden = true;
    $("view-login").hidden = name !== "login";
    $("view-force-pw").hidden = name !== "force-pw";
    $("view-portal").hidden = name !== "portal";
    if ($("btn-logout")) $("btn-logout").hidden = name === "login";
    if ($("role-pill")) $("role-pill").hidden = name === "login";
    if (name === "portal") {
      setActiveDashboardView(window.location.hash, { updateHash: false, scrollTop: false });
    }
  }

  function render2faStatus(enabled) {
    const badge = $("totp-status-badge");
    const disabledActions = $("totp-actions-disabled");
    const setupBox = $("totp-setup-box");
    const disableForm = $("totp-disable-form");

    if (enabled) {
      badge.textContent = "Enabled";
      badge.className = "status-tag enabled";
      disabledActions.hidden = true;
      setupBox.hidden = true;
      disableForm.hidden = false;
    } else {
      badge.textContent = "Disabled";
      badge.className = "status-tag";
      disabledActions.hidden = false;
      disableForm.hidden = true;
    }
  }

  function renderKeysTable() {
    const keysTbody = $("keys-tbody");
    const searchInput = $("keys-search");
    const navKeysEl = $("nav-count-keys");
    if (navKeysEl) navKeysEl.textContent = String(cachedKeys.length);
    const countEl = $("keys-count");
    const q = searchInput ? searchInput.value.trim().toLowerCase() : "";

    const filtered = q
      ? cachedKeys.filter((k) => {
          const name = String(k.name || "").toLowerCase();
          const prefix = String(k.key_prefix || "").toLowerCase();
          const status = k.enabled ? "active" : "revoked";
          return name.includes(q) || prefix.includes(q) || status.includes(q);
        })
      : cachedKeys;

    if (countEl) {
      if (q) {
        countEl.textContent = `${filtered.length} / ${cachedKeys.length} keys`;
      } else {
        countEl.textContent = `${cachedKeys.length} ${cachedKeys.length === 1 ? "key" : "keys"}`;
      }
    }

    keysTbody.innerHTML = "";
    if (cachedKeys.length === 0) {
      keysTbody.innerHTML = '<tr><td colspan="8" class="muted">No API keys yet. Create one above.</td></tr>';
      return;
    }
    if (filtered.length === 0) {
      keysTbody.innerHTML = '<tr><td colspan="8" class="muted">No API keys match your filter.</td></tr>';
      return;
    }

    for (const k of filtered) {
      const tr = document.createElement("tr");
      const tdName = document.createElement("td"); tdName.textContent = k.name;
      const tdPref = document.createElement("td"); tdPref.innerHTML = '<code class="mono-code"></code>'; tdPref.querySelector("code").textContent = k.key_prefix;
      const tdStat = document.createElement("td"); tdStat.textContent = k.enabled ? "Active" : "Revoked";
      const tdReq = document.createElement("td"); tdReq.className = "num"; tdReq.textContent = fmt(k.total_requests);
      const tdTok = document.createElement("td"); tdTok.className = "num"; tdTok.textContent = `${fmt(k.total_prompt_tokens)} / ${fmt(k.total_completion_tokens)}`;
      const tdErr = document.createElement("td"); tdErr.className = "num"; tdErr.textContent = fmt(k.total_errors);
      const tdLat = document.createElement("td"); tdLat.className = "num"; tdLat.textContent = `${Number(k.avg_latency_ms || 0).toFixed(1)} ms`;
      const tdAct = document.createElement("td"); tdAct.className = "num";
      if (k.enabled) {
        const btn = document.createElement("button");
        btn.className = "btn danger btn-sm";
        btn.type = "button";
        btn.textContent = "Revoke";
        btn.addEventListener("click", async () => {
          try {
            await api(`/api/me/keys/${encodeURIComponent(k.id)}`, { method: "DELETE" });
            showToast(`Revoked key "${k.name}"`);
            await loadMe();
          } catch (err) { showToast(err.message); }
        });
        tdAct.appendChild(btn);
      } else {
        tdAct.textContent = "—";
      }
      tr.append(tdName, tdPref, tdStat, tdReq, tdTok, tdErr, tdLat, tdAct);
      keysTbody.appendChild(tr);
    }
  }

  function renderPortal(data) {
    const u = data.user || {};
    const q = data.quotas || {};
    const live = data.live || {};
    const role = String(u.role || "user").toLowerCase();
    const isAdmin = role === "admin" || role === "super_admin";
    $("role-pill").textContent = u.role || "user";
    if ($("admin-link")) $("admin-link").hidden = !isAdmin;
    if ($("user-menu-admin")) $("user-menu-admin").hidden = !isAdmin;
    const welcomeEl = $("portal-welcome");
    if (welcomeEl) {
      welcomeEl.textContent = u.username || "Account";
      welcomeEl.title = u.username || "Account";
    }
    const topbarUserEl = $("topbar-user-name");
    if (topbarUserEl) {
      topbarUserEl.textContent = u.username || "Account";
      topbarUserEl.title = u.username || "Account";
    }
    const emailEl = $("portal-email");
    if (emailEl) {
      emailEl.textContent = u.email || "";
      emailEl.title = u.email || "";
      emailEl.hidden = !u.email;
    }
    const roleEl = $("portal-sub");
    if (roleEl) {
      roleEl.textContent = u.role || "user";
      roleEl.title = u.role || "user";
    }

    $("kpi-reqs").textContent = fmt(u.total_requests);
    $("kpi-ptok").textContent = fmt(u.total_prompt_tokens);
    $("kpi-ctok").textContent = fmt(u.total_completion_tokens);
    $("kpi-errs").textContent = fmt(u.total_errors);
    $("kpi-avglat").textContent = `${Number(u.avg_latency_ms || 0).toFixed(1)} ms`;
    $("kpi-maxlat").textContent = `${Number(u.max_latency_ms || 0).toFixed(1)} ms`;

    render2faStatus(Boolean(u.totp_enabled || u.two_factor_enabled || data.totp_enabled));

    const qRow = $("quotas-row");
    qRow.innerHTML = "";
    const chips = [
      ["Max ctx", q.max_ctx ? fmt(q.max_ctx) : "—"],
      ["Max tokens", q.max_tokens ? fmt(q.max_tokens) : "—"],
      ["RPM", `${fmt(live.rpm_used)} / ${fmt(q.max_rpm)}`],
      ["Concurrency", `${fmt(live.active_requests)} / ${fmt(q.max_concurrent)}`],
      ["Models", Array.isArray(q.allowed_models) ? q.allowed_models.join(", ") : "*"],
    ];
    for (const [label, val] of chips) {
      const div = document.createElement("div");
      div.className = "chip";
      div.innerHTML = `${label}: <strong></strong>`;
      div.querySelector("strong").textContent = val;
      qRow.appendChild(div);
    }

    cachedKeys = Array.isArray(data.by_key) ? data.by_key : [];
    renderKeysTable();

    const modelsTbody = $("models-tbody");
    modelsTbody.innerHTML = "";
    const models = Array.isArray(data.by_model) ? [...data.by_model].sort((a,b)=>Number(b.total_requests||0)-Number(a.total_requests||0)) : [];
    $("usage-model-count").textContent=fmt(models.length);
    $("usage-model-requests").textContent=fmt(models.reduce((s,m)=>s+Number(m.total_requests||0),0));
    $("usage-model-tokens").textContent=fmt(models.reduce((s,m)=>s+Number(m.total_prompt_tokens||0)+Number(m.total_completion_tokens||0),0));
    $("usage-model-errors").textContent=fmt(models.reduce((s,m)=>s+Number(m.total_errors||0),0));
    if (models.length === 0) {
      modelsTbody.innerHTML = '<tr><td colspan="6" class="muted">No model usage recorded yet.</td></tr>';
    } else {
      for (const m of models) {
        const tr = document.createElement("tr");
        const c1 = document.createElement("td"); c1.textContent = m.model || m.model_id || "Unknown model";
        const c2 = document.createElement("td"); c2.className = "num"; c2.textContent = fmt(m.total_requests);
        const c3 = document.createElement("td"); c3.className = "num"; c3.textContent = fmt(m.total_prompt_tokens);
        const c4 = document.createElement("td"); c4.className = "num"; c4.textContent = fmt(m.total_completion_tokens);
        const c5 = document.createElement("td"); c5.className = "num"; c5.textContent = fmt(m.total_errors);
        const c6 = document.createElement("td"); c6.className = "num"; c6.textContent = `${Number(m.avg_latency_ms || 0).toFixed(1)} / ${Number(m.max_latency_ms || 0).toFixed(1)} ms`;
        tr.append(c1, c2, c3, c4, c5, c6);
        modelsTbody.appendChild(tr);
      }
    }
  }

  async function loadMe() {
    if (loggingOut) return;
    const request = ++accountRequest;
    let data;
    try {
      data = await api("/api/me");
      if (request !== accountRequest) return;
    } catch (err) {
      if (request !== accountRequest) return;
      setView("login");
      if (err.status !== 401 && err.status !== 403) {
        $("login-error").textContent = "Account service unavailable: " + err.message;
        $("login-error").hidden = false;
      }
      return;
    }
    if (data.user?.must_change_password) {
      $("role-pill").textContent = data.user.role || "user";
      setView("force-pw");
      return;
    }
    try {
      const next = new URLSearchParams(location.search).get("next");
      if (next === "/chat" || next === "/docs" || /^\/docs\/[a-z-]+$/.test(next || "")) {
        location.replace(next);
        return;
      }
      renderPortal(data);
      setView("portal");
      api("/v1/models").then((mRes) => {
        if (request === accountRequest) renderAvailableModels(Array.isArray(mRes?.data) ? mRes.data : []);
      }).catch(() => {
        if (request === accountRequest) renderAvailableModels([]);
      });
    } catch (err) {
      setView("login");
      $("login-error").textContent = "Account data could not be displayed. Refresh or contact your administrator.";
      $("login-error").hidden = false;
      console.error("Account rendering failed", err);
    }
  }

  const keysSearch = $("keys-search");
  if (keysSearch) {
    keysSearch.addEventListener("input", renderKeysTable);
  }

  // --- 6-digit 2FA modal controller (auto-verifies on 6th digit) ---
  let pendingLoginCreds = null;
  let totpInFlight = false;
  const totpModal = $("totp-modal");
  const totpGrid = $("totp-otp-grid");
  const totpBoxes = totpGrid ? Array.from(totpGrid.querySelectorAll(".otp-digit")) : [];
  const totpErrorEl = $("totp-modal-error");
  const totpStatusEl = $("totp-modal-status");
  const totpAccountEl = $("totp-modal-account");
  const totpCancelBtn = $("totp-modal-cancel");
  const totpCloseBtn = $("totp-modal-close");

  function syncOtpBoxClasses() {
    for (const box of totpBoxes) {
      box.classList.toggle("is-filled", box.value.length === 1);
    }
  }

  function clearOtpBoxes() {
    for (const box of totpBoxes) {
      box.value = "";
      box.classList.remove("is-filled");
    }
  }

  function setTotpBusy(busy) {
    totpInFlight = busy;
    for (const box of totpBoxes) box.disabled = busy;
    if (totpCancelBtn) totpCancelBtn.disabled = busy;
    if (totpCloseBtn) totpCloseBtn.disabled = busy;
    if (totpStatusEl) totpStatusEl.hidden = !busy;
  }

  function openTotpModal(creds) {
    pendingLoginCreds = creds;
    clearOtpBoxes();
    setTotpBusy(false);
    if (totpGrid) totpGrid.classList.remove("is-error", "is-shake");
    if (totpErrorEl) {
      totpErrorEl.textContent = "";
      totpErrorEl.hidden = true;
    }
    if (totpAccountEl) totpAccountEl.textContent = creds.identifier || "your account";
    if (totpModal) totpModal.hidden = false;
    requestAnimationFrame(() => {
      if (totpBoxes[0]) totpBoxes[0].focus();
    });
  }

  function closeTotpModal(returnFocus) {
    if (totpInFlight) return;
    pendingLoginCreds = null;
    clearOtpBoxes();
    if (totpGrid) totpGrid.classList.remove("is-error", "is-shake");
    if (totpErrorEl) {
      totpErrorEl.textContent = "";
      totpErrorEl.hidden = true;
    }
    if (totpStatusEl) totpStatusEl.hidden = true;
    if (totpModal) totpModal.hidden = true;
    if (returnFocus) {
      const btn = $("login-submit");
      if (btn) btn.focus();
    }
  }

  async function submitTotpCode(code) {
    if (totpInFlight || !pendingLoginCreds || code.length !== 6) return;
    const creds = pendingLoginCreds;
    if (totpGrid) totpGrid.classList.remove("is-error", "is-shake");
    if (totpErrorEl) totpErrorEl.hidden = true;
    setTotpBusy(true);
    try {
      const res = await api("/auth/login", {
        method: "POST",
        body: JSON.stringify({
          identifier: creds.identifier,
          password: creds.password,
          totp_code: code,
        }),
      });
      setTotpBusy(false);
      closeTotpModal(false);
      if (res.must_change_password) {
        $("fpw-current").value = creds.password;
        setView("force-pw");
      } else {
        await loadMe();
      }
    } catch (err) {
      setTotpBusy(false);
      clearOtpBoxes();
      if (totpGrid) {
        totpGrid.classList.add("is-error");
        totpGrid.classList.remove("is-shake");
        void totpGrid.offsetWidth;
        totpGrid.classList.add("is-shake");
      }
      if (totpErrorEl) {
        totpErrorEl.textContent = err.message || "Invalid authentication code. Please try again.";
        totpErrorEl.hidden = false;
      }
      if (totpBoxes[0]) totpBoxes[0].focus();
    }
  }

  function applyOtpDigits(startIdx, rawText) {
    const digits = String(rawText || "").replace(/\D/g, "").slice(0, 6);
    if (!digits) return;
    if (totpGrid) totpGrid.classList.remove("is-error", "is-shake");
    if (totpErrorEl) totpErrorEl.hidden = true;
    const base = digits.length >= 6 ? 0 : startIdx;
    for (let i = 0; i < digits.length && base + i < totpBoxes.length; i++) {
      totpBoxes[base + i].value = digits[i];
    }
    syncOtpBoxClasses();
    const fullCode = totpBoxes.map((b) => b.value).join("");
    if (fullCode.length === 6) {
      submitTotpCode(fullCode);
      return;
    }
    const nextIdx = Math.min(base + digits.length, totpBoxes.length - 1);
    totpBoxes[nextIdx].focus();
  }

  totpBoxes.forEach((box, idx) => {
    box.addEventListener("focus", () => box.select());
    box.addEventListener("input", () => {
      if (totpInFlight) return;
      const digits = box.value.replace(/\D/g, "");
      if (!digits) {
        box.value = "";
        syncOtpBoxClasses();
        return;
      }
      if (digits.length > 1) {
        applyOtpDigits(idx, digits);
        return;
      }
      box.value = digits;
      if (totpGrid) totpGrid.classList.remove("is-error", "is-shake");
      if (totpErrorEl) totpErrorEl.hidden = true;
      syncOtpBoxClasses();
      const fullCode = totpBoxes.map((b) => b.value).join("");
      if (fullCode.length === 6) {
        submitTotpCode(fullCode);
      } else if (idx < totpBoxes.length - 1) {
        totpBoxes[idx + 1].focus();
      }
    });
    box.addEventListener("keydown", (e) => {
      if (totpInFlight) {
        e.preventDefault();
        return;
      }
      if (e.key === "Backspace") {
        if (box.value) {
          box.value = "";
          syncOtpBoxClasses();
          e.preventDefault();
        } else if (idx > 0) {
          e.preventDefault();
          totpBoxes[idx - 1].value = "";
          syncOtpBoxClasses();
          totpBoxes[idx - 1].focus();
        }
      } else if (e.key === "ArrowLeft" && idx > 0) {
        e.preventDefault();
        totpBoxes[idx - 1].focus();
      } else if (e.key === "ArrowRight" && idx < totpBoxes.length - 1) {
        e.preventDefault();
        totpBoxes[idx + 1].focus();
      } else if (e.key === "Escape") {
        e.preventDefault();
        closeTotpModal(true);
      } else if (
        e.key.length === 1 &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        !/^[0-9]$/.test(e.key)
      ) {
        e.preventDefault();
      }
    });
    box.addEventListener("paste", (e) => {
      e.preventDefault();
      if (totpInFlight) return;
      const pasted = (e.clipboardData || window.clipboardData)?.getData("text") || "";
      applyOtpDigits(idx, pasted);
    });
  });

  if (totpCancelBtn) totpCancelBtn.addEventListener("click", () => closeTotpModal(true));
  if (totpCloseBtn) totpCloseBtn.addEventListener("click", () => closeTotpModal(true));
  if (totpModal) {
    totpModal.addEventListener("click", (e) => {
      if (e.target === totpModal) closeTotpModal(true);
    });
  }

  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("login-error").hidden = true;
    const submitBtn = $("login-submit");
    const creds = {
      identifier: $("login-id").value.trim(),
      password: $("login-pw").value,
    };
    submitBtn.disabled = true;
    submitBtn.textContent = "Checking…";
    try {
      const res = await api("/auth/login", {
        method: "POST",
        body: JSON.stringify(creds),
      });
      if (res.must_change_password) {
        $("fpw-current").value = creds.password;
        setView("force-pw");
      } else {
        await loadMe();
      }
    } catch (err) {
      if (err.code === "totp_required") {
        openTotpModal(creds);
        return;
      }
      $("login-error").textContent = err.message;
      $("login-error").hidden = false;
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Sign in";
    }
  });

  $("force-pw-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("fpw-error").hidden = true;
    const nw = $("fpw-new").value;
    if (nw.length < 8) {
      $("fpw-error").textContent = "New password must be at least 8 characters.";
      $("fpw-error").hidden = false;
      return;
    }
    if (nw !== $("fpw-confirm").value) {
      $("fpw-error").textContent = "Passwords do not match";
      $("fpw-error").hidden = false;
      return;
    }
    try {
      await api("/auth/password", {
        method: "POST",
        body: JSON.stringify({
          current_password: $("fpw-current").value,
          new_password: nw,
        }),
      });
      $("force-pw-form").reset();
      $("login-pw").value = "";
      showToast("Password updated!");
      await loadMe();
    } catch (err) {
      $("fpw-error").textContent = err.message;
      $("fpw-error").hidden = false;
    }
  });

  $("create-key-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = $("new-key-name").value.trim();
    if (!name) return;
    try {
      const res = await api("/api/me/keys", {
        method: "POST",
        body: JSON.stringify({ name }),
      });
      $("new-key-name").value = "";
      const mintedKey = res && (res.raw_key || res.api_key);
      if (mintedKey) {
        $("new-key-secret").textContent = mintedKey;
        const copyBtn = $("btn-copy-key");
        if (copyBtn) copyBtn.textContent = "Copy Key";
        const banner = $("new-key-banner");
        banner.hidden = false;
        if (banner.scrollIntoView) {
          banner.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      }
      await loadMe();
    } catch (err) {
      showToast(err.message);
    }
  });

  if ($("new-key-secret")) {
    $("new-key-secret").addEventListener("click", () => selectNodeText($("new-key-secret")));
  }

  $("btn-copy-key").addEventListener("click", async () => {
    const secretEl = $("new-key-secret");
    const rawKey = (secretEl ? secretEl.textContent : "").trim();
    const copyBtn = $("btn-copy-key");
    if (!rawKey) {
      showToast("No API key available to copy.");
      return;
    }
    try {
      const copied = await copyText(rawKey);
      if (copied) {
        if (copyBtn) {
          copyBtn.textContent = "Copied";
          clearTimeout(copyBtn._copyTimer);
          copyBtn._copyTimer = setTimeout(() => { copyBtn.textContent = "Copy Key"; }, 2000);
        }
        showToast("Copied API key");
      } else {
        selectNodeText(secretEl);
        showToast("Clipboard blocked — key selected, tap Copy.");
      }
    } catch {
      selectNodeText(secretEl);
      showToast("Copy failed — key selected, tap Copy.");
    }
  });

  $("change-pw-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("cpw-error").hidden = true;
    if ($("cpw-new").value.length < 8) {
      $("cpw-error").textContent = "New password must be at least 8 characters.";
      $("cpw-error").hidden = false;
      return;
    }
    try {
      await api("/auth/password", {
        method: "POST",
        body: JSON.stringify({
          current_password: $("cpw-current").value,
          new_password: $("cpw-new").value,
        }),
      });
      $("cpw-current").value = "";
      $("cpw-new").value = "";
      showToast("Password changed");
    } catch (err) {
      $("cpw-error").textContent = err.message;
      $("cpw-error").hidden = false;
    }
  });

  $("btn-2fa-setup").addEventListener("click", async () => {
    $("totp-setup-error").hidden = true;
    const btn = $("btn-2fa-setup");
    btn.disabled = true;
    try {
      const res = await api("/api/me/2fa/setup", { method: "POST", body: JSON.stringify({}) });
      $("totp-qr-img").src = res.qr_svg_data_uri || res.qr_data_url || res.qr_code || res.qr_url || "";
      $("totp-secret-text").textContent = res.secret || res.totp_secret || "";
      $("totp-verify-code").value = "";
      $("totp-setup-box").hidden = false;
      $("totp-verify-code").focus();
    } catch (err) {
      showToast(err.message);
    } finally {
      btn.disabled = false;
    }
  });

  $("totp-enable-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("totp-setup-error").hidden = true;
    const code = $("totp-verify-code").value.trim();
    if (!code) return;
    const btn = $("btn-2fa-enable");
    btn.disabled = true;
    try {
      await api("/api/me/2fa/enable", {
        method: "POST",
        body: JSON.stringify({ code, totp_code: code }),
      });
      $("totp-setup-box").hidden = true;
      $("totp-verify-code").value = "";
      showToast("Two-factor authentication enabled");
      await loadMe();
    } catch (err) {
      $("totp-setup-error").textContent = err.message;
      $("totp-setup-error").hidden = false;
    } finally {
      btn.disabled = false;
    }
  });

  $("totp-disable-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("totp-disable-error").hidden = true;
    const val = $("totp-disable-code").value.trim();
    const payload = {};
    if (val) {
      if (/^[0-9]{6}$/.test(val)) {
        payload.code = val;
        payload.totp_code = val;
      } else {
        payload.password = val;
      }
    }
    const btn = $("btn-2fa-disable");
    btn.disabled = true;
    try {
      await api("/api/me/2fa/disable", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      $("totp-disable-code").value = "";
      showToast("Two-factor authentication disabled");
      await loadMe();
    } catch (err) {
      $("totp-disable-error").textContent = err.message;
      $("totp-disable-error").hidden = false;
    } finally {
      btn.disabled = false;
    }
  });

  $("btn-logout").addEventListener("click", async () => {
    if (loggingOut) return;
    loggingOut = true;
    closeUserMenu();
    ++accountRequest;
    for (const field of document.querySelectorAll('input[type="password"]')) field.value = "";
    renderAvailableModels([]);
    await api("/auth/logout", { method: "POST" }).catch(() => {});
    loggingOut = false;
    $("new-key-banner").hidden = true;
    $("totp-setup-box").hidden = true;
    closeTotpModal(false);
    setView("login");
  });

  $("btn-refresh").addEventListener("click", loadMe);

  // --- Living Notebook Theme Preference (System / Light / Dark) ---
  const THEME_KEY = "zako.theme";
  const VALID_THEMES = ["system", "light", "dark"];

  function applyTheme(value, persist) {
    const pref = VALID_THEMES.includes(value) ? value : "system";
    document.documentElement.dataset.theme = pref;
    document.querySelectorAll("[data-theme-buttons] [data-theme-value]").forEach((btn) => {
      const active = btn.dataset.themeValue === pref;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    if (persist) {
      try {
        localStorage.setItem(THEME_KEY, pref);
      } catch {
        // Storage unavailable.
      }
    }
  }

  function initUserMenu() {
    const menu = $("user-menu");
    const trigger = $("user-menu-trigger");
    const dropdown = $("user-menu-dropdown");
    const accountLink = $("user-menu-account");
    if (!menu || !trigger || !dropdown) return;

    trigger.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const willOpen = dropdown.hidden;
      dropdown.hidden = !willOpen;
      trigger.setAttribute("aria-expanded", String(willOpen));
    });

    if (accountLink) {
      accountLink.addEventListener("click", (ev) => {
        ev.preventDefault();
        closeUserMenu();
        setActiveDashboardView("overview", { updateHash: true, scrollTop: true });
      });
    }

    document.addEventListener("click", (ev) => {
      if (!dropdown.hidden && !menu.contains(ev.target)) {
        closeUserMenu();
      }
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !dropdown.hidden) {
        const wasInside = menu.contains(document.activeElement);
        closeUserMenu();
        if (wasInside) trigger.focus();
      }
    });
  }

  function initThemeAndSidebar() {
    applyTheme(document.documentElement.dataset.theme || "system", false);
    document.querySelectorAll("[data-theme-buttons]").forEach((group) => {
      group.addEventListener("click", (ev) => {
        const btn = ev.target && ev.target.closest("[data-theme-value]");
        if (btn) applyTheme(btn.dataset.themeValue, true);
      });
    });
    window.addEventListener("storage", (ev) => {
      if (ev.key === THEME_KEY || ev.key === null) {
        applyTheme(ev.key === null ? "system" : ev.newValue, false);
      }
    });
    initUserMenu();

    const sideLinks = Array.from(document.querySelectorAll(".sidebar-nav .side-link[data-view]"));
    sideLinks.forEach((link) => {
      link.addEventListener("click", (ev) => {
        ev.preventDefault();
        const view = link.dataset.view;
        setActiveDashboardView(view, { updateHash: true, scrollTop: true });
      });
    });

    window.addEventListener("hashchange", () => {
      setActiveDashboardView(window.location.hash, { updateHash: false, scrollTop: true });
    });

    const mobileToggle = $("mobile-nav-toggle");
    const sidebarClose = $("sidebar-close-btn");
    const sidebarBackdrop = $("sidebar-backdrop");
    if (mobileToggle) {
      mobileToggle.addEventListener("click", () => {
        const sb = $("dash-sidebar");
        if (sb && sb.classList.contains("is-open")) closeMobileSidebar();
        else openMobileSidebar();
      });
    }
    if (sidebarClose) sidebarClose.addEventListener("click", closeMobileSidebar);
    if (sidebarBackdrop) sidebarBackdrop.addEventListener("click", closeMobileSidebar);

    const copySecretBtn = $("btn-copy-totp-secret");
    if (copySecretBtn) {
      copySecretBtn.addEventListener("click", async () => {
        const val = ($("totp-secret-text") && $("totp-secret-text").textContent || "").trim();
        if (!val) return;
        try {
          const copied = await copyText(val);
          showToast(copied ? "2FA secret copied to clipboard" : "Copy failed; select secret manually.");
        } catch {
          showToast("Copy failed — select secret manually");
        }
      });
    }

    setActiveDashboardView(window.location.hash, { updateHash: false, scrollTop: false });
  }

  initThemeAndSidebar();
  initClientGuide();
  const shell = document.querySelector(".dash-shell");
    const sidebarToggle = document.getElementById("desktop-sidebar-toggle");
    if (shell && sidebarToggle) {
      const key = "zako.sidebar."+'account';
      const apply = value => {shell.classList.toggle("sidebar-collapsed",value);sidebarToggle.setAttribute("aria-expanded",String(!value));sidebarToggle.setAttribute("aria-label",value?"Expand sidebar":"Collapse sidebar");};
      try {apply(localStorage.getItem(key)==="1");} catch {}
      sidebarToggle.addEventListener("click",()=>{const next=!shell.classList.contains("sidebar-collapsed");apply(next);try{localStorage.setItem(key,next?"1":"0")}catch{}});
      document.querySelectorAll(".side-link").forEach(link=>{if(!link.title)link.title=link.textContent.trim();});
    }
  loadMe();
})();
