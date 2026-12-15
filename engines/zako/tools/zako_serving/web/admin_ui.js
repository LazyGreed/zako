(() => {
  "use strict";

  const THEME_KEY = "zako.chat.theme";
  const SESSION_KEY = "zako.admin.key";
  const AUTO_REFRESH_MS = 5000;

  const state = {
    adminKey: "",
    summary: null,
    cluster: null,
    autoRefresh: true,
    refreshTimer: null,
    refreshInFlight: false,
    settingsDirty: false,
    editingUserId: null,
    confirmAction: null,
    lastUpdatedAt: null,
  };

  // --- Safe storage helpers ---
  function readStorage(kind, key) {
    try {
      return window[kind].getItem(key);
    } catch {
      return null;
    }
  }

  function writeStorage(kind, key, value) {
    try {
      if (value === null || value === undefined) {
        window[kind].removeItem(key);
      } else {
        window[kind].setItem(key, String(value));
      }
    } catch {
      // Ignore storage errors (private mode / restricted context)
    }
  }

  // --- Theme management (synced with Chat UI via localStorage) ---
  function getEffectiveTheme() {
    const saved = document.documentElement.dataset.theme;
    if (saved === "dark" || saved === "light") return saved;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  }

  function applyTheme(theme) {
    if (theme === "dark" || theme === "light") {
      document.documentElement.dataset.theme = theme;
      writeStorage("localStorage", THEME_KEY, theme);
    } else {
      delete document.documentElement.dataset.theme;
      writeStorage("localStorage", THEME_KEY, "system");
    }
    updateThemeButtons();
  }

  function updateThemeButtons() {
    const eff = getEffectiveTheme();
    const label = eff === "dark" ? "Light mode" : "Dark mode";
    const dashBtn = document.getElementById("theme-toggle");
    const authBtn = document.getElementById("auth-theme-toggle");
    if (dashBtn) dashBtn.textContent = label;
    if (authBtn) authBtn.textContent = label;
  }

  function toggleTheme() {
    const next = getEffectiveTheme() === "dark" ? "light" : "dark";
    applyTheme(next);
  }

  // Apply saved theme immediately
  const initialTheme = readStorage("localStorage", THEME_KEY);
  if (initialTheme === "dark" || initialTheme === "light") {
    document.documentElement.dataset.theme = initialTheme;
  }

  // --- DOM helpers (strictly textContent / DOM nodes) ---
  function el(tag, props, children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [k, v] of Object.entries(props)) {
        if (v === undefined || v === null) continue;
        if (k === "className") {
          node.className = v;
        } else if (k === "textContent") {
          node.textContent = String(v);
        } else if (k === "dataset") {
          for (const [dk, dv] of Object.entries(v)) {
            if (dv !== undefined && dv !== null) node.dataset[dk] = String(dv);
          }
        } else if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), v);
        } else if (typeof v === "boolean") {
          if (v) node.setAttribute(k, "");
          else node.removeAttribute(k);
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (children !== undefined && children !== null) {
      const list = Array.isArray(children) ? children : [children];
      for (const child of list) {
        if (child === undefined || child === null) continue;
        if (typeof child === "string" || typeof child === "number") {
          node.appendChild(document.createTextNode(String(child)));
        } else {
          node.appendChild(child);
        }
      }
    }
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  // --- Formatting helpers ---
  function fmtInt(n) {
    const num = Number(n);
    if (!Number.isFinite(num)) return "0";
    return Math.round(num).toLocaleString();
  }

  function fmtCompact(n) {
    const num = Number(n);
    if (!Number.isFinite(num)) return "0";
    if (Math.abs(num) >= 1_000_000_000) return (num / 1_000_000_000).toFixed(2) + "B";
    if (Math.abs(num) >= 1_000_000) return (num / 1_000_000).toFixed(2) + "M";
    if (Math.abs(num) >= 10_000) return (num / 1_000).toFixed(1) + "K";
    return Math.round(num).toLocaleString();
  }

  function parseTimestamp(val) {
    if (val === null || val === undefined || val === "") return null;
    if (typeof val === "number") {
      // Handle unix seconds vs milliseconds
      const ms = val < 1e12 ? val * 1000 : val;
      const d = new Date(ms);
      return Number.isNaN(d.getTime()) ? null : d;
    }
    const asNum = Number(val);
    if (Number.isFinite(asNum) && String(val).trim() !== "") {
      const ms = asNum < 1e12 ? asNum * 1000 : asNum;
      const d = new Date(ms);
      return Number.isNaN(d.getTime()) ? null : d;
    }
    const d = new Date(String(val));
    return Number.isNaN(d.getTime()) ? null : d;
  }

  function fmtTime(val) {
    const d = parseTimestamp(val);
    if (!d) return { text: "—", title: "" };
    const now = Date.now();
    const diffSec = Math.floor((now - d.getTime()) / 1000);
    let text;
    if (diffSec < 0) {
      text = d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
    } else if (diffSec < 60) {
      text = "just now";
    } else if (diffSec < 3600) {
      text = Math.floor(diffSec / 60) + "m ago";
    } else if (diffSec < 86400) {
      text = Math.floor(diffSec / 3600) + "h ago";
    } else if (diffSec < 86400 * 30) {
      text = Math.floor(diffSec / 86400) + "d ago";
    } else {
      text = d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
    }
    return { text, title: d.toLocaleString() };
  }

  function normalizeUserId(u) {
    return u.id !== undefined ? u.id : u.user_id;
  }

  function normalizeKeyId(k) {
    return k.id !== undefined ? k.id : k.key_id;
  }

  function normalizeAllowedModels(val) {
    if (Array.isArray(val)) {
      if (val.length === 0) return "*";
      return val.join(", ");
    }
    if (typeof val === "string" && val.trim() !== "") return val.trim();
    return "*";
  }

  function parseAllowedModelsInput(raw) {
    const trimmed = String(raw || "").trim();
    if (!trimmed || trimmed === "*") return ["*"];
    const parts = trimmed
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    return parts.length ? parts : ["*"];
  }

  function parseOptionalPositiveInt(raw) {
    const trimmed = String(raw || "").trim();
    if (trimmed === "") return null;
    const n = Number(trimmed);
    if (!Number.isInteger(n) || n < 1) return NaN;
    return n;
  }

  // --- Toast notifications ---
  function showToast(message, kind) {
    const region = document.getElementById("toast-region");
    if (!region) return;
    const toast = el("div", {
      className: "toast",
      dataset: { kind: kind || "info" },
      textContent: message,
    });
    region.appendChild(toast);
    window.setTimeout(() => {
      if (toast.parentNode) toast.parentNode.removeChild(toast);
    }, 3600);
  }

  // --- API client ---
  class ApiError extends Error {
    constructor(status, message) {
      super(message);
      this.status = status;
    }
  }

  async function apiRequest(method, path, body, keyOverride) {
    const key = keyOverride !== undefined ? keyOverride : state.adminKey;
    const headers = {
      Accept: "application/json",
    };
    if (key) {
      headers.Authorization = "Bearer " + key;
    }
    if (body !== undefined) {
      headers["Content-Type"] = "application/json";
    }

    let resp;
    try {
      resp = await fetch(path, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
    } catch (err) {
      throw new ApiError(0, "Network error: unable to reach Zako server.");
    }

    let payload = null;
    const ct = resp.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      try {
        payload = await resp.json();
      } catch {
        payload = null;
      }
    } else {
      try {
        const txt = await resp.text();
        if (txt) payload = { detail: txt };
      } catch {
        payload = null;
      }
    }

    if (!resp.ok) {
      const msg =
        (payload && (payload.error?.message || payload.detail || payload.message || payload.error)) ||
        `Request failed (${resp.status})`;
      throw new ApiError(resp.status, typeof msg === "string" ? msg : JSON.stringify(msg));
    }

    return payload;
  }

  // --- Auth Gate / Session ---
  function showAuthGate(errorMsg) {
    stopAutoRefresh();
    const gate = document.getElementById("auth-gate");
    const dash = document.getElementById("dashboard");
    const errEl = document.getElementById("auth-error");
    const input = document.getElementById("admin-key-input");

    dash.hidden = true;
    gate.hidden = false;

    if (errorMsg) {
      errEl.textContent = errorMsg;
      errEl.hidden = false;
    } else {
      errEl.textContent = "";
      errEl.hidden = true;
    }
    if (input) input.focus();
  }

  function showDashboard() {
    document.getElementById("auth-gate").hidden = true;
    document.getElementById("dashboard").hidden = false;
    syncAutoRefresh();
  }

  function signOut(reason) {
    state.adminKey = "";
    state.summary = null;
    state.cluster = null;
    state.settingsDirty = false;
    writeStorage("sessionStorage", SESSION_KEY, null);
    hideKeyRevealBanner();
    const clusterPanel = document.getElementById("panel-cluster");
    if (clusterPanel) clusterPanel.hidden = true;
    const input = document.getElementById("admin-key-input");
    if (input) input.value = "";
    showAuthGate(reason || "");
  }

  async function fetchCluster(keyOverride, silent) {
    try {
      const data = await apiRequest("GET", "/admin/api/cluster", undefined, keyOverride);
      state.cluster = data;
      return true;
    } catch (err) {
      if (err.status === 404) {
        state.cluster = null;
        return false;
      }
      if (!silent && err.status !== 401 && err.status !== 403) {
        showToast("Cluster refresh failed: " + err.message, "error");
      }
      return false;
    }
  }

  async function verifyAndEnter(candidateKey) {
    const submitBtn = document.getElementById("auth-submit");
    const errEl = document.getElementById("auth-error");
    errEl.hidden = true;
    submitBtn.disabled = true;
    submitBtn.textContent = "Verifying…";

    try {
      const data = await apiRequest("GET", "/admin/api/summary", undefined, candidateKey);
      state.adminKey = candidateKey;
      writeStorage("sessionStorage", SESSION_KEY, candidateKey);
      state.settingsDirty = false;
      state.summary = data;
      state.lastUpdatedAt = new Date();
      await fetchCluster(candidateKey, true);
      renderAll();
      showDashboard();
    } catch (err) {
      let msg = err.message || "Authentication failed.";
      if (err.status === 401) {
        msg = "401 Unauthorized — invalid or revoked API key.";
      } else if (err.status === 403) {
        msg = "403 Forbidden — this key does not have admin privileges.";
      }
      writeStorage("sessionStorage", SESSION_KEY, null);
      showAuthGate(msg);
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Verify & enter";
    }
  }

  // --- Auto-refresh ---
  function stopAutoRefresh() {
    if (state.refreshTimer !== null) {
      window.clearInterval(state.refreshTimer);
      state.refreshTimer = null;
    }
  }

  function syncAutoRefresh() {
    stopAutoRefresh();
    const btn = document.getElementById("auto-refresh-toggle");
    const lbl = document.getElementById("auto-refresh-label");
    if (btn) btn.setAttribute("aria-pressed", String(state.autoRefresh));
    if (lbl) lbl.textContent = state.autoRefresh ? "Auto 5s" : "Auto off";

    if (state.autoRefresh && state.adminKey) {
      state.refreshTimer = window.setInterval(() => {
        if (!document.hidden) {
          refreshSummary(true);
        }
      }, AUTO_REFRESH_MS);
    }
  }

  async function refreshSummary(silent) {
    if (!state.adminKey || state.refreshInFlight) return;
    state.refreshInFlight = true;
    const refreshBtn = document.getElementById("refresh-btn");
    if (refreshBtn && !silent) refreshBtn.disabled = true;

    try {
      const [data] = await Promise.all([
        apiRequest("GET", "/admin/api/summary"),
        fetchCluster(undefined, true),
      ]);
      state.summary = data;
      state.lastUpdatedAt = new Date();
      renderAll();
    } catch (err) {
      if (err.status === 401 || err.status === 403) {
        signOut("Session expired or admin key revoked (" + err.status + "). Please sign in again.");
        return;
      }
      if (!silent) {
        showToast("Refresh failed: " + err.message, "error");
      }
    } finally {
      state.refreshInFlight = false;
      if (refreshBtn) refreshBtn.disabled = false;
    }
  }

  // --- Rendering ---
  function renderAll() {
    if (!state.summary) return;
    renderHeaderStatus();
    renderKpis();
    if (!state.settingsDirty) {
      renderSettingsForm(state.summary.settings || {});
    }
    renderUsersTable();
    renderKeyUserSelectors();
    renderKeysTable();
    renderClusterPanel();
    renderFooterTimestamp();
  }

  function renderHeaderStatus() {
    const settings = state.summary.settings || {};
    const enforced = Boolean(settings.auth_enabled);
    const pill = document.getElementById("auth-status-pill");
    const text = document.getElementById("auth-status-text");
    pill.dataset.state = enforced ? "enforced" : "open";
    text.textContent = enforced ? "Enforced" : "Open";
  }

  function renderKpis() {
    const stats = state.summary.stats || {};
    const settings = state.summary.settings || {};

    const activeReq = Number(stats.active_requests || 0);
    const globalMax = Number(stats.global_max_concurrent ?? settings.global_max_concurrent ?? 0);
    document.getElementById("kpi-active-val").textContent =
      fmtInt(activeReq) + " / " + fmtInt(globalMax);
    const pct = globalMax > 0 ? Math.min(100, Math.round((activeReq / globalMax) * 100)) : 0;
    document.getElementById("kpi-active-bar").style.width = pct + "%";
    document.getElementById("kpi-active-sub").textContent =
      pct + "% of global concurrency";

    const enabledUsers = Number(stats.enabled_users || 0);
    const maxUsers = Number(stats.max_users ?? settings.max_users ?? 0);
    const totalUsers = Number(stats.total_users || 0);
    document.getElementById("kpi-users-val").textContent =
      fmtInt(enabledUsers) + " / " + fmtInt(maxUsers);
    document.getElementById("kpi-users-sub").textContent =
      fmtInt(totalUsers) + " total registered";

    const activeKeys = Number(stats.active_keys || 0);
    const totalKeys = Number(stats.total_keys || 0);
    document.getElementById("kpi-keys-val").textContent = fmtInt(activeKeys);
    document.getElementById("kpi-keys-sub").textContent =
      fmtInt(totalKeys) + " total keys";

    const totalReqs = Number(stats.total_requests || 0);
    const promptTok = Number(stats.total_prompt_tokens || 0);
    const compTok = Number(stats.total_completion_tokens || 0);
    const totalTok = promptTok + compTok;
    const reqsEl = document.getElementById("kpi-reqs-val");
    reqsEl.textContent = fmtCompact(totalReqs) + " reqs";
    reqsEl.title = fmtInt(totalReqs) + " total requests · " + fmtInt(totalTok) + " total tokens";

    const tokEl = document.getElementById("kpi-tokens-sub");
    tokEl.textContent =
      fmtCompact(promptTok) + " in · " + fmtCompact(compTok) + " out (" + fmtCompact(totalTok) + " tok)";
    tokEl.title =
      fmtInt(promptTok) + " prompt tokens · " + fmtInt(compTok) + " completion tokens";
  }

  function renderSettingsForm(s) {
    document.getElementById("setting-auth-enabled").checked = Boolean(s.auth_enabled);
    document.getElementById("setting-max-users").value = s.max_users ?? "";
    document.getElementById("setting-default-max-ctx").value = s.default_max_ctx ?? "";
    document.getElementById("setting-default-max-tokens").value = s.default_max_tokens ?? "";
    document.getElementById("setting-default-max-rpm").value = s.default_max_rpm ?? "";
    document.getElementById("setting-default-max-concurrent").value = s.default_max_concurrent ?? "";
    document.getElementById("setting-global-max-concurrent").value = s.global_max_concurrent ?? "";
    setSettingsDirty(false);
  }

  function setSettingsDirty(dirty) {
    state.settingsDirty = dirty;
    document.getElementById("settings-dirty-pill").hidden = !dirty;
    document.getElementById("reset-settings-btn").hidden = !dirty;
  }

  function renderQuotaCell(overrideVal, defaultVal) {
    const td = el("td", { className: "num" });
    const hasOverride = overrideVal !== null && overrideVal !== undefined && overrideVal !== "";
    const effective = hasOverride ? overrideVal : defaultVal;
    td.appendChild(
      el("span", {
        className: hasOverride ? "quota-override" : "quota-inherited",
        textContent: effective !== undefined && effective !== null ? fmtInt(effective) : "—",
      })
    );
    td.appendChild(
      el("span", {
        className: "quota-tag",
        textContent: hasOverride ? "override" : "default",
      })
    );
    return td;
  }

  function renderUsersTable() {
    const tbody = document.getElementById("users-tbody");
    const badge = document.getElementById("users-count-badge");
    const users = Array.isArray(state.summary.users) ? state.summary.users : [];
    const settings = state.summary.settings || {};

    badge.textContent = String(users.length);
    clearNode(tbody);

    if (users.length === 0) {
      tbody.appendChild(
        el("tr", null, el("td", { colspan: "10", className: "empty-cell", textContent: "No users yet." }))
      );
      return;
    }

    for (const u of users) {
      const uid = normalizeUserId(u);
      const role = String(u.role || "user").toLowerCase();
      const enabled = u.enabled !== undefined ? Boolean(u.enabled) : true;
      const modelsStr = normalizeAllowedModels(u.allowed_models);
      const activeReqs = Number(u.active_requests || 0);
      const totalReqs = Number(u.total_requests || 0);
      const totalTok =
        Number(u.total_tokens !== undefined
          ? u.total_tokens
          : Number(u.total_prompt_tokens || 0) + Number(u.total_completion_tokens || 0));

      const userCell = el("td", null, [
        el("div", { className: "user-cell-name", textContent: u.username || String(uid) }),
        modelsStr !== "*"
          ? el("div", { className: "user-cell-sub", textContent: "models: " + modelsStr })
          : null,
      ]);

      const roleCell = el(
        "td",
        null,
        el("span", {
          className: "badge " + (role === "admin" ? "badge-admin" : "badge-user"),
          textContent: role,
        })
      );

      const toggleInput = el("input", {
        type: "checkbox",
        "aria-label": "Enable user " + (u.username || uid),
      });
      toggleInput.checked = enabled;
      toggleInput.addEventListener("change", () => handleToggleUserEnabled(u, toggleInput));

      const enabledCell = el(
        "td",
        null,
        el("label", { className: "switch switch-sm" }, [
          toggleInput,
          el("span", { className: "switch-track" }),
        ])
      );

      const reqsCell = el("td", {
        className: "num",
        title: fmtInt(totalReqs) + " requests · " + fmtInt(totalTok) + " tokens",
      }, [
        el("div", { textContent: fmtCompact(totalReqs) + " reqs" }),
        el("div", { className: "quota-tag", textContent: fmtCompact(totalTok) + " tok" }),
      ]);

      const actionsCell = el(
        "td",
        { className: "actions-col" },
        el("div", { className: "row-actions" }, [
          el("button", {
            type: "button",
            className: "btn-outline btn-xs",
            textContent: "Edit",
            onClick: () => openUserModal(u),
          }),
          el("button", {
            type: "button",
            className: "btn-outline btn-xs",
            textContent: "+ Key",
            onClick: () => jumpToCreateKeyForUser(uid),
          }),
          el("button", {
            type: "button",
            className: "btn-danger-ghost btn-xs",
            textContent: "Delete",
            onClick: () => confirmDeleteUser(u),
          }),
        ])
      );

      const tr = el("tr", null, [
        userCell,
        roleCell,
        enabledCell,
        renderQuotaCell(u.max_ctx, settings.default_max_ctx),
        renderQuotaCell(u.max_tokens, settings.default_max_tokens),
        renderQuotaCell(u.max_rpm, settings.default_max_rpm),
        renderQuotaCell(u.max_concurrent, settings.default_max_concurrent),
        el("td", { className: "num", textContent: fmtInt(activeReqs) }),
        reqsCell,
        actionsCell,
      ]);
      tbody.appendChild(tr);
    }
  }

  function renderKeyUserSelectors() {
    const users = Array.isArray(state.summary.users) ? state.summary.users : [];
    const filterSel = document.getElementById("keys-user-filter");
    const createSel = document.getElementById("key-user-select");

    const prevFilter = filterSel.value;
    const prevCreate = createSel.value;

    clearNode(filterSel);
    filterSel.appendChild(el("option", { value: "", textContent: "All users" }));

    clearNode(createSel);
    createSel.appendChild(el("option", { value: "", textContent: "Select user…" }));

    for (const u of users) {
      const uid = String(normalizeUserId(u));
      const label = u.username ? u.username : uid;
      filterSel.appendChild(el("option", { value: uid, textContent: label }));
      createSel.appendChild(el("option", { value: uid, textContent: label }));
    }

    if ([...filterSel.options].some((o) => o.value === prevFilter)) {
      filterSel.value = prevFilter;
    }
    if ([...createSel.options].some((o) => o.value === prevCreate)) {
      createSel.value = prevCreate;
    } else if (users.length === 1) {
      createSel.value = String(normalizeUserId(users[0]));
    }
  }

  function getKeyStatus(k) {
    if (k.revoked === true || k.revoked_at) return "revoked";
    if (k.is_active === false || k.active === false || k.enabled === false) return "revoked";
    if (k.status) {
      const s = String(k.status).toLowerCase();
      if (s === "revoked" || s === "inactive" || s === "disabled") return "revoked";
      if (s === "expired") return "expired";
    }
    if (k.expires_at) {
      const exp = parseTimestamp(k.expires_at);
      if (exp && exp.getTime() <= Date.now()) return "expired";
    }
    return "active";
  }

  function renderKeysTable() {
    const tbody = document.getElementById("keys-tbody");
    const badge = document.getElementById("keys-count-badge");
    const filterUid = document.getElementById("keys-user-filter").value;
    const users = Array.isArray(state.summary.users) ? state.summary.users : [];
    const keys = Array.isArray(state.summary.keys) ? state.summary.keys : [];

    const userMap = new Map();
    for (const u of users) {
      userMap.set(String(normalizeUserId(u)), u.username || String(normalizeUserId(u)));
    }

    const filtered = filterUid
      ? keys.filter((k) => String(k.user_id) === filterUid)
      : keys;

    badge.textContent = filterUid ? filtered.length + " / " + keys.length : String(keys.length);
    clearNode(tbody);

    if (filtered.length === 0) {
      tbody.appendChild(
        el(
          "tr",
          null,
          el("td", {
            colspan: "8",
            className: "empty-cell",
            textContent: filterUid ? "No API keys for this user." : "No API keys created yet.",
          })
        )
      );
      return;
    }

    for (const k of filtered) {
      const prefix = k.key_prefix || k.prefix || "zako_…";
      const owner = k.username || userMap.get(String(k.user_id)) || String(k.user_id || "—");
      const label = k.name || "—";
      const status = getKeyStatus(k);
      const created = fmtTime(k.created_at);
      const lastUsed = fmtTime(k.last_used_at);
      const reqCount = Number(k.total_requests ?? k.request_count ?? 0);

      const statusBadgeClass =
        status === "active"
          ? "badge-active"
          : status === "expired"
            ? "badge-expired"
            : "badge-revoked";

      const revokeBtn = el("button", {
        type: "button",
        className: "btn-danger-ghost btn-xs",
        textContent: status === "revoked" ? "Revoked" : "Revoke",
        disabled: status === "revoked",
        onClick: () => confirmRevokeKey(k, owner),
      });

      const tr = el("tr", null, [
        el("td", { className: "mono-cell", textContent: prefix }),
        el("td", { textContent: owner }),
        el("td", { textContent: label }),
        el("td", null, el("span", { className: "badge " + statusBadgeClass, textContent: status })),
        el("td", { className: "muted-cell", title: created.title, textContent: created.text }),
        el("td", { className: "muted-cell", title: lastUsed.title, textContent: lastUsed.text }),
        el("td", { className: "num", textContent: fmtInt(reqCount) }),
        el("td", { className: "actions-col" }, revokeBtn),
      ]);
      tbody.appendChild(tr);
    }
  }

  function renderClusterPanel() {
    const panel = document.getElementById("panel-cluster");
    if (!panel) return;
    if (!state.cluster) {
      panel.hidden = true;
      return;
    }

    panel.hidden = false;
    const nodes = Array.isArray(state.cluster.nodes) ? state.cluster.nodes : [];
    const healthyCount =
      state.cluster.healthy_nodes !== undefined
        ? Number(state.cluster.healthy_nodes)
        : nodes.filter((n) => Boolean(n.healthy)).length;
    const totalCount =
      state.cluster.total_nodes !== undefined
        ? Number(state.cluster.total_nodes)
        : nodes.length;

    const countBadge = document.getElementById("cluster-count-badge");
    if (countBadge) {
      countBadge.textContent = fmtInt(healthyCount) + " / " + fmtInt(totalCount) + " healthy";
    }

    const thresholdBadge = document.getElementById("cluster-threshold-badge");
    if (thresholdBadge) {
      const threshold = state.cluster.fast_ctx_threshold;
      thresholdBadge.textContent =
        "Fast ctx ≤ " +
        (threshold !== undefined && threshold !== null ? fmtInt(threshold) : "—");
    }

    const tbody = document.getElementById("cluster-tbody");
    if (!tbody) return;
    clearNode(tbody);

    if (nodes.length === 0) {
      tbody.appendChild(
        el(
          "tr",
          null,
          el("td", {
            colspan: "15",
            className: "empty-cell",
            textContent: "No cluster nodes configured.",
          })
        )
      );
      return;
    }

    for (const node of nodes) {
      const name = node.name || "—";
      const url = node.url || "—";
      const tier = String(node.tier || "auto").toLowerCase();
      const tierClass =
        tier === "fast"
          ? "badge-tier-fast"
          : tier === "capacity"
            ? "badge-tier-capacity"
            : "badge-tier-auto";
      const healthy = Boolean(node.healthy);
      const hasRtt =
        node.last_rtt_ms !== null &&
        node.last_rtt_ms !== undefined &&
        Number.isFinite(Number(node.last_rtt_ms));
      const rttText = hasRtt ? Math.round(Number(node.last_rtt_ms)) + " ms" : "";
      const lastErr = node.last_error ? String(node.last_error) : "";

      const nameCell = el("td", null, [
        el("div", { className: "user-cell-name", textContent: name }),
        node.enabled === false
          ? el("div", { className: "user-cell-sub", textContent: "disabled" })
          : null,
      ]);

      const urlCell = el("td", { className: "mono-cell", textContent: url });

      const tierCell = el(
        "td",
        null,
        el("span", { className: "badge " + tierClass, textContent: tier })
      );

      const statusPill = el(
        "span",
        {
          className: "node-status-pill",
          dataset: { healthy: String(healthy) },
          title: lastErr || (healthy ? "Healthy" : "Unhealthy"),
        },
        [
          el("span", { className: "status-dot", "aria-hidden": "true" }),
          el("span", { textContent: healthy ? "Healthy" : "Unhealthy" }),
          rttText ? el("span", { className: "node-rtt", textContent: rttText }) : null,
        ]
      );

      const draining = node.draining === true;
      const drainingBadge = draining
        ? el("span", {
            className: "badge badge-expired node-draining-badge",
            title: "Node is draining — no new requests routed",
            textContent: "Draining",
          })
        : null;

      const statusCell = el("td", null, [
        el("div", { className: "row-actions" }, [statusPill, drainingBadge]),
        !healthy && lastErr
          ? el("div", { className: "node-error-sub", title: lastErr, textContent: lastErr })
          : null,
      ]);

      const maxCtxCell = el("td", {
        className: "num",
        textContent:
          node.max_ctx !== undefined && node.max_ctx !== null ? fmtInt(node.max_ctx) : "—",
      });

      const activeReqs = Number(node.active_requests || 0);
      const maxConc = Number(node.max_concurrent || 0);
      const concCell = el("td", {
        className: "num",
        textContent: fmtInt(activeReqs) + " / " + fmtInt(maxConc),
      });

      const hasQueueDepth =
        node.queue_depth !== undefined &&
        node.queue_depth !== null &&
        Number.isFinite(Number(node.queue_depth));
      const queueCell = el("td", {
        className: "num",
        textContent: hasQueueDepth ? fmtInt(node.queue_depth) : "0",
      });

      const hasTps =
        node.avg_tps !== undefined &&
        node.avg_tps !== null &&
        Number.isFinite(Number(node.avg_tps));
      const tpsCell = el("td", {
        className: "num",
        textContent: hasTps ? Number(node.avg_tps).toFixed(1) : "—",
      });

      const hasTtft =
        node.avg_ttft_ms !== undefined &&
        node.avg_ttft_ms !== null &&
        Number.isFinite(Number(node.avg_ttft_ms));
      const ttftCell = el("td", {
        className: "num",
        textContent: hasTtft ? fmtInt(node.avg_ttft_ms) : "—",
      });

      const fmtPct = (raw) => {
        if (raw === undefined || raw === null || !Number.isFinite(Number(raw))) return "—";
        const v = Number(raw);
        const pct = v >= 0 && v <= 1 ? v * 100 : v;
        return pct.toFixed(1) + "%";
      };

      const utilCell = el("td", {
        className: "num",
        textContent: fmtPct(node.utilization),
      });

      const cacheHitCell = el("td", {
        className: "num",
        textContent: fmtPct(node.cache_hit_rate),
      });

      const fmtMib = (raw) => {
        if (raw === undefined || raw === null || !Number.isFinite(Number(raw))) return null;
        const mib = Number(raw);
        if (mib >= 1024) return (mib / 1024).toFixed(1) + " GiB";
        return Math.round(mib) + " MiB";
      };
      const vramText = fmtMib(node.vram_free_mib);
      const ramText = fmtMib(node.ram_available_mib);
      let memText = "—";
      let memTitle = "VRAM free / RAM available";
      if (vramText && ramText) {
        memText = vramText + " / " + ramText;
        memTitle = "VRAM free: " + vramText + " · RAM available: " + ramText;
      } else if (vramText) {
        memText = "VRAM " + vramText;
        memTitle = "VRAM free: " + vramText;
      } else if (ramText) {
        memText = "RAM " + ramText;
        memTitle = "RAM available: " + ramText;
      }
      const memCell = el("td", {
        className: "num",
        title: memTitle,
        textContent: memText,
      });

      const totalReqs = Number(node.total_requests || 0);
      const totalErrs = Number(node.total_errors || 0);
      const reqsCell = el(
        "td",
        {
          className: "num",
          title: fmtInt(totalReqs) + " requests · " + fmtInt(totalErrs) + " errors",
        },
        [
          fmtCompact(totalReqs) + " / ",
          el("span", {
            className: totalErrs > 0 ? "err-count" : "",
            textContent: fmtInt(totalErrs),
          }),
        ]
      );

      const rawModels =
        Array.isArray(node.discovered_models) && node.discovered_models.length > 0
          ? node.discovered_models
          : Array.isArray(node.models)
            ? node.models
            : [];
      const modelsText = rawModels.length > 0 ? rawModels.join(", ") : "—";
      const modelsCell = el("td", {
        className: "models-cell",
        title: modelsText,
        textContent: modelsText,
      });

      const drainBtn = el("button", {
        type: "button",
        className: "btn-outline btn-xs",
        textContent: draining ? "Undrain" : "Drain",
        onClick: (e) => handleToggleDrainNode(node, e.currentTarget),
      });

      const removeBtn = el("button", {
        type: "button",
        className: "btn-danger-ghost btn-xs",
        textContent: "Remove",
        onClick: () => confirmRemoveNode(node),
      });

      const tr = el("tr", null, [
        nameCell,
        urlCell,
        tierCell,
        statusCell,
        maxCtxCell,
        concCell,
        queueCell,
        tpsCell,
        ttftCell,
        utilCell,
        cacheHitCell,
        memCell,
        reqsCell,
        modelsCell,
        el("td", { className: "actions-col" }, el("div", { className: "row-actions" }, [drainBtn, removeBtn])),
      ]);
      tbody.appendChild(tr);
    }
  }

  function renderFooterTimestamp() {
    const node = document.getElementById("last-updated");
    if (!node || !state.lastUpdatedAt) return;
    node.textContent = "Last synced " + state.lastUpdatedAt.toLocaleTimeString();
  }

  // --- Settings actions ---
  async function handleSaveSettings(e) {
    e.preventDefault();
    const saveBtn = document.getElementById("save-settings-btn");

    const payload = {
      auth_enabled: document.getElementById("setting-auth-enabled").checked,
      max_users: Number(document.getElementById("setting-max-users").value),
      default_max_ctx: Number(document.getElementById("setting-default-max-ctx").value),
      default_max_tokens: Number(document.getElementById("setting-default-max-tokens").value),
      default_max_rpm: Number(document.getElementById("setting-default-max-rpm").value),
      default_max_concurrent: Number(document.getElementById("setting-default-max-concurrent").value),
      global_max_concurrent: Number(document.getElementById("setting-global-max-concurrent").value),
    };

    for (const [k, v] of Object.entries(payload)) {
      if (k === "auth_enabled") continue;
      if (!Number.isInteger(v) || v < 1) {
        showToast("Invalid value for " + k + ": must be a positive integer.", "error");
        return;
      }
    }

    saveBtn.disabled = true;
    saveBtn.textContent = "Saving…";
    try {
      const updated = await apiRequest("PATCH", "/admin/api/settings", payload);
      if (state.summary) {
        state.summary.settings = updated || payload;
      }
      renderSettingsForm(state.summary.settings);
      renderHeaderStatus();
      showToast("Settings saved.", "ok");
      await refreshSummary(true);
    } catch (err) {
      showToast("Failed to save settings: " + err.message, "error");
    } finally {
      saveBtn.disabled = false;
      saveBtn.textContent = "Save settings";
    }
  }

  // --- User actions ---
  async function handleToggleUserEnabled(user, checkbox) {
    const uid = normalizeUserId(user);
    const desired = checkbox.checked;
    checkbox.disabled = true;

    try {
      await apiRequest("PATCH", "/admin/api/users/" + encodeURIComponent(uid), {
        role: user.role || "user",
        max_ctx: user.max_ctx ?? null,
        max_tokens: user.max_tokens ?? null,
        max_rpm: user.max_rpm ?? null,
        max_concurrent: user.max_concurrent ?? null,
        allowed_models: Array.isArray(user.allowed_models)
          ? user.allowed_models
          : parseAllowedModelsInput(user.allowed_models),
        enabled: desired,
      });
      showToast(
        (user.username || uid) + (desired ? " enabled." : " disabled."),
        "ok"
      );
      await refreshSummary(true);
    } catch (err) {
      checkbox.checked = !desired;
      showToast("Failed to update user: " + err.message, "error");
    } finally {
      checkbox.disabled = false;
    }
  }

  function openUserModal(user) {
    const overlay = document.getElementById("user-modal-overlay");
    const kicker = document.getElementById("user-modal-kicker");
    const title = document.getElementById("user-modal-title");
    const submitBtn = document.getElementById("user-modal-submit");
    const errEl = document.getElementById("user-modal-error");
    const usernameInput = document.getElementById("u-username");

    errEl.hidden = true;
    errEl.textContent = "";

    if (user) {
      state.editingUserId = normalizeUserId(user);
      kicker.textContent = "Edit user";
      title.textContent = user.username || String(state.editingUserId);
      submitBtn.textContent = "Save changes";
      usernameInput.value = user.username || "";
      usernameInput.disabled = true;
      const emailInput = document.getElementById("u-email");
      if (emailInput) emailInput.value = user.email || "";
      document.getElementById("u-role").value = (user.role || "user").toLowerCase();
      document.getElementById("u-enabled").checked = user.enabled !== undefined ? Boolean(user.enabled) : true;
      document.getElementById("u-max-ctx").value = user.max_ctx ?? "";
      document.getElementById("u-max-tokens").value = user.max_tokens ?? "";
      document.getElementById("u-max-rpm").value = user.max_rpm ?? "";
      document.getElementById("u-max-concurrent").value = user.max_concurrent ?? "";
      document.getElementById("u-allowed-models").value = normalizeAllowedModels(user.allowed_models);
    } else {
      state.editingUserId = null;
      kicker.textContent = "New user";
      title.textContent = "Create user";
      submitBtn.textContent = "Create user";
      usernameInput.value = "";
      usernameInput.disabled = false;
      const emailInput = document.getElementById("u-email");
      if (emailInput) emailInput.value = "";
      document.getElementById("u-role").value = "user";
      document.getElementById("u-enabled").checked = true;
      document.getElementById("u-max-ctx").value = "";
      document.getElementById("u-max-tokens").value = "";
      document.getElementById("u-max-rpm").value = "";
      document.getElementById("u-max-concurrent").value = "";
      document.getElementById("u-allowed-models").value = "*";
    }

    overlay.hidden = false;
    if (user) {
      document.getElementById("u-role").focus();
    } else {
      usernameInput.focus();
    }
  }

  function closeUserModal() {
    document.getElementById("user-modal-overlay").hidden = true;
    state.editingUserId = null;
  }

  async function handleUserModalSubmit(e) {
    e.preventDefault();
    const errEl = document.getElementById("user-modal-error");
    const submitBtn = document.getElementById("user-modal-submit");
    errEl.hidden = true;

    const username = document.getElementById("u-username").value.trim();
    const role = document.getElementById("u-role").value;
    const enabled = document.getElementById("u-enabled").checked;
    const maxCtx = parseOptionalPositiveInt(document.getElementById("u-max-ctx").value);
    const maxTokens = parseOptionalPositiveInt(document.getElementById("u-max-tokens").value);
    const maxRpm = parseOptionalPositiveInt(document.getElementById("u-max-rpm").value);
    const maxConcurrent = parseOptionalPositiveInt(document.getElementById("u-max-concurrent").value);
    const allowedModels = parseAllowedModelsInput(document.getElementById("u-allowed-models").value);

    if (!state.editingUserId && !username) {
      errEl.textContent = "Username is required.";
      errEl.hidden = false;
      return;
    }

    if ([maxCtx, maxTokens, maxRpm, maxConcurrent].some((v) => Number.isNaN(v))) {
      errEl.textContent = "Quota overrides must be positive integers or left blank.";
      errEl.hidden = false;
      return;
    }

    const emailRaw = ((document.getElementById("u-email") || {}).value || "").trim();
    const body = {
      email: emailRaw || null,
      role,
      max_ctx: maxCtx,
      max_tokens: maxTokens,
      max_rpm: maxRpm,
      max_concurrent: maxConcurrent,
      allowed_models: allowedModels,
      enabled,
    };

    submitBtn.disabled = true;
    const prevLabel = submitBtn.textContent;
    submitBtn.textContent = "Saving…";

    try {
      if (state.editingUserId !== null) {
        await apiRequest(
          "PATCH",
          "/admin/api/users/" + encodeURIComponent(state.editingUserId),
          body
        );
        showToast("User updated.", "ok");
      } else {
        body.username = username;
        await apiRequest("POST", "/admin/api/users", body);
        showToast("User " + username + " created.", "ok");
      }
      closeUserModal();
      await refreshSummary(true);
    } catch (err) {
      errEl.textContent = err.message || "Failed to save user.";
      errEl.hidden = false;
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = prevLabel;
    }
  }

  function confirmDeleteUser(user) {
    const uid = normalizeUserId(user);
    const uname = user.username || String(uid);
    openConfirmModal({
      title: "Delete user " + uname + "?",
      body: "This removes the user and revokes or deletes their associated API keys. This action cannot be undone.",
      confirmLabel: "Delete user",
      onConfirm: async () => {
        await apiRequest("DELETE", "/admin/api/users/" + encodeURIComponent(uid));
        showToast("Deleted user " + uname + ".", "ok");
        await refreshSummary(true);
      },
    });
  }

  // --- API Key actions ---
  function jumpToCreateKeyForUser(uid) {
    const sel = document.getElementById("key-user-select");
    const nameInput = document.getElementById("key-name-input");
    const panel = document.getElementById("panel-keys");
    if (sel) sel.value = String(uid);
    if (panel && panel.scrollIntoView) {
      panel.scrollIntoView({ behavior: "smooth", block: "start" });
    }
    if (nameInput) nameInput.focus();
  }

  function showKeyRevealBanner(rawKey) {
    const banner = document.getElementById("key-reveal-banner");
    const code = document.getElementById("key-reveal-value");
    const copyBtn = document.getElementById("key-reveal-copy");
    code.textContent = rawKey;
    copyBtn.textContent = "Copy key";
    banner.hidden = false;
    if (banner.scrollIntoView) {
      banner.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function hideKeyRevealBanner() {
    const banner = document.getElementById("key-reveal-banner");
    const code = document.getElementById("key-reveal-value");
    if (code) code.textContent = "";
    if (banner) banner.hidden = true;
  }

  async function copyRevealedKey() {
    const rawKey = document.getElementById("key-reveal-value").textContent;
    const copyBtn = document.getElementById("key-reveal-copy");
    if (!rawKey) return;

    let copied = false;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try {
        await navigator.clipboard.writeText(rawKey);
        copied = true;
      } catch {
        copied = false;
      }
    }
    if (!copied) {
      const ta = el("textarea", {
        className: "sr-only",
        value: rawKey,
      });
      ta.value = rawKey;
      document.body.appendChild(ta);
      ta.select();
      try {
        copied = document.execCommand("copy");
      } catch {
        copied = false;
      }
      document.body.removeChild(ta);
    }

    if (copied) {
      copyBtn.textContent = "Copied";
      showToast("API key copied to clipboard.", "ok");
      window.setTimeout(() => {
        if (copyBtn) copyBtn.textContent = "Copy key";
      }, 2000);
    } else {
      showToast("Clipboard unavailable — select and copy the key manually.", "error");
    }
  }

  async function handleCreateKey(e) {
    e.preventDefault();
    const userSel = document.getElementById("key-user-select");
    const nameInput = document.getElementById("key-name-input");
    const expiresInput = document.getElementById("key-expires-input");
    const btn = document.getElementById("create-key-btn");

    const userId = userSel.value;
    const name = nameInput.value.trim();
    const expiresRaw = expiresInput.value.trim();

    if (!userId) {
      showToast("Select a user first.", "error");
      userSel.focus();
      return;
    }
    if (!name) {
      showToast("Enter a key label.", "error");
      nameInput.focus();
      return;
    }

    let expiresAt = null;
    if (expiresRaw) {
      const d = new Date(expiresRaw);
      if (Number.isNaN(d.getTime())) {
        showToast("Invalid expiration date.", "error");
        return;
      }
      expiresAt = d.toISOString();
    }

    btn.disabled = true;
    btn.textContent = "Creating…";
    try {
      const res = await apiRequest("POST", "/admin/api/keys", {
        user_id: userId,
        name,
        expires_at: expiresAt,
      });
      nameInput.value = "";
      expiresInput.value = "";
      if (res && res.raw_key) {
        showKeyRevealBanner(res.raw_key);
      }
      showToast("API key created.", "ok");
      await refreshSummary(true);
    } catch (err) {
      showToast("Failed to create key: " + err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "+ Create key";
    }
  }

  function confirmRevokeKey(keyObj, ownerName) {
    const kid = normalizeKeyId(keyObj);
    const label = keyObj.name || keyObj.key_prefix || keyObj.prefix || String(kid);
    openConfirmModal({
      title: "Revoke API key?",
      body: "Key \"" + label + "\" belonging to " + ownerName + " will immediately stop working for all inference requests.",
      confirmLabel: "Revoke key",
      onConfirm: async () => {
        await apiRequest("DELETE", "/admin/api/keys/" + encodeURIComponent(kid));
        showToast("API key revoked.", "ok");
        await refreshSummary(true);
      },
    });
  }

  // --- Cluster actions ---
  async function handleProbeCluster() {
    const btn = document.getElementById("probe-cluster-btn");
    if (!btn) return;
    btn.disabled = true;
    btn.textContent = "Probing…";
    try {
      const res = await apiRequest("POST", "/admin/api/cluster/probe");
      if (state.cluster && res && Array.isArray(res.nodes)) {
        state.cluster.nodes = res.nodes;
        state.cluster.total_nodes = res.nodes.length;
        state.cluster.healthy_nodes = res.nodes.filter((n) => Boolean(n.healthy)).length;
      }
      await fetchCluster(undefined, true);
      renderClusterPanel();
      showToast("Cluster probe complete.", "ok");
    } catch (err) {
      showToast("Cluster probe failed: " + err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Probe All";
    }
  }

  async function handleAddNode(e) {
    e.preventDefault();
    const nameInput = document.getElementById("node-name-input");
    const urlInput = document.getElementById("node-url-input");
    const tierSelect = document.getElementById("node-tier-select");
    const maxCtxInput = document.getElementById("node-max-ctx-input");
    const maxConcInput = document.getElementById("node-max-concurrent-input");
    const btn = document.getElementById("add-node-btn");

    const name = nameInput.value.trim();
    const url = urlInput.value.trim();
    const tier = tierSelect.value;
    const maxCtx = Number(maxCtxInput.value);
    const maxConcurrent = Number(maxConcInput.value);

    if (!name) {
      showToast("Enter a node name.", "error");
      nameInput.focus();
      return;
    }
    if (!url) {
      showToast("Enter a node URL.", "error");
      urlInput.focus();
      return;
    }
    if (!Number.isInteger(maxCtx) || maxCtx < 1) {
      showToast("Max ctx must be a positive integer.", "error");
      maxCtxInput.focus();
      return;
    }
    if (!Number.isInteger(maxConcurrent) || maxConcurrent < 1) {
      showToast("Max concurrent must be a positive integer.", "error");
      maxConcInput.focus();
      return;
    }

    btn.disabled = true;
    btn.textContent = "Adding…";
    try {
      await apiRequest("POST", "/admin/api/cluster/nodes", {
        name,
        url,
        tier,
        max_ctx: maxCtx,
        max_concurrent: maxConcurrent,
      });
      nameInput.value = "";
      urlInput.value = "";
      showToast("Node " + name + " added.", "ok");
      await fetchCluster(undefined, true);
      renderClusterPanel();
    } catch (err) {
      showToast("Failed to add node: " + err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "+ Add Node";
    }
  }

  async function handleToggleDrainNode(node, btn) {
    const name = node.name || "";
    if (!name) return;
    const nextDraining = !Boolean(node.draining);
    if (btn) {
      btn.disabled = true;
      btn.textContent = nextDraining ? "Draining…" : "Undraining…";
    }
    try {
      await apiRequest(
        "POST",
        "/admin/api/cluster/nodes/" + encodeURIComponent(name) + "/drain",
        { draining: nextDraining }
      );
      showToast(
        nextDraining ? "Node " + name + " set to draining." : "Node " + name + " undrained.",
        "ok"
      );
      await fetchCluster(undefined, true);
      renderClusterPanel();
    } catch (err) {
      showToast(
        "Failed to " + (nextDraining ? "drain" : "undrain") + " node " + name + ": " + err.message,
        "error"
      );
      if (btn) {
        btn.disabled = false;
        btn.textContent = node.draining === true ? "Undrain" : "Drain";
      }
    }
  }

  function confirmRemoveNode(node) {
    const name = node.name || "";
    if (!name) return;
    openConfirmModal({
      title: "Remove node " + name + "?",
      body: "Traffic will no longer be routed to " + (node.url || name) + ".",
      confirmLabel: "Remove node",
      onConfirm: async () => {
        await apiRequest("DELETE", "/admin/api/cluster/nodes/" + encodeURIComponent(name));
        showToast("Removed node " + name + ".", "ok");
        await fetchCluster(undefined, true);
        renderClusterPanel();
      },
    });
  }

  // --- Confirm Modal ---
  function openConfirmModal(opts) {
    state.confirmAction = opts.onConfirm;
    document.getElementById("confirm-title").textContent = opts.title || "Confirm";
    document.getElementById("confirm-body").textContent = opts.body || "";
    const okBtn = document.getElementById("confirm-ok");
    okBtn.textContent = opts.confirmLabel || "Confirm";
    okBtn.disabled = false;
    document.getElementById("confirm-overlay").hidden = false;
    okBtn.focus();
  }

  function closeConfirmModal() {
    document.getElementById("confirm-overlay").hidden = true;
    state.confirmAction = null;
  }

  async function runConfirmAction() {
    const fn = state.confirmAction;
    if (!fn) return closeConfirmModal();
    const okBtn = document.getElementById("confirm-ok");
    okBtn.disabled = true;
    try {
      await fn();
      closeConfirmModal();
    } catch (err) {
      showToast("Action failed: " + err.message, "error");
      okBtn.disabled = false;
    }
  }

  // --- Boot & Event Wiring ---
  function init() {
    updateThemeButtons();

    // Sync theme across tabs
    window.addEventListener("storage", (e) => {
      if (e.key === THEME_KEY) {
        if (e.newValue === "dark" || e.newValue === "light") {
          document.documentElement.dataset.theme = e.newValue;
        } else {
          delete document.documentElement.dataset.theme;
        }
        updateThemeButtons();
      }
    });

    // Auth form
    document.getElementById("auth-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const key = document.getElementById("admin-key-input").value.trim();
      if (!key) {
        const errEl = document.getElementById("auth-error");
        errEl.textContent = "Please enter an admin API key.";
        errEl.hidden = false;
        return;
      }
      verifyAndEnter(key);
    });

    document.getElementById("toggle-key-vis").addEventListener("click", (e) => {
      const input = document.getElementById("admin-key-input");
      const btn = e.currentTarget;
      const showing = input.type === "text";
      input.type = showing ? "password" : "text";
      btn.textContent = showing ? "Show" : "Hide";
      btn.setAttribute("aria-pressed", String(!showing));
      btn.setAttribute("aria-label", showing ? "Show API key" : "Hide API key");
    });

    // Header controls
    document.getElementById("theme-toggle").addEventListener("click", toggleTheme);
    document.getElementById("auth-theme-toggle").addEventListener("click", toggleTheme);

    document.getElementById("auto-refresh-toggle").addEventListener("click", () => {
      state.autoRefresh = !state.autoRefresh;
      syncAutoRefresh();
    });

    document.getElementById("refresh-btn").addEventListener("click", () => {
      refreshSummary(false);
    });

    document.getElementById("sign-out-btn").addEventListener("click", () => {
      signOut("");
    });

    // Settings form
    const settingsForm = document.getElementById("settings-form");
    settingsForm.addEventListener("submit", handleSaveSettings);
    settingsForm.addEventListener("input", () => setSettingsDirty(true));
    settingsForm.addEventListener("change", () => setSettingsDirty(true));

    document.getElementById("reset-settings-btn").addEventListener("click", () => {
      if (state.summary && state.summary.settings) {
        renderSettingsForm(state.summary.settings);
      }
    });

    // Users panel & modal
    document.getElementById("new-user-btn").addEventListener("click", () => openUserModal(null));
    document.getElementById("user-modal-close").addEventListener("click", closeUserModal);
    document.getElementById("user-modal-cancel").addEventListener("click", closeUserModal);
    document.getElementById("user-modal-form").addEventListener("submit", handleUserModalSubmit);
    document.getElementById("user-modal-overlay").addEventListener("click", (e) => {
      if (e.target === e.currentTarget) closeUserModal();
    });

    // Keys panel
    document.getElementById("keys-user-filter").addEventListener("change", renderKeysTable);
    document.getElementById("create-key-form").addEventListener("submit", handleCreateKey);
    document.getElementById("key-reveal-copy").addEventListener("click", copyRevealedKey);
    document.getElementById("key-reveal-dismiss").addEventListener("click", hideKeyRevealBanner);

    // Cluster panel
    document.getElementById("probe-cluster-btn").addEventListener("click", handleProbeCluster);
    document.getElementById("add-node-form").addEventListener("submit", handleAddNode);

    // Confirm modal
    document.getElementById("confirm-cancel").addEventListener("click", closeConfirmModal);
    document.getElementById("confirm-ok").addEventListener("click", runConfirmAction);
    document.getElementById("confirm-overlay").addEventListener("click", (e) => {
      if (e.target === e.currentTarget) closeConfirmModal();
    });

    // Escape closes modals
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!document.getElementById("confirm-overlay").hidden) {
          closeConfirmModal();
        } else if (!document.getElementById("user-modal-overlay").hidden) {
          closeUserModal();
        }
      }
    });

    // Resume session if key already in sessionStorage
    const savedKey = readStorage("sessionStorage", SESSION_KEY);
    if (savedKey) {
      verifyAndEnter(savedKey);
    } else {
      showAuthGate("");
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
