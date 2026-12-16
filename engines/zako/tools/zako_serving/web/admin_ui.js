(() => {
  "use strict";

  const THEME_KEY = "zako.theme";
  const VALID_THEMES = ["system", "light", "dark"];
  const SESSION_KEY = "zako.admin.key";
  const AUTO_REFRESH_MS = 5000;
  const SYSRES_REFRESH_MS = 3000;

  const state = {
    adminKey: "",
    authenticated: false,
    authMode: "key",
    currentUser: null,
    summary: null,
    cluster: null,
    models: [],
    plannedModels: [],
    observedModels: [],
    unplannedModels: [],
    routingGroupNames: [],
    configDrift: null,
    sysRes: null,
    sysResLive: true,
    sysResTimer: null,
    sysResInFlight: false,
    sysResUpdatedAt: null,
    sysResError: null,
    autoRefresh: true,
    refreshTimer: null,
    refreshInFlight: false,
    settingsDirty: false,
    editingUserId: null,
    editingNodeName: null,
    confirmAction: null,
    lastUpdatedAt: null,
    calcTimer: null,
    activeView: "overview",
  };

  const VIEW_TITLES = {
    overview: "Overview",
    cluster: "Infrastructure",
    models: "Models",
    keys: "API keys",
    users: "Users",
    policy: "Policy",
    operations: "Operations",
  };

  const VIEW_ALIASES = {
    overview: "overview",
    "sec-overview": "overview",
    models: "models",
    "panel-models": "models",
    keys: "keys",
    "panel-keys": "keys",
    users: "users",
    "panel-users": "users",
    cluster: "cluster",
    "panel-cluster": "cluster",
    resources: "cluster",
    nodes: "cluster",
    policy: "policy",
    settings: "policy",
    "panel-settings": "policy",
    operations: "operations",
    "panel-operations": "operations",
  };

  function resolveViewFromHash(rawHash) {
    const key = String(rawHash || "").replace(/^#/, "").trim().toLowerCase();
    return VIEW_ALIASES[key] || "overview";
  }

  function setActiveView(viewName, opts) {
    const options = opts || {};
    const view = VIEW_ALIASES[String(viewName || "").toLowerCase()] || "overview";
    state.activeView = view;

    const panels = document.querySelectorAll(".view-panel[data-view]");
    panels.forEach((panel) => {
      const active = panel.dataset.view === view;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });

    const links = document.querySelectorAll(".sidebar-nav .side-link[data-view]");
    links.forEach((link) => {
      const active = link.dataset.view === view;
      link.classList.toggle("is-active", active);
      if (active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });

    if (view === "operations" && state.authenticated) refreshOperations();
    if (view === "cluster" && state.authenticated) refreshWorkerPolicies();

    const titleEl = document.getElementById("active-view-title");
    if (titleEl) {
      titleEl.textContent = VIEW_TITLES[view] || VIEW_TITLES.overview;
    }

    if (options.updateHash !== false) {
      const nextHash = "#" + view;
      if (window.location.hash !== nextHash) {
        try {
          window.history.replaceState(null, "", nextHash);
        } catch {
          window.location.hash = nextHash;
        }
      }
    }

    if (options.scrollTop) {
      window.scrollTo({ top: 0, behavior: "auto" });
    }
    closeMobileSidebar();
  }

  function openMobileSidebar() {
    const sb = document.getElementById("dash-sidebar");
    const bd = document.getElementById("sidebar-backdrop");
    const btn = document.getElementById("mobile-nav-toggle");
    if (sb) sb.classList.add("is-open");
    if (bd) bd.hidden = false;
    if (btn) btn.setAttribute("aria-expanded", "true");
  }

  function closeMobileSidebar() {
    const sb = document.getElementById("dash-sidebar");
    const bd = document.getElementById("sidebar-backdrop");
    const btn = document.getElementById("mobile-nav-toggle");
    if (sb) sb.classList.remove("is-open");
    if (bd) bd.hidden = true;
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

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

  function applyTheme(theme, persist = true) {
    const pref = VALID_THEMES.includes(theme) ? theme : "system";
    document.documentElement.dataset.theme = pref;
    document.querySelectorAll("[data-theme-group] input[type='radio']").forEach((input) => {
      input.checked = input.value === pref;
    });
    document.querySelectorAll("[data-theme-buttons] [data-theme-value]").forEach((btn) => {
      const active = btn.dataset.themeValue === pref;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    if (persist) {
      writeStorage("localStorage", THEME_KEY, pref);
    }
  }

  function updateThemeButtons() {
    const pref = document.documentElement.dataset.theme || "system";
    applyTheme(pref, false);
  }

  // Apply saved theme immediately
  const initialTheme = readStorage("localStorage", THEME_KEY) || document.documentElement.dataset.theme || "system";
  document.documentElement.dataset.theme = VALID_THEMES.includes(initialTheme) ? initialTheme : "system";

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
        } else if (k === "style" && typeof v === "object") {
          Object.assign(node.style, v);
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

  // --- Living Notebook custom <select> enhancer ---
  const lnSelectRegistry = new Set();
  let lnSelectGlobalsBound = false;

  function closeAllCustomSelects(exceptWrap) {
    for (const ctrl of lnSelectRegistry) {
      if (ctrl.wrap !== exceptWrap) ctrl.close(false);
    }
  }

  function bindCustomSelectGlobals() {
    if (lnSelectGlobalsBound) return;
    lnSelectGlobalsBound = true;
    document.addEventListener("click", (e) => {
      for (const ctrl of lnSelectRegistry) {
        if (ctrl.isOpen() && !ctrl.wrap.contains(e.target)) {
          ctrl.close(false);
        }
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        for (const ctrl of lnSelectRegistry) {
          if (ctrl.isOpen()) {
            e.stopPropagation();
            ctrl.close(true);
            break;
          }
        }
      }
    });
  }

  function enhanceSelect(selectEl) {
    if (!selectEl || selectEl.tagName !== "SELECT" || selectEl.dataset.lnSelectEnhanced === "1") {
      return;
    }
    bindCustomSelectGlobals();
    selectEl.dataset.lnSelectEnhanced = "1";

    const wrap = el("div", {
      className: "ln-select" + (selectEl.classList.contains("select-sm") ? " ln-select-sm" : ""),
    });
    const labelSpan = el("span", { className: "ln-select-label" });
    const caretSpan = el("span", { className: "ln-select-caret", "aria-hidden": "true" });
    const menuId = (selectEl.id || "ln-sel-" + Math.random().toString(36).slice(2, 8)) + "-menu";
    const trigger = el(
      "button",
      {
        type: "button",
        className: "ln-select-trigger",
        "aria-haspopup": "listbox",
        "aria-expanded": "false",
        "aria-controls": menuId,
      },
      [labelSpan, caretSpan]
    );
    const ariaLabel = selectEl.getAttribute("aria-label");
    if (ariaLabel) trigger.setAttribute("aria-label", ariaLabel);

    const menu = el("ul", {
      id: menuId,
      className: "ln-select-menu",
      role: "listbox",
      tabindex: "-1",
      hidden: true,
    });

    const parent = selectEl.parentNode;
    if (!parent) return;
    parent.insertBefore(wrap, selectEl);
    wrap.appendChild(selectEl);
    wrap.appendChild(trigger);
    wrap.appendChild(menu);

    selectEl.classList.add("ln-select-native");
    selectEl.tabIndex = -1;
    selectEl.setAttribute("aria-hidden", "true");

    let focusedIdx = -1;
    let optionNodes = [];

    function isOpen() {
      return wrap.classList.contains("is-open");
    }

    function setFocused(idx) {
      if (!optionNodes.length) {
        focusedIdx = -1;
        return;
      }
      const clamped = Math.max(0, Math.min(optionNodes.length - 1, idx));
      focusedIdx = clamped;
      optionNodes.forEach((li, i) => {
        li.classList.toggle("is-focused", i === clamped);
      });
      if (optionNodes[clamped] && typeof optionNodes[clamped].scrollIntoView === "function") {
        optionNodes[clamped].scrollIntoView({ block: "nearest" });
      }
    }

    function syncUI() {
      const opts = Array.from(selectEl.options);
      const selectedOpt = opts[selectEl.selectedIndex] || opts[0] || null;
      labelSpan.textContent = selectedOpt ? selectedOpt.textContent : "";
      trigger.disabled = Boolean(selectEl.disabled);

      clearNode(menu);
      optionNodes = [];
      opts.forEach((opt, i) => {
        const selected = i === selectEl.selectedIndex;
        const li = el("li", {
          role: "option",
          className:
            "ln-select-option" +
            (selected ? " is-selected" : "") +
            (opt.disabled ? " is-disabled" : ""),
          "aria-selected": selected ? "true" : "false",
          dataset: { value: opt.value, index: String(i) },
          textContent: opt.textContent,
        });
        li.addEventListener("click", (e) => {
          e.stopPropagation();
          if (opt.disabled) return;
          selectIndex(i);
        });
        li.addEventListener("mouseenter", () => {
          if (!opt.disabled) setFocused(i);
        });
        menu.appendChild(li);
        optionNodes.push(li);
      });
    }

    function open() {
      if (selectEl.disabled) return;
      closeAllCustomSelects(wrap);
      syncUI();
      wrap.classList.add("is-open");
      menu.hidden = false;
      trigger.setAttribute("aria-expanded", "true");
      setFocused(selectEl.selectedIndex >= 0 ? selectEl.selectedIndex : 0);
    }

    function close(restoreFocus) {
      if (!isOpen()) return;
      wrap.classList.remove("is-open");
      menu.hidden = true;
      trigger.setAttribute("aria-expanded", "false");
      focusedIdx = -1;
      if (restoreFocus) trigger.focus();
    }

    function selectIndex(idx) {
      const opts = Array.from(selectEl.options);
      if (idx < 0 || idx >= opts.length || opts[idx].disabled) return;
      const changed = selectEl.selectedIndex !== idx;
      selectEl.selectedIndex = idx;
      syncUI();
      close(true);
      if (changed) {
        selectEl.dispatchEvent(new Event("change", { bubbles: true }));
      }
    }

    function moveFocus(delta) {
      const opts = Array.from(selectEl.options);
      if (!opts.length) return;
      let next = focusedIdx < 0 ? (selectEl.selectedIndex >= 0 ? selectEl.selectedIndex : 0) : focusedIdx;
      for (let step = 0; step < opts.length; step++) {
        next = (next + delta + opts.length) % opts.length;
        if (!opts[next].disabled) {
          setFocused(next);
          return;
        }
      }
    }

    trigger.addEventListener("click", (e) => {
      e.stopPropagation();
      if (isOpen()) close(false);
      else open();
    });

    trigger.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (!isOpen()) open();
        else moveFocus(1);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (!isOpen()) open();
        else moveFocus(-1);
      } else if (e.key === "Home" && isOpen()) {
        e.preventDefault();
        setFocused(0);
      } else if (e.key === "End" && isOpen()) {
        e.preventDefault();
        setFocused(optionNodes.length - 1);
      } else if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        if (!isOpen()) open();
        else if (focusedIdx >= 0) selectIndex(focusedIdx);
      } else if (e.key === "Escape" && isOpen()) {
        e.preventDefault();
        e.stopPropagation();
        close(true);
      } else if (e.key === "Tab" && isOpen()) {
        close(false);
      }
    });

    // Clicking an associated <label for="selectId"> focuses the native select — forward to trigger
    selectEl.addEventListener("focus", () => {
      if (!selectEl.disabled) trigger.focus();
    });
    selectEl.addEventListener("change", syncUI);
    if (selectEl.form) {
      selectEl.form.addEventListener("reset", () => window.setTimeout(syncUI, 0));
    }

    // Keep programmatic `selectEl.value = ...` automatically synced
    const valDesc = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value");
    if (valDesc && valDesc.get && valDesc.set) {
      Object.defineProperty(selectEl, "value", {
        configurable: true,
        get() {
          return valDesc.get.call(this);
        },
        set(v) {
          valDesc.set.call(this, v);
          syncUI();
        },
      });
    }

    // Watch dynamic option additions/removals (e.g. renderKeyUserSelectors)
    if (typeof MutationObserver === "function") {
      const mo = new MutationObserver(syncUI);
      mo.observe(selectEl, { childList: true, subtree: true, attributes: true, attributeFilter: ["disabled"] });
    }

    lnSelectRegistry.add({ wrap, close, isOpen, syncUI });
    syncUI();
  }

  let lnSelectBodyObserverBound = false;
  function enhanceAllSelects(root) {
    const scope = root || document;
    scope.querySelectorAll("select").forEach(enhanceSelect);
    if (!lnSelectBodyObserverBound && typeof MutationObserver === "function" && document.body) {
      lnSelectBodyObserverBound = true;
      const bodyObserver = new MutationObserver((mutations) => {
        for (const m of mutations) {
          for (const node of m.addedNodes) {
            if (!node || node.nodeType !== 1) continue;
            if (node.tagName === "SELECT") {
              enhanceSelect(node);
            } else if (node.querySelectorAll) {
              node.querySelectorAll("select").forEach(enhanceSelect);
            }
          }
        }
      });
      bodyObserver.observe(document.body, { childList: true, subtree: true });
    }
  }

  // --- API Key Allowed Models multi-select picker ---
  function collectAvailableModelIds() {
    const ids = new Set();
    const addModel = (m) => {
      if (!m) return;
      if (typeof m === "string") {
        const s = m.trim();
        if (s && s !== "*") ids.add(s);
        return;
      }
      if (typeof m === "object") {
        const s = String(m.model_id || m.id || "").trim();
        if (s && s !== "*") ids.add(s);
      }
    };
    if (Array.isArray(state.models)) state.models.forEach(addModel);
    if (Array.isArray(state.observedModels)) state.observedModels.forEach(addModel);
    if (Array.isArray(state.plannedModels)) state.plannedModels.forEach(addModel);
    if (Array.isArray(state.cluster?.nodes)) {
      for (const n of state.cluster.nodes) {
        if (Array.isArray(n?.models)) n.models.forEach(addModel);
        if (n?.model_slots && typeof n.model_slots === "object" && !Array.isArray(n.model_slots)) {
          Object.keys(n.model_slots).forEach(addModel);
        }
      }
    }
    if (Array.isArray(state.routingGroupNames)) {
      state.routingGroupNames.forEach(addModel);
    }
    return [...ids].sort((a, b) => a.localeCompare(b));
  }

  function renderKeyPolicyModelsPicker() {
    const listEl = document.getElementById("key-policy-models-list");
    const allCb = document.getElementById("key-policy-models-all");
    if (!listEl) return;

    const checkedBefore = new Set(
      Array.from(listEl.querySelectorAll("input.key-policy-model-cb:checked")).map((cb) => cb.value)
    );
    const modelIds = collectAvailableModelIds();
    clearNode(listEl);

    if (!modelIds.length) {
      listEl.appendChild(
        el("span", { className: "model-picker-empty", textContent: "No cluster models detected yet." })
      );
      if (allCb) allCb.checked = true;
      return;
    }

    const useAll = !allCb || allCb.checked;
    for (const mid of modelIds) {
      const cb = el("input", {
        type: "checkbox",
        className: "key-policy-model-cb",
        value: mid,
      });
      cb.checked = !useAll && checkedBefore.has(mid);
      cb.addEventListener("change", () => {
        if (!allCb) return;
        const anyChecked = Boolean(listEl.querySelector("input.key-policy-model-cb:checked"));
        allCb.checked = !anyChecked;
      });
      listEl.appendChild(
        el("label", { className: "model-picker-option", title: mid }, [
          cb,
          el("span", { textContent: mid }),
        ])
      );
    }
  }

  function wireKeyPolicyModelsPicker() {
    const allCb = document.getElementById("key-policy-models-all");
    const listEl = document.getElementById("key-policy-models-list");
    if (allCb && listEl) {
      allCb.addEventListener("change", () => {
        if (allCb.checked) {
          listEl.querySelectorAll("input.key-policy-model-cb").forEach((cb) => {
            cb.checked = false;
          });
        } else {
          const anyChecked = Boolean(listEl.querySelector("input.key-policy-model-cb:checked"));
          if (!anyChecked) {
            const first = listEl.querySelector("input.key-policy-model-cb");
            if (first) first.checked = true;
            else allCb.checked = true;
          }
        }
      });
    }
    renderKeyPolicyModelsPicker();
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
    constructor(status, message, code) {
      super(message);
      this.status = status;
      this.code = code || null;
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
        credentials: "same-origin",
        ...(typeof AbortSignal.timeout === "function" && method === "GET" && ["/api/me","/admin/api/summary"].includes(path) ? {signal: AbortSignal.timeout(15000)} : {}),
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
        if (txt) {
          const isHtml = /<!doctype\b|<html\b/i.test(txt);
          payload = { detail: !resp.ok && isHtml ? `Server error (${resp.status}). Please retry.` : txt };
        }
      } catch {
        payload = null;
      }
    }

    if (!resp.ok) {
      const msg =
        (payload && (payload.error?.message || payload.detail || payload.message || payload.error)) ||
        `Request failed (${resp.status})`;
      throw new ApiError(resp.status, typeof msg === "string" ? msg : JSON.stringify(msg), payload && payload.error && payload.error.code);
    }

    return payload;
  }

  // --- Auth Gate / Session ---
  function showAuthGate(errorMsg) {
    document.getElementById("session-check").hidden = true;
    stopAutoRefresh();
    const gate = document.getElementById("auth-gate");
    const dash = document.getElementById("dashboard");
    const errEl = document.getElementById("admin-login-error");
    const input = document.getElementById("admin-login-id");

    const fpwGate = document.getElementById("admin-force-pw");
    if (fpwGate) fpwGate.hidden = true;
    dash.hidden = true;
    gate.hidden = false;

    if (errEl) {
      if (errorMsg) {
        errEl.textContent = errorMsg;
        errEl.hidden = false;
      } else {
        errEl.textContent = "";
        errEl.hidden = true;
      }
    }
    if (input) input.focus();
  }

  function showDashboard() {
    document.getElementById("session-check").hidden = true;
    document.getElementById("auth-gate").hidden = true;
    document.getElementById("dashboard").hidden = false;
    setActiveView(resolveViewFromHash(window.location.hash), { updateHash: false });
    syncAutoRefresh();
    syncSysResPolling();
    fetchSystemResources(true);
  }

  function signOut(reason) {
    const wasSession = state.authMode === "session";
    state.adminKey = "";
    state.authenticated = false;
    state.authMode = "key";
    state.currentUser = null;
    state.summary = null;
    for (const id of ["ops-nodes","ops-sessions","ops-audit","routing-groups-tbody","routing-decisions-tbody"]) document.getElementById(id)?.replaceChildren();
    state.cluster = null;
    state.models = [];
    state.sysRes = null;
    state.sysResUpdatedAt = null;
    state.sysResError = null;
    state.settingsDirty = false;
    stopSysResPolling();
    writeStorage("sessionStorage", SESSION_KEY, null);
    if (wasSession) {
      apiRequest("POST", "/auth/logout", undefined).catch(() => {});
    }
    hideKeyRevealBanner();
    const pwInput = document.getElementById("admin-login-pw");
    if (pwInput) pwInput.value = "";
    const totpWrap = document.getElementById("admin-login-totp-wrap");
    const totpInput = document.getElementById("admin-login-totp");
    if (totpWrap) { totpWrap.hidden = true; totpWrap.classList.remove("is-required-highlight"); }
    if (totpInput) totpInput.value = "";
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

  async function fetchModels(keyOverride, silent) {
    try {
      const data = await apiRequest("GET", "/admin/api/models", undefined, keyOverride);
      if (Array.isArray(data)) {
        state.models = data;
        state.plannedModels = [];
        state.observedModels = [];
        state.unplannedModels = [];
        state.configDrift = null;
      } else if (data && typeof data === "object") {
        state.models = Array.isArray(data.models) ? data.models : [];
        state.plannedModels = Array.isArray(data.planned_models) ? data.planned_models : [];
        state.observedModels = Array.isArray(data.observed_models) ? data.observed_models : [];
        state.unplannedModels = Array.isArray(data.unplanned_models) ? data.unplanned_models : [];
        state.configDrift = data.config_drift || null;
      } else {
        state.models = [];
        state.plannedModels = [];
        state.observedModels = [];
        state.unplannedModels = [];
        state.configDrift = null;
      }
      return true;
    } catch (err) {
      if (err.status === 404) {
        state.models = [];
        state.plannedModels = [];
        state.observedModels = [];
        state.unplannedModels = [];
        state.configDrift = null;
        return false;
      }
      if (!silent && err.status !== 401 && err.status !== 403) {
        showToast("Models refresh failed: " + err.message, "error");
      }
      return false;
    }
  }

  async function loadAdminMe(keyOverride) {
    try {
      const me = await apiRequest("GET", "/api/me", undefined, keyOverride);
      state.currentUser = (me && me.user)
        ? { ...me.user, totp_enabled: Boolean(me.user.totp_enabled || me.user.two_factor_enabled || me.totp_enabled) }
        : me;
    } catch {
      state.currentUser = null;
    }
    renderAdminSecurityStatus();
  }

  async function verifySessionAndEnter(silent) {
    try {
      // Handle a restored first-login session without briefly showing the sign-in form.
      const me = await apiRequest("GET", "/api/me", undefined, "");
      if (me.user?.must_change_password && ["admin", "super_admin"].includes(me.user.role)) {
        document.getElementById("session-check").hidden = true;
        document.getElementById("auth-gate").hidden = true;
        document.getElementById("dashboard").hidden = true;
        document.getElementById("admin-force-pw").hidden = false;
        return true;
      }
      const data = await apiRequest("GET", "/admin/api/summary", undefined, "");
      state.adminKey = "";
      state.authenticated = true;
      state.authMode = "session";
      state.settingsDirty = false;
      state.summary = data;
      state.lastUpdatedAt = new Date();
      await Promise.all([
        fetchCluster("", true),
        fetchModels("", true),
        loadAdminMe(""),
      ]);
      renderAll();
      showDashboard();
      return true;
    } catch (err) {
      if (!silent) {
        const errEl = document.getElementById("admin-login-error");
        let msg = err.message || "Authentication failed.";
        if (err.status === 403) {
          msg = "403 Forbidden — this account does not have admin privileges.";
        }
        if (errEl) {
          errEl.textContent = msg;
          errEl.hidden = false;
        }
      }
      if (silent && err.status !== 401) showAuthGate(err.status === 403
        ? "This account cannot administer the gateway."
        : "Session check failed. " + (err.message || "Try refreshing."));
      return false;
    }
  }

  // --- Auto-refresh ---
  function stopAutoRefresh() {
    if (state.refreshTimer !== null) {
      window.clearInterval(state.refreshTimer);
      state.refreshTimer = null;
    }
  }

  // Polling must not replace focused controls or interrupt a modal interaction.
  function isEditingConsole() {
    const focused = document.activeElement;
    return Boolean(
      document.querySelector(".modal-overlay:not([hidden])") ||
      (focused && focused.closest(".main-wrap") &&
        focused.matches("input, select, textarea, button, [contenteditable=true]"))
    );
  }

  function syncAutoRefresh() {
    stopAutoRefresh();
    const btn = document.getElementById("auto-refresh-toggle");
    const lbl = document.getElementById("auto-refresh-label");
    if (btn) btn.setAttribute("aria-pressed", String(state.autoRefresh));
    if (lbl) lbl.textContent = state.autoRefresh ? "Auto 5s" : "Auto off";

    if (state.autoRefresh && state.authenticated) {
      state.refreshTimer = window.setInterval(() => {
        if (!document.hidden && !isEditingConsole()) {
          refreshSummary(true);
        }
      }, AUTO_REFRESH_MS);
    }
  }


  // --- Realtime System Resources (3s polling) ---
  function stopSysResPolling() {
    if (state.sysResTimer !== null) {
      window.clearInterval(state.sysResTimer);
      state.sysResTimer = null;
    }
  }

  function syncSysResPolling() {
    stopSysResPolling();
    document.querySelectorAll("[data-sysres-toggle]").forEach((btn) => {
      btn.setAttribute("aria-pressed", String(state.sysResLive));
      btn.textContent = state.sysResLive ? "Live 3s" : "Paused";
    });
    if (state.sysResLive && state.authenticated) {
      state.sysResTimer = window.setInterval(() => {
        if (document.visibilityState === "visible") {
          fetchSystemResources(true);
        }
      }, SYSRES_REFRESH_MS);
    }
  }

  async function fetchSystemResources(silent) {
    if (!state.authenticated || state.sysResInFlight) return;
    state.sysResInFlight = true;
    try {
      const data = await apiRequest("GET", "/admin/api/system-resources");
      state.sysRes = data;
      state.sysResError = null;
      state.sysResUpdatedAt = new Date();
      renderSystemResources();
    } catch (err) {
      if (err.status === 401 || err.status === 403) {
        return;
      }
      state.sysResError = err.message || "Telemetry unavailable";
      renderSystemResources();
      if (!silent) {
        showToast("Telemetry failed: " + state.sysResError, "error");
      }
    } finally {
      state.sysResInFlight = false;
    }
  }

  function fmtUptime(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const d = Math.floor(s / 86400);
    const h = Math.floor((s % 86400) / 3600);
    const m = Math.floor((s % 3600) / 60);
    if (d > 0) return `${d}d ${h}h ${m}m`;
    if (h > 0) return `${h}h ${m}m`;
    return `${m}m ${s % 60}s`;
  }

  function fmtNum1(n) {
    const v = Number(n);
    return Number.isFinite(v) ? v.toFixed(1) : "0.0";
  }

  function barClassForPct(pct) {
    const v = Number(pct) || 0;
    if (v >= 90) return "sysres-bar-fill is-high";
    if (v >= 75) return "sysres-bar-fill is-warn";
    return "sysres-bar-fill";
  }

  function buildMetricRow(label, rightText, pct) {
    const reported = pct !== null && pct !== undefined && Number.isFinite(Number(pct));
    const clamped = reported ? Math.max(0, Math.min(100, Number(pct))) : 0;
    return el("div", { className: "sysres-row" }, [
      el("div", { className: "sysres-row-top" }, [
        el("span", { className: "sysres-metric-label", textContent: label }),
        el("span", { className: "sysres-val", textContent: rightText }),
      ]),
      el("div", { className: "sysres-bar", dataset: { reported: String(reported) },
        ...(reported ? {role: "meter", "aria-label": label, "aria-valuemin": "0",
          "aria-valuemax": "100", "aria-valuenow": String(clamped)} : {"aria-hidden": "true"}) }, [
        el("div", { className: barClassForPct(clamped), style: { width: clamped.toFixed(1) + "%" } }),
      ]),
    ]);
  }

  function buildTelemetryCard(title, subtitle, badges, sr, statusClass) {
    const card = el("article", { className: "sysres-card" + (statusClass ? " " + statusClass : "") });
    const badgeNodes = badges.map((b) =>
      el("span", { className: "badge" + (b.cls ? " " + b.cls : ""), textContent: b.text })
    );
    card.appendChild(
      el("div", { className: "sysres-card-head" }, [
        el("div", {}, [
          el("div", { className: "sysres-machine-name", textContent: title }),
          el("div", { className: "sysres-machine-meta", textContent: subtitle }),
        ]),
        el("div", { className: "sysres-head-badges" }, badgeNodes),
      ])
    );

    if (!sr) {
      card.appendChild(
        el("div", { className: "muted-text", textContent: "Telemetry not reported by this node." })
      );
      return card;
    }

    const metrics = el("div", { className: "sysres-metrics" });
    if (sr.cpu) {
      const cpuPct = Number(sr.cpu.percent) || 0;
      const cores = sr.cpu.cores ? `${sr.cpu.cores}c` : "";
      const loads =
        sr.cpu.load_1m !== undefined
          ? `load ${fmtNum1(sr.cpu.load_1m)} / ${fmtNum1(sr.cpu.load_5m)} / ${fmtNum1(sr.cpu.load_15m)}`
          : "";
      const meta = [cores, loads].filter(Boolean).join(" · ");
      metrics.appendChild(
        buildMetricRow("CPU", `${fmtNum1(cpuPct)}%${meta ? "  (" + meta + ")" : ""}`, cpuPct)
      );
    }

    if (sr.memory) {
      const memPct = Number(sr.memory.percent) || 0;
      metrics.appendChild(
        buildMetricRow(
          "RAM",
          `${fmtNum1(sr.memory.used_gib)} / ${fmtNum1(sr.memory.total_gib)} GiB (${fmtNum1(memPct)}%)`,
          memPct
        )
      );
    }

    if (sr.disk) {
      const diskPct = Number(sr.disk.percent) || 0;
      const mount = sr.disk.path ? ` [${sr.disk.path}]` : "";
      metrics.appendChild(
        buildMetricRow(
          "Disk" + mount,
          `${fmtNum1(sr.disk.used_gib)} / ${fmtNum1(sr.disk.total_gib)} GiB (${fmtNum1(diskPct)}%)`,
          diskPct
        )
      );
    }
    card.appendChild(metrics);

    const gpus = Array.isArray(sr.gpus) ? sr.gpus : [];
    if (gpus.length > 0) {
      const gpuWrap = el("div", { className: "sysres-gpus" });
      gpus.forEach((g, idx) => {
        const gIndex = g.index !== undefined ? g.index : idx;
        const gName = g.name || `GPU ${gIndex}`;
        const utilPct = g.utilization_pct == null ? null : Number(g.utilization_pct);
        const statsParts = [];
        if (g.temperature_c !== undefined && g.temperature_c !== null) {
          statsParts.push(`${Math.round(Number(g.temperature_c))}°C`);
        }
        if (g.power_w !== undefined && g.power_w !== null) {
          const pl = g.power_limit_w ? ` / ${Math.round(Number(g.power_limit_w))}W` : "W";
          statsParts.push(`${Math.round(Number(g.power_w))}${g.power_limit_w ? "" : ""}${pl}`);
        }
        const gpuBox = el("div", { className: "sysres-gpu-item" }, [
          el("div", { className: "sysres-gpu-head" }, [
            el("span", { className: "sysres-gpu-name", textContent: `GPU ${gIndex} · ${gName}` }),
            el("span", { className: "sysres-gpu-stats", textContent: (g.sample_stale ? "Stale · " : "") + (statsParts.join(" · ") || "Not reported") }),
          ]),
        ]);

        const bars = el("div", { className: "sysres-gpu-bars" });
        bars.appendChild(buildMetricRow("Utilization", utilPct == null ? "Not reported" : fmtNum1(utilPct)+"%", utilPct));

        if (g.unified_memory) {
          const usedGiB = g.memory_used_mib != null ? (Number(g.memory_used_mib) / 1024).toFixed(1) : null;
          const vramTxt = usedGiB !== null ? `${usedGiB} GiB · Unified Memory` : "Unified Memory (shared RAM)";
          // Shared system RAM is not dedicated VRAM utilization.
          bars.appendChild(buildMetricRow("VRAM", vramTxt, null));
        } else {
          const usedGiB = (Number(g.memory_used_mib) || 0) / 1024;
          const totalGiB = (Number(g.memory_total_mib) || 0) / 1024;
          const memPct = g.memory_pct != null ? Number(g.memory_pct) : null;
          bars.appendChild(
            buildMetricRow("VRAM", `${usedGiB.toFixed(1)} / ${totalGiB.toFixed(1)} GiB (${fmtNum1(memPct)}%)`, memPct)
          );
        }
        gpuBox.appendChild(bars);
        gpuWrap.appendChild(gpuBox);
      });
      card.appendChild(gpuWrap);
    }

    return card;
  }

  // Correlate reports conservatively: hostname alone is not a machine identity.
  function hostReportsMatch(a, b) {
    if (!a || !b || !a.hostname || a.hostname !== b.hostname) return false;
    if (a.host_instance_id && b.host_instance_id) return a.host_instance_id === b.host_instance_id;
    const fields = [a.timestamp, a.uptime_s, b.timestamp, b.uptime_s,
      a.cpu?.cores, b.cpu?.cores, a.memory?.total_gib, b.memory?.total_gib];
    if (!fields.every(v => typeof v === "number" && Number.isFinite(v))) return false;
    if (Math.abs((a.timestamp - a.uptime_s) - (b.timestamp - b.uptime_s)) > 2) return false;
    if (a.cpu.cores !== b.cpu.cores || a.memory.total_gib !== b.memory.total_gib) return false;
    if (!Array.isArray(a.gpus) || !Array.isArray(b.gpus)) return false;
    const fingerprint = sr => JSON.stringify(sr.gpus.map(g =>
      [g.index, g.name, Boolean(g.unified_memory), g.memory_total_mib ?? null]));
    return fingerprint(a) === fingerprint(b);
  }

  function groupTelemetryHosts(data) {
    const groups = [];
    const add = (service, report) => {
      const group = report ? groups.find(g => g.reports.length &&
        g.reports.every(r => hostReportsMatch(r, report))) : null;
      if (group) {
        group.services.push(service);
        group.reports.push(report);
        if ((report.timestamp ?? 0) > (group.sample.timestamp ?? 0)) group.sample = report;
      } else {
        groups.push({services: [service], reports: report ? [report] : [], sample: report || null});
      }
    };
    if (data.host) add({name: "Gateway", status: "online", gateway: true}, data.host);
    for (const n of (Array.isArray(data.nodes) ? data.nodes : [])) {
      add({name: n.name || "Worker", status: String(n.status || "unknown").toLowerCase(),
        tier: n.tier, gateway: false}, n.system_resources);
    }
    return groups;
  }

  function renderSystemResources() {
    const grids = [
      document.getElementById("overview-sysres-grid"),
      document.getElementById("cluster-sysres-grid"),
    ].filter(Boolean);

    const clockText = state.sysResUpdatedAt
      ? "Updated " + state.sysResUpdatedAt.toLocaleTimeString([], { hour12: false })
      : state.sysResError ? "Telemetry offline" : "Telemetry —";
    ["overview-sysres-clock", "cluster-sysres-clock"].forEach((id) => {
      const node = document.getElementById(id);
      if (node) node.textContent = clockText;
    });

    const groups = state.sysRes ? groupTelemetryHosts(state.sysRes) : [];
    const countText = state.sysRes ? groups.filter(g => g.sample).length +
      " reported hosts" + (groups.some(g => !g.sample) ?
        " · " + groups.filter(g => !g.sample).length + " worker reports missing" : "") : "Awaiting telemetry";
    ["overview-host-count", "cluster-host-count"].forEach(id => {
      const node = document.getElementById(id);
      if (node) node.textContent = countText;
    });
    grids.forEach(grid => {
      clearNode(grid);
      if (!groups.length) {
        grid.appendChild(el("div", {className: "sysres-empty", textContent: state.sysResError
          ? "System resources endpoint unavailable: " + state.sysResError
          : state.sysRes ? "No host or worker telemetry reported." : "Waiting for live system telemetry…"}));
        return;
      }
      for (const group of groups) {
        const sr = group.sample;
        const services = group.services;
        const badges = services.map(service => ({
          text: service.name + " · " + service.status,
          cls: ["healthy", "online"].includes(service.status) ? "badge-online" :
            ["draining", "degraded"].includes(service.status) ? "badge-degraded" : "badge-offline",
        }));
        const healthy = services.some(service => ["healthy", "online"].includes(service.status));
        const sampleAge = sr && Number.isFinite(sr.timestamp) ?
          Math.max(0, Math.floor((Date.now() / 1000) - sr.timestamp)) : null;
        const sub = [
          sr && sr.uptime_s !== undefined ? "Up " + fmtUptime(sr.uptime_s) : "",
          sampleAge !== null ? (sampleAge > 30 ? "Last reported " + fmtUptime(sampleAge) + " ago" : "Sample " + sampleAge + "s ago") : "",
        ].filter(Boolean).join(" · ");
        const card = buildTelemetryCard(sr?.hostname || services[0].name,
          sub || "No confirmed host telemetry", badges, sr, healthy ? "" : "is-offline");
        card.dataset.hostReport = sr ? "present" : "missing";
        card.dataset.services = services.map(service => service.name).join(",");
        grid.appendChild(card);
      }
    });
  }

  function renderSidebarCounts() {
    const users = (state.summary && Array.isArray(state.summary.users)) ? state.summary.users : [];
    const keys = (state.summary && Array.isArray(state.summary.keys)) ? state.summary.keys : [];
    const nodes = (state.cluster && Array.isArray(state.cluster.nodes)) ? state.cluster.nodes : [];
    const models = Array.isArray(state.models) ? state.models : [];

    const setTxt = (id, val) => {
      const node = document.getElementById(id);
      if (node) node.textContent = String(val);
    };
    setTxt("nav-count-nodes", nodes.length);
    setTxt("nav-count-models", models.length);
    setTxt("nav-count-keys", keys.length);
    setTxt("nav-count-users", users.length);
  }

  function renderOverviewQuickTables() {
    const modelsTbody = document.getElementById("overview-models-tbody");
    if (modelsTbody) {
      clearNode(modelsTbody);
      const list = Array.isArray(state.models) ? state.models : [];
      if (list.length === 0) {
        modelsTbody.appendChild(
          el("tr", {}, [el("td", { colSpan: 4, className: "empty-cell", textContent: "No models configured." })])
        );
      } else {
        list.slice(0, 6).forEach((m) => {
          const enabled = m.enabled !== false;
          modelsTbody.appendChild(
            el("tr", {}, [
              el("td", { className: "mono-cell", textContent: m.display_name || m.model_id || "—" }),
              el("td", { className: "mono-cell", textContent: `${m.quantization || m.quant || "—"} / ${m.kv_mode || "—"}` }),
              el("td", { className: "num", textContent: fmtInt(m.max_context || m.max_ctx || 0) }),
              el("td", {}, [
                el("span", {
                  className: "badge " + (enabled ? "badge-active" : "badge-revoked"),
                  textContent: enabled ? "Enabled" : "Disabled",
                }),
              ]),
            ])
          );
        });
      }
    }

    const nodesTbody = document.getElementById("overview-nodes-tbody");
    if (nodesTbody) {
      clearNode(nodesTbody);
      const list = (state.cluster && Array.isArray(state.cluster.nodes)) ? state.cluster.nodes : [];
      if (list.length === 0) {
        nodesTbody.appendChild(
          el("tr", {}, [el("td", { colSpan: 4, className: "empty-cell", textContent: "No worker nodes registered." })])
        );
      } else {
        list.slice(0, 6).forEach((n) => {
          const st = n.enabled === false ? "Disabled" : n.operator_hold ? "Held" :
            n.draining ? "Draining" : n.healthy === true ? "Healthy" :
            n.healthy === false ? "Offline" : "Unknown";
          const stCls = st === "Healthy" ? "badge-online" :
            ["Held", "Draining"].includes(st) ? "badge-degraded" : "badge-offline";
          nodesTbody.appendChild(
            el("tr", {}, [
              el("td", { className: "mono-cell", textContent: n.name || "—" }),
              el("td", { className: "mono-cell", textContent: n.tier || "auto" }),
              el("td", { className: "num", textContent: `${fmtInt(n.active_requests || 0)} / ${fmtInt(n.effective_concurrency ?? n.max_concurrent ?? 0)}` }),
              el("td", {}, [el("span", { className: "badge " + stCls, textContent: st })]),
            ])
          );
        });
      }
    }
  }

  async function refreshSummary(silent) {
    if (!state.authenticated || state.refreshInFlight) return;
    state.refreshInFlight = true;
    const refreshBtn = document.getElementById("refresh-btn");
    if (refreshBtn && !silent) refreshBtn.disabled = true;

    try {
      const [data] = await Promise.all([
        apiRequest("GET", "/admin/api/summary"),
        fetchCluster(undefined, true),
        fetchModels(undefined, true),
        refreshWorkerPolicies(true),
      ]);
      state.summary = data;
      state.lastUpdatedAt = new Date();
      if (!silent || !isEditingConsole()) renderAll();
      else renderFooterTimestamp();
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
    renderKeyPolicyModelsPicker();
    renderKeysTable();
    renderClusterPanel();
    renderModelsTable();
    renderSidebarCounts();
    renderOverviewQuickTables();
    renderAdminSecurityStatus();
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
    const healthLabel = document.getElementById("overview-health-label");
    const healthDetail = document.getElementById("overview-health-detail");
    const healthDot = document.getElementById("overview-health-dot");
    const nodes = Array.isArray(state.cluster?.nodes) ? state.cluster.nodes : [];
    const ready = nodes.filter(n => n.enabled !== false && n.healthy === true && !n.draining && !n.operator_hold);
    const held = nodes.filter(n => n.operator_hold || n.draining);
    const stats = state.summary.stats || {};
    const settings = state.summary.settings || {};
    const activeReq = Number(stats.active_requests || 0);
    const globalMax = Number(stats.global_max_concurrent ?? settings.global_max_concurrent ?? 0);
    const workerFree = ready.reduce((sum, n) => sum + Math.max(0, Number(n.effective_concurrency ?? n.max_concurrent ?? 0) - Number(n.active_requests ?? 0)), 0);
    const availableSlots = globalMax > 0 ? Math.min(workerFree, Math.max(0, globalMax - activeReq)) : workerFree;
    if (!state.cluster) {
      healthLabel.textContent = "Cluster state unavailable";
      healthDetail.textContent = "No cluster status has been reported.";
      healthDot.dataset.health = "unknown";
    } else if (nodes.length === 0) {
      healthLabel.textContent = "No workers registered";
      healthDetail.textContent = "Register a worker to begin routing inference.";
      healthDot.dataset.health = "warn";
    } else {
      healthLabel.textContent = !ready.length ? "No eligible workers" : !availableSlots ? "Gateway capacity exhausted" : ready.length === nodes.length ? "All workers available" : "Reduced routing capacity";
      healthDetail.textContent = ready.length + " / " + nodes.length + " eligible · " + availableSlots + " free gateway slots" + (availableSlots < workerFree ? " (global limit)" : "") + (held.length ? " · " + held.length + " held or draining" : "");
      healthDot.dataset.health = !ready.length ? "down" : !availableSlots || ready.length !== nodes.length ? "warn" : "ok";
    }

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
    reqsEl.textContent = fmtCompact(totalReqs);
    reqsEl.title = fmtInt(totalReqs) + " total requests · " + fmtInt(totalTok) + " total tokens";

    const tokEl = document.getElementById("kpi-tokens-sub");
    tokEl.textContent =
      fmtCompact(promptTok) + " in · " + fmtCompact(compTok) + " out (" + fmtCompact(totalTok) + " tok)";
    tokEl.title =
      fmtInt(promptTok) + " prompt tokens · " + fmtInt(compTok) + " completion tokens";

    const totalTokEl = document.getElementById("kpi-total-tokens-val");
    const totalTokSubEl = document.getElementById("kpi-total-tokens-sub");
    if (totalTokEl) totalTokEl.textContent = fmtCompact(totalTok);
    if (totalTokSubEl) totalTokSubEl.textContent = fmtCompact(promptTok) + " prompt · " + fmtCompact(compTok) + " completion";

    const nodesList = (state.cluster && Array.isArray(state.cluster.nodes)) ? state.cluster.nodes : [];
    const onlineNodes = nodesList.filter(n => n.enabled !== false && n.healthy === true).length;
    const nodesValEl = document.getElementById("kpi-nodes-val");
    const nodesSubEl = document.getElementById("kpi-nodes-sub");
    if (nodesValEl) nodesValEl.textContent = fmtInt(onlineNodes) + " / " + fmtInt(nodesList.length);
    if (nodesSubEl) nodesSubEl.textContent = fmtInt(nodesList.length) + " worker nodes registered";

    const modelsList = Array.isArray(state.models) ? state.models : [];
    const enabledModels = modelsList.filter((m) => m.enabled !== false).length;
    const modelsValEl = document.getElementById("kpi-models-val");
    const modelsSubEl = document.getElementById("kpi-models-sub");
    if (modelsValEl) modelsValEl.textContent = fmtInt(modelsList.length);
    if (modelsSubEl) modelsSubEl.textContent = fmtInt(enabledModels) + " enabled in catalog";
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
      el("span", { className: "quota-cell-wrap" }, [
        el("span", {
          className: hasOverride ? "quota-override" : "quota-inherited",
          textContent: effective !== undefined && effective !== null ? fmtInt(effective) : "—",
        }),
        el("span", {
          className: "quota-tag" + (hasOverride ? " quota-tag-override" : ""),
          textContent: hasOverride ? "override" : "default",
        }),
      ])
    );
    return td;
  }

  function renderUsersTable() {
    const tbody = document.getElementById("users-tbody");
    const badge = document.getElementById("users-count-badge");
    const searchEl = document.getElementById("users-search");
    const query = searchEl ? searchEl.value.trim().toLowerCase() : "";
    const users = Array.isArray(state.summary.users) ? state.summary.users : [];
    const settings = state.summary.settings || {};

    const filtered = query
      ? users.filter((u) => {
          const uname = String(u.username || "").toLowerCase();
          const email = String(u.email || "").toLowerCase();
          const role = String(u.role || "user").toLowerCase();
          return uname.includes(query) || email.includes(query) || role.includes(query);
        })
      : users;

    badge.textContent = query ? filtered.length + " / " + users.length : String(users.length);
    clearNode(tbody);

    if (filtered.length === 0) {
      tbody.appendChild(
        el("tr", null, el("td", {
          colspan: "10",
          className: "empty-cell",
          textContent: query ? "No users match your search." : "No users yet.",
        }))
      );
      return;
    }

    for (const u of filtered) {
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

      const roleBadgeClass =
        role === "super_admin"
          ? "badge-super-admin"
          : role === "admin"
            ? "badge-admin"
            : "badge-user";
      const roleCell = el(
        "td",
        null,
        el("span", {
          className: "badge " + roleBadgeClass,
          textContent: role,
        })
      );

      const toggleInput = el("input", {
        type: "checkbox",
        className: "switch-input",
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

      const totalErrs = Number(u.total_errors ?? u.error_count ?? u.errors ?? 0);
      const reqsCell = el("td", {
        className: "num",
        title: fmtInt(totalReqs) + " requests · " + fmtInt(totalErrs) + " errors · " + fmtInt(totalTok) + " tokens",
      }, [
        el("div", { className: "user-reqs-main", textContent: fmtCompact(totalReqs) + " reqs · " + fmtCompact(totalErrs) + " err" }),
        el("div", { className: "user-cell-sub", textContent: fmtCompact(totalTok) + " tok" }),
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
          isSuperAdminActor() && role !== "super_admin"
            ? el("button", {
                type: "button",
                className: "btn-outline btn-xs",
                textContent: "Promote & Link Super Admin",
                onClick: () => confirmPromoteSuperAdmin(u),
              })
            : null,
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

  function buildKeyPolicyBadges(policy) {
    if (!policy || typeof policy !== "object") return null;
    const pills = [];
    if (Array.isArray(policy.allowed_models) && policy.allowed_models.length > 0) {
      const cleaned = policy.allowed_models.map((m) => String(m).trim()).filter(Boolean);
      if (cleaned.length > 0 && !(cleaned.length === 1 && cleaned[0] === "*")) {
        const preview = cleaned.length > 2 ? `${cleaned.slice(0, 2).join(", ")} +${cleaned.length - 2}` : cleaned.join(", ");
        pills.push(el("span", {
          className: "key-policy-badge",
          title: "Allowed models: " + cleaned.join(", "),
          textContent: "models: " + preview,
        }));
      }
    }
    if (policy.rpm_limit !== undefined && policy.rpm_limit !== null && Number.isFinite(Number(policy.rpm_limit))) {
      pills.push(el("span", { className: "key-policy-badge", textContent: "RPM " + fmtInt(policy.rpm_limit) }));
    }
    if (policy.tpm_limit !== undefined && policy.tpm_limit !== null && Number.isFinite(Number(policy.tpm_limit))) {
      pills.push(el("span", { className: "key-policy-badge", textContent: "TPM " + fmtCompact(policy.tpm_limit) }));
    }
    if (policy.max_total_tokens !== undefined && policy.max_total_tokens !== null && Number.isFinite(Number(policy.max_total_tokens))) {
      pills.push(el("span", { className: "key-policy-badge", textContent: "Cap " + fmtCompact(policy.max_total_tokens) + " tok" }));
    }
    if (!pills.length) return null;
    return el("div", { className: "key-policy-badges" }, pills);
  }

  function renderKeysTable() {
    const tbody = document.getElementById("keys-tbody");
    const badge = document.getElementById("keys-count-badge");
    const filterUid = document.getElementById("keys-user-filter").value;
    const searchEl = document.getElementById("keys-search");
    const query = searchEl ? searchEl.value.trim().toLowerCase() : "";
    const users = Array.isArray(state.summary.users) ? state.summary.users : [];
    const keys = Array.isArray(state.summary.keys) ? state.summary.keys : [];

    const userMap = new Map();
    for (const u of users) {
      userMap.set(String(normalizeUserId(u)), u.username || String(normalizeUserId(u)));
    }

    const filtered = keys.filter((k) => {
      if (filterUid && String(k.user_id) !== filterUid) return false;
      if (query) {
        const name = String(k.name || "").toLowerCase();
        const prefix = String(k.key_prefix || k.prefix || "").toLowerCase();
        const owner = String(k.username || userMap.get(String(k.user_id)) || k.user_id || "").toLowerCase();
        if (!name.includes(query) && !prefix.includes(query) && !owner.includes(query)) return false;
      }
      return true;
    });

    const hasFilter = Boolean(filterUid || query);
    badge.textContent = hasFilter ? filtered.length + " / " + keys.length : String(keys.length);
    clearNode(tbody);

    if (filtered.length === 0) {
      tbody.appendChild(
        el(
          "tr",
          null,
          el("td", {
            colspan: "8",
            className: "empty-cell",
            textContent: query
              ? "No API keys match your search."
              : filterUid
                ? "No API keys for this user."
                : "No API keys created yet.",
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

      const policyBadges = buildKeyPolicyBadges(k.policy);
      const labelCell = policyBadges
        ? el("td", null, [el("div", { textContent: label }), policyBadges])
        : el("td", { textContent: label });

      const tr = el("tr", null, [
        el("td", { className: "mono-cell", textContent: prefix }),
        el("td", { textContent: owner }),
        labelCell,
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
      const countBadge = document.getElementById("cluster-count-badge");
      if (countBadge) countBadge.textContent = "0 / 0";
      const thresholdBadge = document.getElementById("cluster-threshold-badge");
      if (thresholdBadge) thresholdBadge.textContent = "Fast ctx ≤ —";
      const tbody = document.getElementById("cluster-tbody");
      if (tbody) {
        clearNode(tbody);
        tbody.appendChild(
          el("tr", null, el("td", {
            colspan: "11",
            className: "empty-cell",
            textContent: "Cluster routing not configured on this server.",
          }))
        );
      }
      return;
    }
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
            colspan: "11",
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

      const cooldown = node.cooldown && node.cooldown.cooling_down ? node.cooldown : null;
      const cooldownSec = cooldown ? Math.max(0, Math.ceil(Number(cooldown.cooldown_remaining_s || 0))) : 0;
      const cooldownBadge = cooldown
        ? el("span", {
            className: "badge badge-warn node-cooldown-pill",
            title: [
              cooldown.consecutive_failures ? `${cooldown.consecutive_failures} consecutive failures` : "",
              cooldown.last_error ? String(cooldown.last_error) : "",
            ].filter(Boolean).join(" · ") || "Worker in cooldown",
            textContent: `Cooldown ${cooldownSec}s`,
          })
        : null;

      const statusCell = el("td", null, [
        el("div", { className: "row-actions" }, [statusPill, drainingBadge, cooldownBadge, node.operator_hold ? el("span",{className:"badge badge-expired",textContent:"Operator hold"}) : null]),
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
      const maxConc = Number(node.effective_concurrency ?? node.max_concurrent ?? 0);
      const hasExecSlots =
        node.execution_slots !== undefined &&
        node.execution_slots !== null &&
        Number.isFinite(Number(node.execution_slots));
      const execSlots = hasExecSlots ? Number(node.execution_slots) : null;
      const concCell = el("td", {
        className: "num",
        textContent:
          execSlots !== null
            ? fmtInt(activeReqs) + " / " + fmtInt(execSlots) + (maxConc > 0 && maxConc !== execSlots ? " (cap " + fmtInt(maxConc) + ")" : "")
            : fmtInt(activeReqs) + " / " + fmtInt(maxConc),
      });

      const hasQueueDepth =
        node.queue_depth !== undefined &&
        node.queue_depth !== null &&
        Number.isFinite(Number(node.queue_depth));
      const hasMaxQueue =
        node.max_queue !== undefined &&
        node.max_queue !== null &&
        Number.isFinite(Number(node.max_queue));
      const queueDepthVal = hasQueueDepth ? fmtInt(node.queue_depth) : "0";
      const queueCell = el("td", {
        className: "num",
        textContent: hasMaxQueue ? queueDepthVal + " / " + fmtInt(node.max_queue) : queueDepthVal,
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
      const budgetRaw = node.max_memory_gib ?? node.policy?.max_memory_gib;
      const hasBudget =
        budgetRaw !== undefined &&
        budgetRaw !== null &&
        Number.isFinite(Number(budgetRaw)) &&
        Number(budgetRaw) > 0;
      const budgetText = hasBudget ? Number(budgetRaw).toFixed(1) + " GiB" : null;
      const memCell = hasBudget
        ? el(
            "td",
            { title: memTitle + " · Max memory budget: " + budgetText },
            el("div", { className: "cell-stack" }, [
              el("div", null, [el("span", { className: "num", textContent: memText })]),
              el("div", null, [
                el("span", { className: "muted", textContent: "Budget " }),
                el("span", { className: "num", textContent: budgetText }),
              ]),
            ])
          )
        : el("td", {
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
      const modelSlotsMap =
        node.model_slots && typeof node.model_slots === "object" && !Array.isArray(node.model_slots)
          ? node.model_slots
          : null;
      const modelSlotEntries = modelSlotsMap ? Object.entries(modelSlotsMap) : [];
      const formattedModels =
        rawModels.length > 0
          ? rawModels.map((mid) => {
              if (modelSlotsMap && Object.prototype.hasOwnProperty.call(modelSlotsMap, mid)) {
                const s = modelSlotsMap[mid];
                const slotVal = typeof s === "object" && s !== null ? (s.execution_slots ?? s.slots ?? s.total_slots) : s;
                if (slotVal !== undefined && slotVal !== null) return `${mid} (${fmtInt(slotVal)}s)`;
              }
              return mid;
            })
          : modelSlotEntries.map(([mid, s]) => {
              const slotVal = typeof s === "object" && s !== null ? (s.execution_slots ?? s.slots ?? s.total_slots) : s;
              return slotVal !== undefined && slotVal !== null ? `${mid} (${fmtInt(slotVal)}s)` : mid;
            });
      const modelsText = formattedModels.length > 0 ? formattedModels.join(", ") : "—";
      const modelsCell = el("td", {
        className: "models-cell num",
        title: modelsText,
        textContent: modelsText,
      });

      const editBtn = el("button", {
        type: "button",
        className: "btn-outline btn-xs",
        textContent: "Edit",
        onClick: () => openNodeModal(node),
      });

      const drainBtn = el("button", {
        type: "button",
        className: "btn-outline btn-xs",
        textContent: draining ? "Undrain" : "Drain",
        onClick: (e) => handleToggleDrainNode(node, e.currentTarget),
      });

      const resetCooldownBtn = cooldown
        ? el("button", {
            type: "button",
            className: "btn-outline btn-xs ops-cooldown-btn",
            textContent: "Reset Cooldown",
            onClick: (e) => handleClearNodeCooldown(name, e.currentTarget),
          })
        : null;

      const removeBtn = el("button", {
        type: "button",
        className: "btn-danger-ghost btn-xs",
        textContent: "Remove",
        onClick: () => confirmRemoveNode(node),
      });

      nameCell.appendChild(el("div", { className: "user-cell-sub cluster-endpoint", textContent: url, title: url }));
      const stackCell = (...pairs) =>
        el(
          "td",
          { className: "cluster-metric-cell" },
          el(
            "div",
            { className: "cell-stack" },
            pairs.map(([label, cell]) =>
              el("div", { className: "cell-stack-row" }, [
                el("span", { className: "cell-stack-label muted", textContent: label }),
                el("span", { className: "cell-stack-val num", textContent: cell.textContent }),
              ])
            )
          )
        );
      const tr = el("tr", null, [
        nameCell, tierCell, statusCell, maxCtxCell,
        stackCell([execSlots !== null ? "Exec" : "Active", concCell], [hasMaxQueue ? "Queue" : "Queued", queueCell]),
        stackCell(["tok/s",tpsCell],["TTFT ms",ttftCell]),
        stackCell(["Cache",cacheHitCell],["Slots",utilCell]),
        memCell, reqsCell, modelsCell,
        el("td", { className: "actions-col" }, el("div", { className: "row-actions" }, [editBtn, drainBtn, resetCooldownBtn, removeBtn])),
      ]);
      tbody.appendChild(tr);
    }
    renderKeyPolicyModelsPicker();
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
    setActiveView("keys", { updateHash: true, scrollTop: true });
    const sel = document.getElementById("key-user-select");
    const nameInput = document.getElementById("key-name-input");
    if (sel) sel.value = String(uid);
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

  async function copyText(value) {
    if (navigator.clipboard?.writeText) {
      try { await navigator.clipboard.writeText(value); return true; } catch { /* HTTP fallback */ }
    }
    const prev = document.activeElement;
    const field = document.createElement("textarea");
    field.className = "sr-only";
    field.value = value;
    field.readOnly = true;
    document.body.appendChild(field);
    field.select();
    try { return document.execCommand("copy"); }
    catch { return false; }
    finally { field.remove(); prev?.focus(); }
  }

  async function copyRevealedKey() {
    const rawKey = document.getElementById("key-reveal-value").textContent;
    const copyBtn = document.getElementById("key-reveal-copy");
    if (!rawKey) return;

    const copied = await copyText(rawKey);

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

    const policyModelsAll = document.getElementById("key-policy-models-all");
    const policyModelsList = document.getElementById("key-policy-models-list");
    const policyRpmInput = document.getElementById("key-policy-rpm-input");
    const policyTpmInput = document.getElementById("key-policy-tpm-input");
    const policyMaxTokensInput = document.getElementById("key-policy-max-tokens-input");

    const policy = {};
    if (policyModelsList && (!policyModelsAll || !policyModelsAll.checked)) {
      const selectedModels = Array.from(
        policyModelsList.querySelectorAll("input.key-policy-model-cb:checked")
      )
        .map((cb) => cb.value.trim())
        .filter(Boolean);
      if (selectedModels.length > 0) {
        policy.allowed_models = selectedModels;
      }
    }
    if (policyRpmInput && policyRpmInput.value.trim() !== "") {
      const rpm = parseOptionalPositiveInt(policyRpmInput.value);
      if (Number.isNaN(rpm)) {
        showToast("RPM limit must be a positive integer.", "error");
        policyRpmInput.focus();
        return;
      }
      if (rpm !== null) policy.rpm_limit = rpm;
    }
    if (policyTpmInput && policyTpmInput.value.trim() !== "") {
      const tpm = parseOptionalPositiveInt(policyTpmInput.value);
      if (Number.isNaN(tpm)) {
        showToast("TPM limit must be a positive integer.", "error");
        policyTpmInput.focus();
        return;
      }
      if (tpm !== null) policy.tpm_limit = tpm;
    }
    if (policyMaxTokensInput && policyMaxTokensInput.value.trim() !== "") {
      const maxTok = parseOptionalPositiveInt(policyMaxTokensInput.value);
      if (Number.isNaN(maxTok)) {
        showToast("Max total tokens must be a positive integer.", "error");
        policyMaxTokensInput.focus();
        return;
      }
      if (maxTok !== null) policy.max_total_tokens = maxTok;
    }

    const payload = {
      user_id: userId,
      name,
      expires_at: expiresAt,
    };
    if (Object.keys(policy).length > 0) {
      payload.policy = policy;
    }

    btn.disabled = true;
    btn.textContent = "Creating…";
    try {
      const res = await apiRequest("POST", "/admin/api/keys", payload);
      nameInput.value = "";
      expiresInput.value = "";
      if (policyModelsAll) policyModelsAll.checked = true;
      if (policyModelsList) {
        policyModelsList.querySelectorAll("input.key-policy-model-cb").forEach((cb) => {
          cb.checked = false;
        });
      }
      if (policyRpmInput) policyRpmInput.value = "";
      if (policyTpmInput) policyTpmInput.value = "";
      if (policyMaxTokensInput) policyMaxTokensInput.value = "";
      if (res && res.raw_key) {
        showKeyRevealBanner(res.raw_key);
      }
      showToast("API key created.", "ok");
      await refreshSummary(true);
    } catch (err) {
      showToast("Failed to create key: " + err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Create Key";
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
  async function handleClearNodeCooldown(name, button) {
    if (!name) return;
    if (button) button.disabled = true;
    try {
      await apiRequest("POST", "/admin/api/cluster/nodes/" + encodeURIComponent(name) + "/cooldown/clear");
      showToast("Cooldown cleared for " + name + ".", "ok");
      await fetchCluster(undefined, true);
      renderClusterPanel();
      await refreshWorkerPolicies(true);
      if (state.activeView === "operations") {
        await refreshOperations();
      }
    } catch (err) {
      showToast("Failed to clear cooldown: " + err.message, "error");
    } finally {
      if (button) button.disabled = false;
    }
  }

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
      await refreshWorkerPolicies(true);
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
    const maxMemGibInput = document.getElementById("node-max-memory-gib-input");
    const btn = document.getElementById("add-node-btn");

    const name = nameInput.value.trim();
    const url = urlInput.value.trim();
    const tier = tierSelect.value;
    const maxCtx = Number(maxCtxInput.value);
    const maxConcurrent = Number(maxConcInput.value);
    const maxMemRaw = maxMemGibInput ? maxMemGibInput.value.trim() : "";
    const maxMemoryGib = maxMemRaw === "" ? null : Number(maxMemRaw);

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
    if (maxMemoryGib !== null && (!Number.isFinite(maxMemoryGib) || maxMemoryGib <= 0 || maxMemoryGib > 4096)) {
      showToast("Max memory budget must be between 0 and 4096 GiB.", "error");
      maxMemGibInput.focus();
      return;
    }

    btn.disabled = true;
    btn.textContent = "Adding…";
    try {
      const nodePayload = {
        name,
        url,
        tier,
        max_ctx: maxCtx,
        max_concurrent: maxConcurrent,
      };
      if (maxMemoryGib !== null) {
        nodePayload.max_memory_gib = maxMemoryGib;
      }
      await apiRequest("POST", "/admin/api/cluster/nodes", nodePayload);
      nameInput.value = "";
      urlInput.value = "";
      if (maxMemGibInput) maxMemGibInput.value = "";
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

  function openNodeModal(node) {
    if (!node || !node.name) return;
    const overlay = document.getElementById("node-modal-overlay");
    const title = document.getElementById("node-modal-title");
    const errEl = document.getElementById("node-modal-error");
    const nameInput = document.getElementById("n-name");
    const urlInput = document.getElementById("n-url");
    const tierSelect = document.getElementById("n-tier");
    const maxCtxInput = document.getElementById("n-max-ctx");
    const maxConcInput = document.getElementById("n-max-concurrent");
    const maxMemInput = document.getElementById("n-max-memory-gib");
    const weightInput = document.getElementById("n-weight");
    const drainingInput = document.getElementById("n-draining");
    if (!overlay || !nameInput || !urlInput) return;

    state.editingNodeName = String(node.name);
    if (errEl) {
      errEl.hidden = true;
      errEl.textContent = "";
    }
    if (title) title.textContent = state.editingNodeName;

    nameInput.value = state.editingNodeName;
    urlInput.value = node.url || "";
    const tier = String(node.tier || "auto").toLowerCase();
    tierSelect.value = ["fast", "capacity", "auto"].includes(tier) ? tier : "auto";
    maxCtxInput.value = node.max_ctx !== undefined && node.max_ctx !== null ? String(node.max_ctx) : "131072";
    const concVal = node.max_concurrent ?? node.effective_concurrency ?? 16;
    maxConcInput.value = concVal !== undefined && concVal !== null ? String(concVal) : "16";
    const memVal = node.max_memory_gib ?? node.policy?.max_memory_gib;
    maxMemInput.value = memVal !== undefined && memVal !== null && Number.isFinite(Number(memVal)) ? String(memVal) : "0";
    const weightVal = node.weight ?? node.effective_weight ?? 1;
    weightInput.value = weightVal !== undefined && weightVal !== null && Number.isFinite(Number(weightVal)) ? String(weightVal) : "1";
    drainingInput.checked = Boolean(node.draining);

    overlay.hidden = false;
    urlInput.focus();
  }

  function closeNodeModal() {
    const overlay = document.getElementById("node-modal-overlay");
    if (overlay) overlay.hidden = true;
    state.editingNodeName = null;
  }

  async function handleNodeModalSubmit(e) {
    e.preventDefault();
    const name = state.editingNodeName;
    if (!name) return;

    const errEl = document.getElementById("node-modal-error");
    const submitBtn = document.getElementById("node-modal-submit");
    if (errEl) {
      errEl.hidden = true;
      errEl.textContent = "";
    }

    const url = document.getElementById("n-url").value.trim();
    const tier = document.getElementById("n-tier").value;
    const maxCtx = Number(document.getElementById("n-max-ctx").value);
    const maxConcurrent = Number(document.getElementById("n-max-concurrent").value);
    const maxMemRaw = document.getElementById("n-max-memory-gib").value.trim();
    const maxMemoryGib = maxMemRaw === "" ? 0 : Number(maxMemRaw);
    const weight = Number(document.getElementById("n-weight").value);
    const draining = Boolean(document.getElementById("n-draining").checked);

    const fail = (msg) => {
      if (errEl) {
        errEl.textContent = msg;
        errEl.hidden = false;
      }
    };

    if (!url) return fail("Worker URL is required.");
    if (!["fast", "capacity", "auto"].includes(tier)) return fail("Tier must be fast, capacity, or auto.");
    if (!Number.isInteger(maxCtx) || maxCtx < 1) return fail("Max context must be an integer greater than 0.");
    if (!Number.isInteger(maxConcurrent) || maxConcurrent < 1) return fail("Max concurrent must be an integer greater than 0.");
    if (!Number.isFinite(maxMemoryGib) || maxMemoryGib < 0) return fail("Max memory budget must be 0 or greater.");
    if (!Number.isFinite(weight) || weight <= 0) return fail("Weight must be greater than 0.");

    const body = {
      url,
      tier,
      max_ctx: maxCtx,
      max_concurrent: maxConcurrent,
      max_memory_gib: maxMemoryGib,
      weight,
      draining,
    };

    submitBtn.disabled = true;
    const prevLabel = submitBtn.textContent;
    submitBtn.textContent = "Saving…";

    try {
      const res = await apiRequest(
        "PATCH",
        "/admin/api/cluster/nodes/" + encodeURIComponent(name),
        body
      );
      const updated = (res && res.node) || res;
      const updatedName = (updated && updated.name) || name;
      showToast("Worker " + updatedName + " updated.", "ok");
      closeNodeModal();
      await fetchCluster(undefined, true);
      renderClusterPanel();
      renderKpis();
      renderSidebarCounts();
      renderOverviewQuickTables();
      await refreshWorkerPolicies(true);
      if (state.activeView === "operations") await refreshOperations();
    } catch (err) {
      fail(err.message || "Failed to update worker.");
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = prevLabel;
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
        await refreshWorkerPolicies(true);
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

  function isSuperAdminActor() {
    const actorRole =
      (state.currentUser && state.currentUser.role) ||
      (state.summary && state.summary.actor_role) ||
      (state.summary && state.summary.current_user && state.summary.current_user.role) ||
      "";
    return String(actorRole).toLowerCase() === "super_admin";
  }

  function confirmPromoteSuperAdmin(user) {
    const uid = normalizeUserId(user);
    const uname = user.username || String(uid);
    openConfirmModal({
      title: "Promote & Link Super Admin?",
      body: "Promote " + uname + " to super_admin and link them to super-admin privileges?",
      confirmLabel: "Promote & Link",
      onConfirm: async () => {
        await apiRequest("POST", "/admin/api/super-admin/link", {
          user_id: uid,
          username: user.username,
        });
        showToast("Promoted & linked " + uname + " as super_admin.", "ok");
        await refreshSummary(true);
      },
    });
  }

  // --- Model Config & Resource Calculator ---
  function kvBytesForMode(mode) {
    const m = String(mode || "fp8").toLowerCase();
    if (m === "bf16" || m === "fp16") return 2;
    if (m === "int4") return 0.5;
    return 1; // fp8, int8
  }

  function readModelFormPayload() {
    return {
      model_id: document.getElementById("mc-model-id").value.trim(),
      display_name: document.getElementById("mc-display-name").value.trim(),
      track: document.getElementById("mc-track").value.trim() || "text",
      quant: document.getElementById("mc-quant").value.trim() || "Q4_K_M",
      kv_mode: document.getElementById("mc-kv-mode").value,
      max_ctx: Number(document.getElementById("mc-max-ctx").value || 0),
      max_tokens: Number(document.getElementById("mc-max-tokens").value || 0),
      max_slots: Number(document.getElementById("mc-max-slots").value || 1),
      weights_gib: Number(document.getElementById("mc-weights-gib").value || 0),
      num_layers: Number(document.getElementById("mc-num-layers").value || 0),
      num_kv_heads: Number(document.getElementById("mc-num-kv-heads").value || 0),
      head_dim: Number(document.getElementById("mc-head-dim").value || 0),
      dflash_gib: Number(document.getElementById("mc-dflash-gib").value || 0),
      host_vram_gib: Number(document.getElementById("mc-host-vram-gib").value || 0),
      rpm_limit: Number(document.getElementById("mc-rpm-limit").value || 0),
      tpm_limit: Number(document.getElementById("mc-tpm-limit").value || 0),
      idle_timeout_s: Number(document.getElementById("m-idle-timeout").value || 300),
      keep_hot: document.getElementById("m-keep-hot").checked,
      enabled: document.getElementById("mc-enabled").checked,
    };
  }

  function applyCalcPreview(calc, payload) {
    const weights = Number(calc.weights_gib ?? payload.weights_gib ?? 0);
    const kvSlot = Number(calc.kv_per_slot_gib ?? calc.kv_slot_gib ?? 0);
    const totalKv = Number(calc.total_kv_gib ?? 0);
    const overhead = Number(calc.overhead_gib ?? 0);
    const totalEst = Number(calc.total_est_gib ?? calc.total_vram_gib ?? (weights + totalKv + overhead));
    const hostVram = Number(payload.host_vram_gib || 0);
    const utilPct = calc.utilization_pct !== undefined
      ? Number(calc.utilization_pct)
      : (hostVram > 0 ? (totalEst / hostVram) * 100 : 0);

    document.getElementById("calc-weights-gib").textContent = weights.toFixed(2) + " GiB";
    document.getElementById("calc-kv-slot-gib").textContent = kvSlot.toFixed(2) + " GiB";
    document.getElementById("calc-total-kv-gib").textContent = totalKv.toFixed(2) + " GiB";
    document.getElementById("calc-overhead-gib").textContent = overhead.toFixed(2) + " GiB";
    document.getElementById("calc-total-est-gib").textContent = totalEst.toFixed(2) + " GiB";

    const resBadge = document.getElementById("calc-residency-badge");
    if (resBadge) {
      resBadge.textContent = payload.keep_hot ? "Hot" : "On-demand";
      resBadge.className = "badge " + (payload.keep_hot ? "badge-hot" : "badge-ondemand");
    }

    const fitEl = document.getElementById("calc-host-fit");
    const barEl = document.getElementById("calc-fit-bar");
    const previewCard = document.getElementById("mc-calc-preview");
    let fitKind = "";
    if (hostVram > 0) {
      const fitLabel = utilPct > 100 ? "Exceeds" : utilPct > 85 ? "Tight" : "Fits";
      fitKind = utilPct > 100 ? "danger" : utilPct > 85 ? "warn" : "ok";
      fitEl.textContent = fitLabel + " (" + utilPct.toFixed(1) + "%)";
      fitEl.dataset.fit = fitKind;
      barEl.style.width = Math.min(100, Math.max(0, utilPct)).toFixed(1) + "%";
      barEl.dataset.fit = fitKind;
      if (previewCard) previewCard.dataset.fit = fitKind;
    } else {
      fitEl.textContent = "—";
      delete fitEl.dataset.fit;
      barEl.style.width = "0%";
      delete barEl.dataset.fit;
      if (previewCard) delete previewCard.dataset.fit;
    }

    // Stacked VRAM Breakdown Bar (Weights + KV Cache + DFlash + Overhead)
    const dflash = Math.max(0, Number(calc.dflash_gib ?? payload.dflash_gib ?? 0));
    const pureOverhead = Math.abs((weights + totalKv + dflash + overhead) - totalEst) < 0.05
      ? Math.max(0, overhead)
      : Math.max(0, totalEst - weights - totalKv - dflash);

    const barDenom = hostVram > 0 ? Math.max(hostVram, totalEst) : (totalEst > 0 ? totalEst : 1);
    const pctDenom = hostVram > 0 ? hostVram : (totalEst > 0 ? totalEst : 1);

    const segs = [
      { segId: "vram-seg-weights", legId: "vram-leg-weights", val: Math.max(0, weights) },
      { segId: "vram-seg-kv", legId: "vram-leg-kv", val: Math.max(0, totalKv) },
      { segId: "vram-seg-dflash", legId: "vram-leg-dflash", val: dflash },
      { segId: "vram-seg-overhead", legId: "vram-leg-overhead", val: pureOverhead },
    ];
    for (const s of segs) {
      const segEl = document.getElementById(s.segId);
      const legEl = document.getElementById(s.legId);
      const barPct = barDenom > 0 ? (s.val / barDenom) * 100 : 0;
      const hostPct = pctDenom > 0 ? (s.val / pctDenom) * 100 : 0;
      if (segEl) segEl.style.width = Math.min(100, Math.max(0, barPct)).toFixed(2) + "%";
      if (legEl) legEl.textContent = s.val.toFixed(2) + " GiB (" + hostPct.toFixed(1) + "%)";
    }

    const stackBar = document.getElementById("vram-breakdown-bar");
    if (stackBar) {
      stackBar.classList.toggle("is-over-budget", hostVram > 0 && totalEst > hostVram);
    }
    const summaryEl = document.getElementById("vram-breakdown-summary");
    if (summaryEl) {
      if (hostVram > 0) {
        summaryEl.textContent =
          totalEst.toFixed(2) + " / " + hostVram.toFixed(2) + " GiB (" + utilPct.toFixed(1) + "%)";
        summaryEl.dataset.fit = fitKind;
      } else {
        summaryEl.textContent = totalEst.toFixed(2) + " GiB total";
        delete summaryEl.dataset.fit;
      }
    }
  }

  function recalculateModelResources() {
    const p = readModelFormPayload();
    const bytes = kvBytesForMode(p.kv_mode);
    const kvPerSlotGib =
      (2 * Math.max(0, p.num_layers) * Math.max(0, p.num_kv_heads) * Math.max(0, p.head_dim) * Math.max(0, p.max_ctx) * bytes) /
      1073741824;
    const totalKvGib = kvPerSlotGib * Math.max(1, p.max_slots);
    const overheadGib = Math.max(0, p.dflash_gib) + Math.max(0.5, 0.05 * (Math.max(0, p.weights_gib) + totalKvGib));
    const totalEstGib = Math.max(0, p.weights_gib) + totalKvGib + overheadGib;
    applyCalcPreview(
      {
        weights_gib: p.weights_gib,
        kv_per_slot_gib: kvPerSlotGib,
        total_kv_gib: totalKvGib,
        overhead_gib: overheadGib,
        total_est_gib: totalEstGib,
      },
      p
    );

    if (state.calcTimer) window.clearTimeout(state.calcTimer);
    if (state.authenticated) {
      state.calcTimer = window.setTimeout(async () => {
        try {
          const res = await apiRequest("POST", "/admin/api/models/calculate", p);
          if (res && typeof res === "object") {
            applyCalcPreview(res, p);
          }
        } catch {
          // Keep local JS estimate if backend calculator endpoint is unavailable
        }
      }, 180);
    }
  }

  function defaultModelLimits(modelId) {
    if (typeof modelId === "string" && /gemma[-_]?4/i.test(modelId)) {
      return { max_ctx: 65536, max_tokens: 8192, max_slots: 1 };
    }
    return { max_ctx: 131072, max_tokens: 32768, max_slots: 1 };
  }

  function applyModelPreset(presetKey) {
    const defaults = defaultModelLimits(presetKey === "gemma4" ? "gemma-4" : "qwen4");
    document.getElementById("mc-max-ctx").value = defaults.max_ctx;
    document.getElementById("mc-max-tokens").value = defaults.max_tokens;
    document.getElementById("mc-max-slots").value = defaults.max_slots;
    recalculateModelResources();
  }

  function populateModelForm(m) {
    const defaults = defaultModelLimits(m.model_id);
    document.getElementById("model-editor").open = true;
    document.getElementById("mc-model-id").value = m.model_id || "";
    document.getElementById("mc-display-name").value = m.display_name || "";
    document.getElementById("mc-track").value = m.track || "text";
    document.getElementById("mc-quant").value = m.quant || "Q4_K_M";
    document.getElementById("mc-kv-mode").value = m.kv_mode || "fp8";
    document.getElementById("mc-max-ctx").value = m.max_ctx ?? defaults.max_ctx;
    document.getElementById("mc-max-tokens").value = m.max_tokens ?? defaults.max_tokens;
    document.getElementById("mc-max-slots").value = m.max_slots ?? defaults.max_slots;
    document.getElementById("mc-weights-gib").value = m.weights_gib ?? 20;
    document.getElementById("mc-num-layers").value = m.num_layers ?? 32;
    document.getElementById("mc-num-kv-heads").value = m.num_kv_heads ?? 8;
    document.getElementById("mc-head-dim").value = m.head_dim ?? 128;
    document.getElementById("mc-dflash-gib").value = m.dflash_gib ?? 0;
    document.getElementById("mc-host-vram-gib").value = m.host_vram_gib ?? 24;
    document.getElementById("mc-rpm-limit").value = m.rpm_limit ?? 60;
    document.getElementById("mc-tpm-limit").value = m.tpm_limit ?? 100000;
    document.getElementById("m-idle-timeout").value = m.idle_timeout_s ?? 300;
    document.getElementById("m-keep-hot").checked = Boolean(m.keep_hot);
    document.getElementById("mc-enabled").checked = m.enabled !== undefined ? Boolean(m.enabled) : true;
    recalculateModelResources();
    setActiveView("models", { updateHash: true });
    const formEl = document.getElementById("model-config-form");
    if (formEl && formEl.scrollIntoView) formEl.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function resetModelForm() {
    document.getElementById("model-config-form").reset();
    document.getElementById("mc-kv-mode").value = "fp8";
    document.getElementById("mc-max-ctx").value = 131072;
    document.getElementById("mc-max-tokens").value = 32768;
    document.getElementById("mc-max-slots").value = 1;
    document.getElementById("mc-weights-gib").value = 20;
    document.getElementById("mc-num-layers").value = 32;
    document.getElementById("mc-num-kv-heads").value = 8;
    document.getElementById("mc-head-dim").value = 128;
    document.getElementById("mc-dflash-gib").value = 0;
    document.getElementById("mc-host-vram-gib").value = 24;
    document.getElementById("mc-rpm-limit").value = 60;
    document.getElementById("mc-tpm-limit").value = 100000;
    document.getElementById("m-idle-timeout").value = 300;
    document.getElementById("m-keep-hot").checked = false;
    document.getElementById("mc-enabled").checked = true;
    recalculateModelResources();
  }

  function formatDriftValue(val) {
    if (val === null || val === undefined || val === "") return "—";
    if (typeof val === "boolean") return val ? "true" : "false";
    if (typeof val === "number") return Number.isInteger(val) ? fmtInt(val) : String(val);
    return String(val);
  }

  function formatObservedMeta(obs) {
    if (!obs || typeof obs !== "object") return "0 workers";
    const workers = Number(obs.worker_count || 0);
    const parts = [fmtInt(workers) + (workers === 1 ? " worker" : " workers")];
    const execSlots = obs.execution_slots ?? obs.total_slots ?? obs.max_concurrent;
    if (execSlots !== undefined && execSlots !== null && Number.isFinite(Number(execSlots))) {
      const qPart =
        obs.max_queue !== undefined && obs.max_queue !== null && Number.isFinite(Number(obs.max_queue))
          ? " / q " + fmtInt(obs.max_queue)
          : "";
      parts.push(fmtInt(execSlots) + " slots" + qPart);
    }
    if (obs.max_seq !== undefined && obs.max_seq !== null && Number.isFinite(Number(obs.max_seq)) && Number(obs.max_seq) > 0) {
      parts.push(fmtInt(obs.max_seq) + " ctx");
    }
    if (obs.kv) {
      parts.push("kv " + String(obs.kv));
    }
    return parts.join(" · ");
  }

  function renderModelsDriftCallout(configDrift, unplannedRows) {
    const callout = document.getElementById("models-drift-callout");
    const titleEl = document.getElementById("models-drift-title");
    const detailEl = document.getElementById("models-drift-detail");
    if (!callout || !titleEl || !detailEl) return;

    const hasDrift = Boolean(configDrift && configDrift.has_drift);
    if (!hasDrift) {
      callout.hidden = true;
      titleEl.textContent = "";
      detailEl.textContent = "";
      return;
    }

    const driftedList = Array.isArray(configDrift.drifted_models) ? configDrift.drifted_models : [];
    const driftedCount = Number.isFinite(Number(configDrift.drifted_count))
      ? Number(configDrift.drifted_count)
      : driftedList.length;
    const unplannedIds = Array.isArray(configDrift.unplanned_models)
      ? configDrift.unplanned_models.map((u) => (typeof u === "string" ? u : u && u.model_id ? u.model_id : "")).filter(Boolean)
      : unplannedRows.map((u) => u.model_id).filter(Boolean);

    const summaryParts = [];
    if (driftedCount > 0) summaryParts.push(fmtInt(driftedCount) + (driftedCount === 1 ? " drifted model" : " drifted models"));
    if (unplannedIds.length > 0) summaryParts.push(fmtInt(unplannedIds.length) + (unplannedIds.length === 1 ? " unplanned model" : " unplanned models"));
    titleEl.textContent = summaryParts.length ? summaryParts.join(" · ") : "Live worker configuration differs from catalog";

    const detailParts = [];
    if (driftedList.length > 0) detailParts.push("Drifted: " + driftedList.join(", "));
    if (unplannedIds.length > 0) detailParts.push("Unplanned: " + unplannedIds.join(", "));
    if (detailParts.length === 0 && Array.isArray(configDrift.items) && configDrift.items.length > 0) {
      detailParts.push(
        configDrift.items
          .map((item) => item.model_id || item.id || "")
          .filter(Boolean)
          .join(", ")
      );
    }
    detailEl.textContent = detailParts.join(" · ");
    callout.hidden = false;
  }

  function buildObservedDriftCell(obs, drift) {
    const hasWorkers = Boolean(obs && (obs.available || Number(obs.worker_count || 0) > 0));
    const driftStatus = drift && drift.status ? String(drift.status).toLowerCase() : "";
    const isUnplanned = driftStatus === "unplanned";
    const isDrifted = !isUnplanned && Boolean(drift && (drift.has_drift || driftStatus === "drifted"));
    const diffs = drift && Array.isArray(drift.diffs) ? drift.diffs : [];
    const fields = drift && Array.isArray(drift.fields) ? drift.fields : [];
    const driftCount = Number.isFinite(Number(drift?.count))
      ? Number(drift.count)
      : diffs.length || fields.length || (isDrifted ? 1 : 0);

    let badgeClass = "badge";
    let statusText = "Not deployed";
    if (isUnplanned) {
      badgeClass = "badge badge-cobalt";
      statusText = "Unplanned";
    } else if (isDrifted) {
      badgeClass = "badge badge-warn";
      statusText = "Drift (" + fmtInt(driftCount) + ")";
    } else if (hasWorkers) {
      badgeClass = "badge badge-ok";
      statusText = "In sync";
    }

    const diffStrings = diffs.map((d) => {
      const f = d.field || "field";
      return `${f}: ${formatDriftValue(d.planned)} → ${formatDriftValue(d.observed)}`;
    });
    let diffSummary = "";
    let diffTitle = "";
    if (isUnplanned) {
      diffSummary = "Observed on workers, missing from catalog";
      diffTitle = diffSummary;
    } else if (isDrifted) {
      if (diffStrings.length > 0) {
        diffTitle = diffStrings.join("; ");
        diffSummary =
          diffStrings.length > 3
            ? diffStrings.slice(0, 3).join("; ") + ` (+${diffStrings.length - 3} more)`
            : diffTitle;
      } else if (fields.length > 0) {
        diffTitle = fields.join(", ");
        diffSummary = diffTitle;
      }
    }

    const obsMetaText = formatObservedMeta(obs);
    return el("td", null, [
      el("div", { className: "model-obs-cell" }, [
        el("div", { className: "model-obs-status" }, [
          el("span", { className: badgeClass, textContent: statusText }),
        ]),
        el("div", { className: "model-obs-meta", textContent: obsMetaText, title: obsMetaText }),
        diffSummary
          ? el("div", { className: "model-drift-diffs", textContent: diffSummary, title: diffTitle })
          : null,
      ]),
    ]);
  }

  function renderModelsTable() {
    const tbody = document.getElementById("models-tbody");
    const badge = document.getElementById("models-count-badge");
    if (!tbody || !badge) return;
    const models = Array.isArray(state.models) ? state.models : [];
    const configDrift = state.configDrift || (state.summary && state.summary.config_drift) || null;
    const observedMap = new Map();
    const observedList = Array.isArray(state.observedModels) && state.observedModels.length
      ? state.observedModels
      : (state.summary && Array.isArray(state.summary.observed_models) ? state.summary.observed_models : []);
    for (const o of observedList) {
      if (o && o.model_id) observedMap.set(o.model_id, o);
    }

    const plannedIds = new Set(models.map((m) => m && m.model_id).filter(Boolean));
    const rawUnplanned =
      Array.isArray(state.unplannedModels) && state.unplannedModels.length
        ? state.unplannedModels
        : state.summary && Array.isArray(state.summary.unplanned_models) && state.summary.unplanned_models.length
          ? state.summary.unplanned_models
          : configDrift && Array.isArray(configDrift.unplanned_models)
            ? configDrift.unplanned_models
            : [];
    const unplannedRows = [];
    const seenUnplanned = new Set();
    for (const entry of rawUnplanned) {
      const mid = typeof entry === "string" ? entry : entry && entry.model_id ? entry.model_id : "";
      if (!mid || plannedIds.has(mid) || seenUnplanned.has(mid)) continue;
      seenUnplanned.add(mid);
      const obs =
        typeof entry === "object" && entry !== null
          ? (entry.observed || entry)
          : (observedMap.get(mid) || { model_id: mid });
      unplannedRows.push({ model_id: mid, observed: obs });
    }

    renderModelsDriftCallout(configDrift, unplannedRows);

    badge.textContent =
      unplannedRows.length > 0
        ? fmtInt(models.length) + " + " + fmtInt(unplannedRows.length) + " unplanned"
        : String(models.length);
    clearNode(tbody);

    if (models.length === 0 && unplannedRows.length === 0) {
      tbody.appendChild(
        el("tr", null, el("td", { colspan: "10", className: "empty-cell", textContent: "No models configured." }))
      );
      return;
    }

    for (const m of models) {
      const keepHot = Boolean(m.keep_hot);
      const enabled = m.enabled !== undefined ? Boolean(m.enabled) : true;
      const modelCell = el("td", { className: "model-id-cell" }, [
        el("span", { className: "model-id-text", textContent: m.model_id || "—" }),
        el("div", { className: "model-meta-row" }, [
          el("span", {
            className: "badge " + (keepHot ? "badge-hot" : "badge-ondemand"),
            textContent: keepHot ? "Pinned" : "On-demand",
          }),
          !enabled
            ? el("span", { className: "badge badge-revoked", textContent: "disabled" })
            : null,
          m.display_name && m.display_name !== m.model_id
            ? el("span", { className: "model-display-sub", textContent: m.display_name })
            : null,
        ]),
      ]);

      const kvBytes = kvBytesForMode(m.kv_mode);
      const estKv =
        m.est_kv_gib !== undefined
          ? Number(m.est_kv_gib)
          : ((2 * Number(m.num_layers || 0) * Number(m.num_kv_heads || 0) * Number(m.head_dim || 0) * Number(m.max_ctx || 0) * kvBytes) / 1073741824) * Number(m.max_slots || 1);
      const weights = Number(m.weights_gib || 0);
      const estTotal =
        m.est_total_vram_gib !== undefined
          ? Number(m.est_total_vram_gib)
          : weights + estKv + Number(m.dflash_gib || 0) + Math.max(0.5, 0.05 * (weights + estKv));

      const obs = m.observed || observedMap.get(m.model_id) || null;
      const drift = m.drift || m.config_drift || null;

      const tr = el("tr", null, [
        modelCell,
        el("td", null, (m.track || "text") + " / " + (m.quant || "—")),
        el("td", null, el("code", { textContent: m.kv_mode || "fp8" })),
        el("td", { className: "num", textContent: fmtInt(m.max_ctx || 0) + " × " + fmtInt(m.max_slots || 1) }),
        el("td", { className: "num", textContent: weights.toFixed(1) + " GiB" }),
        el("td", { className: "num", textContent: estKv.toFixed(2) + " GiB" }),
        el("td", { className: "num", textContent: estTotal.toFixed(2) + " GiB" }),
        el("td", { className: "num", textContent: fmtInt(m.rpm_limit || 0) + " / " + fmtCompact(m.tpm_limit || 0) }),
        buildObservedDriftCell(obs, drift),
        el(
          "td",
          { className: "actions-col" },
          el("div", { className: "row-actions" }, [
            el("button", {
              type: "button",
              className: "btn-outline btn-xs",
              textContent: "Edit",
              onClick: () => populateModelForm(m),
            }),
            el("button", {
              type: "button",
              className: "btn-danger-ghost btn-xs",
              textContent: "Delete",
              onClick: () => confirmDeleteModel(m),
            }),
          ])
        ),
      ]);
      tbody.appendChild(tr);
    }

    for (const u of unplannedRows) {
      const obs = u.observed || {};
      const obsSlots = obs.execution_slots ?? obs.total_slots ?? obs.max_concurrent;
      const obsCtxText =
        obs.max_seq !== undefined && obs.max_seq !== null && Number(obs.max_seq) > 0
          ? fmtInt(obs.max_seq) + " × " + fmtInt(obsSlots || 1)
          : "—";
      const modelCell = el("td", { className: "model-id-cell" }, [
        el("span", { className: "model-id-text", textContent: u.model_id }),
        el("div", { className: "model-meta-row" }, [
          el("span", { className: "badge badge-cobalt", textContent: "Unplanned" }),
          Array.isArray(obs.nodes) && obs.nodes.length > 0
            ? el("span", { className: "model-display-sub", textContent: "Workers: " + obs.nodes.join(", ") })
            : null,
        ]),
      ]);

      const tr = el("tr", { className: "is-unplanned-row" }, [
        modelCell,
        el("td", { className: "muted-cell", textContent: "—" }),
        el("td", null, obs.kv ? el("code", { textContent: String(obs.kv) }) : "—"),
        el("td", { className: "num", textContent: obsCtxText }),
        el("td", { className: "num muted-cell", textContent: "—" }),
        el("td", { className: "num muted-cell", textContent: "—" }),
        el("td", { className: "num muted-cell", textContent: "—" }),
        el("td", { className: "num muted-cell", textContent: "—" }),
        buildObservedDriftCell(obs, { has_drift: true, status: "unplanned", count: 1 }),
        el(
          "td",
          { className: "actions-col" },
          el("div", { className: "row-actions" }, [
            el("button", {
              type: "button",
              className: "btn-outline btn-xs",
              textContent: "Plan",
              onClick: () => {
                const defaults = defaultModelLimits(u.model_id);
                populateModelForm({
                  model_id: u.model_id,
                  kv_mode: obs.kv || "fp8",
                  max_ctx: obs.max_seq || defaults.max_ctx,
                  max_tokens: obs.max_output || defaults.max_tokens,
                  max_slots: obsSlots || defaults.max_slots,
                });
              },
            }),
          ])
        ),
      ]);
      tbody.appendChild(tr);
    }
  }

  async function handleSaveModelConfig(e) {
    e.preventDefault();
    const payload = readModelFormPayload();
    if (!payload.model_id) {
      showToast("Model ID is required.", "error");
      return;
    }
    const btn = document.getElementById("mc-save-btn");
    btn.disabled = true;
    btn.textContent = "Saving…";
    try {
      await apiRequest("POST", "/admin/api/models", payload);
      showToast("Saved model " + payload.model_id + ".", "ok");
      await fetchModels(undefined, true);
      renderModelsTable();
    } catch (err) {
      showToast("Failed to save model: " + err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Save model config";
    }
  }

  function confirmDeleteModel(m) {
    const mid = m.model_id || "";
    openConfirmModal({
      title: "Delete model " + mid + "?",
      body: "Remove this per-model configuration from the gateway?",
      confirmLabel: "Delete model",
      onConfirm: async () => {
        await apiRequest("DELETE", "/admin/api/models/" + encodeURIComponent(mid));
        showToast("Deleted model " + mid + ".", "ok");
        await fetchModels(undefined, true);
        renderModelsTable();
      },
    });
  }

  // --- Admin Identity Badges ---
  function renderAdminSecurityStatus() {
    const sideUser = document.getElementById("sidebar-admin-user");
    const sideEmail = document.getElementById("sidebar-admin-email");
    const sideRole = document.getElementById("sidebar-admin-role");
    const u = state.currentUser;
    if (sideUser) {
      const name = u ? (u.username || u.email || "admin") : "—";
      sideUser.textContent = name;
      sideUser.title = "Manage account & security";
    }
    if (sideEmail) {
      const showEmail = Boolean(u && u.email && u.email !== u.username);
      sideEmail.textContent = showEmail ? u.email : "";
      sideEmail.title = showEmail ? u.email : "";
      sideEmail.hidden = !showEmail;
    }
    if (sideRole) {
      const roleText = u ? (u.role || "admin") : "";
      sideRole.textContent = roleText;
      sideRole.title = roleText;
      sideRole.hidden = !roleText;
    }
    const headerUser = document.getElementById("topbar-admin-badge");
    if (headerUser) {
      headerUser.hidden = !u;
      headerUser.textContent = u ? (u.username || u.email || "admin") : "";
      headerUser.title = "Manage account & security";
    }
  }

  // --- Boot & Event Wiring ---
  let opsCursor = null;
  let opsLoading = false;
  function opsMessage(msg) {
    const opsEl = document.getElementById("ops-status");
    if (opsEl) opsEl.textContent = msg;
    const clusterOpsEl = document.getElementById("cluster-ops-status");
    if (clusterOpsEl) clusterOpsEl.textContent = msg;
  }
  async function refreshWorkerPolicies(silent) {
    const root = document.getElementById("ops-nodes");
    if (!root || !state.authenticated) return;
    try {
      const data = await apiRequest("GET", "/admin/api/operations/overview");
      renderOperationNodes(data);
    } catch (err) {
      if (!silent) opsMessage(err.message || "Failed to load worker policies.");
    }
  }
  function opsEmpty(target, cols, text) {
    target.replaceChildren(el("tr", null, el("td", {colspan: String(cols), className:"empty-cell", textContent:text})));
  }
  async function opsMutation(path, body, button, message) {
    button.disabled = true;
    opsMessage(message);
    try {
      await apiRequest("POST", "/admin/api/operations/" + path, body);
      showToast("Operation completed.", "ok");
      await refreshOperations();
      await fetchCluster(undefined, true);
      renderClusterPanel();
    } catch (err) {
      opsMessage(err.message);
      showToast(err.message, "error");
    } finally { button.disabled = false; }
  }
  function renderOperationNodes(data) {
    const root = document.getElementById("ops-nodes");
    if (!root) return;
    root.replaceChildren();
    if (!data.cluster_supported) {
      root.append(el("p", { className: "muted", textContent: "Standalone server: cluster routing controls are not available." }));
      return;
    }
    const clusterNodes = state.cluster && Array.isArray(state.cluster.nodes) ? state.cluster.nodes : [];
    const clusterMap = new Map(clusterNodes.map((node) => [node.name, node]));
    const live = new Map((data.nodes || []).map((node) => [node.name, node]));
    const names = [...new Set([...live.keys(), ...clusterMap.keys(), ...Object.keys(data.node_policies || {})])].sort();
    if (!names.length) {
      root.append(el("p", { className: "muted", textContent: "No workers registered." }));
      return;
    }
    const privileged = data.role === "super_admin";
    const fmtMib = (raw) => {
      if (raw === undefined || raw === null || !Number.isFinite(Number(raw))) return null;
      const mib = Number(raw);
      return mib >= 1024 ? (mib / 1024).toFixed(1) + " GiB" : Math.round(mib) + " MiB";
    };

    for (const name of names) {
      const liveNode = live.get(name) || null;
      const clusterNode = clusterMap.get(name) || null;
      const n = liveNode && clusterNode ? { ...clusterNode, ...liveNode } : (liveNode || clusterNode);
      const policy = data.node_policies?.[name] || {};
      const hold = Boolean(n?.operator_hold || policy.hold);
      const draining = Boolean(n?.draining);

      const weight = el("input", {
        type: "number",
        min: "1",
        max: "100",
        placeholder: "Worker default",
        value: policy.weight ?? "",
        style: { fontVariantNumeric: "tabular-nums" },
        "aria-label": "Routing weight for " + name,
      });
      const cap = el("input", {
        type: "number",
        min: "1",
        max: "4096",
        placeholder: "Worker default",
        value: policy.concurrency_cap ?? "",
        style: { fontVariantNumeric: "tabular-nums" },
        "aria-label": "Concurrency cap for " + name,
      });
      const memBudget = el("input", {
        type: "number",
        min: "1",
        max: "4096",
        step: "0.5",
        placeholder: "Auto (VRAM+RAM)",
        value: policy.max_memory_gib ?? n?.max_memory_gib ?? "",
        style: { fontVariantNumeric: "tabular-nums" },
        "aria-label": "Max memory budget (GiB) for " + name,
      });
      weight.disabled = cap.disabled = memBudget.disabled = !privileged;

      const save = el("button", { type: "button", className: "btn-primary btn-sm", textContent: "Apply routing policy" });
      const toggle = el("button", { type: "button", className: "btn-outline btn-sm", textContent: hold ? "Resume routing" : "Hold routing" });
      const editBtn = el("button", {
        type: "button",
        className: "btn-outline btn-sm ops-edit-btn",
        textContent: "Edit",
        title: n ? "Edit worker configuration for " + name : "Worker must be registered to edit",
      });
      editBtn.disabled = !n;
      editBtn.addEventListener("click", () => {
        if (n) openNodeModal(n);
      });
      const drainBtn = el("button", {
        type: "button",
        className: "btn-outline btn-sm ops-drain-btn",
        textContent: draining ? "Undrain" : "Drain",
        title: n
          ? (draining ? "Resume accepting new traffic on " + name : "Gracefully drain active requests on " + name)
          : "Worker must be registered to drain",
        dataset: { draining: String(draining) },
      });
      save.disabled = toggle.disabled = !privileged;
      drainBtn.disabled = !n;
      toggle.addEventListener("click", () => opsMutation("node-policy", { node: name, hold: !hold }, toggle, "Updating routing hold…"));
      drainBtn.addEventListener("click", () => {
        const nextDraining = !draining;
        openConfirmModal({
          title: (nextDraining ? "Drain worker " : "Undrain worker ") + name + "?",
          body: nextDraining
            ? "New requests will stop routing to " + name + " while in-flight requests finish gracefully."
            : "Allow new requests to route to " + name + " again.",
          confirmLabel: nextDraining ? "Drain" : "Undrain",
          onConfirm: async () => {
            drainBtn.disabled = true;
            drainBtn.textContent = nextDraining ? "Draining…" : "Undraining…";
            opsMessage((nextDraining ? "Draining worker " : "Undraining worker ") + name + "…");
            try {
              const res = await apiRequest(
                "POST",
                `/admin/api/cluster/nodes/${encodeURIComponent(name)}/drain`,
                { draining: nextDraining }
              );
              const activeReq = res && typeof res.active_requests === "number" ? res.active_requests : null;
              const suffix = nextDraining && activeReq !== null ? ` (${activeReq} active)` : "";
              const doneMsg = nextDraining
                ? `Worker ${name} set to draining${suffix}.`
                : `Worker ${name} undrained.`;
              showToast(doneMsg, "ok");
              opsMessage(doneMsg);
              await fetchCluster(undefined, true);
              renderClusterPanel();
              await refreshWorkerPolicies(true);
            } catch (err) {
              opsMessage(err.message);
              drainBtn.disabled = !n;
              drainBtn.textContent = draining ? "Undrain" : "Drain";
              throw err;
            }
          },
        });
      });
      save.addEventListener("click", () => {
        const w = weight.value === "" ? null : Number(weight.value);
        const c = cap.value === "" ? null : Number(cap.value);
        const m = memBudget.value === "" ? null : Number(memBudget.value);
        if (
          (w !== null && (!Number.isInteger(w) || w < 1 || w > 100)) ||
          (c !== null && (!Number.isInteger(c) || c < 1 || c > 4096)) ||
          (m !== null && (!Number.isFinite(m) || m <= 0 || m > 4096))
        ) {
          return opsMessage("Weight must be 1–100; cap 1–4096; max memory budget > 0–4096 GiB.");
        }
        const patch = { node: name, weight: w, concurrency_cap: c };
        if (m !== null || policy.max_memory_gib !== undefined) patch.max_memory_gib = m;
        opsMutation("node-policy", patch, save, "Saving policy…");
      });

      // Header status & tier & latency
      const tier = n?.tier ? String(n.tier).toLowerCase() : null;
      const tierClass =
        tier === "fast"
          ? "badge-tier-fast"
          : tier === "capacity"
            ? "badge-tier-capacity"
            : "badge-tier-auto";
      const hasRtt =
        n?.last_rtt_ms !== null &&
        n?.last_rtt_ms !== undefined &&
        Number.isFinite(Number(n.last_rtt_ms));
      const rttText = hasRtt ? Math.round(Number(n.last_rtt_ms)) + " ms" : "";

      let statusText = "Offline";
      let statusCls = "badge-offline";
      if (!n) {
        statusText = "Offline";
        statusCls = "badge-offline";
      } else if (hold) {
        statusText = "Held";
        statusCls = "badge-warn";
      } else if (draining) {
        statusText = "Draining";
        statusCls = "badge-warn";
      } else if (n.healthy) {
        statusText = "Ready";
        statusCls = "badge-ok";
      } else {
        statusText = "Offline";
        statusCls = "badge-offline";
      }

      const cooldown = n && n.cooldown && n.cooldown.cooling_down ? n.cooldown : null;
      const cooldownSec = cooldown ? Math.max(0, Math.ceil(Number(cooldown.cooldown_remaining_s || 0))) : 0;
      const cooldownPill = cooldown
        ? el("span", {
            className: "badge badge-warn node-cooldown-pill",
            title:
              [
                cooldown.consecutive_failures ? `${cooldown.consecutive_failures} consecutive failures` : "",
                cooldown.last_error ? String(cooldown.last_error) : "",
              ]
                .filter(Boolean)
                .join(" · ") || "Worker in cooldown",
            textContent: `Cooldown ${cooldownSec}s`,
          })
        : null;
      const resetCooldownBtn = cooldown
        ? el("button", {
            type: "button",
            className: "btn-outline btn-sm ops-cooldown-btn",
            textContent: "Reset Cooldown",
            onClick: (e) => handleClearNodeCooldown(name, e.currentTarget),
          })
        : null;

      // Metric stat strip (5 mini-tiles)
      const activeReqVal = n?.active_requests ?? 0;
      const execSlotsVal = n?.execution_slots ?? n?.effective_concurrency ?? n?.max_concurrent;
      const effSlotsVal = n?.effective_concurrency ?? n?.max_concurrent;
      const slotsMain = execSlotsVal !== undefined && execSlotsVal !== null ? `${activeReqVal} / ${execSlotsVal}` : `${activeReqVal} / —`;
      const slotsSub = effSlotsVal !== undefined && effSlotsVal !== null ? `${effSlotsVal} eff` : "—";

      const qDepth = n?.queue_depth ?? 0;
      const qMax = n?.max_queue;
      const queueMain = qMax !== undefined && qMax !== null ? `${qDepth} / ${qMax}` : `${qDepth}`;
      const queueSub = qMax !== undefined && qMax !== null ? "depth / cap" : "queued";

      const vramFree = fmtMib(n?.vram_free_mib);
      const ramAvail = fmtMib(n?.ram_available_mib);
      const memMain = vramFree && ramAvail ? `${vramFree} / ${ramAvail}` : (vramFree || ramAvail || "—");
      const effMemBudget = policy.max_memory_gib ?? n?.max_memory_gib;
      const hasBudget = effMemBudget !== undefined && effMemBudget !== null && Number.isFinite(Number(effMemBudget)) && Number(effMemBudget) > 0;
      const memSub = hasBudget ? `budget ${Number(effMemBudget).toFixed(1)} GiB` : "Auto budget";

      const tpsVal = n?.avg_tps !== undefined && n?.avg_tps !== null && Number.isFinite(Number(n.avg_tps))
        ? `${Number(n.avg_tps).toFixed(1)} tok/s`
        : "0.0 tok/s";
      const cacheRaw = n?.cache_hit_rate;
      const cachePct = cacheRaw !== undefined && cacheRaw !== null && Number.isFinite(Number(cacheRaw))
        ? Math.round(Number(cacheRaw) <= 1 ? Number(cacheRaw) * 100 : Number(cacheRaw))
        : 0;
      const perfSub = `${cachePct}% cache`;

      const effWeight = n?.effective_weight ?? policy.weight ?? n?.weight ?? 1;
      const weightSub = policy.weight !== undefined && policy.weight !== null ? "override" : "default";

      const makeTile = (label, val, sub) =>
        el("div", { className: "ops-metric-tile" }, [
          el("span", { className: "ops-metric-label", textContent: label }),
          el("strong", { className: "ops-metric-val", textContent: val }),
          el("span", { className: "ops-metric-sub", textContent: sub }),
        ]);

      const metricsStrip = el("div", { className: "ops-node-metrics" }, [
        makeTile("Active / Slots", slotsMain, slotsSub),
        makeTile("Queue", queueMain, queueSub),
        makeTile("Memory / Budget", memMain, memSub),
        makeTile("Perf / Cache", tpsVal, perfSub),
        makeTile("Weight", String(effWeight), weightSub),
      ]);

      // Loaded Models row
      const modelChips = [];
      if (n?.model_slots && typeof n.model_slots === "object" && !Array.isArray(n.model_slots)) {
        for (const [mid, s] of Object.entries(n.model_slots)) {
          const val = typeof s === "object" && s !== null ? (s.execution_slots ?? s.slots ?? s.total_slots) : s;
          const slotLabel =
            val !== undefined && val !== null && Number.isFinite(Number(val))
              ? `${Number(val)} ${Number(val) === 1 ? "slot" : "slots"}`
              : null;
          modelChips.push(
            el("span", { className: "ops-model-chip" }, [
              el("span", { className: "ops-model-chip-id", textContent: mid }),
              slotLabel ? el("span", { className: "ops-model-chip-slots", textContent: slotLabel }) : null,
            ])
          );
        }
      } else if (Array.isArray(n?.models) && n.models.length > 0) {
        for (const mEntry of n.models) {
          const mid = typeof mEntry === "string" ? mEntry : (mEntry && (mEntry.id || mEntry.model_id));
          if (!mid) continue;
          modelChips.push(
            el("span", { className: "ops-model-chip" }, [
              el("span", { className: "ops-model-chip-id", textContent: mid }),
            ])
          );
        }
      }

      const modelsRow = el("div", { className: "ops-node-models" }, [
        el("span", { className: "ops-models-label", textContent: "Loaded models" }),
        el(
          "div",
          { className: "ops-model-chips" },
          modelChips.length > 0
            ? modelChips
            : [el("span", { className: "ops-models-empty", textContent: "No loaded models reported" })]
        ),
      ]);

      root.append(
        el("article", { className: "ops-node" }, [
          el("div", { className: "ops-node-head" }, [
            el("div", { className: "ops-node-ident" }, [
              el("div", { className: "ops-node-title-row" }, [
                el("h4", { textContent: name }),
                tier ? el("span", { className: "badge " + tierClass, textContent: tier }) : null,
              ]),
              el("p", {
                className: "muted ops-node-endpoint",
                textContent: n?.url || "Waiting for worker registration",
                title: n?.url || "",
              }),
            ]),
            el("div", { className: "ops-node-status-wrap" }, [
              cooldownPill,
              rttText ? el("span", { className: "ops-node-rtt mono-meta", textContent: rttText }) : null,
              el("span", { className: "badge " + statusCls, textContent: statusText }),
            ]),
          ]),
          metricsStrip,
          modelsRow,
          el("div", { className: "ops-node-inputs" }, [
            el("label", { className: "ops-node-field" }, [el("span", { textContent: "Weight" }), weight]),
            el("label", { className: "ops-node-field" }, [el("span", { textContent: "Gateway slot cap" }), cap]),
            el("label", { className: "ops-node-field" }, [el("span", { textContent: "Max memory budget (GiB)" }), memBudget]),
          ]),
          el("div", { className: "ops-node-actions" }, [save, editBtn, toggle, drainBtn, resetCooldownBtn]),
        ])
      );
    }
  }
  function renderOpsSessions(rows) {
    const root=document.getElementById("ops-sessions");
    if (!rows.length) { opsEmpty(root,4,"No active sessions.");return; }
    root.replaceChildren();
    for (const session of rows) {
      const one=el("button",{type:"button",className:"btn-outline btn-xs",textContent:"Revoke"});
      const all=el("button",{type:"button",className:"btn-danger-ghost btn-xs",textContent:"Revoke account sessions"});
      one.addEventListener("click",()=>{if(window.confirm("Revoke this session?"))opsMutation("sessions/revoke",{id:session.id},one,"Revoking session…");});
      all.addEventListener("click",()=>{if(window.confirm("Sign out every session for "+session.username+"?"))opsMutation("sessions/revoke-user",{user_id:session.user_id},all,"Revoking account sessions…");});
      root.append(el("tr",null,[el("td",{textContent:session.username}),el("td",{textContent:session.role}),el("td",{textContent:new Date(session.expires_at*1000).toLocaleString()}),el("td",null,el("div",{className:"row-actions"},[one,all]))]));
    }
  }
  async function loadOpsAudit(older=false) {
    const root=document.getElementById("ops-audit"), next=document.getElementById("ops-older");
    const data=await apiRequest("GET","/admin/api/operations/audit?limit=100"+(older&&opsCursor?"&before="+opsCursor:""));
    const rows=data.events||[];
    if (!older) root.replaceChildren();
    if (!rows.length&&!older) {opsEmpty(root,4,"No operator events recorded yet.");}
    for (const event of rows) root.append(el("tr",null,[el("td",{textContent:new Date(event.timestamp*1000).toLocaleString()}),el("td",{textContent:event.actor_name}),el("td",{className:"mono",textContent:event.method+" "+event.route}),el("td",{textContent:String(event.status)})]));
    opsCursor=data.next_before; next.disabled=!opsCursor||rows.length<100;
  }
  function formatAuditTimestamp(raw) {
    const d = parseTimestamp(raw);
    if (!d) return raw ? String(raw) : "—";
    const pad = (v) => String(v).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }
  function formatAuditDetail(val) {
    if (val === null || val === undefined || val === "") return "—";
    if (typeof val === "object") {
      try {
        return JSON.stringify(val);
      } catch {
        return String(val);
      }
    }
    return String(val);
  }
  async function loadRecentAuditEvents() {
    const section = document.getElementById("recent-audit-section");
    const tbody = document.getElementById("recent-audit-tbody");
    const refreshBtn = document.getElementById("recent-audit-refresh");
    if (!section || !tbody) return;
    if (refreshBtn) refreshBtn.disabled = true;
    try {
      const data = await apiRequest("GET", "/admin/api/audit?limit=25");
      section.hidden = false;
      const rows = Array.isArray(data)
        ? data
        : (data && (data.events || data.items || data.audit || [])) || [];
      if (!rows.length) {
        opsEmpty(tbody, 5, "No recent audit events.");
        return;
      }
      tbody.replaceChildren();
      for (const ev of rows) {
        const tsRaw = ev.timestamp ?? ev.ts ?? ev.created_at ?? ev.time;
        const tsText = formatAuditTimestamp(tsRaw);
        const tsDate = parseTimestamp(tsRaw);
        const actor = ev.actor ?? ev.actor_name ?? ev.user ?? ev.username ?? "—";
        const action = ev.action ?? (ev.method && ev.route ? `${ev.method} ${ev.route}` : ev.event ?? "—");
        const target = ev.target ?? ev.resource ?? ev.node ?? ev.route ?? "—";
        const detail = ev.detail !== undefined
          ? formatAuditDetail(ev.detail)
          : ev.message !== undefined
            ? formatAuditDetail(ev.message)
            : ev.summary !== undefined
              ? formatAuditDetail(ev.summary)
              : ev.status !== undefined
                ? `HTTP ${ev.status}`
                : "—";
        tbody.append(el("tr", null, [
          el("td", { className: "audit-ts", textContent: tsText, title: tsDate ? tsDate.toLocaleString() : "" }),
          el("td", { textContent: String(actor) }),
          el("td", { className: "audit-action", textContent: String(action) }),
          el("td", { className: "mono-cell", textContent: String(target) }),
          el("td", { className: "audit-detail", textContent: detail }),
        ]));
      }
    } catch (err) {
      if (err && (err.status === 404 || err.status === 405 || err.status === 501)) {
        section.hidden = true;
      } else if (err && (err.status === 401 || err.status === 403)) {
        section.hidden = false;
        opsEmpty(tbody, 5, "Administrator access required.");
      } else {
        section.hidden = false;
        opsEmpty(tbody, 5, "Audit feed unavailable.");
      }
    } finally {
      if (refreshBtn) refreshBtn.disabled = false;
    }
  }
  async function loadRoutingGroups() {
    const section = document.getElementById("ops-routing-groups-section");
    const tbody = document.getElementById("routing-groups-tbody");
    const refreshBtn = document.getElementById("ops-groups-refresh");
    if (!section || !tbody) return;
    if (refreshBtn) refreshBtn.disabled = true;
    try {
      const data = await apiRequest("GET", "/admin/api/routing/groups");
      section.hidden = false;
      const rawGroups = data && typeof data === "object" ? data.groups : null;
      const entries = rawGroups && typeof rawGroups === "object" && !Array.isArray(rawGroups)
        ? Object.entries(rawGroups)
        : [];
      state.routingGroupNames = entries.map(([name]) => name);
      renderKeyPolicyModelsPicker();
      if (!entries.length) {
        opsEmpty(tbody, 5, "No routing groups configured.");
        return;
      }
      tbody.replaceChildren();
      entries.sort(([a], [b]) => a.localeCompare(b));
      for (const [name, cfg] of entries) {
        const members = Array.isArray(cfg?.members) ? cfg.members.map(String) : [];
        const strategy = cfg?.strategy || "priority";
        const desc = cfg?.description || "—";
        const editBtn = el("button", {
          type: "button",
          className: "btn-outline btn-xs",
          textContent: "Edit",
          onClick: () => {
            const nameEl = document.getElementById("rg-name-input");
            const membersEl = document.getElementById("rg-members-input");
            const stratEl = document.getElementById("rg-strategy-select");
            const descEl = document.getElementById("rg-description-input");
            if (nameEl) nameEl.value = name;
            if (membersEl) membersEl.value = members.join(", ");
            if (stratEl) stratEl.value = strategy === "round_robin" ? "round_robin" : "priority";
            if (descEl) descEl.value = cfg?.description || "";
            if (nameEl) nameEl.focus();
          },
        });
        const delBtn = el("button", {
          type: "button",
          className: "btn-danger-ghost btn-xs",
          textContent: "Delete",
          onClick: async (e) => {
            const btn = e.currentTarget;
            btn.disabled = true;
            try {
              await apiRequest("DELETE", "/admin/api/routing/groups/" + encodeURIComponent(name));
              showToast("Deleted routing group " + name + ".", "ok");
              await loadRoutingGroups();
            } catch (err) {
              showToast("Failed to delete group: " + err.message, "error");
              btn.disabled = false;
            }
          },
        });
        tbody.append(el("tr", null, [
          el("td", { className: "mono-cell", textContent: name }),
          el("td", null, el("span", { className: "badge", textContent: strategy })),
          el("td", { className: "mono-cell", textContent: members.length ? members.join(", ") : "—" }),
          el("td", { className: "muted-cell", textContent: desc }),
          el("td", { className: "actions-col" }, el("div", { className: "row-actions" }, [editBtn, delBtn])),
        ]));
      }
    } catch (err) {
      if (err && (err.status === 404 || err.status === 405 || err.status === 501)) {
        section.hidden = true;
      } else if (err && (err.status === 401 || err.status === 403)) {
        section.hidden = false;
        opsEmpty(tbody, 5, "Administrator access required.");
      } else {
        section.hidden = false;
        opsEmpty(tbody, 5, "Routing groups unavailable.");
      }
    } finally {
      if (refreshBtn) refreshBtn.disabled = false;
    }
  }

  async function handleSaveRoutingGroup(e) {
    e.preventDefault();
    const nameEl = document.getElementById("rg-name-input");
    const membersEl = document.getElementById("rg-members-input");
    const stratEl = document.getElementById("rg-strategy-select");
    const descEl = document.getElementById("rg-description-input");
    const submitBtn = document.getElementById("rg-submit-btn");
    if (!nameEl || !membersEl || !stratEl) return;

    const name = nameEl.value.trim();
    const members = membersEl.value
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const strategy = stratEl.value || "priority";
    const description = descEl ? descEl.value.trim() : "";

    if (!name) {
      showToast("Enter a group name (e.g. group/default).", "error");
      nameEl.focus();
      return;
    }
    if (!members.length) {
      showToast("Enter at least one member model.", "error");
      membersEl.focus();
      return;
    }

    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = "Saving…";
    }
    try {
      await apiRequest("POST", "/admin/api/routing/groups", {
        name,
        members,
        strategy,
        description,
      });
      nameEl.value = "";
      membersEl.value = "";
      if (descEl) descEl.value = "";
      showToast("Saved routing group " + name + ".", "ok");
      await loadRoutingGroups();
    } catch (err) {
      showToast("Failed to save routing group: " + err.message, "error");
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = "Save Group";
      }
    }
  }

  async function loadRoutingDecisions() {
    const section = document.getElementById("ops-routing-inspector-section");
    const tbody = document.getElementById("routing-decisions-tbody");
    const refreshBtn = document.getElementById("ops-decisions-refresh");
    if (!section || !tbody) return;
    if (refreshBtn) refreshBtn.disabled = true;
    try {
      const data = await apiRequest("GET", "/admin/api/routing/decisions");
      section.hidden = false;
      const rows = data && Array.isArray(data.decisions) ? data.decisions : [];
      if (!rows.length) {
        opsEmpty(tbody, 5, "No recent routing decisions.");
        return;
      }
      tbody.replaceChildren();
      for (const d of rows) {
        const tsText = formatAuditTimestamp(d.ts);
        const tsDate = parseTimestamp(d.ts);
        const reqModel = d.requested_model || "—";
        const resModel = d.resolved_model || "";
        const modelChildren = resModel && resModel !== reqModel
          ? [
              el("span", { className: "mono-cell", textContent: reqModel }),
              el("span", { className: "routing-decision-arrow", textContent: "→" }),
              el("span", { className: "mono-cell", textContent: resModel }),
            ]
          : [el("span", { className: "mono-cell", textContent: reqModel })];
        if (d.group) {
          modelChildren.push(el("div", { className: "user-cell-sub", textContent: "group: " + d.group }));
        }

        const nodeChildren = [el("span", { className: "mono-cell", textContent: d.selected_node || "—" })];
        if (d.tier) {
          nodeChildren.push(el("span", { className: "badge", textContent: String(d.tier) }));
        }

        const flagNodes = [];
        if (d.reason) {
          flagNodes.push(el("span", { className: "audit-detail", textContent: String(d.reason) }));
        }
        if (d.sticky_hit) {
          flagNodes.push(el("span", { className: "badge badge-cobalt", textContent: "sticky" }));
        }
        if (Number(d.fallback_index) > 0) {
          flagNodes.push(el("span", { className: "badge badge-warn", textContent: `fallback #${Number(d.fallback_index)}` }));
        }
        if (!flagNodes.length) {
          flagNodes.push(el("span", { className: "muted-cell", textContent: "—" }));
        }

        const rawStatus = d.status !== undefined && d.status !== null ? String(d.status) : "—";
        const statusNum = Number(d.status);
        const statusLower = rawStatus.toLowerCase();
        const statusCls =
          statusLower === "ok" || statusLower === "success" || (Number.isFinite(statusNum) && statusNum >= 200 && statusNum < 300)
            ? "badge badge-ok"
            : statusLower === "error" || statusLower === "failed" || (Number.isFinite(statusNum) && statusNum >= 400)
              ? "badge badge-danger"
              : "badge";
        const hasLat = d.latency_ms !== undefined && d.latency_ms !== null && Number.isFinite(Number(d.latency_ms));
        const latText = hasLat ? `${Math.round(Number(d.latency_ms))} ms` : null;

        tbody.append(el("tr", null, [
          el("td", { className: "audit-ts", textContent: tsText, title: tsDate ? tsDate.toLocaleString() : "" }),
          el("td", null, modelChildren),
          el("td", null, el("div", { className: "routing-flags" }, nodeChildren)),
          el("td", null, el("div", { className: "routing-flags" }, flagNodes)),
          el("td", null, el("div", { className: "routing-status-cell" }, [
            el("span", { className: statusCls, textContent: rawStatus }),
            latText ? el("span", { className: "mono-meta", textContent: latText }) : null,
          ])),
        ]));
      }
    } catch (err) {
      if (err && (err.status === 404 || err.status === 405 || err.status === 501)) {
        section.hidden = true;
      } else if (err && (err.status === 401 || err.status === 403)) {
        section.hidden = false;
        opsEmpty(tbody, 5, "Administrator access required.");
      } else {
        section.hidden = false;
        opsEmpty(tbody, 5, "Routing inspector unavailable.");
      }
    } finally {
      if (refreshBtn) refreshBtn.disabled = false;
    }
  }

  async function refreshOperations() {
    if (opsLoading) return;
    opsLoading=true;
    opsMessage("Refreshing…");
    try {
      const data=await apiRequest("GET","/admin/api/operations/overview");
      renderOperationNodes(data);
      const privileged=data.role==="super_admin";
      document.getElementById("ops-export").disabled=!privileged;
      document.getElementById("ops-older").disabled=!privileged;
      if (privileged) {
        const sessions=await apiRequest("GET","/admin/api/operations/sessions");
        renderOpsSessions(sessions.sessions||[]);
        await loadOpsAudit();
      } else {
        opsEmpty(document.getElementById("ops-sessions"),4,"Super-admin access required.");
        opsEmpty(document.getElementById("ops-audit"),4,"Super-admin access required.");
      }
      await Promise.all([
        loadRoutingGroups(),
        loadRoutingDecisions(),
        loadRecentAuditEvents(),
      ]);
      opsMessage("Last refreshed "+new Date().toLocaleTimeString()+".");
    } catch(err) { opsMessage(err.message); }
    finally {opsLoading=false;}
  }
  function initOperations() {
    document.getElementById("ops-refresh").addEventListener("click",refreshOperations);
    const groupsRefresh = document.getElementById("ops-groups-refresh");
    if (groupsRefresh) groupsRefresh.addEventListener("click", () => loadRoutingGroups());
    const groupForm = document.getElementById("routing-group-form");
    if (groupForm) groupForm.addEventListener("submit", handleSaveRoutingGroup);
    const decisionsRefresh = document.getElementById("ops-decisions-refresh");
    if (decisionsRefresh) decisionsRefresh.addEventListener("click", () => loadRoutingDecisions());
    const recentAuditRefresh = document.getElementById("recent-audit-refresh");
    if (recentAuditRefresh) recentAuditRefresh.addEventListener("click", () => loadRecentAuditEvents());
    document.getElementById("ops-older").addEventListener("click",()=>loadOpsAudit(true).catch(e=>opsMessage(e.message)));
    document.getElementById("ops-export").addEventListener("click",async()=>{
      try {
        const data=await apiRequest("GET","/admin/api/operations/export");
        const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
        const link=el("a",{href:url,download:"zako-operations-"+new Date().toISOString().slice(0,10)+".json"});
        document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
        showToast("Snapshot exported. Keep account and usage data private.","ok");
      } catch(err) {opsMessage(err.message);}
    });
  }

  function init() {
    const shell = document.querySelector(".dash-shell");
    const sidebarToggle = document.getElementById("desktop-sidebar-toggle");
    if (shell && sidebarToggle) {
      const key = "zako.sidebar."+'admin';
      const apply = value => {shell.classList.toggle("sidebar-collapsed",value);sidebarToggle.setAttribute("aria-expanded",String(!value));sidebarToggle.setAttribute("aria-label",value?"Expand sidebar":"Collapse sidebar");};
      try {apply(localStorage.getItem(key)==="1");} catch {}
      sidebarToggle.addEventListener("click",()=>{const next=!shell.classList.contains("sidebar-collapsed");apply(next);try{localStorage.setItem(key,next?"1":"0")}catch{}});
      document.querySelectorAll(".side-link").forEach(link=>{if(!link.title)link.title=link.textContent.trim();});
    }
    initOperations();
    const endpoint = document.getElementById("gateway-base-url");
    if (endpoint) endpoint.textContent = window.location.origin + "/v1";
    const copyEndpoint = document.getElementById("copy-gateway-url");
    if (copyEndpoint) copyEndpoint.addEventListener("click", async () => {
      const ok = await copyText(endpoint.textContent);
      showToast(ok ? "Base URL copied." : "Select and copy the URL manually.", ok ? "ok" : "error");
    });
    updateThemeButtons();

    // 3-state theme controls (auth-gate radios + user-menu icon buttons) + cross-tab sync
    document.querySelectorAll("[data-theme-group]").forEach((group) => {
      group.addEventListener("change", (ev) => {
        if (ev.target && ev.target.matches("input[type='radio']")) {
          applyTheme(ev.target.value, true);
        }
      });
    });
    document.querySelectorAll("[data-theme-buttons] [data-theme-value]").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyTheme(btn.dataset.themeValue, true);
      });
    });
    window.addEventListener("storage", (e) => {
      if (e.key === THEME_KEY || e.key === null) {
        applyTheme(e.key === null ? "system" : e.newValue, false);
      }
    });

    // Header User Menu Dropdown
    const userMenu = document.getElementById("user-menu");
    const userMenuTrigger = document.getElementById("user-menu-trigger");
    const userMenuDropdown = document.getElementById("user-menu-dropdown");
    const closeUserMenu = (restoreFocus) => {
      if (!userMenu || !userMenuTrigger || !userMenuDropdown || userMenuDropdown.hidden) return;
      userMenuDropdown.hidden = true;
      userMenu.classList.remove("is-open");
      userMenuTrigger.setAttribute("aria-expanded", "false");
      if (restoreFocus) userMenuTrigger.focus();
    };
    const openUserMenu = () => {
      if (!userMenu || !userMenuTrigger || !userMenuDropdown) return;
      userMenuDropdown.hidden = false;
      userMenu.classList.add("is-open");
      userMenuTrigger.setAttribute("aria-expanded", "true");
    };
    if (userMenuTrigger && userMenuDropdown) {
      userMenuTrigger.addEventListener("click", (e) => {
        e.stopPropagation();
        if (userMenuDropdown.hidden) openUserMenu();
        else closeUserMenu(false);
      });
      document.addEventListener("click", (e) => {
        if (userMenu && !userMenu.contains(e.target)) closeUserMenu(false);
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !userMenuDropdown.hidden) {
          e.stopPropagation();
          closeUserMenu(true);
        }
      });
    }

    // LiteLLM-style tabbed sidebar navigation + hash routing
    const sideLinks = Array.from(document.querySelectorAll(".sidebar-nav .side-link[data-view]"));
    sideLinks.forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        setActiveView(a.dataset.view, { updateHash: true, scrollTop: true });
      });
    });
    window.addEventListener("hashchange", () => {
      setActiveView(resolveViewFromHash(window.location.hash), { updateHash: false });
    });
    setActiveView(resolveViewFromHash(window.location.hash), { updateHash: false });

    document.getElementById("auto-refresh-toggle").addEventListener("click", () => {
      state.autoRefresh = !state.autoRefresh;
      syncAutoRefresh();
    });

    document.getElementById("refresh-btn").addEventListener("click", () => {
      refreshSummary(false);
      fetchSystemResources(true);
    });

    document.getElementById("sign-out-btn").addEventListener("click", () => {
      closeUserMenu(false);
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
    const usersSearchEl = document.getElementById("users-search");
    if (usersSearchEl) usersSearchEl.addEventListener("input", renderUsersTable);
    document.getElementById("new-user-btn").addEventListener("click", () => openUserModal(null));
    document.getElementById("user-modal-close").addEventListener("click", closeUserModal);
    document.getElementById("user-modal-cancel").addEventListener("click", closeUserModal);
    document.getElementById("user-modal-form").addEventListener("submit", handleUserModalSubmit);
    document.getElementById("user-modal-overlay").addEventListener("click", (e) => {
      if (e.target === e.currentTarget) closeUserModal();
    });

    // Keys panel
    const keysSearchEl = document.getElementById("keys-search");
    if (keysSearchEl) keysSearchEl.addEventListener("input", renderKeysTable);
    document.getElementById("keys-user-filter").addEventListener("change", renderKeysTable);
    document.getElementById("create-key-form").addEventListener("submit", handleCreateKey);
    document.getElementById("key-reveal-copy").addEventListener("click", copyRevealedKey);
    document.getElementById("key-reveal-dismiss").addEventListener("click", hideKeyRevealBanner);

    // Cluster panel & worker edit modal
    document.getElementById("probe-cluster-btn").addEventListener("click", handleProbeCluster);
    document.getElementById("add-node-form").addEventListener("submit", handleAddNode);
    const nodeModalClose = document.getElementById("node-modal-close");
    const nodeModalCancel = document.getElementById("node-modal-cancel");
    const nodeModalForm = document.getElementById("node-modal-form");
    const nodeModalOverlay = document.getElementById("node-modal-overlay");
    if (nodeModalClose) nodeModalClose.addEventListener("click", closeNodeModal);
    if (nodeModalCancel) nodeModalCancel.addEventListener("click", closeNodeModal);
    if (nodeModalForm) nodeModalForm.addEventListener("submit", handleNodeModalSubmit);
    if (nodeModalOverlay) {
      nodeModalOverlay.addEventListener("click", (e) => {
        if (e.target === e.currentTarget) closeNodeModal();
      });
    }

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
        } else if (nodeModalOverlay && !nodeModalOverlay.hidden) {
          closeNodeModal();
        } else if (!document.getElementById("user-modal-overlay").hidden) {
          closeUserModal();
        }
      }
    });

    // Mobile sidebar drawer
    const mobileToggle = document.getElementById("mobile-nav-toggle");
    const sidebarClose = document.getElementById("sidebar-close-btn");
    const sidebarBackdrop = document.getElementById("sidebar-backdrop");
    if (mobileToggle) {
      mobileToggle.addEventListener("click", () => {
        const sb = document.getElementById("dash-sidebar");
        if (sb && sb.classList.contains("is-open")) closeMobileSidebar();
        else openMobileSidebar();
      });
    }
    if (sidebarClose) sidebarClose.addEventListener("click", closeMobileSidebar);
    if (sidebarBackdrop) sidebarBackdrop.addEventListener("click", closeMobileSidebar);

    // Overview quick jump links
    document.querySelectorAll("[data-jump-view]").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        setActiveView(link.dataset.jumpView, { updateHash: true, scrollTop: true });
      });
    });

    // Realtime system resources Live/Pause toggles + tab visibility resume
    document.querySelectorAll("[data-sysres-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sysResLive = !state.sysResLive;
        syncSysResPolling();
        if (state.sysResLive) fetchSystemResources(true);
      });
    });
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible" && state.authenticated && state.sysResLive) {
        fetchSystemResources(true);
      }
    });

    const loginForm = document.getElementById("auth-login-form");

    if (loginForm) {
      loginForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const errEl = document.getElementById("admin-login-error");
        const submitBtn = document.getElementById("admin-login-submit");
        errEl.hidden = true;
        const identifier = document.getElementById("admin-login-id").value.trim();
        const password = document.getElementById("admin-login-pw").value;
        const totpCode = document.getElementById("admin-login-totp").value.trim();
        const payload = { identifier, password };
        if (totpCode) payload.totp_code = totpCode;

        submitBtn.disabled = true;
        submitBtn.textContent = "Signing in…";
        try {
          const loginRes = await apiRequest("POST", "/auth/login", payload, "");
          document.getElementById("admin-login-totp").value = "";
          document.getElementById("admin-login-totp-wrap").hidden = true;
          document.getElementById("admin-login-totp-wrap").classList.remove("is-required-highlight");
          if (loginRes && loginRes.must_change_password) {
            document.getElementById("auth-gate").hidden = true;
            document.getElementById("dashboard").hidden = true;
            const fpwGate = document.getElementById("admin-force-pw");
            const curInput = document.getElementById("admin-fpw-current");
            if (curInput) curInput.value = password;
            if (fpwGate) fpwGate.hidden = false;
            const newInput = document.getElementById("admin-fpw-new");
            if (newInput) newInput.focus();
            return;
          }
          await verifySessionAndEnter(false);
        } catch (err) {
          if (err.code === "totp_required") {
            document.getElementById("admin-login-totp-wrap").hidden = false; document.getElementById("admin-login-totp-wrap").classList.add("is-required-highlight");
            errEl.textContent = err.message || "Enter your 6-digit 2FA code.";
            errEl.hidden = false;
            document.getElementById("admin-login-totp").focus();
          } else {
            errEl.textContent = err.message || "Sign in failed.";
            errEl.hidden = false;
          }
        } finally {
          submitBtn.disabled = false;
          submitBtn.textContent = "Sign in";
        }
      });
    }


    const adminFpwForm = document.getElementById("admin-fpw-form");
    if (adminFpwForm) {
      adminFpwForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const errEl = document.getElementById("admin-fpw-error");
        const btn = document.getElementById("admin-fpw-submit");
        errEl.hidden = true;
        const cur = document.getElementById("admin-fpw-current").value;
        const nw = document.getElementById("admin-fpw-new").value;
        const cf = document.getElementById("admin-fpw-confirm").value;
        if (nw.length < 6) {
          errEl.textContent = "New password must be at least 6 characters.";
          errEl.hidden = false;
          return;
        }
        if (nw !== cf) {
          errEl.textContent = "Passwords do not match.";
          errEl.hidden = false;
          return;
        }
        btn.disabled = true;
        try {
          await apiRequest("POST", "/auth/password", { current_password: cur, new_password: nw }, "");
          document.getElementById("admin-fpw-current").value = "";
          document.getElementById("admin-fpw-new").value = "";
          document.getElementById("admin-fpw-confirm").value = "";
          document.getElementById("admin-force-pw").hidden = true;
          await verifySessionAndEnter(false);
        } catch (err) {
          errEl.textContent = err.message || "Failed to update password.";
          errEl.hidden = false;
        } finally {
          btn.disabled = false;
        }
      });
    }

    // Models panel & live resource calculator
    const modelForm = document.getElementById("model-config-form");
    if (modelForm) {
      modelForm.addEventListener("input", recalculateModelResources);
      modelForm.addEventListener("change", recalculateModelResources);
      modelForm.addEventListener("submit", handleSaveModelConfig);
      recalculateModelResources();
    }
    const mcResetBtn = document.getElementById("mc-reset-btn");
    if (mcResetBtn) mcResetBtn.addEventListener("click", () => { document.getElementById("model-editor").open = true; });
    if (mcResetBtn) mcResetBtn.addEventListener("click", resetModelForm);
    const mcPresetQwen4 = document.getElementById("mc-preset-qwen4");
    if (mcPresetQwen4) mcPresetQwen4.addEventListener("click", () => applyModelPreset("qwen4"));
    const mcPresetGemma4 = document.getElementById("mc-preset-gemma4");
    if (mcPresetGemma4) mcPresetGemma4.addEventListener("click", () => applyModelPreset("gemma4"));

    // Living Notebook custom selects & allowed-models picker
    enhanceAllSelects(document);
    wireKeyPolicyModelsPicker();

    // Session-only authentication (username/password + TOTP)
    writeStorage("sessionStorage", SESSION_KEY, null);
    verifySessionAndEnter(true).then((ok) => {
      if (!ok && !document.getElementById("session-check").hidden) showAuthGate("");
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
