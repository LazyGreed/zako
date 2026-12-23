(() => {
  "use strict";
  const Z = (window.ZakoAdmin = window.ZakoAdmin || { _loaded: {} });
  if (Z._loaded.core) return;
  Z._loaded.core = true;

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
    requests: "Requests",
    leaderboard: "Leaderboard",
    "pi-setup": "Pi Setup",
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
    clusters: "cluster",
    clusteres: "cluster",
    requests: "requests",
    traffic: "requests",
    logs: "requests",
    leaderboard: "leaderboard",
    ranks: "leaderboard",
    top: "leaderboard",
    "pi-setup": "pi-setup",
    pi: "pi-setup",
    "panel-cluster": "cluster",
    resources: "cluster",
    nodes: "cluster",
    policy: "policy",
    settings: "policy",
    "panel-settings": "policy",
    operations: "operations",
    "panel-operations": "operations",
  };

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

  const initialTheme = readStorage("localStorage", THEME_KEY) || document.documentElement.dataset.theme || "system";
  document.documentElement.dataset.theme = VALID_THEMES.includes(initialTheme) ? initialTheme : "system";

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

  function parseAllowedModelsInput(raw) {
    if (Array.isArray(raw)) {
      const cleaned = raw.map((s) => String(s || "").trim()).filter(Boolean);
      return cleaned.length ? cleaned : ["*"];
    }
    const trimmed = String(raw || "").trim();
    if (!trimmed || trimmed === "*") return ["*"];
    if (trimmed.startsWith("[")) {
      try {
        const parsed = JSON.parse(trimmed);
        if (Array.isArray(parsed)) {
          const cleaned = parsed.map((s) => String(s || "").trim()).filter(Boolean);
          return cleaned.length ? cleaned : ["*"];
        }
      } catch {
        // Fall through to comma-separated parsing.
      }
    }
    const parts = trimmed
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    return parts.length ? parts : ["*"];
  }

  function normalizeAllowedModels(val) {
    const parsed = parseAllowedModelsInput(val);
    if (!parsed.length || parsed.includes("*")) return "*";
    return parsed.join(", ");
  }

  function parseOptionalPositiveInt(raw) {
    const trimmed = String(raw || "").trim();
    if (trimmed === "") return null;
    const n = Number(trimmed);
    if (!Number.isInteger(n) || n < 1) return NaN;
    return n;
  }

  function fallbackCopyText(text) {
    const prev = document.activeElement;
    const field = document.createElement("textarea");
    field.value = text;
    field.setAttribute("aria-hidden", "true");
    field.tabIndex = -1;
    field.style.position = "fixed";
    field.style.top = "0";
    field.style.left = "0";
    field.style.width = "2em";
    field.style.height = "2em";
    field.style.padding = "0";
    field.style.border = "0";
    field.style.outline = "0";
    field.style.background = "transparent";
    field.style.opacity = "0";
    field.style.fontSize = "16px";
    field.style.pointerEvents = "none";
    document.body.appendChild(field);
    let copied = false;
    try {
      field.contentEditable = "true";
      field.readOnly = false;
      field.focus({ preventScroll: true });
      field.select();
      field.setSelectionRange(0, text.length);
      copied = document.execCommand("copy");
      if (!copied && window.getSelection) {
        const range = document.createRange();
        range.selectNodeContents(field);
        const sel = window.getSelection();
        if (sel) {
          sel.removeAllRanges();
          sel.addRange(range);
        }
        field.setSelectionRange(0, text.length);
        copied = document.execCommand("copy");
      }
    } catch {
      copied = false;
    } finally {
      field.remove();
      if (prev && typeof prev.focus === "function") {
        try { prev.focus({ preventScroll: true }); } catch { prev.focus(); }
      }
    }
    return copied;
  }

  async function copyText(value) {
    const text = value == null ? "" : String(value);
    if (!text) return false;
    if (window.isSecureContext && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch {
        // Fall through to execCommand fallback
      }
    }
    return fallbackCopyText(text);
  }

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

  function initCore() {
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
    Z.closeUserMenu = closeUserMenu;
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

    // Confirm modal
    document.getElementById("confirm-cancel").addEventListener("click", closeConfirmModal);
    document.getElementById("confirm-ok").addEventListener("click", runConfirmAction);
    document.getElementById("confirm-overlay").addEventListener("click", (e) => {
      if (e.target === e.currentTarget) closeConfirmModal();
    });


    // Escape closes modals
    const nodeModalOverlay = document.getElementById("node-modal-overlay");
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!document.getElementById("confirm-overlay").hidden) {
          closeConfirmModal();
        } else if (nodeModalOverlay && !nodeModalOverlay.hidden) {
          Z.closeNodeModal();
        } else if (!document.getElementById("user-modal-overlay").hidden) {
          Z.closeUserModal();
        }
      }
    });


    enhanceAllSelects(document);
  }

  Object.assign(Z, { THEME_KEY, VALID_THEMES, SESSION_KEY, AUTO_REFRESH_MS, SYSRES_REFRESH_MS, state, VIEW_TITLES, VIEW_ALIASES, readStorage, writeStorage, getEffectiveTheme, applyTheme, updateThemeButtons, el, clearNode, closeAllCustomSelects, enhanceSelect, enhanceAllSelects, fmtInt, fmtCompact, parseTimestamp, fmtTime, normalizeUserId, normalizeKeyId, normalizeAllowedModels, parseAllowedModelsInput, parseOptionalPositiveInt, copyText, showToast, apiRequest, openConfirmModal, closeConfirmModal, runConfirmAction, isSuperAdminActor, initCore });
})();
