"use strict";
// Apply explicit preference before CSS/first paint; OS theme is the fallback.
try {
  const theme = localStorage.getItem("zako.theme") || localStorage.getItem("zako.chat.theme");
  if (["system", "light", "dark"].includes(theme)) document.documentElement.dataset.theme = theme;
} catch (_) {}
document.addEventListener("DOMContentLoaded", () => {
  const $ = id => document.getElementById(id);
  const elements = {
    sidebar: $("sidebar"), history: $("history"), newChat: $("new-chat"),
    clear: $("clear-history"), menu: $("menu"), sidebarToggle: $("desktop-sidebar-toggle"),
    model: $("model"), modelValue: $("model-value"), modelMenu: $("model-menu"),
    thinking: $("thinking"), thinkingValue: $("thinking-value"), thinkingMenu: $("thinking-menu"),
    refresh: $("refresh"), connection: $("connection"),
    userMenu: $("user-menu"), userMenuTrigger: $("user-menu-trigger"),
    userMenuLabel: $("user-menu-label"), userMenuPanel: $("user-menu-panel"),
    userMenuAdmin: $("user-menu-admin"),
    userMenuLogout: $("user-menu-logout"), userMenuSignin: $("user-menu-signin"),
    apiKey: $("api-key"), thread: $("thread"), messages: $("messages"),
    welcome: $("welcome"), contextLine: $("context-line"), contextLabel: $("context-label"),
    contextProgress: $("context-progress"), contextPanel: $("context-panel"), form: $("composer"), prompt: $("prompt"),
    attachmentStrip: $("attachment-strip"), fileInput: $("file-input"), attachBtn: $("attach-btn"), micBtn: $("mic-btn"),
    send: $("send"), stop: $("stop"), activity: $("activity"),
    confirmOverlay: $("confirm-overlay"), confirmCancel: $("confirm-cancel"), confirmOk: $("confirm-ok"),
  };
  const THEME_KEY = "zako.theme";
  const THINKING_KEY = "zako.chat.thinking";
  const THINKING_BY_MODEL_KEY = "zako.chat.thinkingByModel";
  const API_KEY_STORAGE = "zako.chat.apiKey";
  let CHAT_KEY = "zako.chat.sessions.v2";
  const THINKING_MODES = ["auto", "off", "low", "medium", "high", "xhigh"];
  const number = new Intl.NumberFormat(undefined, {maximumFractionDigits: 1});
  const finite = n => typeof n === "number" && Number.isFinite(n);
  const fmt = n => finite(n) ? number.format(n) : "—";
  const compactCtx = n => {
    if (!finite(n) || n <= 0) return "";
    if (n >= 1024 && n % 1024 === 0) return (n / 1024) + "K ctx";
    if (n >= 1000) return number.format(n / 1000) + "K ctx";
    return n + " ctx";
  };
  const seconds = n => finite(n) ? (n < 1000 ? fmt(n) + " ms" : fmt(n / 1000) + " s") : "—";
  const rate = n => finite(n) ? fmt(n) + " tok/s" : "—";
  const percentage = n => finite(n) ? fmt(n * 100) + "%" : "—";
  const id = () => globalThis.crypto?.randomUUID?.() || (Date.now().toString(36) + Math.random().toString(36).slice(2));
  function readStorage(store, key) { try { return window[store].getItem(key); } catch (_) { return null; } }
  function writeStorage(store, key, value) { try { window[store].setItem(key, value); return true; } catch (_) { return false; } }
  function removeStorage(store, key) { try { window[store].removeItem(key); return true; } catch (_) { return false; } }
  function authHeaders(extra = {}) { return {...extra}; }
  function create(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }
  const MERMAID_CDN = "https://cdn.jsdelivr.net/npm/mermaid@11.17.2/dist/mermaid.min.js";
  const MERMAID_SRI = "sha384-EOXBFmc3gx5mb+vn0vPvvGqACToJD24hhacX5Yx+8NUUQrHIle/Qi5Bg9o3zKwW2";
  const KATEX_JS_CDN = "https://cdn.jsdelivr.net/npm/katex@0.16.21/dist/katex.min.js";
  const KATEX_JS_SRI = "sha384-Rma6DA2IPUwhNxmrB/7S3Tno0YY7sFu9WSYMCuulLhIqYSGZ2gKCJWIqhBWqMQfh";
  const KATEX_CSS_CDN = "https://cdn.jsdelivr.net/npm/katex@0.16.21/dist/katex.min.css";
  const KATEX_CSS_SRI = "sha384-zh0CIslj+VczCZtlzBcjt5ppRcsAmDnRem7ESsYwWwg3m/OaJ2l4x7YBZl9Kxxib";
  let katexLoader = null;
  function ensureKatexStylesheet() {
    if (document.querySelector('link[data-katex-css="1"]')) return;
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = KATEX_CSS_CDN;
    link.integrity = KATEX_CSS_SRI;
    link.crossOrigin = "anonymous";
    link.dataset.katexCss = "1";
    document.head.appendChild(link);
  }
  function renderMathElement(el) {
    if (!window.katex || typeof window.katex.render !== "function") return false;
    const tex = el.dataset.tex || "";
    const displayMode = el.dataset.display === "1";
    try {
      window.katex.render(tex, el, { displayMode, throwOnError: false, strict: false, trust: false });
      el.classList.remove("math-pending");
      return true;
    } catch (_) {
      return false;
    }
  }
  function flushPendingMath() {
    document.querySelectorAll(".math-pending").forEach(el => renderMathElement(el));
  }
  function loadKatex() {
    if (window.katex && typeof window.katex.render === "function") {
      return Promise.resolve(window.katex);
    }
    if (katexLoader) return katexLoader;
    ensureKatexStylesheet();
    katexLoader = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = KATEX_JS_CDN;
      script.async = true;
      script.integrity = KATEX_JS_SRI;
      script.crossOrigin = "anonymous";
      script.onload = () => {
        if (window.katex && typeof window.katex.render === "function") {
          flushPendingMath();
          resolve(window.katex);
        } else {
          katexLoader = null;
          reject(new Error("KaTeX unavailable"));
        }
      };
      script.onerror = () => { katexLoader = null; reject(new Error("Offline or CDN blocked")); };
      document.head.appendChild(script);
    });
    return katexLoader;
  }
  function createMathNode(tex, displayMode) {
    const el = create(displayMode ? "div" : "span", displayMode ? "math-block" : "math-inline");
    el.dataset.tex = tex;
    el.dataset.display = displayMode ? "1" : "0";
    if (!renderMathElement(el)) {
      el.classList.add("math-pending");
      el.textContent = displayMode ? ("$$" + tex + "$$") : ("$" + tex + "$");
      loadKatex().then(flushPendingMath).catch(() => {});
    }
    return el;
  }
  let mermaidLoader = null;
  let mermaidRenderSeq = 0;

  function resolvedMermaidTheme() {
    const t = document.documentElement.dataset.theme;
    if (t === "dark") return "dark";
    if (t === "light") return "default";
    return (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) ? "dark" : "default";
  }

  function loadMermaid() {
    if (window.mermaid && typeof window.mermaid.render === "function") {
      return Promise.resolve(window.mermaid);
    }
    if (mermaidLoader) return mermaidLoader;
    mermaidLoader = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = MERMAID_CDN;
      script.async = true;
      script.integrity = MERMAID_SRI;
      script.crossOrigin = "anonymous";
      script.onload = () => {
        if (window.mermaid && typeof window.mermaid.render === "function") resolve(window.mermaid);
        else { mermaidLoader = null; reject(new Error("Mermaid unavailable")); }
      };
      script.onerror = () => { mermaidLoader = null; reject(new Error("Offline or CDN blocked")); };
      document.head.appendChild(script);
    });
    return mermaidLoader;
  }

  async function renderMermaidBlock(wrapper, source) {
    const stage = wrapper.querySelector(".mermaid-stage");
    const status = wrapper.querySelector(".mermaid-status");
    const toggleBtn = wrapper.querySelector(".mermaid-toggle");
    if (!stage || !status) return;
    if (!source || !source.trim()) {
      wrapper.dataset.view = "source";
      status.textContent = "Empty Mermaid diagram.";
      status.hidden = false;
      return;
    }
    try {
      const m = await loadMermaid();
      m.initialize({
        startOnLoad: false,
        securityLevel: "strict",
        theme: resolvedMermaidTheme(),
      });
      const renderId = "zako-mermaid-" + (++mermaidRenderSeq);
      const result = await m.render(renderId, source);
      const parsed = new DOMParser().parseFromString(result.svg, "image/svg+xml");
      const svgEl = parsed.documentElement;
      if (!svgEl || svgEl.nodeName.toLowerCase() !== "svg" || parsed.querySelector("parsererror")) {
        throw new Error("Invalid SVG output");
      }
      svgEl.querySelectorAll("script").forEach(n => n.remove());
      stage.replaceChildren(document.importNode(svgEl, true));
      status.hidden = true;
      status.classList.remove("is-error");
      if (wrapper.dataset.userView !== "source") {
        wrapper.dataset.view = "diagram";
        if (toggleBtn) toggleBtn.textContent = "Source";
      }
    } catch (err) {
      wrapper.dataset.view = "source";
      if (toggleBtn) toggleBtn.textContent = "Diagram";
      status.textContent = "Mermaid preview unavailable (" + (err && err.message ? err.message : "syntax error") + ") — showing source.";
      status.classList.add("is-error");
      status.hidden = false;
    }
  }

  function rerenderMermaidBlocks() {
    document.querySelectorAll(".mermaid-block").forEach(block => {
      if (block.dataset.mermaidSource) {
        renderMermaidBlock(block, block.dataset.mermaidSource);
      }
    });
  }

  function setTheme(theme) {
    if (!["system", "light", "dark"].includes(theme)) theme = "system";
    document.documentElement.dataset.theme = theme;
    document.querySelectorAll("[data-theme-choice]").forEach(btn => {
      btn.setAttribute("aria-pressed", String(btn.dataset.themeChoice === theme));
    });
    writeStorage("localStorage", THEME_KEY, theme);
    rerenderMermaidBlocks();
  }
  setTheme(readStorage("localStorage", THEME_KEY) || readStorage("localStorage", "zako.chat.theme") || "system");
  window.addEventListener("storage", e => { if (e.key === THEME_KEY) setTheme(e.newValue || "system"); });
  document.querySelectorAll("[data-theme-choice]").forEach(btn => {
    btn.addEventListener("click", () => setTheme(btn.dataset.themeChoice));
  });

  function savedThinkingDefault() {
    const v = readStorage("localStorage", THINKING_KEY);
    return THINKING_MODES.includes(v) ? v : "auto";
  }

  let chats = [];
  let selected = null;
  let models = [];
  const activeStreams = new Map();
  function activeStream(chat = current()) {
    return chat ? activeStreams.get(chat.id) || null : null;
  }
  function isStreaming(chat = current()) {
    return !!activeStream(chat);
  }
  let loadingModels = false;
  let openPicker = null;
  function restoreChats() {
  try {
    const saved = JSON.parse(readStorage("sessionStorage", CHAT_KEY) || "null");
    if (saved && Array.isArray(saved.chats)) {
      chats = saved.chats.filter(c => c && typeof c.id === "string" && Array.isArray(c.messages));
      selected = saved.selected;
      for (const chat of chats) {
        if (!THINKING_MODES.includes(chat.thinking)) chat.thinking = savedThinkingDefault();
        for (const message of chat.messages) {
          if (message.status === "streaming") message.status = "stopped";
        }
      }
    }
  } catch (_) { /* Session storage is optional. */ }
  }
  function current() { return chats.find(c => c.id === selected); }
  function save() { writeStorage("sessionStorage", CHAT_KEY, JSON.stringify({chats, selected})); }
  function makeChat(model = models[0]?.id || "", thinking = savedThinkingDefault()) {
    const c = {id: id(), model, thinking: THINKING_MODES.includes(thinking) ? thinking : "auto", title: "New conversation", messages: [], maxOutput: ""};
    chats.unshift(c);
    selected = c.id;
    return c;
  }
  if (!current()) makeChat();
  function setActivity(message, isError = false) {
    if (!elements.activity) return;
    if (isError && message) {
      elements.activity.textContent = message;
      elements.activity.hidden = false;
    } else {
      elements.activity.textContent = "";
      elements.activity.hidden = true;
    }
  }
  function closeSidebar() {
    elements.sidebar.classList.remove("is-open");
    elements.menu.setAttribute("aria-expanded", "false");
  }
  function closeUserMenu(restoreFocus = false) {
    if (!elements.userMenuPanel || elements.userMenuPanel.hidden) return;
    elements.userMenuPanel.hidden = true;
    elements.userMenuTrigger?.setAttribute("aria-expanded", "false");
    if (restoreFocus) elements.userMenuTrigger?.focus();
  }
  function normalizeMeUser(data) {
    const raw = (data && typeof data.user === "object" && data.user) ? data.user : data;
    if (!raw || typeof raw !== "object") return null;
    const uid = raw.id ?? raw.user_id ?? data?.user_id ?? null;
    if (!uid) return null;
    return {
      ...raw,
      id: String(uid),
      username: raw.username ?? data?.username ?? "",
      role: raw.role ?? data?.role ?? "",
      is_admin: Boolean(raw.is_admin ?? data?.is_admin),
      must_change_password: Boolean(raw.must_change_password ?? data?.must_change_password),
    };
  }
  function setUserMenuState(user) {
    const label = user?.username || "Account";
    if (elements.userMenuLabel) {
      elements.userMenuLabel.textContent = label;
      elements.userMenuLabel.title = label;
    }
    const signedIn = Boolean(user?.id ?? user?.user_id);
    const role = String(user?.role || "").toLowerCase();
    const isAdmin = signedIn && (role === "admin" || role === "super_admin" || Boolean(user?.is_admin));
    if (elements.userMenuAdmin) elements.userMenuAdmin.hidden = !isAdmin;
    if (elements.userMenuLogout) elements.userMenuLogout.hidden = !signedIn;
    if (elements.userMenuSignin) elements.userMenuSignin.hidden = signedIn;
  }
  function closeContextPanel(restoreFocus = false) {
    if (!elements.contextPanel || elements.contextPanel.hidden) return;
    elements.contextPanel.hidden = true;
    elements.contextLine.setAttribute("aria-expanded", "false");
    if (restoreFocus) elements.contextLine.focus();
  }

  // Unified themed dropdown controller (ARIA combobox + listbox, keyboard + click-outside)
  const pickers = {};
  function closePicker(name, restoreFocus = false) {
    const p = name ? pickers[name] : openPicker ? pickers[openPicker] : null;
    if (!p || p.menu.hidden) return;
    p.menu.hidden = true;
    p.trigger.setAttribute("aria-expanded", "false");
    if (openPicker === p.name) openPicker = null;
    if (restoreFocus) p.trigger.focus();
  }
  function focusOption(menu, idx) {
    const opts = [...menu.querySelectorAll(".dropdown-option:not(:disabled)")];
    if (!opts.length) return;
    const clamped = ((idx % opts.length) + opts.length) % opts.length;
    opts.forEach((o, i) => o.classList.toggle("is-focused", i === clamped));
    opts[clamped].focus();
  }
  function registerPicker(name, trigger, menu, onSelect) {
    const state = {name, trigger, menu, onSelect};
    pickers[name] = state;
    function open() {
      if (trigger.disabled) return;
      if (openPicker && openPicker !== name) closePicker(openPicker);
      closeUserMenu();
      closeContextPanel();
      menu.hidden = false;
      trigger.setAttribute("aria-expanded", "true");
      openPicker = name;
      const opts = [...menu.querySelectorAll(".dropdown-option:not(:disabled)")];
      const activeIdx = Math.max(0, opts.findIndex(o => o.getAttribute("aria-selected") === "true"));
      if (opts.length) focusOption(menu, activeIdx);
    }
    trigger.addEventListener("click", () => {
      if (menu.hidden) open(); else closePicker(name, true);
    });
    trigger.addEventListener("keydown", event => {
      if (event.key === "ArrowDown" || event.key === "ArrowUp" || event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        if (menu.hidden) open();
      }
    });
    menu.addEventListener("keydown", event => {
      const opts = [...menu.querySelectorAll(".dropdown-option:not(:disabled)")];
      const idx = opts.indexOf(document.activeElement);
      if (event.key === "ArrowDown") { event.preventDefault(); focusOption(menu, idx + 1); }
      else if (event.key === "ArrowUp") { event.preventDefault(); focusOption(menu, idx - 1); }
      else if (event.key === "Home") { event.preventDefault(); focusOption(menu, 0); }
      else if (event.key === "End") { event.preventDefault(); focusOption(menu, opts.length - 1); }
      else if (event.key === "Escape") { event.preventDefault(); closePicker(name, true); }
      else if (event.key === "Tab") { closePicker(name, false); }
    });
    return state;
  }

  registerPicker("model", elements.model, elements.modelMenu, value => {
    const chat = current();
    if (!chat || isStreaming(chat)) return;
    chat.model = value;
    const savedForModel = getThinkingForModel(value);
    const nextInfo = models.find(m => m.id === value);
    chat.thinking = clampThinkingMode(savedForModel || chat.thinking || "auto", nextInfo);
    save(); chooseModel(); updateContext(); updateControls();
  });
  registerPicker("thinking", elements.thinking, elements.thinkingMenu, value => {
    const chat = current();
    if (!chat || isStreaming(chat)) return;
    const info = modelInfo(chat);
    const options = thinkingOptionsFor(info);
    if (!options.some(o => o.value === value)) return;
    chat.thinking = value;
    writeStorage("localStorage", THINKING_KEY, value);
    saveThinkingForModel(chat.model, value);
    save(); renderThinking();
  });

  const app = document.querySelector(".app");
  const applySidebarCollapsed = collapsed => {
    if (app) app.classList.toggle("chat-sidebar-collapsed", collapsed);
    if (elements.sidebarToggle) {
      elements.sidebarToggle.setAttribute("aria-expanded", String(!collapsed));
      elements.sidebarToggle.setAttribute("aria-label", collapsed ? "Expand sidebar" : "Collapse sidebar");
    }
  };
  try { applySidebarCollapsed(localStorage.getItem("zako.chat.sidebar") === "collapsed"); } catch {}
  elements.sidebarToggle?.addEventListener("click", () => {
    if (!app) return;
    const next = !app.classList.contains("chat-sidebar-collapsed");
    applySidebarCollapsed(next);
    try { localStorage.setItem("zako.chat.sidebar", next ? "collapsed" : "open"); } catch {}
  });
  elements.menu?.addEventListener("click", () => {
    const open = elements.sidebar.classList.toggle("is-open");
    elements.menu.setAttribute("aria-expanded", String(open));
    if (open) elements.newChat.focus();
  });
  $("close-sidebar")?.addEventListener("click", () => { closeSidebar(); elements.menu.focus(); });
  elements.userMenuTrigger?.addEventListener("click", () => {
    if (!elements.userMenuPanel) return;
    if (elements.userMenuPanel.hidden) {
      closePicker();
      closeContextPanel();
      elements.userMenuPanel.hidden = false;
      elements.userMenuTrigger.setAttribute("aria-expanded", "true");
    } else {
      closeUserMenu(true);
    }
  });
  elements.userMenuLogout?.addEventListener("click", async () => {
    elements.userMenuLogout.disabled = true;
    try {
      await fetch("/auth/logout", { method: "POST", credentials: "same-origin" });
    } catch (_) {}
    location.replace("/account");
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      if (openPicker) { closePicker(openPicker, true); return; }
      if (!elements.userMenuPanel?.hidden) { closeUserMenu(true); return; }
      if (!elements.contextPanel?.hidden) { closeContextPanel(true); return; }
      if (elements.sidebar.classList.contains("is-open")) { closeSidebar(); elements.menu.focus(); }
    }
  });
  document.addEventListener("pointerdown", event => {
    if (openPicker) {
      const p = pickers[openPicker];
      if (p && !p.menu.contains(event.target) && !p.trigger.contains(event.target)) closePicker(openPicker);
    }
    if (!elements.userMenuPanel?.hidden && !elements.userMenu?.contains(event.target)) {
      closeUserMenu();
    }
    if (!elements.contextPanel?.hidden && !elements.contextPanel.contains(event.target) && !elements.contextLine.contains(event.target)) {
      closeContextPanel();
    }
    if (elements.sidebar.classList.contains("is-open") &&
        !elements.sidebar.contains(event.target) && !elements.menu.contains(event.target)) closeSidebar();
  });

  function modelInfo(chat = current()) { return models.find(m => m.id === chat?.model); }
  function isGemma4(info) {
    return info?.family === "gemma4" || (typeof info?.id === "string" && /gemma[-_]?4/i.test(info.id));
  }
  const EFFORT_CATALOG = {
    off: {value: "off", label: "Off", meta: "Direct answer, no thinking"},
    low: {value: "low", label: "Low", meta: "Brief reasoning pass"},
    medium: {value: "medium", label: "Medium", meta: "Balanced reasoning pass"},
    high: {value: "high", label: "High", meta: "Thorough reasoning pass"},
    xhigh: {value: "xhigh", label: "Max", meta: "Deepest reasoning (xhigh)"},
  };
  function thinkingOptionsFor(info) {
    const srvDefault = info?.default_reasoning_effort;
    const autoMeta = srvDefault ? ("Server default · " + srvDefault) : "Use server default";
    if (info?.supports_thinking === false) {
      return [{value: "off", label: "Off", meta: "Thinking not supported by model"}];
    }
    const rawEfforts = Array.isArray(info?.reasoning_efforts)
      ? info.reasoning_efforts
      : (Array.isArray(info?.thinking_efforts) ? info.thinking_efforts : null);
    if (rawEfforts && rawEfforts.length > 0) {
      const normalized = [];
      for (const raw of rawEfforts) {
        const key = String(raw || "").trim().toLowerCase();
        if (EFFORT_CATALOG[key] && !normalized.includes(key)) normalized.push(key);
      }
      if (normalized.length === 2 && normalized.includes("off") && normalized.includes("high")) {
        return [
          {value: "auto", label: "Auto", meta: autoMeta},
          {value: "off", label: "Off", meta: "Direct answer, no thought block"},
          {value: "high", label: "On", meta: "Enable thinking channel"},
        ];
      }
      if (normalized.length > 0) {
        return [
          {value: "auto", label: "Auto", meta: autoMeta},
          ...normalized.map(k => EFFORT_CATALOG[k]),
        ];
      }
    }
    if (isGemma4(info)) {
      return [
        {value: "auto", label: "Auto", meta: autoMeta},
        {value: "off", label: "Off", meta: "Direct answer, no thought block"},
        {value: "high", label: "On", meta: "Enable thinking channel"},
      ];
    }
    return [
      {value: "auto", label: "Auto", meta: autoMeta},
      EFFORT_CATALOG.off,
      EFFORT_CATALOG.low,
      EFFORT_CATALOG.high,
      EFFORT_CATALOG.xhigh,
    ];
  }
  function loadThinkingByModel() {
    try {
      const raw = readStorage("localStorage", THINKING_BY_MODEL_KEY);
      const parsed = raw ? JSON.parse(raw) : null;
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (_) {
      return {};
    }
  }
  function getThinkingForModel(modelId) {
    if (!modelId) return null;
    const map = loadThinkingByModel();
    const val = map[modelId];
    return typeof val === "string" && THINKING_MODES.includes(val) ? val : null;
  }
  function saveThinkingForModel(modelId, mode) {
    if (!modelId || !THINKING_MODES.includes(mode)) return;
    const map = loadThinkingByModel();
    map[modelId] = mode;
    writeStorage("localStorage", THINKING_BY_MODEL_KEY, JSON.stringify(map));
  }
  function clampThinkingMode(rawMode, info) {
    const options = thinkingOptionsFor(info);
    let mode = rawMode || "auto";
    if (!options.some(o => o.value === mode)) {
      mode = (mode !== "off" && options.some(o => o.value === "high")) ? "high" : options[0].value;
    }
    return mode;
  }
  function resolvedThinkingMode(chat = current(), info = modelInfo(chat)) {
    return clampThinkingMode(chat?.thinking || "auto", info);
  }
  function renderThinking() {
    const chat = current();
    const info = modelInfo(chat);
    const options = thinkingOptionsFor(info);
    const mode = resolvedThinkingMode(chat, info);
    if (chat && chat.thinking !== mode) chat.thinking = mode;
    const activeOpt = options.find(o => o.value === mode) || options[0];
    const effective = mode === "auto" ? (info?.default_reasoning_effort || "high") : mode;
    elements.thinkingValue.textContent = activeOpt.label;
    elements.thinking.dataset.thinking = mode;
    elements.thinking.dataset.thinkingActive = String(effective !== "off");
    elements.thinking.disabled = isStreaming(chat) || options.length <= 1;
    elements.thinking.title = "Thinking mode: " + activeOpt.label + " (" + activeOpt.meta + ")";

    elements.thinkingMenu.replaceChildren();
    for (const opt of options) {
      const btn = create("button", "dropdown-option");
      btn.type = "button";
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", String(opt.value === activeOpt.value));
      const main = create("span", "option-main");
      main.append(create("span", "option-title", opt.label), create("span", "option-meta", opt.meta));
      const check = create("span", "option-check", "✓");
      check.setAttribute("aria-hidden", "true");
      btn.append(main, check);
      btn.addEventListener("click", () => {
        pickers.thinking.onSelect(opt.value);
        closePicker("thinking", true);
      });
      elements.thinkingMenu.append(btn);
    }
  }

  function updateControls() {
    const stream = activeStream();
    const active = !!stream;
    const anyActive = activeStreams.size > 0;
    elements.model.disabled = active || loadingModels || !models.length;
    elements.thinking.disabled = active || thinkingOptionsFor(modelInfo()).length <= 1;
    elements.refresh.disabled = anyActive || loadingModels;
    if (elements.apiKey) elements.apiKey.disabled = anyActive;
    elements.newChat.disabled = false;
    elements.clear.disabled = anyActive;
    if (elements.attachBtn) elements.attachBtn.disabled = active;
    if (elements.micBtn) elements.micBtn.disabled = active;
    elements.send.disabled = active || loadingModels || !modelInfo() || (!elements.prompt.value.trim() && pendingAttachments.length === 0);
    elements.stop.hidden = !active;
    elements.stop.disabled = !!stream?.controller.signal.aborted;
    elements.history.querySelectorAll(".history-select").forEach(b => b.disabled = false);
    elements.history.querySelectorAll(".history-delete").forEach(b => b.disabled = activeStreams.has(b.dataset.chatId));
    if (active && openPicker) closePicker(openPicker);
  }
  function renderHistory() {
    elements.history.replaceChildren();
    for (const chat of chats) {
      const row = create("div", "history-item" + (activeStreams.has(chat.id) ? " is-streaming" : ""));
      const button = create("button", "history-select", chat.title || "New conversation");
      button.type = "button";
      button.title = chat.title || "New conversation";
      button.setAttribute("aria-current", String(chat.id === selected));
      button.dataset.streaming = String(activeStreams.has(chat.id));
      button.addEventListener("click", () => {
        selected = chat.id;
        elements.prompt.value = "";
        pendingAttachments = [];
        renderAttachments();
        save(); render();
        const s = activeStream();
        setActivity(s ? s.activity : "Ready"); closeSidebar();
      });
      const del = create("button", "history-delete", "×");
      del.type = "button";
      del.dataset.chatId = chat.id;
      del.title = "Delete conversation";
      del.setAttribute("aria-label", "Delete conversation " + (chat.title || "New conversation"));
      del.addEventListener("click", event => {
        event.stopPropagation();
        if (activeStreams.has(chat.id)) return;
        const idx = chats.findIndex(c => c.id === chat.id);
        if (idx === -1) return;
        const fallbackModel = chat.model;
        chats.splice(idx, 1);
        if (!chats.length) makeChat(fallbackModel);
        else if (selected === chat.id) selected = chats[Math.min(idx, chats.length - 1)].id;
        save(); render(); setActivity("Conversation removed");
      });
      row.append(button, del);
      elements.history.append(row);
    }
    updateControls();
  }
  function modelMetaLine(model) {
    const parts = [];
    const ctx = compactCtx(model.context_window);
    if (ctx) parts.push(ctx);
    if (model.supports_vision) parts.push("vision");
    if (model.supports_audio) parts.push("audio");
    if (model.weight_format) parts.push(model.weight_format);
    else if (model.family) parts.push(model.family);
    if (model.engine_state) parts.push(model.engine_state);
    return parts.join(" · ");
  }
  function chooseModel() {
    const chat = current();
    if (!chat) return;
    elements.modelMenu.replaceChildren();
    if (!models.length) {
      elements.modelValue.textContent = loadingModels ? "Connecting…" : "No models available";
      elements.modelMenu.append(create("div", "dropdown-empty", loadingModels ? "Connecting to server…" : "No models available"));
      renderThinking();
      return;
    }
    if (!modelInfo(chat)) chat.model = models[0].id;
    elements.modelValue.textContent = chat.model;
    for (const model of models) {
      const btn = create("button", "dropdown-option");
      btn.type = "button";
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", String(model.id === chat.model));
      const main = create("span", "option-main");
      main.append(create("span", "option-title", model.id));
      const meta = modelMetaLine(model);
      if (meta) main.append(create("span", "option-meta", meta));
      const check = create("span", "option-check", "✓");
      check.setAttribute("aria-hidden", "true");
      btn.append(main, check);
      btn.addEventListener("click", () => {
        pickers.model.onSelect(model.id);
        closePicker("model", true);
      });
      elements.modelMenu.append(btn);
    }
    renderThinking();
  }
  async function loadModels() {
    if (activeStreams.size > 0 || loadingModels) return;
    loadingModels = true;
    const hadModels = models.length > 0;
    if (!hadModels) {
      elements.connection.textContent = "Connecting";
      elements.connection.dataset.state = "loading";
    }
    updateControls();
    try {
      const response = await fetch("/v1/models", {cache: "no-store", credentials: "same-origin", headers: authHeaders()});
      if (!response.ok) {
        if (response.status === 401) {
          location.replace("/account?next=%2Fchat");
          return;
        }
        throw new Error("Model list unavailable (HTTP " + response.status + ")");
      }
      const payload = await response.json();
      models = Array.isArray(payload.data) ? payload.data.filter(m => m && typeof m.id === "string") : [];
      elements.connection.textContent = models.length ? "Connected" : "No models";
      elements.connection.dataset.state = models.length ? "online" : "offline";
      setActivity(models.length ? "" : "Configure a model on the server.", !models.length);
    } catch (err) {
      if (!hadModels) models = [];
      elements.connection.textContent = "Disconnected";
      elements.connection.dataset.state = "offline";
      setActivity(err.message + " · Refresh to retry.", true);
    } finally {
      loadingModels = false;
      chooseModel(); updateContext(); updateControls(); save();
    }
  }

  async function copyText(text) {
    const value = text == null ? "" : String(text);
    if (!value) return false;
    if (window.isSecureContext && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(value);
        return true;
      } catch (_) {}
    }
    const prev = document.activeElement;
    const ta = document.createElement("textarea");
    ta.value = value;
    ta.setAttribute("aria-hidden", "true");
    ta.tabIndex = -1;
    ta.style.position = "fixed";
    ta.style.top = "0";
    ta.style.left = "0";
    ta.style.width = "2em";
    ta.style.height = "2em";
    ta.style.padding = "0";
    ta.style.border = "0";
    ta.style.outline = "0";
    ta.style.background = "transparent";
    ta.style.opacity = "0";
    ta.style.fontSize = "16px";
    ta.style.pointerEvents = "none";
    document.body.appendChild(ta);
    let ok = false;
    try {
      ta.contentEditable = "true";
      ta.readOnly = false;
      ta.focus({ preventScroll: true });
      ta.select();
      ta.setSelectionRange(0, value.length);
      ok = document.execCommand("copy");
      if (!ok && window.getSelection) {
        const range = document.createRange();
        range.selectNodeContents(ta);
        const sel = window.getSelection();
        if (sel) {
          sel.removeAllRanges();
          sel.addRange(range);
        }
        ta.setSelectionRange(0, value.length);
        ok = document.execCommand("copy");
      }
    } catch (_) {
      ok = false;
    } finally {
      document.body.removeChild(ta);
      if (prev && typeof prev.focus === "function") {
        try { prev.focus({ preventScroll: true }); } catch (_) { prev.focus(); }
      }
    }
    return ok;
  }
  function flashButtonLabel(button, copiedText, originalText) {
    button.textContent = copiedText;
    clearTimeout(button._copyTimer);
    button._copyTimer = setTimeout(() => { button.textContent = originalText; }, 1600);
  }

  // Deliberately render a small Markdown subset with DOM text nodes, never model-supplied HTML.
  function inline(parent, value) {
    const re = /(\x60[^\x60\n]+\x60|\$\$[^$\n]+?\$\$|\\\((?:\\.|[^\\\n])+?\\\)|\\\[(?:\\.|[^\\\n])+?\\\]|(?<![\\$])\$(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)\$(?!\d)|\*\*[^*\n]+\*\*|\*[^*\n]+\*|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\))/g;
    let cursor = 0;
    for (const match of value.matchAll(re)) {
      parent.append(document.createTextNode(value.slice(cursor, match.index)));
      const part = match[0];
      if (part.startsWith("\x60")) parent.append(create("code", "", part.slice(1, -1)));
      else if (part.startsWith("$$") && part.endsWith("$$")) parent.append(createMathNode(part.slice(2, -2).trim(), true));
      else if (part.startsWith("\\(") && part.endsWith("\\)")) parent.append(createMathNode(part.slice(2, -2).trim(), false));
      else if (part.startsWith("\\[") && part.endsWith("\\]")) parent.append(createMathNode(part.slice(2, -2).trim(), true));
      else if (part.startsWith("$") && part.endsWith("$")) parent.append(createMathNode(part.slice(1, -1).trim(), false));
      else if (part.startsWith("**")) parent.append(create("strong", "", part.slice(2, -2)));
      else if (part.startsWith("*")) parent.append(create("em", "", part.slice(1, -1)));
      else {
        const split = part.lastIndexOf("](");
        const link = create("a", "", part.slice(1, split));
        try {
          const url = new URL(part.slice(split + 2, -1));
          if (!["https:", "http:"].includes(url.protocol)) throw new Error("Invalid URL");
          link.href = url.href; link.target = "_blank"; link.rel = "noopener noreferrer";
          parent.append(link);
        } catch (_) { parent.append(document.createTextNode(part)); }
      }
      cursor = match.index + part.length;
    }
    parent.append(document.createTextNode(value.slice(cursor)));
  }
  function splitTableRow(raw) {
    let s = raw.trim();
    if (s.startsWith("|")) s = s.slice(1);
    if (s.endsWith("|") && !s.endsWith("\\|")) s = s.slice(0, -1);
    const cells = [];
    let cur = "";
    for (let k = 0; k < s.length; k++) {
      if (s[k] === "\\" && s[k + 1] === "|") { cur += "|"; k++; }
      else if (s[k] === "|") { cells.push(cur.trim()); cur = ""; }
      else cur += s[k];
    }
    cells.push(cur.trim());
    return cells;
  }
  function isTableSeparator(line) {
    const t = line.trim();
    if (!t.includes("-") || !t.includes("|")) return false;
    const cells = splitTableRow(t);
    return cells.length > 0 && cells.every(c => /^:?-{3,}:?$/.test(c));
  }
  function tableAlignments(sepLine) {
    return splitTableRow(sepLine).map(c => {
      if (c.startsWith(":") && c.endsWith(":")) return "align-center";
      if (c.endsWith(":")) return "align-right";
      return "";
    });
  }
  function isTableStart(lines, idx) {
    return idx + 1 < lines.length && lines[idx].includes("|") && isTableSeparator(lines[idx + 1]);
  }
  function markdown(target, value) {
    target.replaceChildren();
    const lines = String(value || "").replace(/\r\n/g, "\n").split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      if (/^\s*\x60{3}/.test(line)) {
        const lang = line.replace(/^\s*\x60{3}/, "").trim();
        const block = [];
        i++;
        while (i < lines.length && !/^\s*\x60{3}\s*$/.test(lines[i])) block.push(lines[i++]);
        const isClosed = i < lines.length;
        if (isClosed) i++;
        const source = block.join("\n");
        if (lang.toLowerCase() === "mermaid") {
          const wrapper = create("div", "code-block mermaid-block");
          wrapper.dataset.view = "source";
          wrapper.dataset.mermaidSource = source;
          const header = create("div", "code-header");
          header.append(create("span", "", "mermaid"));
          const actions = create("div", "mermaid-actions");
          const toggleBtn = create("button", "code-copy mermaid-toggle", "Source");
          toggleBtn.type = "button";
          toggleBtn.addEventListener("click", () => {
            const next = wrapper.dataset.view === "diagram" ? "source" : "diagram";
            wrapper.dataset.view = next;
            wrapper.dataset.userView = next;
            toggleBtn.textContent = next === "diagram" ? "Source" : "Diagram";
          });
          const copyBtn = create("button", "code-copy", "Copy");
          copyBtn.type = "button";
          copyBtn.addEventListener("click", async () => {
            if (await copyText(source)) flashButtonLabel(copyBtn, "Copied", "Copy");
            else setActivity("Clipboard unavailable. Select the code to copy.", true);
          });
          actions.append(toggleBtn, copyBtn);
          header.append(actions);
          const stage = create("div", "mermaid-stage");
          stage.setAttribute("role", "img");
          stage.setAttribute("aria-label", "Mermaid diagram");
          const status = create("div", "mermaid-status", "Rendering diagram…");
          status.hidden = true;
          const pre = create("pre");
          const code = create("code", "", source);
          pre.setAttribute("aria-label", "mermaid code");
          pre.append(code);
          wrapper.append(header, status, stage, pre);
          target.append(wrapper);
          if (isClosed) {
            renderMermaidBlock(wrapper, source);
          }
          continue;
        }
        const wrapper = create("div", "code-block");
        const header = create("div", "code-header");
        header.append(create("span", "", lang || "code"));
        const copyBtn = create("button", "code-copy", "Copy");
        copyBtn.type = "button";
        copyBtn.addEventListener("click", async () => {
          if (await copyText(source)) flashButtonLabel(copyBtn, "Copied", "Copy");
          else setActivity("Clipboard unavailable. Select the code to copy.", true);
        });
        header.append(copyBtn);
        const pre = create("pre");
        const code = create("code", "", source);
        if (lang) pre.setAttribute("aria-label", lang + " code");
        pre.append(code);
        wrapper.append(header, pre);
        target.append(wrapper);
        continue;
      }
      const singleDollarBlock = /^\s*\$\$(.+?)\$\$\s*$/.exec(line);
      if (singleDollarBlock) {
        target.append(createMathNode(singleDollarBlock[1].trim(), true));
        i++; continue;
      }
      if (/^\s*\$\$\s*$/.test(line)) {
        const block = [];
        i++;
        while (i < lines.length && !/^\s*\$\$\s*$/.test(lines[i])) block.push(lines[i++]);
        if (i < lines.length) i++;
        target.append(createMathNode(block.join("\n").trim(), true));
        continue;
      }
      const singleBracketBlock = /^\s*\\\[(.+?)\\\]\s*$/.exec(line);
      if (singleBracketBlock) {
        target.append(createMathNode(singleBracketBlock[1].trim(), true));
        i++; continue;
      }
      if (/^\s*\\\[\s*$/.test(line)) {
        const block = [];
        i++;
        while (i < lines.length && !/^\s*\\\]\s*$/.test(lines[i])) block.push(lines[i++]);
        if (i < lines.length) i++;
        target.append(createMathNode(block.join("\n").trim(), true));
        continue;
      }
      if (isTableStart(lines, i)) {
        const headers = splitTableRow(lines[i]);
        const aligns = tableAlignments(lines[i + 1]);
        i += 2;
        const wrap = create("div", "table-wrap");
        const table = create("table");
        const thead = create("thead");
        const headRow = create("tr");
        headers.forEach((cell, colIdx) => {
          const th = create("th", aligns[colIdx] || "");
          inline(th, cell);
          headRow.append(th);
        });
        thead.append(headRow);
        table.append(thead);
        const tbody = create("tbody");
        while (i < lines.length && lines[i].trim() && lines[i].includes("|") && !/^\s*\x60{3}/.test(lines[i])) {
          const rowCells = splitTableRow(lines[i++]);
          const tr = create("tr");
          const colCount = Math.max(headers.length, rowCells.length);
          for (let c = 0; c < colCount; c++) {
            const td = create("td", aligns[c] || "");
            inline(td, rowCells[c] || "");
            tr.append(td);
          }
          tbody.append(tr);
        }
        table.append(tbody);
        wrap.append(table);
        target.append(wrap);
        continue;
      }
      const heading = /^(#{1,6})\s+(.+)$/.exec(line);
      if (heading) {
        const h = create("h" + Math.min(4, heading[1].length + 1));
        inline(h, heading[2]); target.append(h); i++; continue;
      }
      if (/^\s*[-*+]\s+/.test(line) || /^\s*\d+\.\s+/.test(line)) {
        const ordered = /^\s*\d+\.\s+/.test(line);
        const prefix = ordered ? /^\s*\d+\.\s+/ : /^\s*[-*+]\s+/;
        const list = create(ordered ? "ol" : "ul");
        if (ordered) {
          const startMatch = /^\s*(\d+)\.\s+/.exec(line);
          if (startMatch) {
            const startNum = parseInt(startMatch[1], 10);
            if (startNum > 1) list.start = startNum;
          }
        }
        while (i < lines.length) {
          if (prefix.test(lines[i])) {
            const li = create("li");
            inline(li, lines[i++].replace(prefix, ""));
            while (
              i < lines.length &&
              lines[i].trim() &&
              !/^(?:\s*`{3}|\s*\$\$|\s*\\\[|#{1,6}\s|\s*[-*+]\s|\s*\d+\.\s|>)/.test(lines[i]) &&
              !isTableStart(lines, i)
            ) {
              li.append(create("br"));
              inline(li, lines[i++].trim());
            }
            list.append(li);
          } else if (!lines[i].trim()) {
            let next = i;
            while (next < lines.length && !lines[next].trim()) next++;
            if (next < lines.length && prefix.test(lines[next])) {
              i = next;
            } else {
              break;
            }
          } else {
            break;
          }
        }
        target.append(list); continue;
      }
      if (/^>\s?/.test(line)) {
        const quote = create("blockquote");
        while (i < lines.length && /^>\s?/.test(lines[i])) {
          if (quote.childNodes.length) quote.append(create("br"));
          inline(quote, lines[i++].replace(/^>\s?/, ""));
        }
        target.append(quote); continue;
      }
      const p = create("p");
      inline(p, line); i++;
      while (i < lines.length && lines[i].trim() &&
             !/^(?:\s*\x60{3}|\s*\$\$|\s*\\\[|#{1,6}\s|\s*[-*+]\s|\s*\d+\.\s|>)/.test(lines[i]) &&
             !isTableStart(lines, i)) {
        p.append(create("br")); inline(p, lines[i++]);
      }
      target.append(p);
    }
  }
  function responseMetrics(message) {
    const m = message.metrics;
    if (!m || (!finite(m.output_tokens) && !finite(m.ttft_ms))) return null;
    const details = create("details", "metrics");
    const brief = [];
    if (finite(m.decode_tps)) brief.push(rate(m.decode_tps));
    if (finite(m.output_tokens)) brief.push(fmt(m.output_tokens) + " tokens");
    if (finite(m.ttft_ms)) brief.push(seconds(m.ttft_ms) + " to first token");
    details.append(create("summary", "", "Response details" + (brief.length ? " · " + brief.join(" · ") : "")));
    const grid = create("dl", "metrics-grid");
    const metric = (label, value, title = "") => {
      const item = create("div", "metric");
      const dt = create("dt", "", label);
      if (title) dt.title = title;
      item.append(dt, create("dd", "", value)); grid.append(item);
    };
    metric("Prefill speed", rate(m.prefill_tps), "Engine-reported prompt processing throughput.");
    metric("Decode speed", rate(m.decode_tps), "Engine-reported generation throughput.");
    metric("First token (TTFT)", seconds(m.ttft_ms), "Server request to first generated token, including queue and model load.");
    metric("Context used / window", fmt(m.context_used) + " / " + fmt(m.context_window), "Prompt + generated tokens for this response.");
    metric("Output tokens", fmt(m.output_tokens));
    metric("Input tokens", fmt(m.prompt_tokens));
    const estimated = m.cache_source === "estimated";
    metric("Cache read" + (estimated ? " (est.)" : ""), fmt(m.cache_read_tokens), "Cached prompt tokens reported by the engine or estimated from prefix matches.");
    metric("Cache hit rate" + (estimated ? " (est.)" : ""), percentage(m.cache_hit_rate), "Cached prompt tokens divided by input tokens for this request.");
    metric("Total time", seconds(m.elapsed_ms), "Server-side request duration.");
    if (finite(m.spec_avg_accept)) metric("Spec. acceptance", fmt(m.spec_avg_accept) + "×", "Engine-reported average accepted tokens.");
    if (finite(m.vram_mib)) metric("Device memory", fmt(m.vram_mib / 1024) + " GiB", "Engine-reported memory allocation.");
    if (finite(m.max_output_tokens)) metric("Output limit", fmt(m.max_output_tokens), "Effective generation limit after context validation.");
    details.append(grid);
    const source = estimated ? "Cache figures are prefix-match estimates, not measured GPU cache reads."
      : m.cache_source === "engine" ? "Cache figures are reported by the engine."
      : "This backend did not report cache reads.";
    details.append(create("p", "note", source + " A dash means unavailable."));
    return details;
  }
  function updateContext(metrics = null) {
    const chat = current();
    const info = modelInfo(chat);
    const last = metrics || [...(chat?.messages || [])].reverse().find(m => m.model === chat.model && m.metrics)?.metrics;
    const limit = last?.context_window ?? info?.context_window;
    const used = last?.context_used;
    elements.contextLine.hidden = !finite(limit) || limit <= 0;
    if (elements.contextLine.hidden) return;
    elements.contextLabel.textContent = finite(used)
      ? "Context · " + fmt(used) + " / " + fmt(limit) + " tokens"
      : "Context window · " + fmt(limit) + " tokens";
    elements.contextProgress.hidden = !finite(used);
    elements.contextProgress.value = finite(used) ? Math.min(1, Math.max(0, used / limit)) : 0;
    elements.contextLabel.title = "Click to inspect context breakdown (/context)";
  }

  function estimateTokens(text) {
    const s = String(text || "");
    return s ? Math.max(1, Math.ceil(s.length / 4)) : 0;
  }
  function buildFallbackContextReport(chat, info) {
    const hist = requestHistory(chat);
    let userToks = 0, asstToks = 0, sysToks = 0;
    const perMsg = hist.map((m, idx) => {
      const toks = estimateTokens(m.content);
      if (m.role === "assistant") asstToks += toks;
      else if (m.role === "system") sysToks += toks;
      else userToks += toks;
      const preview = String(m.content || "").replace(/\s+/g, " ").trim();
      return {index: idx, role: m.role, tokens: toks, preview: preview.length > 72 ? preview.slice(0, 71) + "…" : preview};
    });
    const draftToks = estimateTokens(elements.prompt.value.trim());
    const templateToks = hist.length ? hist.length * 4 + 3 : 0;
    const limit = info?.context_window || 0;
    const maxOut = info?.max_output_tokens || 32768;
    return {
      model: chat.model,
      exact: false,
      context_window: limit,
      max_output_tokens: maxOut,
      total_prompt_tokens: sysToks + userToks + asstToks + templateToks,
      draft_tokens: draftToks,
      categories: {system: sysToks, template: templateToks, user: userToks, assistant: asstToks, draft: draftToks},
      messages: perMsg,
    };
  }
  function renderContextPanel(report) {
    const chat = current();
    const lastMetrics = [...(chat?.messages || [])].reverse().find(m => m.model === chat.model && m.metrics)?.metrics;
    const limit = report.context_window || 1;
    const cats = report.categories || {};
    const sysAndTpl = (cats.system || 0) + (cats.template || 0);
    const userToks = cats.user || 0;
    const asstToks = cats.assistant || 0;
    const draftToks = cats.draft || 0;
    const totalUsed = (report.total_prompt_tokens || 0) + draftToks;
    const freeToks = Math.max(0, limit - totalUsed);
    const pct = n => limit > 0 ? percentage(n / limit) : "—";

    elements.contextPanel.replaceChildren();
    const head = create("div", "ctx-head");
    const titleWrap = create("div");
    titleWrap.append(
      create("span", "ctx-title", "/context"),
      create("span", "ctx-badge", report.exact ? "exact tokenizer" : "estimated"),
    );
    const closeBtn = create("button", "ctx-close", "×");
    closeBtn.type = "button";
    closeBtn.setAttribute("aria-label", "Close context breakdown");
    closeBtn.addEventListener("click", () => closeContextPanel(true));
    head.append(titleWrap, closeBtn);
    elements.contextPanel.append(head);

    const summary = create("div", "ctx-summary");
    const leftSum = create("span");
    leftSum.append(create("strong", "", fmt(totalUsed)), document.createTextNode(" / " + fmt(limit) + " tokens"));
    summary.append(leftSum, create("span", "", pct(totalUsed) + " used"));
    elements.contextPanel.append(summary);

    // CSP-safe segmented SVG bar (no inline styles; colors via CSS classes).
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("class", "ctx-bar-svg");
    svg.setAttribute("viewBox", "0 0 1000 10");
    svg.setAttribute("preserveAspectRatio", "none");
    svg.setAttribute("aria-hidden", "true");
    let cursor = 0;
    const addSeg = (tokens, cls) => {
      if (!tokens || limit <= 0) return;
      const w = Math.max(4, Math.min(1000 - cursor, (tokens / limit) * 1000));
      if (w <= 0) return;
      const rect = document.createElementNS(svgNS, "rect");
      rect.setAttribute("x", String(cursor));
      rect.setAttribute("y", "0");
      rect.setAttribute("width", String(w));
      rect.setAttribute("height", "10");
      rect.setAttribute("class", cls);
      svg.append(rect);
      cursor += w;
    };
    addSeg(sysAndTpl, "ctx-seg-system");
    addSeg(userToks, "ctx-seg-user");
    addSeg(asstToks, "ctx-seg-assistant");
    addSeg(draftToks, "ctx-seg-draft");
    elements.contextPanel.append(svg);

    const rows = create("div", "ctx-rows");
    const userCount = (report.messages || []).filter(m => m.role === "user").length;
    const asstCount = (report.messages || []).filter(m => m.role === "assistant").length;
    const addRow = (swatchCls, label, tokens, muted = false, pctOverride = null) => {
      const cat = create("span", "ctx-cat");
      cat.append(create("span", "ctx-swatch " + swatchCls), create("span", "", label));
      const val = create("span", "ctx-val", fmt(tokens));
      const p = create("span", "ctx-pct", pctOverride !== null ? pctOverride : pct(tokens));
      if (muted) { cat.classList.add("ctx-row-muted"); val.classList.add("ctx-row-muted"); }
      rows.append(cat, val, p);
    };
    addRow("system", "System & chat template", sysAndTpl);
    addRow("user", "User messages (" + userCount + ")", userToks);
    addRow("assistant", "Assistant messages (" + asstCount + ")", asstToks);
    if (draftToks > 0) addRow("draft", "Unsent draft", draftToks);
    if (finite(lastMetrics?.cache_read_tokens) && lastMetrics.cache_read_tokens > 0) {
      const cLabel = lastMetrics.cache_source === "estimated" ? "Cached prefix (est.)" : "Cached prefix";
      addRow("cache", cLabel, lastMetrics.cache_read_tokens, true, percentage(lastMetrics.cache_hit_rate));
    }
    addRow("free", "Free context", freeToks, true);
    elements.contextPanel.append(rows);

    if (Array.isArray(report.messages) && report.messages.length) {
      const details = create("details", "ctx-turns");
      details.open = report.messages.length <= 6;
      details.append(create("summary", "", "Per-turn breakdown (" + report.messages.length + " messages)"));
      const list = create("ul", "ctx-turn-list");
      for (const m of report.messages) {
        const li = create("li", "ctx-turn-item");
        li.append(
          create("span", "ctx-turn-role " + (m.role === "user" ? "user" : ""), "#" + (m.index + 1) + " " + (m.role === "user" ? "You" : m.role === "assistant" ? "Zako" : m.role)),
          create("span", "ctx-turn-preview", m.preview || "(empty)"),
          create("span", "ctx-turn-toks", fmt(m.tokens) + " tok"),
        );
        list.append(li);
      }
      details.append(list);
      elements.contextPanel.append(details);
    }

    const footText = "Output cap: " + fmt(report.max_output_tokens) + " tokens · Model: " + (report.model || "—");
    elements.contextPanel.append(create("p", "ctx-foot", footText));
  }
  async function toggleContextPanel() {
    if (!elements.contextPanel.hidden) { closeContextPanel(true); return; }
    if (openPicker) closePicker(openPicker);
    const chat = current();
    const info = modelInfo(chat);
    if (!chat || !info) return;
    elements.contextPanel.hidden = false;
    elements.contextLine.setAttribute("aria-expanded", "true");
    // Render immediate estimate, then upgrade to exact server tokenizer counts.
    renderContextPanel(buildFallbackContextReport(chat, info));
    try {
      const payload = {
        model: chat.model,
        messages: requestHistory(chat),
        draft: elements.prompt.value.trim(),
      };
      const effort = resolvedThinkingMode(chat, info);
      if (effort && effort !== "auto") {
        payload.reasoning_effort = effort;
        payload.enable_thinking = effort !== "off";
      }
      const res = await fetch("/v1/context/inspect", {
        method: "POST",
        headers: authHeaders({"Content-Type": "application/json"}),
        body: JSON.stringify(payload),
      });
      if (res.status === 401 || res.status === 403) {
        setActivity("Unauthorized (HTTP " + res.status + ") — sign in via My Account.", true);
      } else if (res.ok && !elements.contextPanel.hidden) {
        renderContextPanel(await res.json());
      }
    } catch (_) { /* Keep fallback estimate on offline/legacy server. */ }
  }
  elements.contextLine.addEventListener("click", toggleContextPanel);
  function addMessage(message, index) {
    const article = create("article", "message " + message.role);
    article._msgRef = message;
    article._renderedTextLen = (message.content || "").length;
    article._renderedReasonLen = (message.reasoning || "").length;
    article.setAttribute("aria-label", message.role === "user" ? "Your message" : "Assistant response");
    const label = create("div", "message-label");
    label.append(create("strong", "", message.role === "user" ? "You" : "Zako"));
    if (message.role === "assistant" && message.model) label.append(create("span", "", message.model));
    article.append(label);
    let reasoning = null, reasoningBody = null, reasoningText = null;
    if (message.role === "assistant") {
      reasoning = create("details", "reasoning" + (message.status === "streaming" && message.reasoning && !message.content ? " is-thinking" : ""));
      reasoning.hidden = !message.reasoning;
      const sum = create("summary", "");
      sum.append(create("span", "reasoning-label", message.status === "streaming" && !message.content ? "Thinking" : "Thought process"));
      reasoning.append(sum);
      reasoningBody = create("pre"); reasoningText = document.createTextNode(message.reasoning || "");
      reasoningBody.append(reasoningText); reasoning.append(reasoningBody); article.append(reasoning);
    }
    if (message.role === "user" && Array.isArray(message.attachments) && message.attachments.length) {
      const attWrap = create("div", "message-attachments");
      for (const att of message.attachments) {
        if (att.kind === "image" && att.dataUrl) {
          const img = create("img", "message-thumb");
          img.src = att.dataUrl;
          img.alt = att.name || "Attached image";
          attWrap.append(img);
        } else if (att.kind === "audio") {
          attWrap.append(create("span", "message-audio-chip", "Audio · " + (att.name || (att.format || "wav").toUpperCase())));
        }
      }
      article.append(attWrap);
    }
    const body = create("div", "body" + (message.status === "streaming" ? (" streaming" + (message.content ? " has-content" : "")) : ""));
    let textNode;
    if (message.role === "user" || message.status === "streaming") {
      textNode = document.createTextNode(message.content || ""); body.append(textNode);
    } else markdown(body, message.content);
    article.append(body);
    if (message.role === "assistant") {
      const actions = create("div", "response-actions");
      if (message.status === "streaming") {
        const stateEl = create("span", "message-state is-waiting");
        stateEl.setAttribute("role", "status");
        stateEl.setAttribute("aria-label", "Responding");
        stateEl.append(create("span", "stream-orb"));
        stateEl.hidden = Boolean(message.content || message.reasoning);
        actions.append(stateEl);
      }
      else {
        if (message.content) {
          const copy = create("button", "quiet", "Copy response"); copy.type = "button";
          copy.addEventListener("click", async () => {
            if (await copyText(message.content)) flashButtonLabel(copy, "Copied", "Copy response");
            else setActivity("Clipboard unavailable. Select the text to copy.", true);
          });
          actions.append(copy);
        }
        if (message.status === "error" || message.status === "stopped") {
          actions.append(create("span", "message-state", message.status === "error" ? message.error || "Request failed" : "Stopped"));
        } else if (message.finishReason === "length") actions.append(create("span", "message-state", "Output limit reached"));
        if (index === current().messages.length - 1) {
          const retry = create("button", "quiet", "Retry"); retry.type = "button";
          retry.disabled = isStreaming();
          retry.addEventListener("click", () => {
            if (isStreaming()) return;
            const chat = current();
            if (chat.messages[index] !== message || chat.messages[index - 1]?.role !== "user") return;
            const prevUser = chat.messages[index - 1];
            const original = prevUser.content || "";
            if (Array.isArray(prevUser.attachments) && prevUser.attachments.length) {
              pendingAttachments = prevUser.attachments.map(a => ({...a}));
              renderAttachments();
            }
            chat.messages.splice(index - 1, 2); elements.prompt.value = original;
            save(); render(); elements.prompt.focus();
          });
          actions.append(retry);
        }
      }
      article.append(actions);
      const metrics = responseMetrics(message);
      if (metrics && message.status !== "streaming") article.append(metrics);
    }
    elements.messages.append(article);
    return {article, body, textNode, reasoning, reasoningText};
  }
  let autoFollow = true;
  let lastScrollTop = 0;
  function nearBottom(threshold = 24) {
    return elements.thread.scrollHeight - elements.thread.scrollTop - elements.thread.clientHeight <= threshold;
  }
  function bottom() {
    elements.thread.scrollTop = elements.thread.scrollHeight;
    lastScrollTop = elements.thread.scrollTop;
  }
  elements.thread.addEventListener("wheel", e => {
    if (e.deltaY < 0) autoFollow = false;
  }, {passive: true});
  elements.thread.addEventListener("touchmove", () => {
    if (!nearBottom(32)) autoFollow = false;
  }, {passive: true});
  elements.thread.addEventListener("scroll", () => {
    const top = elements.thread.scrollTop;
    if (top < lastScrollTop - 2) {
      autoFollow = false;
    } else if (nearBottom(24)) {
      autoFollow = true;
    }
    lastScrollTop = top;
  }, {passive: true});
  function renderThread(scroll = true) {
    const prevTop = elements.thread.scrollTop;
    elements.messages.replaceChildren();
    const chat = current();
    if (!chat?.messages.length) elements.messages.append(elements.welcome);
    else chat.messages.forEach(addMessage);
    if (scroll) {
      autoFollow = true;
      bottom();
    } else {
      elements.thread.scrollTop = prevTop;
      lastScrollTop = elements.thread.scrollTop;
    }
  }
  function render() { chooseModel(); renderHistory(); renderThread(); updateContext(); updateControls(); }
  elements.newChat.addEventListener("click", () => {
    const prev = current();
    if (prev?.messages.length) makeChat(prev.model, prev.thinking);
    elements.prompt.value = "";
    pendingAttachments = [];
    renderAttachments();
    save(); render(); closeSidebar(); elements.prompt.focus(); setActivity("Ready");
  });
  function openClearConfirm() {
    if (!elements.confirmOverlay) return;
    elements.confirmOverlay.hidden = false;
    elements.confirmCancel?.focus();
  }
  function closeClearConfirm() {
    if (!elements.confirmOverlay) return;
    elements.confirmOverlay.hidden = true;
    elements.clear?.focus();
  }
  function doClearConversations() {
    closeClearConfirm();
    const prev = current();
    chats = []; makeChat(prev?.model, prev?.thinking);
    elements.prompt.value = "";
    save(); render(); closeSidebar(); setActivity("Conversations cleared");
  }
  elements.clear.addEventListener("click", () => {
    if (activeStreams.size > 0) return;
    openClearConfirm();
  });
  elements.confirmCancel?.addEventListener("click", closeClearConfirm);
  elements.confirmOk?.addEventListener("click", doClearConversations);
  elements.confirmOverlay?.addEventListener("click", event => {
    if (event.target === elements.confirmOverlay) closeClearConfirm();
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && elements.confirmOverlay && !elements.confirmOverlay.hidden) {
      closeClearConfirm();
    }
  });
  if (elements.apiKey) {
    removeStorage("localStorage", API_KEY_STORAGE);
    elements.apiKey.value = readStorage("sessionStorage", API_KEY_STORAGE) || "";
    elements.apiKey.addEventListener("input", () => {
      const val = elements.apiKey.value.trim();
      if (val) writeStorage("sessionStorage", API_KEY_STORAGE, val);
      else removeStorage("sessionStorage", API_KEY_STORAGE);
    });
    elements.apiKey.addEventListener("change", () => {
      if (activeStreams.size === 0 && !models.length) loadModels();
    });
  }
  elements.refresh.addEventListener("click", loadModels);
  elements.prompt.addEventListener("input", updateControls);
  elements.prompt.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault(); if (!elements.send.disabled) elements.form.requestSubmit();
    }
  });
  elements.welcome.querySelectorAll("[data-prompt]").forEach(button => button.addEventListener("click", () => {
    elements.prompt.value = button.dataset.prompt; updateControls(); elements.prompt.focus();
  }));
  elements.stop.addEventListener("click", () => {
    const s = activeStream();
    if (s) {
      s.controller.abort();
      s.activity = "Stopping…";
      elements.stop.disabled = true;
      setActivity("Stopping…");
    }
  });

  // SSE framing: handle arbitrary UTF-8 network chunks, CRLF, comments and multiline data.
  async function consumeSSE(response, onEvent) {
    if (!response.body) throw new Error("The server did not return a stream.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", data = [], finished = false;
    function line(raw) {
      if (raw.endsWith("\r")) raw = raw.slice(0, -1);
      if (raw === "") {
        if (!data.length) return;
        const value = data.join("\n"); data = [];
        if (value === "[DONE]") { finished = true; return; }
        onEvent(JSON.parse(value));
      } else if (raw.startsWith("data:")) data.push(raw.slice(5).replace(/^ /, ""));
    }
    function drain() {
      let end;
      while (!finished && (end = buffer.indexOf("\n")) !== -1) {
        line(buffer.slice(0, end)); buffer = buffer.slice(end + 1);
      }
    }
    try {
      while (!finished) {
        const chunk = await reader.read();
        if (chunk.done) {
          buffer += decoder.decode(); drain();
          if (buffer && !finished) line(buffer);
          if (!finished) line("");
          break;
        }
        buffer += decoder.decode(chunk.value, {stream: true}); drain();
      }
      if (!finished) throw new Error("Response stream ended before completion.");
    } finally { try { await reader.cancel(); } catch (_) {} reader.releaseLock(); }
  }
  let pendingAttachments = [];
  let recordingState = null;

  function renderAttachments() {
    if (!elements.attachmentStrip) return;
    elements.attachmentStrip.replaceChildren();
    if (!pendingAttachments.length) {
      elements.attachmentStrip.hidden = true;
      updateControls();
      return;
    }
    elements.attachmentStrip.hidden = false;
    for (const att of pendingAttachments) {
      const chip = create("div", "attachment-chip");
      if (att.kind === "image" && att.dataUrl) {
        const img = create("img", "attachment-thumb");
        img.src = att.dataUrl;
        img.alt = att.name || "Image";
        chip.append(img);
      } else {
        chip.append(create("span", "attachment-badge", (att.format || "wav").toUpperCase()));
      }
      chip.append(create("span", "attachment-name", att.name || (att.kind === "image" ? "image" : "audio")));
      const rm = create("button", "attachment-remove", "×");
      rm.type = "button";
      rm.setAttribute("aria-label", "Remove " + (att.name || "attachment"));
      rm.addEventListener("click", () => {
        pendingAttachments = pendingAttachments.filter(x => x.id !== att.id);
        renderAttachments();
      });
      chip.append(rm);
      elements.attachmentStrip.append(chip);
    }
    updateControls();
  }

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ""));
      reader.onerror = () => reject(new Error("Failed to read file"));
      reader.readAsDataURL(file);
    });
  }

  const AUDIO_ACCEPT = "audio/*,.wav,.mp3,.m4a,.aac,.ogg,.oga,.opus,.flac,.webm,.weba,.mp4,.amr,.aiff,.aif,.wma,.3gp,.mka,.caf,.alac,.spx,.wv,.ape,.ac3,.dts,.mpeg,.mpga,.mp2,.ra,.mid,.midi,.m4b,.m4r";
  const IMAGE_EXTENSIONS = new Set(["png", "jpg", "jpeg", "webp", "gif", "bmp", "avif", "heic", "heif", "tif", "tiff", "svg"]);
  const AUDIO_EXTENSIONS = new Set([
    "wav", "mp3", "m4a", "aac", "ogg", "oga", "opus", "flac", "webm", "weba", "mp4",
    "amr", "aiff", "aif", "wma", "3gp", "mka", "caf", "alac", "spx", "wv", "ape",
    "ac3", "dts", "mpeg", "mpga", "mp2", "ra", "mid", "midi", "m4b", "m4r", "au",
    "snd", "voc", "gsm", "tak", "tta", "mpc", "ofr", "shn", "dsf", "dff",
  ]);

  function fileExtension(name) {
    const base = String(name || "").trim();
    const dot = base.lastIndexOf(".");
    if (dot <= 0 || dot === base.length - 1) return "";
    return base.slice(dot + 1).toLowerCase().replace(/[^a-z0-9]/g, "");
  }

  function isImageFile(file) {
    const mime = (file?.type || "").split(";")[0].trim().toLowerCase();
    if (mime.startsWith("image/")) return true;
    const ext = fileExtension(file?.name);
    return !mime && IMAGE_EXTENSIONS.has(ext);
  }

  function isAudioFile(file) {
    const mime = (file?.type || "").split(";")[0].trim().toLowerCase();
    const ext = fileExtension(file?.name);
    if (mime.startsWith("audio/")) return true;
    if (mime === "application/ogg") return true;
    if (AUDIO_EXTENSIONS.has(ext)) return true;
    // Allow unknown/generic MIME types (e.g. application/octet-stream or empty) for any non-image audio file
    if ((!mime || mime === "application/octet-stream") && !IMAGE_EXTENSIONS.has(ext)) return true;
    return false;
  }

  function inferAudioFormat(name, mime) {
    const ext = fileExtension(name);
    if (ext && !IMAGE_EXTENSIONS.has(ext)) {
      return ext === "mpeg" ? "mp3" : ext;
    }
    const cleanMime = (mime || "").split(";")[0].trim().toLowerCase();
    if (cleanMime.includes("mpeg") || cleanMime.includes("mp3")) return "mp3";
    if (cleanMime.includes("opus")) return "opus";
    if (cleanMime.includes("ogg")) return "ogg";
    if (cleanMime.includes("webm")) return "webm";
    if (cleanMime.includes("flac")) return "flac";
    if (cleanMime.includes("mp4") || cleanMime.includes("m4a")) return "m4a";
    if (cleanMime.includes("aac")) return "aac";
    if (cleanMime.startsWith("audio/")) {
      const sub = cleanMime.slice(6).replace(/^x-/, "");
      if (sub) return sub;
    }
    return "wav";
  }

  async function addFiles(fileList) {
    if (!fileList || !fileList.length) return;
    for (const file of Array.from(fileList)) {
      const mime = (file.type || "").toLowerCase();
      if (isImageFile(file)) {
        if (file.size > 16 * 1024 * 1024) {
          setActivity("Image exceeds 16 MB limit.", true);
          continue;
        }
        try {
          const dataUrl = await readFileAsDataUrl(file);
          pendingAttachments.push({
            id: "att-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8),
            kind: "image",
            name: file.name || "image.png",
            mime: mime || "image/png",
            dataUrl,
          });
        } catch (_) {
          setActivity("Could not read image file.", true);
        }
      } else if (isAudioFile(file)) {
        if (file.size > 25 * 1024 * 1024) {
          setActivity("Audio exceeds 25 MB limit.", true);
          continue;
        }
        try {
          const dataUrl = await readFileAsDataUrl(file);
          const comma = dataUrl.indexOf(",");
          const base64 = comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl;
          const format = inferAudioFormat(file.name, mime);
          pendingAttachments.push({
            id: "att-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8),
            kind: "audio",
            name: file.name || ("audio." + format),
            mime: mime || ("audio/" + format),
            base64,
            format,
          });
        } catch (_) {
          setActivity("Could not read audio file.", true);
        }
      } else {
        setActivity("Unsupported file type: " + (file.name || mime || "unknown"), true);
      }
    }
    renderAttachments();
  }

  function encodeWav16kMono(chunks, inputSampleRate) {
    let totalLen = 0;
    for (const c of chunks) totalLen += c.length;
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) { merged.set(c, offset); offset += c.length; }
    const targetRate = 16000;
    const ratio = inputSampleRate / targetRate;
    const outLen = Math.max(1, Math.floor(merged.length / ratio));
    const buffer = new ArrayBuffer(44 + outLen * 2);
    const view = new DataView(buffer);
    const writeStr = (pos, s) => { for (let i = 0; i < s.length; i++) view.setUint8(pos + i, s.charCodeAt(i)); };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + outLen * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, targetRate, true);
    view.setUint32(28, targetRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, outLen * 2, true);
    for (let i = 0; i < outLen; i++) {
      const idx = Math.min(merged.length - 1, Math.floor(i * ratio));
      const s = Math.max(-1, Math.min(1, merged[idx]));
      view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buffer], {type: "audio/wav"});
  }

  async function toggleMicRecording() {
    if (!elements.micBtn) return;
    if (recordingState) {
      const rec = recordingState;
      recordingState = null;
      elements.micBtn.classList.remove("is-recording");
      elements.micBtn.setAttribute("aria-pressed", "false");
      try { rec.processor.disconnect(); rec.source.disconnect(); } catch (_) {}
      try { rec.stream.getTracks().forEach(t => t.stop()); } catch (_) {}
      const sr = rec.ctx.sampleRate || 16000;
      try { await rec.ctx.close(); } catch (_) {}
      const wavBlob = encodeWav16kMono(rec.chunks, sr);
      setActivity("Transcribing audio…");
      try {
        const fd = new FormData();
        fd.append("file", wavBlob, "recording.wav");
        fd.append("model", "whisper-1");
        fd.append("response_format", "json");
        const resp = await fetch("/v1/audio/transcriptions", {
          method: "POST",
          headers: authHeaders({}),
          body: fd,
        });
        if (resp.ok) {
          const data = await resp.json();
          const transcript = String(data.text || "").trim();
          if (transcript) {
            elements.prompt.value = (elements.prompt.value ? elements.prompt.value.trimEnd() + " " : "") + transcript;
            elements.prompt.focus();
            updateControls();
            setActivity("Audio transcribed");
            return;
          }
        }
      } catch (_) {}
      // Fallback: attach as input_audio chip when STT endpoint is unavailable.
      const dataUrl = await readFileAsDataUrl(wavBlob);
      const comma = dataUrl.indexOf(",");
      pendingAttachments.push({
        id: "att-" + Date.now() + "-" + Math.random().toString(36).slice(2, 8),
        kind: "audio",
        name: "recording.wav",
        mime: "audio/wav",
        base64: comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl,
        format: "wav",
      });
      renderAttachments();
      setActivity("Attached recorded WAV clip");
      return;
    }

    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      if (typeof document !== "undefined" && document.createElement) {
        const picker = document.createElement("input");
        picker.type = "file";
        picker.accept = AUDIO_ACCEPT;
        picker.setAttribute("capture", "user");
        picker.style.display = "none";
        picker.addEventListener("change", () => {
          if (picker.files?.length) addFiles(picker.files);
          picker.remove();
        });
        picker.addEventListener("cancel", () => picker.remove());
        document.body.appendChild(picker);
        picker.click();
        setActivity(!window.isSecureContext
          ? "HTTP mode: opened audio capture/file picker (HTTPS required for live in-browser mic)."
          : "Live mic API unavailable; opened audio file picker.");
      } else {
        setActivity(!window.isSecureContext
          ? "Microphone requires HTTPS (open via HTTPS URL, or tap attach for audio files)."
          : "Microphone unavailable (navigator.mediaDevices.getUserMedia unsupported).", true);
      }
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({audio: true});
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      const chunks = [];
      processor.onaudioprocess = ev => {
        const ch = ev.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(ch));
      };
      source.connect(processor);
      processor.connect(ctx.destination);
      recordingState = {stream, ctx, source, processor, chunks};
      elements.micBtn.classList.add("is-recording");
      elements.micBtn.setAttribute("aria-pressed", "true");
      setActivity("Recording… click mic again to stop");
    } catch (_) {
      setActivity("Microphone permission denied.", true);
    }
  }

  if (elements.attachBtn && elements.fileInput) {
    elements.attachBtn.addEventListener("click", () => elements.fileInput.click());
    elements.fileInput.addEventListener("change", () => {
      if (elements.fileInput.files?.length) addFiles(elements.fileInput.files);
      elements.fileInput.value = "";
    });
  }
  if (elements.micBtn) {
    elements.micBtn.addEventListener("click", toggleMicRecording);
  }
  if (elements.form) {
    elements.form.addEventListener("paste", ev => {
      const items = ev.clipboardData?.items;
      if (!items) return;
      const pasted = [];
      for (const item of Array.from(items)) {
        if (item.kind === "file" && ((item.type || "").startsWith("image/") || (item.type || "").startsWith("audio/"))) {
          const f = item.getAsFile();
          if (f) pasted.push(f);
        }
      }
      if (pasted.length) {
        ev.preventDefault();
        addFiles(pasted);
      }
    });
    let dragDepth = 0;
    elements.form.addEventListener("dragenter", ev => {
      ev.preventDefault();
      dragDepth += 1;
      elements.form.classList.add("is-dragover");
    });
    elements.form.addEventListener("dragover", ev => {
      ev.preventDefault();
    });
    elements.form.addEventListener("dragleave", ev => {
      ev.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) elements.form.classList.remove("is-dragover");
    });
    elements.form.addEventListener("drop", ev => {
      ev.preventDefault();
      dragDepth = 0;
      elements.form.classList.remove("is-dragover");
      if (ev.dataTransfer?.files?.length) addFiles(ev.dataTransfer.files);
    });
  }

  function serializeMessageContent(m) {
    if (m.role === "user" && Array.isArray(m.attachments) && m.attachments.length) {
      const blocks = [];
      if (m.content) blocks.push({type: "text", text: m.content});
      for (const att of m.attachments) {
        if (att.kind === "image" && att.dataUrl) {
          blocks.push({type: "image_url", image_url: {url: att.dataUrl}});
        } else if (att.kind === "audio" && att.base64) {
          blocks.push({type: "input_audio", input_audio: {data: att.base64, format: att.format || "wav"}});
        }
      }
      return blocks;
    }
    return m.content;
  }

  function requestHistory(chat) {
    return chat.messages
      .filter(m => m.role === "user" || (m.role === "assistant" && m.content && m.status !== "error" && m.status !== "streaming"))
      .map(m => ({role: m.role, content: serializeMessageContent(m)}));
  }
  async function generate(event) {
    event.preventDefault();
    const chat = current();
    const text = elements.prompt.value.trim();
    const attachments = pendingAttachments.slice();
    const chatId = chat.id;
    if (activeStreams.has(chatId) || (!text && !attachments.length) || !modelInfo(chat)) return;
    if (!chat.messages.length) {
      const fallbackTitle = attachments.some(a => a.kind === "image") ? "Image attachment" : "Audio attachment";
      chat.title = (text || fallbackTitle).replace(/\s+/g, " ").slice(0, 72);
    }
    const userMsg = attachments.length ? {role: "user", content: text, attachments} : {role: "user", content: text};
    chat.messages.push(userMsg);
    pendingAttachments = [];
    renderAttachments();
    const payload = {model: chat.model, messages: requestHistory(chat), stream: true,
      stream_options: {include_usage: true, include_zako_metrics: true}};
    const effort = resolvedThinkingMode(chat, modelInfo(chat));
    if (effort && effort !== "auto") {
      payload.reasoning_effort = effort;
      payload.enable_thinking = effort !== "off";
    }
    const reply = {role: "assistant", model: chat.model, content: "", reasoning: "", status: "streaming", metrics: null};
    chat.messages.push(reply);
    const controller = new AbortController();
    const streamState = {controller, reply, chatId, activity: "Preparing response…"};
    activeStreams.set(chatId, streamState);
    const isSelected = () => selected === chatId;
    const setStreamActivity = (msg, err = false) => {
      streamState.activity = msg;
      if (isSelected()) setActivity(msg, err);
    };
    const findLiveArticle = () => {
      if (!isSelected()) return null;
      const last = elements.messages.lastElementChild;
      return last && last._msgRef === reply ? last : null;
    };
    elements.prompt.value = "";
    autoFollow = true;
    save(); renderHistory(); renderThread(); updateControls(); setStreamActivity("Preparing response…");
    let frame = 0;
    const started = performance.now();
    let clientFirst = null, gotFinal = false;
    function flush() {
      frame = 0;
      const article = findLiveArticle();
      if (!article) return;
      const follow = autoFollow;
      const body = article.querySelector(".body");
      const reasoning = article.querySelector(".reasoning");
      const reasoningLabel = reasoning?.querySelector(".reasoning-label");
      const reasonBody = reasoning?.querySelector("pre");
      const stateEl = article.querySelector(".message-state");
      const rLen = article._renderedReasonLen || 0;
      if (reply.reasoning.length > rLen && reasoning && reasonBody) {
        const deltaR = reply.reasoning.slice(rLen);
        reasoning.hidden = false;
        reasoning.classList.add("is-thinking");
        if (reasoningLabel) reasoningLabel.textContent = "Thinking";
        if (stateEl) stateEl.hidden = true;
        reasonBody.append(document.createTextNode(deltaR));
        article._renderedReasonLen = reply.reasoning.length;
      }
      const tLen = article._renderedTextLen || 0;
      if (reply.content.length > tLen && body) {
        const deltaT = reply.content.slice(tLen);
        if (reasoning && reasoning.classList.contains("is-thinking")) {
          reasoning.classList.remove("is-thinking");
          if (reasoningLabel) reasoningLabel.textContent = "Thought process";
        }
        if (stateEl) stateEl.hidden = true;
        body.classList.add("has-content");
        body.append(document.createTextNode(deltaT));
        article._renderedTextLen = reply.content.length;
      }
      if (follow) bottom();
    }
    function schedule() { if (!frame && isSelected()) frame = requestAnimationFrame(flush); }
    try {
      const response = await fetch("/v1/chat/completions", {
        method: "POST", headers: authHeaders({"Content-Type": "application/json", "Accept": "text/event-stream"}),
        body: JSON.stringify(payload), signal: controller.signal,
      });
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        const baseMsg = error.error?.message || "Request failed (HTTP " + response.status + ")";
        if (response.status === 401 || response.status === 403) {
          throw new Error(baseMsg + " — sign in via My Account.");
        }
        throw new Error(baseMsg);
      }
      await consumeSSE(response, chunk => {
        if (chunk.error) throw new Error(chunk.error.message || "The engine returned an error.");
        if (chunk.zako_metrics) {
          reply.metrics = {...(reply.metrics || {}), ...chunk.zako_metrics};
          if (isSelected()) updateContext(reply.metrics);
          if (chunk.zako_metrics.phase === "complete") gotFinal = true;
          if (chunk.zako_metrics.phase === "generating") {
            const count = fmt(reply.metrics.output_tokens);
            setStreamActivity("Generating · " + count + " tokens · " + seconds(reply.metrics.ttft_ms) + " to first token");
          }
        }
        if (chunk.usage) {
          const u = chunk.usage;
          // Compatibility with a server that exposes usage but not the Zako extension.
          reply.metrics = {...(reply.metrics || {}),
            prompt_tokens: u.prompt_tokens, output_tokens: u.completion_tokens, context_used: u.total_tokens};
          if (isSelected()) updateContext(reply.metrics);
          gotFinal = true;
        }
        const choice = chunk.choices?.[0];
        if (!choice) return;
        if (choice.finish_reason) reply.finishReason = choice.finish_reason;
        const delta = choice.delta || {};
        const content = typeof delta.content === "string" ? delta.content : "";
        const thought = typeof delta.reasoning_content === "string" ? delta.reasoning_content : "";
        if ((content || thought) && clientFirst === null) {
          clientFirst = performance.now() - started;
          if (!finite(reply.metrics?.ttft_ms)) setStreamActivity("Generating · first streamed text in " + seconds(clientFirst));
          const ms = findLiveArticle()?.querySelector(".message-state");
          if (ms) ms.hidden = true;
        }
        if (content) reply.content += content;
        if (thought) reply.reasoning += thought;
        if (content || thought) schedule();
      });
      if (!gotFinal && !reply.finishReason) throw new Error("Incomplete response; no final metrics or finish reason.");
      reply.status = "complete";
      setStreamActivity(reply.finishReason === "length" ? "Output limit reached" : "Response complete");
    } catch (err) {
      reply.status = controller.signal.aborted ? "stopped" : "error";
      reply.error = controller.signal.aborted ? "" : err.message;
      setStreamActivity(controller.signal.aborted ? "" : "Request failed · " + err.message, !controller.signal.aborted);
    } finally {
      if (frame) cancelAnimationFrame(frame);
      const onThisChat = isSelected();
      const follow = onThisChat && autoFollow;
      if (onThisChat) flush();
      activeStreams.delete(chatId);
      // Partial stream data must not be presented as a completed engine receipt.
      if (reply.status !== "complete" && !gotFinal) reply.metrics = null;
      save();
      renderHistory();
      if (onThisChat) {
        renderThread(false);
        if (follow) bottom();
        updateContext();
        elements.prompt.focus({preventScroll: true});
      }
      updateControls();
    }
  }
  elements.form.addEventListener("submit", generate);
  async function startPlayground() {
    let user = null;
    try {
      const response = await fetch("/api/me", {cache: "no-store", credentials: "same-origin"});
      if (response.status === 401 || response.status === 403) {
        location.replace("/account?next=%2Fchat");
        return;
      }
      if (!response.ok) throw new Error("Account check failed (HTTP " + response.status + ")");
      const data = await response.json();
      user = normalizeMeUser(data);
      if (!user || user.must_change_password) {
        location.replace("/account?next=%2Fchat");
        return;
      }
    } catch (err) {
      elements.connection.textContent = "Disconnected";
      elements.connection.dataset.state = "offline";
      setActivity((err && err.message ? err.message : "Unable to reach server") + " · Refresh to retry.", true);
      chooseModel(); updateControls();
      return;
    }
    setUserMenuState(user);
    CHAT_KEY += ":" + user.id;
    removeStorage("localStorage", API_KEY_STORAGE);
    removeStorage("sessionStorage", API_KEY_STORAGE);
    restoreChats();
    render();
    await loadModels();
  }
  startPlayground();
});
