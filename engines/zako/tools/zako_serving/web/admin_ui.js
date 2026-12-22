(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.bootstrap) return;
  Z._loaded.bootstrap = true;
  const { SESSION_KEY, AUTO_REFRESH_MS, state, VIEW_TITLES, VIEW_ALIASES, writeStorage, apiRequest, closeConfirmModal } = Z;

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

    if (view === "operations" && state.authenticated) Z.refreshOperations();
    if (view === "cluster" && state.authenticated) Z.refreshWorkerPolicies();
    if (view === "users" && state.authenticated && Z.refreshInvites) Z.refreshInvites();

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
    Z.syncSysResPolling();
    Z.fetchSystemResources(true);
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
    Z.stopSysResPolling();
    writeStorage("sessionStorage", SESSION_KEY, null);
    if (wasSession) {
      apiRequest("POST", "/auth/logout", undefined).catch(() => {});
    }
    Z.hideKeyRevealBanner();
    const pwInput = document.getElementById("admin-login-pw");
    if (pwInput) pwInput.value = "";
    const totpWrap = document.getElementById("admin-login-totp-wrap");
    const totpInput = document.getElementById("admin-login-totp");
    if (totpWrap) { totpWrap.hidden = true; totpWrap.classList.remove("is-required-highlight"); }
    if (totpInput) totpInput.value = "";
    showAuthGate(reason || "");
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
    Z.renderAdminSecurityStatus();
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
        Z.fetchCluster("", true),
        Z.fetchModels("", true),
        loadAdminMe(""),
      ]);
      Z.renderAll();
      showDashboard();
      return true;
    } catch (err) {
      if (!silent) {
        let msg = err.message || "Authentication failed.";
        if (err.status === 403) {
          msg = "403 Forbidden — this account does not have admin privileges.";
        }
        showAuthGate(msg);
      }
      if (silent && err.status !== 401) showAuthGate(err.status === 403
        ? "This account cannot administer the gateway."
        : "Session check failed. " + (err.message || "Try refreshing."));
      return false;
    }
  }

  function stopAutoRefresh() {
    if (state.refreshTimer !== null) {
      window.clearInterval(state.refreshTimer);
      state.refreshTimer = null;
    }
  }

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
          Z.refreshSummary(true);
        }
      }, AUTO_REFRESH_MS);
    }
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
    Z.initCore();
    Z.initOverview();
    Z.initOperations();
    Z.initSettingsForm();
    Z.initUsers();
    Z.initKeys();
    Z.initWorkers();
    Z.initModels();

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
      Z.refreshSummary(false);
      Z.fetchSystemResources(true);
    });

    document.getElementById("sign-out-btn").addEventListener("click", () => {
      if (typeof Z.closeUserMenu === "function") Z.closeUserMenu(false);
      signOut("");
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
        if (nw.length < 8) {
          errEl.textContent = "New password must be at least 8 characters.";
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
          document.getElementById("admin-login-pw").value = "";
          await verifySessionAndEnter(false);
        } catch (err) {
          errEl.textContent = err.message || "Failed to update password.";
          errEl.hidden = false;
        } finally {
          btn.disabled = false;
        }
      });
    }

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

  Object.assign(Z, { resolveViewFromHash, setActiveView, openMobileSidebar, closeMobileSidebar, showAuthGate, showDashboard, signOut, loadAdminMe, verifySessionAndEnter, stopAutoRefresh, isEditingConsole, syncAutoRefresh });
})();
