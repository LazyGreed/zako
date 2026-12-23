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

    if (view === "requests" && state.authenticated && Z.refreshRequests) Z.refreshRequests(false);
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
    if (typeof closeAdminTotpModal === "function") closeAdminTotpModal(false);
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
    Z.initRequests();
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

    // --- Admin 6-digit 2FA modal controller (auto-verifies on 6th digit) ---
    let pendingAdminCreds = null;
    let adminTotpInFlight = false;
    const adminTotpModal = document.getElementById("admin-totp-modal");
    const adminTotpGrid = document.getElementById("admin-totp-otp-grid");
    const adminTotpBoxes = adminTotpGrid ? Array.from(adminTotpGrid.querySelectorAll(".otp-digit")) : [];
    const adminTotpErrorEl = document.getElementById("admin-totp-modal-error");
    const adminTotpStatusEl = document.getElementById("admin-totp-modal-status");
    const adminTotpAccountEl = document.getElementById("admin-totp-modal-account");
    const adminTotpCancelBtn = document.getElementById("admin-totp-modal-cancel");
    const adminTotpCloseBtn = document.getElementById("admin-totp-modal-close");

    function syncAdminOtpClasses() {
      for (const box of adminTotpBoxes) {
        box.classList.toggle("is-filled", box.value.length === 1);
      }
    }

    function clearAdminOtpBoxes() {
      for (const box of adminTotpBoxes) {
        box.value = "";
        box.classList.remove("is-filled");
      }
    }

    function setAdminTotpBusy(busy) {
      adminTotpInFlight = busy;
      for (const box of adminTotpBoxes) box.disabled = busy;
      if (adminTotpCancelBtn) adminTotpCancelBtn.disabled = busy;
      if (adminTotpCloseBtn) adminTotpCloseBtn.disabled = busy;
      if (adminTotpStatusEl) adminTotpStatusEl.hidden = !busy;
    }

    function openAdminTotpModal(creds) {
      pendingAdminCreds = creds;
      clearAdminOtpBoxes();
      setAdminTotpBusy(false);
      if (adminTotpGrid) adminTotpGrid.classList.remove("is-error", "is-shake");
      if (adminTotpErrorEl) {
        adminTotpErrorEl.textContent = "";
        adminTotpErrorEl.hidden = true;
      }
      if (adminTotpAccountEl) adminTotpAccountEl.textContent = creds.identifier || "your account";
      if (adminTotpModal) adminTotpModal.hidden = false;
      requestAnimationFrame(() => {
        if (adminTotpBoxes[0]) adminTotpBoxes[0].focus();
      });
    }

    function closeAdminTotpModal(returnFocus) {
      if (adminTotpInFlight) return;
      pendingAdminCreds = null;
      clearAdminOtpBoxes();
      if (adminTotpGrid) adminTotpGrid.classList.remove("is-error", "is-shake");
      if (adminTotpErrorEl) {
        adminTotpErrorEl.textContent = "";
        adminTotpErrorEl.hidden = true;
      }
      if (adminTotpStatusEl) adminTotpStatusEl.hidden = true;
      if (adminTotpModal) adminTotpModal.hidden = true;
      if (returnFocus) {
        const btn = document.getElementById("admin-login-submit");
        if (btn) btn.focus();
      }
    }

    async function completeAdminLoginSuccess(loginRes, password) {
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
    }

    async function submitAdminTotpCode(code) {
      if (adminTotpInFlight || !pendingAdminCreds || code.length !== 6) return;
      const creds = pendingAdminCreds;
      if (adminTotpGrid) adminTotpGrid.classList.remove("is-error", "is-shake");
      if (adminTotpErrorEl) adminTotpErrorEl.hidden = true;
      setAdminTotpBusy(true);
      try {
        const loginRes = await apiRequest(
          "POST",
          "/auth/login",
          { identifier: creds.identifier, password: creds.password, totp_code: code },
          ""
        );
        setAdminTotpBusy(false);
        closeAdminTotpModal(false);
        await completeAdminLoginSuccess(loginRes, creds.password);
      } catch (err) {
        setAdminTotpBusy(false);
        clearAdminOtpBoxes();
        if (adminTotpGrid) {
          adminTotpGrid.classList.add("is-error");
          adminTotpGrid.classList.remove("is-shake");
          void adminTotpGrid.offsetWidth;
          adminTotpGrid.classList.add("is-shake");
        }
        if (adminTotpErrorEl) {
          adminTotpErrorEl.textContent = err.message || "Invalid authentication code. Please try again.";
          adminTotpErrorEl.hidden = false;
        }
        if (adminTotpBoxes[0]) adminTotpBoxes[0].focus();
      }
    }

    function applyAdminOtpDigits(startIdx, rawText) {
      const digits = String(rawText || "").replace(/\D/g, "").slice(0, 6);
      if (!digits) return;
      if (adminTotpGrid) adminTotpGrid.classList.remove("is-error", "is-shake");
      if (adminTotpErrorEl) adminTotpErrorEl.hidden = true;
      const base = digits.length >= 6 ? 0 : startIdx;
      for (let i = 0; i < digits.length && base + i < adminTotpBoxes.length; i++) {
        adminTotpBoxes[base + i].value = digits[i];
      }
      syncAdminOtpClasses();
      const fullCode = adminTotpBoxes.map((b) => b.value).join("");
      if (fullCode.length === 6) {
        submitAdminTotpCode(fullCode);
        return;
      }
      const nextIdx = Math.min(base + digits.length, adminTotpBoxes.length - 1);
      adminTotpBoxes[nextIdx].focus();
    }

    adminTotpBoxes.forEach((box, idx) => {
      box.addEventListener("focus", () => box.select());
      box.addEventListener("input", () => {
        if (adminTotpInFlight) return;
        const digits = box.value.replace(/\D/g, "");
        if (!digits) {
          box.value = "";
          syncAdminOtpClasses();
          return;
        }
        if (digits.length > 1) {
          applyAdminOtpDigits(idx, digits);
          return;
        }
        box.value = digits;
        if (adminTotpGrid) adminTotpGrid.classList.remove("is-error", "is-shake");
        if (adminTotpErrorEl) adminTotpErrorEl.hidden = true;
        syncAdminOtpClasses();
        const fullCode = adminTotpBoxes.map((b) => b.value).join("");
        if (fullCode.length === 6) {
          submitAdminTotpCode(fullCode);
        } else if (idx < adminTotpBoxes.length - 1) {
          adminTotpBoxes[idx + 1].focus();
        }
      });
      box.addEventListener("keydown", (e) => {
        if (adminTotpInFlight) {
          e.preventDefault();
          return;
        }
        if (e.key === "Backspace") {
          if (box.value) {
            box.value = "";
            syncAdminOtpClasses();
            e.preventDefault();
          } else if (idx > 0) {
            e.preventDefault();
            adminTotpBoxes[idx - 1].value = "";
            syncAdminOtpClasses();
            adminTotpBoxes[idx - 1].focus();
          }
        } else if (e.key === "ArrowLeft" && idx > 0) {
          e.preventDefault();
          adminTotpBoxes[idx - 1].focus();
        } else if (e.key === "ArrowRight" && idx < adminTotpBoxes.length - 1) {
          e.preventDefault();
          adminTotpBoxes[idx + 1].focus();
        } else if (e.key === "Escape") {
          e.preventDefault();
          closeAdminTotpModal(true);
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
        if (adminTotpInFlight) return;
        const pasted = (e.clipboardData || window.clipboardData)?.getData("text") || "";
        applyAdminOtpDigits(idx, pasted);
      });
    });

    if (adminTotpCancelBtn) adminTotpCancelBtn.addEventListener("click", () => closeAdminTotpModal(true));
    if (adminTotpCloseBtn) adminTotpCloseBtn.addEventListener("click", () => closeAdminTotpModal(true));
    if (adminTotpModal) {
      adminTotpModal.addEventListener("click", (e) => {
        if (e.target === adminTotpModal) closeAdminTotpModal(true);
      });
    }

    if (loginForm) {
      loginForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const errEl = document.getElementById("admin-login-error");
        const submitBtn = document.getElementById("admin-login-submit");
        errEl.hidden = true;
        const creds = {
          identifier: document.getElementById("admin-login-id").value.trim(),
          password: document.getElementById("admin-login-pw").value,
        };

        submitBtn.disabled = true;
        submitBtn.textContent = "Checking…";
        try {
          const loginRes = await apiRequest("POST", "/auth/login", creds, "");
          await completeAdminLoginSuccess(loginRes, creds.password);
        } catch (err) {
          if (err.code === "totp_required") {
            openAdminTotpModal(creds);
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
