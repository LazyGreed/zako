(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.overview) return;
  Z._loaded.overview = true;
  const { state, updateThemeButtons, el, clearNode, fmtInt, fmtCompact, copyText, showToast, apiRequest } = Z;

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
    const activeReqs = Number((state.summary && state.summary.active_requests) || 0);
    const reqPill = document.getElementById("nav-count-requests");
    if (reqPill && (activeReqs > 0 || state.activeView !== "requests")) {
      reqPill.textContent = String(activeReqs);
      reqPill.classList.toggle("is-live", activeReqs > 0);
    }
  }

  function workerLoadMeter(name, active, capacity) {
    const cap = Number(capacity);
    if (capacity === null || capacity === undefined || !Number.isFinite(cap) || cap <= 0) return null;
    const used = Math.max(0, Number(active) || 0);
    const clamped = Math.min(used, cap);
    const pct = Math.min(100, Math.round((clamped / cap) * 100));
    const loadState = clamped <= 0 ? "idle" : pct >= 100 ? "full" : pct >= 80 ? "high" : "normal";
    const who = name ? `${name}: ` : "";
    const fill = el("span", { className: "worker-load-meter-fill" });
    fill.style.width = `${pct}%`;
    return el("span", {
      className: "worker-load-meter",
      role: "meter",
      "aria-valuemin": "0",
      "aria-valuemax": String(cap),
      "aria-valuenow": String(clamped),
      "aria-label": `${who}${used} of ${cap} concurrency in use`,
      title: `${used} / ${cap}`,
      dataset: { loadState },
    }, [fill]);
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
          const active = Number(n.active_requests || 0);
          const capacity = n.effective_concurrency ?? n.max_concurrent;
          const cap = Number(capacity);
          const hasCapacity = capacity !== null && capacity !== undefined && Number.isFinite(cap) && cap > 0;
          const meter = workerLoadMeter(n.name, active, capacity);
          const countTitle = hasCapacity ? undefined : "Concurrency capacity unknown";
          nodesTbody.appendChild(
            el("tr", {}, [
              el("td", { className: "mono-cell", textContent: n.name || "—" }),
              el("td", { className: "mono-cell", textContent: n.tier || "auto" }),
              el("td", { className: "num" }, [
                el("span", { className: "worker-active-cell" }, [
                  el("span", { className: "worker-count", title: countTitle, textContent: `${fmtInt(active)} / ${hasCapacity ? fmtInt(cap) : "?"}` }),
                  meter,
                ]),
              ]),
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
        Z.fetchCluster(undefined, true),
        Z.fetchModels(undefined, true),
        Z.refreshWorkerPolicies(true),
        (state.activeView === "requests" && Z.refreshRequests) ? Z.refreshRequests(true) : Promise.resolve(),
      ]);
      state.summary = data;
      state.lastUpdatedAt = new Date();
      if (!silent || !Z.isEditingConsole()) renderAll();
      else renderFooterTimestamp();
    } catch (err) {
      if (err.status === 401 || err.status === 403) {
        Z.signOut("Session expired or admin key revoked (" + err.status + "). Please sign in again.");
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

  function renderAll() {
    if (!state.summary) return;
    renderHeaderStatus();
    renderKpis();
    if (!state.settingsDirty) {
      Z.renderSettingsForm(state.summary.settings || {});
    }
    Z.renderUsersTable();
    Z.renderKeyUserSelectors();
    Z.renderKeyPolicyModelsPicker();
    Z.renderKeysTable();
    Z.renderClusterPanel();
    Z.renderModelsTable();
    if (typeof Z.renderLeaderboard === "function") Z.renderLeaderboard();
    if (typeof Z.renderPiSetup === "function") Z.renderPiSetup();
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

  function renderFooterTimestamp() {
    const node = document.getElementById("last-updated");
    if (!node || !state.lastUpdatedAt) return;
    node.textContent = "Last synced " + state.lastUpdatedAt.toLocaleTimeString();
  }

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

  function initOverview() {
    const endpoint = document.getElementById("gateway-base-url");
    if (endpoint) endpoint.textContent = window.location.origin + "/v1";
    const copyEndpoint = document.getElementById("copy-gateway-url");
    if (copyEndpoint) copyEndpoint.addEventListener("click", async () => {
      const ok = await copyText(endpoint.textContent);
      showToast(ok ? "Base URL copied." : "Select and copy the URL manually.", ok ? "ok" : "error");
    });
    updateThemeButtons();

    // Overview quick jump links
    document.querySelectorAll("[data-jump-view]").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        Z.setActiveView(link.dataset.jumpView, { updateHash: true, scrollTop: true });
      });
    });

  }

  Object.assign(Z, { renderSidebarCounts, renderOverviewQuickTables, refreshSummary, renderAll, renderHeaderStatus, renderKpis, renderFooterTimestamp, renderAdminSecurityStatus, initOverview });
})();
