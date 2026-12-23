(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.requests) return;
  Z._loaded.requests = true;
  const { state, el, clearNode, apiRequest, fmtInt, fmtTimeAgo, showToast, openConfirmModal } = Z;

  let initialized = false;
  let refreshInFlight = false;
  let filterTimer = null;
  let selectedId = null;
  let lastData = { active_count: 0, active: [], items: [] };

  function getFilters() {
    const val = (id) => {
      const node = document.getElementById(id);
      return node ? String(node.value || "").trim() : "";
    };
    return {
      q: val("req-filter-q"),
      user: val("req-filter-user"),
      key: val("req-filter-key"),
      model: val("req-filter-model"),
      status: val("req-filter-status"),
    };
  }

  function buildQuery() {
    const f = getFilters();
    const params = new URLSearchParams();
    params.set("limit", "150");
    if (f.q) params.set("q", f.q);
    if (f.user) params.set("user", f.user);
    if (f.key) params.set("key", f.key);
    if (f.model) params.set("model", f.model);
    if (f.status) params.set("status", f.status);
    return "/admin/api/requests?" + params.toString();
  }

  function fmtExactTime(ts) {
    if (!ts) return "—";
    const d = new Date(Number(ts) > 1e12 ? Number(ts) : Number(ts) * 1000);
    return Number.isNaN(d.getTime()) ? "—" : d.toLocaleString();
  }

  function fmtRelative(ts) {
    if (!ts) return "—";
    if (typeof fmtTimeAgo === "function") return fmtTimeAgo(ts);
    return fmtExactTime(ts);
  }

  function fmtLatency(row) {
    if (row.status === "in_flight") {
      const elapsed = Math.max(0, Date.now() - Number(row.created_at || 0) * 1000);
      return (elapsed / 1000).toFixed(1) + "s live";
    }
    const ms = Number(row.latency_ms || 0);
    if (ms >= 1000) return (ms / 1000).toFixed(2) + "s";
    return Math.round(ms) + " ms";
  }

  function statusBadge(row) {
    if (row.status === "in_flight") {
      return el("span", { className: "badge req-badge-live" }, [
        el("span", { className: "req-live-dot", "aria-hidden": "true" }),
        "In flight",
      ]);
    }
    if (row.status === "ok") {
      return el("span", { className: "badge badge-ok" }, row.http_status ? String(row.http_status) + " OK" : "OK");
    }
    const label = row.http_status ? String(row.http_status) + " " + row.status : (row.status || "error");
    return el("span", { className: "badge badge-danger" }, label);
  }

  function formatKeyCell(row) {
    const wrap = el("div", { className: "req-cell-stack" });
    if (row.key_name || row.key_prefix) {
      if (row.key_name) wrap.appendChild(el("span", { className: "req-primary" }, row.key_name));
      if (row.key_prefix) wrap.appendChild(el("code", { className: "req-mono-sub" }, /[.…]$/.test(row.key_prefix) ? row.key_prefix : row.key_prefix + "…"));
    } else if (row.key_id) {
      wrap.appendChild(el("code", { className: "req-mono-sub" }, row.key_id));
    } else {
      wrap.appendChild(el("span", { className: "req-muted" }, row.auth_method || "session"));
    }
    return wrap;
  }

  function formatCallerCell(row) {
    const wrap = el("div", { className: "req-cell-stack" });
    wrap.appendChild(el("span", { className: "req-primary" }, row.username || row.user_id || "anonymous"));
    if (row.auth_method) {
      wrap.appendChild(el("span", { className: "req-muted" }, row.auth_method));
    }
    return wrap;
  }

  function formatModelCell(row) {
    const wrap = el("div", { className: "req-cell-stack" });
    wrap.appendChild(el("code", { className: "req-model-code" }, row.model || "—"));
    const metaParts = [];
    if (row.node) metaParts.push(row.node);
    if (row.stream) metaParts.push("SSE");
    if (row.endpoint && row.endpoint !== "/v1/chat/completions") metaParts.push(row.endpoint);
    if (metaParts.length) {
      wrap.appendChild(el("span", { className: "req-muted" }, metaParts.join(" · ")));
    }
    return wrap;
  }

  function formatPreviewCell(row) {
    const wrap = el("div", { className: "req-preview-stack" });
    const reqText = (row.request_preview || "").replace(/\s+/g, " ").trim();
    const resText = (row.response_preview || "").replace(/\s+/g, " ").trim();
    wrap.appendChild(el("div", { className: "req-preview-line" }, reqText || "(empty prompt)"));
    if (resText) {
      wrap.appendChild(el("div", { className: "req-preview-reply" }, "→ " + resText));
    } else if (row.status === "in_flight") {
      wrap.appendChild(el("div", { className: "req-preview-reply" }, "→ streaming…"));
    }
    return wrap;
  }

  function renderRequestsTable() {
    const tbody = document.getElementById("requests-tbody");
    const countMeta = document.getElementById("requests-count-meta");
    const navPill = document.getElementById("nav-count-requests");
    if (!tbody) return;

    const active = Array.isArray(lastData.active) ? lastData.active : [];
    const items = Array.isArray(lastData.items) ? lastData.items : [];
    const activeCount = Number(lastData.active_count || active.length || 0);

    if (navPill) {
      navPill.textContent = String(activeCount > 0 ? activeCount : items.length);
      navPill.classList.toggle("is-live", activeCount > 0);
    }
    if (countMeta) {
      countMeta.textContent = activeCount + " in flight · " + items.length + " recent";
    }

    const rows = active.concat(items);
    clearNode(tbody);
    if (!rows.length) {
      const tr = el("tr");
      const td = el("td", { colSpan: "7", className: "table-empty" }, "No matching requests logged yet.");
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    rows.forEach((row) => {
      const tr = el("tr", {
        className: "req-row" + (row.status === "in_flight" ? " is-live" : "") + (selectedId === row.id ? " is-selected" : ""),
        tabIndex: 0,
      });
      tr.addEventListener("click", () => selectRequest(row.id));
      tr.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectRequest(row.id);
        }
      });

      const tdTime = el("td", { title: fmtExactTime(row.created_at) }, fmtRelative(row.created_at));
      const tdCaller = el("td", {}, formatCallerCell(row));
      const tdKey = el("td", {}, formatKeyCell(row));
      const tdModel = el("td", {}, formatModelCell(row));
      const tdStatus = el("td", {}, statusBadge(row));

      const tokText = (row.prompt_tokens || row.completion_tokens)
        ? (fmtInt(row.prompt_tokens || 0) + " → " + fmtInt(row.completion_tokens || 0))
        : "—";
      const tdMetrics = el("td", {}, el("div", { className: "req-cell-stack" }, [
        el("span", { className: "req-primary" }, tokText),
        el("span", { className: "req-muted" }, fmtLatency(row)),
      ]));
      const tdPreview = el("td", { className: "req-preview-col" }, formatPreviewCell(row));

      tr.append(tdTime, tdCaller, tdKey, tdModel, tdStatus, tdMetrics, tdPreview);
      tbody.appendChild(tr);
    });
  }

  function renderInspector(entry) {
    const panel = document.getElementById("request-inspector");
    if (!panel) return;
    if (!entry) {
      panel.hidden = true;
      return;
    }
    panel.hidden = false;

    const title = document.getElementById("req-insp-title");
    const meta = document.getElementById("req-insp-meta");
    const reqPre = document.getElementById("req-insp-request");
    const resPre = document.getElementById("req-insp-response");

    if (title) {
      const who = entry.username || entry.user_id || "anonymous";
      title.textContent = who + " · " + (entry.model || "unknown");
    }
    if (meta) {
      clearNode(meta);
      const chips = [
        ["Status", entry.status + (entry.http_status ? " (" + entry.http_status + ")" : "")],
        ["Key", entry.key_name ? (entry.key_name + (entry.key_prefix ? " [" + (/[.…]$/.test(entry.key_prefix) ? entry.key_prefix : entry.key_prefix + "…") + "]" : "")) : (entry.key_prefix || entry.auth_method || "session")],
        ["Endpoint", entry.endpoint || "—"],
        ["Node", entry.node || "—"],
        ["Mode", entry.stream ? "Streaming (SSE)" : "Non-streaming"],
        ["Tokens", fmtInt(entry.prompt_tokens || 0) + " in / " + fmtInt(entry.completion_tokens || 0) + " out"],
        ["Latency", fmtLatency(entry)],
        ["Time", fmtExactTime(entry.created_at)],
      ];
      chips.forEach(([k, v]) => {
        meta.appendChild(el("div", { className: "req-meta-chip" }, [
          el("span", { className: "req-meta-k" }, k),
          el("span", { className: "req-meta-v" }, String(v)),
        ]));
      });
    }
    if (reqPre) reqPre.textContent = entry.request_content || "(empty request content)";
    if (resPre) {
      resPre.textContent = entry.response_content
        || (entry.status === "in_flight" ? "(streaming in progress — refresh or wait for completion…)" : "(empty response content)");
    }
  }

  async function selectRequest(id) {
    selectedId = id;
    renderRequestsTable();
    try {
      const entry = await apiRequest("GET", "/admin/api/requests/" + encodeURIComponent(id));
      if (selectedId === id) renderInspector(entry);
    } catch (err) {
      showToast("Failed to load request details: " + err.message, "error");
    }
  }

  async function refreshRequests(silent) {
    if (!state.authenticated || refreshInFlight) return;
    refreshInFlight = true;
    try {
      const data = await apiRequest("GET", buildQuery());
      lastData = data || { active_count: 0, active: [], items: [] };
      renderRequestsTable();
      if (selectedId) {
        const stillLive = (lastData.active || []).some((r) => r.id === selectedId);
        if (stillLive) {
          const entry = await apiRequest("GET", "/admin/api/requests/" + encodeURIComponent(selectedId));
          if (selectedId === entry.id) renderInspector(entry);
        }
      }
    } catch (err) {
      if (!silent) showToast("Failed to load requests: " + err.message, "error");
    } finally {
      refreshInFlight = false;
    }
  }

  function scheduleFilterRefresh() {
    if (filterTimer) window.clearTimeout(filterTimer);
    filterTimer = window.setTimeout(() => refreshRequests(true), 180);
  }

  function copyPre(id, label) {
    const node = document.getElementById(id);
    if (!node || !navigator.clipboard) return;
    navigator.clipboard.writeText(node.textContent || "").then(
      () => showToast(label + " copied.", "ok"),
      () => showToast("Copy failed.", "error"),
    );
  }

  function initRequests() {
    if (initialized) return;
    initialized = true;

    ["req-filter-q", "req-filter-user", "req-filter-key", "req-filter-model"].forEach((id) => {
      const inp = document.getElementById(id);
      if (inp) inp.addEventListener("input", scheduleFilterRefresh);
    });
    const statusSel = document.getElementById("req-filter-status");
    if (statusSel) statusSel.addEventListener("change", () => refreshRequests(false));

    const refreshBtn = document.getElementById("req-refresh-btn");
    if (refreshBtn) refreshBtn.addEventListener("click", () => refreshRequests(false));

    const clearBtn = document.getElementById("req-clear-btn");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        openConfirmModal({
          title: "Clear request history",
          body: "Delete all persisted request traffic logs? Active in-flight requests are unaffected.",
          confirmLabel: "Clear logs",
          onConfirm: async () => {
            try {
              const res = await apiRequest("DELETE", "/admin/api/requests");
              selectedId = null;
              renderInspector(null);
              showToast("Cleared " + fmtInt((res && res.cleared) || 0) + " logged requests.", "ok");
              await refreshRequests(true);
            } catch (err) {
              showToast("Clear failed: " + err.message, "error");
            }
          },
        });
      });
    }

    const closeBtn = document.getElementById("req-insp-close");
    if (closeBtn) {
      closeBtn.addEventListener("click", () => {
        selectedId = null;
        renderInspector(null);
        renderRequestsTable();
      });
    }

    const copyReq = document.getElementById("req-insp-copy-req");
    if (copyReq) copyReq.addEventListener("click", () => copyPre("req-insp-request", "Request content"));
    const copyRes = document.getElementById("req-insp-copy-res");
    if (copyRes) copyRes.addEventListener("click", () => copyPre("req-insp-response", "Response content"));
  }

  Object.assign(Z, { initRequests, refreshRequests });
})();
