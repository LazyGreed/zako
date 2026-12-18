(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.operations) return;
  Z._loaded.operations = true;
  const { state, el, parseTimestamp, showToast, apiRequest } = Z;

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
      let normalizedSettings = payload;
      if (updated && Array.isArray(updated.settings)) {
        const map = { ...payload };
        for (const row of updated.settings) {
          if (!row || typeof row.key !== "string") continue;
          if (row.key === "auth_enabled") {
            map[row.key] = row.value === true || row.value === "true" || row.value === "1";
          } else if (Object.prototype.hasOwnProperty.call(payload, row.key)) {
            const num = Number(row.value);
            if (Number.isFinite(num)) map[row.key] = num;
          }
        }
        normalizedSettings = map;
      } else if (updated && updated.settings && typeof updated.settings === "object") {
        normalizedSettings = updated.settings;
      } else if (updated && typeof updated === "object" && !Array.isArray(updated)) {
        normalizedSettings = updated;
      }
      if (state.summary) {
        state.summary.settings = normalizedSettings;
      }
      renderSettingsForm(normalizedSettings);
      Z.renderHeaderStatus();
      showToast("Settings saved.", "ok");
      await Z.refreshSummary(true);
    } catch (err) {
      showToast("Failed to save settings: " + err.message, "error");
    } finally {
      saveBtn.disabled = false;
      saveBtn.textContent = "Save settings";
    }
  }

  let opsCursor = null;

  let opsLoading = false;

  function renderOpsSessions(rows) {
    const root=document.getElementById("ops-sessions");
    if (!rows.length) { Z.opsEmpty(root,4,"No active sessions.");return; }
    root.replaceChildren();
    for (const session of rows) {
      const one=el("button",{type:"button",className:"btn-outline btn-xs",textContent:"Revoke"});
      const all=el("button",{type:"button",className:"btn-danger-ghost btn-xs",textContent:"Revoke account sessions"});
      one.addEventListener("click",()=>{if(window.confirm("Revoke this session?"))Z.opsMutation("sessions/revoke",{id:session.id},one,"Revoking session…");});
      all.addEventListener("click",()=>{if(window.confirm("Sign out every session for "+session.username+"?"))Z.opsMutation("sessions/revoke-user",{user_id:session.user_id},all,"Revoking account sessions…");});
      root.append(el("tr",null,[el("td",{textContent:session.username}),el("td",{textContent:session.role}),el("td",{textContent:new Date(session.expires_at*1000).toLocaleString()}),el("td",null,el("div",{className:"row-actions"},[one,all]))]));
    }
  }

  async function loadOpsAudit(older=false) {
    const root=document.getElementById("ops-audit"), next=document.getElementById("ops-older");
    const data=await apiRequest("GET","/admin/api/operations/audit?limit=100"+(older&&opsCursor?"&before="+opsCursor:""));
    const rows=data.events||[];
    if (!older) root.replaceChildren();
    if (!rows.length&&!older) {Z.opsEmpty(root,4,"No operator events recorded yet.");}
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
      let rows = [];
      if (Array.isArray(data)) {
        rows = data;
      } else if (data && typeof data === "object") {
        if (Array.isArray(data.events) || Array.isArray(data.items) || Array.isArray(data.audit)) {
          rows = data.events || data.items || data.audit || [];
        } else if (Array.isArray(data.audit_events) || Array.isArray(data.operator_events)) {
          const auditRows = Array.isArray(data.audit_events) ? data.audit_events : [];
          const opRows = Array.isArray(data.operator_events) ? data.operator_events : [];
          rows = [...auditRows, ...opRows]
            .sort((a, b) => Number(b.timestamp ?? b.ts ?? 0) - Number(a.timestamp ?? a.ts ?? 0))
            .slice(0, 25);
        }
      }
      if (!rows.length) {
        Z.opsEmpty(tbody, 5, "No recent audit events.");
        return;
      }
      tbody.replaceChildren();
      for (const ev of rows) {
        const tsRaw = ev.timestamp ?? ev.ts ?? ev.created_at ?? ev.time;
        const tsText = formatAuditTimestamp(tsRaw);
        const tsDate = parseTimestamp(tsRaw);
        const actor = ev.actor ?? ev.actor_name ?? ev.user ?? ev.username ?? "—";
        const action = ev.action ?? ev.event_type ?? (ev.method && ev.route ? `${ev.method} ${ev.route}` : ev.event ?? "—");
        const target = ev.target ?? (ev.target_type && ev.target_id ? `${ev.target_type}:${ev.target_id}` : ev.target_id ?? ev.resource ?? ev.node ?? ev.route ?? "—");
        const detail = ev.detail !== undefined
          ? formatAuditDetail(ev.detail)
          : ev.details !== undefined
            ? formatAuditDetail(ev.details)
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
        Z.opsEmpty(tbody, 5, "Administrator access required.");
      } else {
        section.hidden = false;
        Z.opsEmpty(tbody, 5, "Audit feed unavailable.");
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
      const rawGroups = data && typeof data === "object" ? (data.groups ?? data.routing_groups) : null;
      let entries = [];
      if (Array.isArray(rawGroups)) {
        for (const item of rawGroups) {
          if (!item || typeof item.name !== "string" || !item.name) continue;
          let members = [];
          if (Array.isArray(item.members)) {
            members = item.members;
          } else if (typeof item.members_json === "string") {
            try {
              const parsed = JSON.parse(item.members_json);
              if (Array.isArray(parsed)) members = parsed;
            } catch {}
          }
          entries.push([item.name, {
            members,
            strategy: item.strategy || "priority",
            description: item.description || "",
          }]);
        }
      } else if (rawGroups && typeof rawGroups === "object") {
        entries = Object.entries(rawGroups);
      }
      state.routingGroupNames = entries.map(([name]) => name);
      Z.renderKeyPolicyModelsPicker();
      if (!entries.length) {
        Z.opsEmpty(tbody, 5, "No routing groups configured.");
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
        Z.opsEmpty(tbody, 5, "Administrator access required.");
      } else {
        section.hidden = false;
        Z.opsEmpty(tbody, 5, "Routing groups unavailable.");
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
        Z.opsEmpty(tbody, 5, "No recent routing decisions.");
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
        Z.opsEmpty(tbody, 5, "Administrator access required.");
      } else {
        section.hidden = false;
        Z.opsEmpty(tbody, 5, "Routing inspector unavailable.");
      }
    } finally {
      if (refreshBtn) refreshBtn.disabled = false;
    }
  }

  async function refreshOperations() {
    if (opsLoading) return;
    opsLoading=true;
    Z.opsMessage("Refreshing…");
    try {
      const data=await apiRequest("GET","/admin/api/operations/overview");
      Z.renderOperationNodes(data);
      const privileged=data.role==="super_admin";
      document.getElementById("ops-export").disabled=!privileged;
      document.getElementById("ops-older").disabled=!privileged;
      if (privileged) {
        const sessions=await apiRequest("GET","/admin/api/operations/sessions");
        renderOpsSessions(sessions.sessions||[]);
        await loadOpsAudit();
      } else {
        Z.opsEmpty(document.getElementById("ops-sessions"),4,"Super-admin access required.");
        Z.opsEmpty(document.getElementById("ops-audit"),4,"Super-admin access required.");
      }
      await Promise.all([
        loadRoutingGroups(),
        loadRoutingDecisions(),
        loadRecentAuditEvents(),
      ]);
      Z.opsMessage("Last refreshed "+new Date().toLocaleTimeString()+".");
    } catch(err) { Z.opsMessage(err.message); }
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
    document.getElementById("ops-older").addEventListener("click",()=>loadOpsAudit(true).catch(e=>Z.opsMessage(e.message)));
    document.getElementById("ops-export").addEventListener("click",async()=>{
      try {
        const data=await apiRequest("GET","/admin/api/operations/export");
        const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
        const link=el("a",{href:url,download:"zako-operations-"+new Date().toISOString().slice(0,10)+".json"});
        document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
        showToast("Snapshot exported. Keep account and usage data private.","ok");
      } catch(err) {Z.opsMessage(err.message);}
    });
  }

  function initSettingsForm() {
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

  }

  Object.assign(Z, { renderSettingsForm, setSettingsDirty, handleSaveSettings, renderOpsSessions, loadOpsAudit, formatAuditTimestamp, formatAuditDetail, loadRecentAuditEvents, loadRoutingGroups, handleSaveRoutingGroup, loadRoutingDecisions, refreshOperations, initOperations, initSettingsForm });
})();
