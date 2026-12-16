(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.models) return;
  Z._loaded.models = true;
  const { state, el, clearNode, fmtInt, fmtCompact, showToast, apiRequest, openConfirmModal } = Z;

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
      return state.models;
    } catch (err) {
      if (!silent) showToast("Failed to load models: " + err.message, "error");
      return [];
    }
  }

  function readOptionalPositiveInt(id) {
    const raw = (document.getElementById(id)?.value || "").trim();
    if (!raw) return null;
    const n = Number(raw);
    return Number.isFinite(n) && n > 0 ? Math.floor(n) : null;
  }

  function readModelFormPayload() {
    const idleTimeout = Number(document.getElementById("m-idle-timeout")?.value || 300);
    return {
      model_id: (document.getElementById("mc-model-id")?.value || "").trim(),
      display_name: (document.getElementById("mc-display-name")?.value || "").trim(),
      max_ctx: Number(document.getElementById("mc-max-ctx")?.value || 0),
      max_tokens: Number(document.getElementById("mc-max-tokens")?.value || 0),
      rpm_limit: readOptionalPositiveInt("mc-rpm-limit"),
      tpm_limit: readOptionalPositiveInt("mc-tpm-limit"),
      keep_hot: Boolean(document.getElementById("m-keep-hot")?.checked),
      idle_timeout_sec: Number.isFinite(idleTimeout) && idleTimeout > 0 ? Math.floor(idleTimeout) : 300,
      enabled: Boolean(document.getElementById("mc-enabled")?.checked),
    };
  }

  function defaultModelLimits(modelId) {
    const lower = String(modelId || "").toLowerCase();
    if (lower.includes("gemma")) {
      return { max_ctx: 131072, max_tokens: 16384 };
    }
    return { max_ctx: 131072, max_tokens: 32768 };
  }

  function populateModelForm(m) {
    const defaults = defaultModelLimits(m.model_id);
    const editor = document.getElementById("model-editor");
    if (editor) editor.open = true;
    document.getElementById("mc-model-id").value = m.model_id || "";
    document.getElementById("mc-display-name").value = m.display_name || "";
    document.getElementById("mc-max-ctx").value = m.max_ctx !== undefined && m.max_ctx !== null ? m.max_ctx : defaults.max_ctx;
    document.getElementById("mc-max-tokens").value = m.max_tokens !== undefined && m.max_tokens !== null ? m.max_tokens : defaults.max_tokens;
    document.getElementById("mc-rpm-limit").value = m.rpm_limit !== undefined && m.rpm_limit !== null ? m.rpm_limit : "";
    document.getElementById("mc-tpm-limit").value = m.tpm_limit !== undefined && m.tpm_limit !== null ? m.tpm_limit : "";
    const keepHotEl = document.getElementById("m-keep-hot");
    if (keepHotEl) keepHotEl.checked = Boolean(m.keep_hot);
    const idleEl = document.getElementById("m-idle-timeout");
    if (idleEl) idleEl.value = m.idle_timeout_sec !== undefined ? m.idle_timeout_sec : (m.idle_timeout_s !== undefined ? m.idle_timeout_s : 300);
    document.getElementById("mc-enabled").checked = m.enabled !== undefined ? Boolean(m.enabled) : true;
    document.getElementById("mc-model-id").scrollIntoView({ behavior: "smooth", block: "center" });
    document.getElementById("mc-model-id").focus();
  }

  function resetModelForm() {
    document.getElementById("mc-model-id").value = "";
    document.getElementById("mc-display-name").value = "";
    document.getElementById("mc-max-ctx").value = 131072;
    document.getElementById("mc-max-tokens").value = 32768;
    document.getElementById("mc-rpm-limit").value = "";
    document.getElementById("mc-tpm-limit").value = "";
    const keepHotEl = document.getElementById("m-keep-hot");
    if (keepHotEl) keepHotEl.checked = false;
    const idleEl = document.getElementById("m-idle-timeout");
    if (idleEl) idleEl.value = 300;
    document.getElementById("mc-enabled").checked = true;
    document.getElementById("mc-model-id").focus();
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
      parts.push("ctx " + fmtInt(obs.max_seq));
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

    const drifted = Number((configDrift && configDrift.drifted_models) || 0);
    const unplannedCount = Math.max(
      Number((configDrift && configDrift.unplanned_count) || 0),
      Array.isArray(unplannedRows) ? unplannedRows.length : 0
    );
    const unservedCount = Number((configDrift && configDrift.unserved_count) || 0);

    if (drifted <= 0 && unplannedCount <= 0 && unservedCount <= 0) {
      callout.hidden = true;
      return;
    }

    const parts = [];
    if (drifted > 0) parts.push(fmtInt(drifted) + (drifted === 1 ? " drifted model" : " drifted models"));
    if (unplannedCount > 0) parts.push(fmtInt(unplannedCount) + " unconfigured live " + (unplannedCount === 1 ? "model" : "models"));
    if (unservedCount > 0) parts.push(fmtInt(unservedCount) + " unserved");

    callout.hidden = false;
    callout.dataset.severity = drifted > 0 || unservedCount > 0 ? "warn" : "info";
    titleEl.textContent = parts.join(" · ");
    const unplannedNames = (unplannedRows || []).map((u) => u.model_id).filter(Boolean);
    const details = [];
    if (drifted > 0) {
      details.push("Live worker settings differ from catalog values on one or more models.");
    }
    if (unplannedNames.length > 0) {
      details.push("Workers are serving " + unplannedNames.join(", ") + " without a gateway policy entry.");
    }
    if (unservedCount > 0) {
      details.push("Some configured models have no healthy worker serving them.");
    }
    detailEl.textContent = details.join(" ");
  }

  const IGNORED_WORKER_DRIFT_FIELDS = new Set(["kv", "max_concurrent"]);

  function filterPolicyDiffs(drift) {
    const raw = Array.isArray(drift && drift.diffs)
      ? drift.diffs
      : (Array.isArray(drift && drift.mismatches) ? drift.mismatches : []);
    return raw.filter((d) => d && !IGNORED_WORKER_DRIFT_FIELDS.has(String(d.field || "")));
  }

  function buildObservedDriftCell(obs, drift) {
    const mismatches = filterPolicyDiffs(drift);
    const status = (drift && drift.status) || (obs && Number(obs.worker_count || 0) > 0 ? "matched" : "unserved");
    const hasWorkers = Boolean(obs && Number(obs.worker_count || 0) > 0);
    const hasPolicyDrift = mismatches.length > 0;
    let badgeClass = "badge badge-ok";
    let badgeText = "Synced";
    if (status === "unplanned") {
      badgeClass = "badge badge-cobalt";
      badgeText = "Unconfigured";
    } else if (status === "unserved" || (!hasWorkers && status !== "unplanned")) {
      badgeClass = "badge badge-warn";
      badgeText = "No worker";
    } else if (hasPolicyDrift) {
      badgeClass = "badge badge-warn";
      badgeText = "Drift (" + fmtInt(mismatches.length) + ")";
    }
    const mismatchText = mismatches
      .slice(0, 2)
      .map((mm) => (mm.field || "field") + ": " + formatDriftValue(mm.planned) + " → " + formatDriftValue(mm.observed))
      .join(" · ");
    const moreCount = mismatches.length > 2 ? " (+" + (mismatches.length - 2) + ")" : "";

    return el("td", { className: "drift-cell" }, [
      el("div", { className: "drift-cell-stack" }, [
        el("div", { className: "drift-cell-top" }, [
          el("span", { className: badgeClass, textContent: badgeText }),
          el("span", { className: "drift-observed-meta", textContent: formatObservedMeta(obs) }),
        ]),
        mismatchText
          ? el("div", { className: "drift-mismatch-line", textContent: mismatchText + moreCount })
          : null,
      ]),
    ]);
  }

  function formatRateLimits(m) {
    const rpm = m.rpm_limit !== undefined && m.rpm_limit !== null && Number(m.rpm_limit) > 0 ? fmtInt(m.rpm_limit) : "∞";
    const tpm = m.tpm_limit !== undefined && m.tpm_limit !== null && Number(m.tpm_limit) > 0 ? fmtCompact(m.tpm_limit) : "∞";
    return rpm + " / " + tpm;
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

    const policyDriftedCount = models.filter((m) => filterPolicyDiffs(m.drift || m.config_drift).length > 0).length;
    renderModelsDriftCallout(
      configDrift ? Object.assign({}, configDrift, { drifted_models: policyDriftedCount }) : null,
      unplannedRows
    );

    badge.textContent =
      unplannedRows.length > 0
        ? fmtInt(models.length) + " + " + fmtInt(unplannedRows.length) + " live"
        : String(models.length);
    clearNode(tbody);

    if (models.length === 0 && unplannedRows.length === 0) {
      tbody.appendChild(
        el("tr", null, el("td", { colspan: "6", className: "empty-cell", textContent: "No models configured." }))
      );
      return;
    }

    for (const m of models) {
      const keepHot = Boolean(m.keep_hot);
      const enabled = m.enabled !== undefined ? Boolean(m.enabled) : true;
      const idleSec = m.idle_timeout_sec !== undefined ? m.idle_timeout_sec : (m.idle_timeout_s !== undefined ? m.idle_timeout_s : 300);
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

      const obs = m.observed || observedMap.get(m.model_id) || null;
      const drift = m.drift || m.config_drift || null;

      const tr = el("tr", null, [
        modelCell,
        el("td", { className: "num", textContent: fmtInt(m.max_ctx || 0) + " / " + fmtInt(m.max_tokens || 0) }),
        el("td", { className: "num", textContent: formatRateLimits(m) }),
        el("td", { className: "num", textContent: keepHot ? "Pinned" : fmtInt(idleSec) + "s" }),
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
      const obsCtxText =
        obs.max_seq !== undefined && obs.max_seq !== null && Number(obs.max_seq) > 0
          ? fmtInt(obs.max_seq) + " / " + (obs.max_output ? fmtInt(obs.max_output) : "—")
          : "—";
      const modelCell = el("td", { className: "model-id-cell" }, [
        el("span", { className: "model-id-text", textContent: u.model_id }),
        el("div", { className: "model-meta-row" }, [
          el("span", { className: "badge badge-cobalt", textContent: "Unconfigured" }),
          Array.isArray(obs.nodes) && obs.nodes.length > 0
            ? el("span", { className: "model-display-sub", textContent: "Workers: " + obs.nodes.join(", ") })
            : null,
        ]),
      ]);

      const tr = el("tr", { className: "is-unplanned-row" }, [
        modelCell,
        el("td", { className: "num", textContent: obsCtxText }),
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
              textContent: "Configure",
              onClick: () => {
                const defaults = defaultModelLimits(u.model_id);
                populateModelForm({
                  model_id: u.model_id,
                  max_ctx: obs.max_seq || defaults.max_ctx,
                  max_tokens: obs.max_output || defaults.max_tokens,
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
      btn.textContent = "Save Model Config";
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

  function initModels() {
    const modelForm = document.getElementById("model-config-form");
    if (modelForm) {
      modelForm.addEventListener("submit", handleSaveModelConfig);
    }
    const mcResetBtn = document.getElementById("mc-reset-btn");
    if (mcResetBtn) {
      mcResetBtn.addEventListener("click", () => {
        const editor = document.getElementById("model-editor");
        if (editor) editor.open = true;
        resetModelForm();
      });
    }
  }

  Object.assign(Z, {
    fetchModels,
    readModelFormPayload,
    defaultModelLimits,
    populateModelForm,
    resetModelForm,
    formatDriftValue,
    formatObservedMeta,
    renderModelsDriftCallout,
    buildObservedDriftCell,
    renderModelsTable,
    handleSaveModelConfig,
    confirmDeleteModel,
    initModels,
  });
})();
