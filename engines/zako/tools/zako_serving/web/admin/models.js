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
      idle_timeout_sec: Math.max(0, Number(document.getElementById("m-idle-timeout").value ?? 300)),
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
    document.getElementById("m-idle-timeout").value = m.idle_timeout_sec ?? m.idle_timeout_s ?? 300;
    document.getElementById("m-keep-hot").checked = Boolean(m.keep_hot);
    document.getElementById("mc-enabled").checked = m.enabled !== undefined ? Boolean(m.enabled) : true;
    recalculateModelResources();
    Z.setActiveView("models", { updateHash: true });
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

  function initModels() {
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

  }

  Object.assign(Z, { fetchModels, kvBytesForMode, readModelFormPayload, applyCalcPreview, recalculateModelResources, defaultModelLimits, applyModelPreset, populateModelForm, resetModelForm, formatDriftValue, formatObservedMeta, renderModelsDriftCallout, buildObservedDriftCell, renderModelsTable, handleSaveModelConfig, confirmDeleteModel, initModels });
})();
