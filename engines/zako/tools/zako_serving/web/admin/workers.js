(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.workers) return;
  Z._loaded.workers = true;
  const { SYSRES_REFRESH_MS, state, el, clearNode, fmtInt, fmtCompact, showToast, apiRequest, openConfirmModal } = Z;

  let clusterRequest = 0;
  let policyRequest = 0;
  let clusterUnavailable = false;
  const pendingModels = new Map();
  const modelKey = (name, id) => JSON.stringify([name, id]);
  let wsEditorDirty = false;
  let wsEditingKey = null;

  async function fetchWarmSchedules(keyOverride, silent) {
    try {
      const data = await apiRequest("GET", "/admin/api/cluster/schedules", undefined, keyOverride);
      state.warmSchedules = Array.isArray(data && data.schedules) ? data.schedules : [];
      const rawTargets = (data && (data.available_targets || data.targets)) || [];
      state.warmScheduleTargets = Array.isArray(rawTargets) ? rawTargets : [];
      return true;
    } catch (err) {
      if (err.status === 404) {
        state.warmSchedules = [];
        state.warmScheduleTargets = [];
        return false;
      }
      if (!silent && err.status !== 401 && err.status !== 403) {
        showToast("Warm schedules refresh failed: " + err.message, "error");
      }
      return false;
    }
  }

  async function fetchCluster(keyOverride, silent) {
    const request = ++clusterRequest;
    try {
      const data = await apiRequest("GET", "/admin/api/cluster", undefined, keyOverride);
      if (request !== clusterRequest) return false;
      if (!Array.isArray(data?.nodes)) throw new Error("Invalid worker snapshot");
      clusterUnavailable = false;
      state.cluster = data;
      await fetchWarmSchedules(keyOverride, true);
      return request === clusterRequest;
    } catch (err) {
      if (request !== clusterRequest) return false;
      state.cluster = null;
      clusterUnavailable = err.status !== 404;
      renderClusterPanel();
      if (clusterUnavailable && !silent && err.status !== 401 && err.status !== 403) {
        showToast("Could not refresh worker state.", "error");
      }
      return false;
    }
  }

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
          const usage = Number.isFinite(g.memory_used_mib) && g.memory_used_mib >= 0
            ? " · " + fmtNum1(g.memory_used_mib / 1024) + " GiB in use by GPU" : "";
          bars.appendChild(el("div", {className: "muted-text", textContent: "Uses shared system RAM" + usage}));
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
        healthy: n.healthy, tier: n.tier, gateway: false}, n.system_resources);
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
        const badges = services.map(service => {
          const held = service.status === "degraded";
          const label = held ? (service.healthy === false ? "Routing held · unhealthy" : "Routing held") : service.status;
          const online = ["healthy", "online"].includes(service.status);
          const warning = service.status === "draining" || (held && service.healthy !== false);
          return {text: service.name + " · " + label,
            cls: online ? "badge-online" : warning ? "badge-degraded" : "badge-offline"};
        });
        const healthy = sr && services.some(service => ["healthy", "online"].includes(service.status) ||
          (service.status === "degraded" && service.healthy === true));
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

  function workerModelStatus(node, md) {
    const state = String(md.engine_state || "").toLowerCase();
    const loaded = md.engine_loaded ?? md.loaded;
    const pinned = md.pin === true || md.resident === true;
    const busy = Number(md.active_requests) > 0;
    let label = "Unknown";
    if (node.last_error || (node.healthy === false && node.ready !== false)) label = "Unknown";
    else if (state === "loading") label = "Loading";
    else if (state === "evicting" || state === "unloading") label = "Unloading";
    else if (state === "failed" || state === "error") label = "Failed";
    else if (state === "parked") label = "Parked";
    else if (loaded === false && ["ready", "loaded", "warm"].includes(state)) label = "Failed";
    else if (loaded === true && ["cold", "unloaded"].includes(state)) label = "Unknown";
    else if (loaded === true || ["ready", "loaded", "warm"].includes(state)) label = "Loaded";
    else if (loaded === false || ["cold", "unloaded"].includes(state)) label = "Unloaded";
    const pending = pendingModels.get(modelKey(node.name, md.id));
    const enabled = !pending && node.enabled !== false && md.controls_enabled !== false;
    return {
      label, pinned, busy, pending,
      canWarm: enabled && ["Unloaded", "Failed"].includes(label),
      canUnload: enabled && !pinned && !busy && ["Loaded", "Parked"].includes(label),
    };
  }

  function renderNodeRegistration() {
    const hint = document.getElementById("node-registration-hint");
    const button = document.getElementById("add-node-btn");
    if (!hint || !button) return;
    button.disabled = !state.cluster || state.cluster.node_registration_supported === false;
    hint.textContent = !state.cluster ? "Worker status unavailable. Refresh to retry."
      : button.disabled ? "This gateway does not support manual registration. Configure a worker to send heartbeats."
      : "Add a logical inference endpoint to the gateway.";
  }

  function renderClusterPanel() {
    const panel = document.getElementById("panel-cluster");
    if (!panel) return;
    renderNodeRegistration();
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
            colspan: "8",
            className: "empty-cell",
            textContent: clusterUnavailable ? "Worker state unavailable. Refresh to retry."
              : "Cluster routing not configured on this server.",
          }))
        );
      }
      renderWarmSchedules();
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
            colspan: "8",
            className: "empty-cell",
            textContent: "No cluster nodes configured.",
          })
        )
      );
      renderWarmSchedules();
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
      const isUnifiedMem = Boolean(
        vramText && ramText && (
          (Array.isArray(node.gpus) && node.gpus.some((g) => g && g.unified_memory)) ||
          vramText === ramText
        )
      );
      if (isUnifiedMem) {
        memText = ramText + " unified";
        memTitle = "Unified memory available: " + ramText;
      } else if (vramText && ramText) {
        memText = "VRAM " + vramText + " · RAM " + ramText;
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
      const modelDetails =
        Array.isArray(node.model_details) && node.model_details.length > 0
          ? node.model_details
          : rawModels
              .filter((mid) => typeof mid === "string" && mid.trim())
              .map((mid) => {
                const s =
                  modelSlotsMap && Object.prototype.hasOwnProperty.call(modelSlotsMap, mid)
                    ? modelSlotsMap[mid]
                    : null;
                const slotVal =
                  typeof s === "object" && s !== null
                    ? (s.execution_slots ?? s.slots ?? s.total_slots)
                    : s;
                return {
                  id: mid,
                  engine_state: null,
                  engine_loaded: null,
                  kv_mode: null,
                  execution_slots:
                    slotVal !== undefined && slotVal !== null && Number.isFinite(Number(slotVal))
                      ? Number(slotVal)
                      : null,
                  available_slots: null,
                  pin: null,
                };
              });

      const modelPills = modelDetails.map((md) => {
        const mid = String((md && md.id) || "");
        if (!mid.trim()) return null;
        if (mid === "*") {
          return el("div", { className: "worker-model-pill worker-model-wildcard" }, [
            el("span", { className: "worker-model-id", textContent: "*" }),
          ]);
        }
        const { label: stateLabel, pinned, busy, pending, canWarm, canUnload } = workerModelStatus(node, md);
        const stateClass = ["Loading", "Unloading", "Failed"].includes(stateLabel)
          ? "badge badge-warn worker-model-state"
          : stateLabel === "Loaded"
            ? "badge badge-ok worker-model-state"
            : "badge badge-muted worker-model-state";

        const metaParts = [];
        if (md.kv_mode) metaParts.push("kv " + String(md.kv_mode));
        if (
          md.execution_slots !== undefined &&
          md.execution_slots !== null &&
          Number.isFinite(Number(md.execution_slots))
        ) {
          const totalS = fmtInt(md.execution_slots);
          if (
            md.available_slots !== undefined &&
            md.available_slots !== null &&
            Number.isFinite(Number(md.available_slots))
          ) {
            metaParts.push(fmtInt(md.available_slots) + "/" + totalS + " slots");
          } else {
            metaParts.push(totalS + " slots");
          }
        }
        if (pinned) metaParts.push("pinned");
        if (busy) metaParts.push(fmtInt(md.active_requests) + " active");

        const warmBtn = el("button", {
          type: "button",
          className: "btn-outline btn-xs worker-model-btn",
          textContent: "Warm",
          title: "Warm / load " + mid + " on " + name,
          disabled: !canWarm,
          dataset: { workerModelAction: "warm", nodeName: name, modelId: mid },
          onClick: (e) => handleWorkerModelLifecycle(node, mid, "warm", e.currentTarget),
        });
        const unloadBtn = el("button", {
          type: "button",
          className: "btn-outline btn-xs worker-model-btn",
          textContent: "Unload",
          title: "Unload " + mid + " on " + name,
          disabled: !canUnload,
          dataset: { workerModelAction: "unload", nodeName: name, modelId: mid },
          onClick: (e) => handleWorkerModelLifecycle(node, mid, "unload", e.currentTarget),
        });

        if (pending === "warm") warmBtn.textContent = "Warming…";
        if (pending === "unload") unloadBtn.textContent = "Unloading…";
        return el("div", { className: "worker-model-pill" }, [
          el("div", { className: "worker-model-head" }, [
            el("span", { className: "worker-model-id", textContent: mid, title: mid }),
            el("span", { className: stateClass, textContent: stateLabel }),
          ]),
          metaParts.length > 0
            ? el("div", { className: "worker-model-meta", textContent: metaParts.join(" · ") })
            : null,
          el("div", { className: "worker-model-actions" }, [warmBtn, unloadBtn]),
        ]);
      }).filter(Boolean);

      const modelsCell = el(
        "td",
        { className: "models-cell" },
        modelPills.length > 0
          ? el("div", { className: "worker-models-list" }, modelPills)
          : el("span", { className: "muted", textContent: "—" })
      );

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

      const resetCooldownBtn = cooldown ? cooldownButton(name, "btn-xs", state.cluster) : null;

      const removeBtn = el("button", {
        type: "button",
        className: "btn-danger-ghost btn-xs",
        textContent: "Remove",
        onClick: () => confirmRemoveNode(node),
      });

      const ctxText =
        node.max_ctx !== undefined && node.max_ctx !== null
          ? fmtCompact(node.max_ctx) + " ctx"
          : null;
      const workerIdentCell = el("td", { className: "worker-ident-cell" }, [
        el("div", { className: "worker-ident-head" }, [
          el("span", { className: "user-cell-name", textContent: name }),
          el("span", { className: "badge " + tierClass, textContent: tier }),
          statusPill,
          drainingBadge,
          cooldownBadge,
          node.operator_hold
            ? el("span", { className: "badge badge-expired", textContent: "Operator hold" })
            : null,
          node.enabled === false
            ? el("span", { className: "badge badge-muted", textContent: "Disabled" })
            : null,
        ]),
        el("div", { className: "worker-ident-meta" }, [
          el("span", { className: "user-cell-sub cluster-endpoint", textContent: url, title: url }),
          ctxText ? el("span", { className: "worker-ctx-pill", textContent: ctxText, title: "Max context: " + fmtInt(node.max_ctx) }) : null,
        ]),
        !healthy && lastErr
          ? el("div", { className: "node-error-sub", title: lastErr, textContent: lastErr })
          : null,
      ]);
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
        workerIdentCell,
        stackCell([execSlots !== null ? "Exec" : "Active", concCell], [hasMaxQueue ? "Queue" : "Queued", queueCell]),
        stackCell(["tok/s", tpsCell], ["TTFT ms", ttftCell]),
        stackCell(["Cache", cacheHitCell], ["Slots", utilCell]),
        memCell,
        reqsCell,
        modelsCell,
        el("td", { className: "actions-col" }, el("div", { className: "row-actions" }, [editBtn, drainBtn, resetCooldownBtn, removeBtn])),
      ]);
      tbody.appendChild(tr);
    }
    Z.renderKeyPolicyModelsPicker();
    renderWarmSchedules();
  }

  async function handleWorkerModelLifecycle(node, modelId, action, button) {
    if (!node || !node.name || !modelId) return;
    const key = modelKey(node.name, modelId);
    if (pendingModels.has(key)) return;
    pendingModels.set(key, action);
    const isWarm = action === "warm";
    if (button) {
      button.disabled = true;
      button.textContent = isWarm ? "Warming…" : "Unloading…";
    }
    try {
      const url =
        "/admin/api/cluster/nodes/" +
        encodeURIComponent(node.name) +
        "/models/" +
        encodeURIComponent(modelId) +
        "/" +
        action;
      await apiRequest("POST", url, {});
      showToast(
        (isWarm ? "Warmed " : "Unloaded ") + modelId + " on " + node.name + ".",
        "ok"
      );
    } catch (err) {
      const reason = err.status === 409 ? "Model is pinned or busy."
        : err.status === 507 ? "Insufficient worker memory."
        : err.status === 403 ? "Access denied."
        : err.status === 404 ? "Worker model or control unavailable."
        : err.status === 504 ? "Worker timed out. Check its current state."
        : "Check the worker connection and configuration.";
      showToast("Failed to " + action + " " + modelId + " on " + node.name + ". " + reason, "error");
    } finally {
      await fetchCluster(undefined, true);
      pendingModels.delete(key);
      renderClusterPanel();
      if (state.activeView === "operations" && typeof Z.refreshOperations === "function") {
        await Z.refreshOperations();
      } else if (state.activeView === "cluster") {
        await refreshWorkerPolicies(true);
      }
    }
  }

  function cooldownButton(name, size, cluster) {
    const disabled = cluster?.cooldown_reset_supported === false;
    return el("button", {
      type: "button",
      className: "btn-outline " + size + " ops-cooldown-btn",
      textContent: disabled ? "Cooldown reset unavailable" : "Reset Cooldown",
      disabled,
      onClick: (e) => handleClearNodeCooldown(name, e.currentTarget),
    });
  }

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
        await Z.refreshOperations();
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
    btn.textContent = "Refreshing…";
    try {
      await apiRequest("POST", "/admin/api/cluster/probe");
      if (!await fetchCluster(undefined, true)) {
        showToast("Could not refresh worker status.", "error");
        return;
      }
      renderClusterPanel();
      await refreshWorkerPolicies(true);
      showToast("Worker status refreshed.", "ok");
    } catch (err) {
      showToast("Could not refresh worker status: " + err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Refresh status";
    }
  }

  async function handleAddNode(e) {
    e.preventDefault();
    if (!state.cluster || state.cluster.node_registration_supported === false) return;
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
      renderNodeRegistration();
      btn.textContent = "Add Node";
    }
  }

  function setNodeDraining(name, draining) {
    return apiRequest("PATCH", "/admin/api/cluster/nodes/" + encodeURIComponent(name), { draining });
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
      await setNodeDraining(name, nextDraining);
      showToast(
        nextDraining ? "Node " + name + " set to draining." : "Node " + name + " undrained.",
        "ok"
      );
      await fetchCluster(undefined, true);
      renderClusterPanel();
      await refreshWorkerPolicies(true);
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
      Z.renderKpis();
      Z.renderSidebarCounts();
      Z.renderOverviewQuickTables();
      await refreshWorkerPolicies(true);
      if (state.activeView === "operations") await Z.refreshOperations();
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

  function opsMessage(msg) {
    const opsEl = document.getElementById("ops-status");
    if (opsEl) opsEl.textContent = msg;
    const clusterOpsEl = document.getElementById("cluster-ops-status");
    if (clusterOpsEl) clusterOpsEl.textContent = msg;
  }

  async function refreshWorkerPolicies(silent) {
    const root = document.getElementById("ops-nodes");
    if (!root || !state.authenticated) return;
    const request = ++policyRequest;
    try {
      const data = await apiRequest("GET", "/admin/api/operations/overview");
      if (request === policyRequest && state.authenticated) renderOperationNodes(data);
    } catch {
      if (request !== policyRequest || !state.authenticated) return;
      root.replaceChildren();
      if (!silent) opsMessage("Failed to load worker policies.");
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
      await Z.refreshOperations();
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
              const res = await setNodeDraining(name, nextDraining);
              const activeReq = res?.node?.active_requests ?? res?.active_requests ?? null;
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
      const resetCooldownBtn = cooldown ? cooldownButton(name, "btn-sm", data.cluster || state.cluster) : null;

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
        makeTile("Active", slotsMain, slotsSub),
        makeTile("Queue", queueMain, queueSub),
        makeTile("Memory", memMain, memSub),
        makeTile("Perf / Cache", tpsVal, perfSub),
        makeTile("Weight", String(effWeight), weightSub),
      ]);

      // Configured Models row (with live loaded/unloaded hint when available)
      const detailStateMap = new Map();
      if (Array.isArray(n?.model_details)) {
        for (const md of n.model_details) {
          if (md && md.id) {
            const { label } = workerModelStatus(n, md);
            detailStateMap.set(String(md.id), label.toLowerCase());
          }
        }
      }
      const modelChips = [];
      if (n?.model_slots && typeof n.model_slots === "object" && !Array.isArray(n.model_slots)) {
        for (const [mid, s] of Object.entries(n.model_slots)) {
          const val = typeof s === "object" && s !== null ? (s.execution_slots ?? s.slots ?? s.total_slots) : s;
          const slotLabel =
            val !== undefined && val !== null && Number.isFinite(Number(val))
              ? `${Number(val)} ${Number(val) === 1 ? "slot" : "slots"}`
              : null;
          const stLbl = detailStateMap.get(mid) || null;
          modelChips.push(
            el("span", { className: "ops-model-chip" }, [
              el("span", { className: "ops-model-chip-id", textContent: mid }),
              slotLabel ? el("span", { className: "ops-model-chip-slots", textContent: slotLabel }) : null,
              stLbl ? el("span", { className: "ops-model-chip-slots", textContent: stLbl }) : null,
            ])
          );
        }
      } else if (Array.isArray(n?.models) && n.models.length > 0) {
        for (const mEntry of n.models) {
          const mid = typeof mEntry === "string" ? mEntry : (mEntry && (mEntry.id || mEntry.model_id));
          if (!mid) continue;
          const stLbl = detailStateMap.get(mid) || null;
          modelChips.push(
            el("span", { className: "ops-model-chip" }, [
              el("span", { className: "ops-model-chip-id", textContent: mid }),
              stLbl ? el("span", { className: "ops-model-chip-slots", textContent: stLbl }) : null,
            ])
          );
        }
      }

      const modelsRow = el("div", { className: "ops-node-models" }, [
        el("span", { className: "ops-models-label", textContent: "Models" }),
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

  const WS_DAY_LABELS = { mon: "Mon", tue: "Tue", wed: "Wed", thu: "Thu", fri: "Fri", sat: "Sat", sun: "Sun" };
  const WS_ALL_DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];

  function formatScheduleDays(days) {
    const arr = Array.isArray(days) ? days.map((d) => String(d).toLowerCase()) : [];
    const set = new Set(arr);
    if (WS_ALL_DAYS.every((d) => set.has(d))) return "Daily";
    if (["mon", "tue", "wed", "thu", "fri"].every((d) => set.has(d)) && !set.has("sat") && !set.has("sun")) {
      return "Weekdays";
    }
    if (set.size === 2 && set.has("sat") && set.has("sun")) return "Weekends";
    return WS_ALL_DAYS.filter((d) => set.has(d)).map((d) => WS_DAY_LABELS[d]).join(", ") || "—";
  }

  function formatActionTime(ts) {
    if (!ts || !Number.isFinite(Number(ts))) return "";
    const diff = Math.max(0, Math.round(Date.now() / 1000 - Number(ts)));
    if (diff < 60) return diff + "s ago";
    if (diff < 3600) return Math.floor(diff / 60) + "m ago";
    if (diff < 86400) return Math.floor(diff / 3600) + "h ago";
    return new Date(Number(ts) * 1000).toLocaleDateString();
  }

  function getWarmScheduleTargetsList() {
    const map = new Map();
    const targets = Array.isArray(state.warmScheduleTargets) ? state.warmScheduleTargets : [];
    for (const t of targets) {
      if (!t || !t.node_name) continue;
      map.set(String(t.node_name), Array.isArray(t.models) ? t.models.slice() : []);
    }
    const nodes = state.cluster && Array.isArray(state.cluster.nodes) ? state.cluster.nodes : [];
    for (const n of nodes) {
      if (!n || !n.name) continue;
      const nm = String(n.name);
      const raw =
        Array.isArray(n.discovered_models) && n.discovered_models.length > 0
          ? n.discovered_models
          : Array.isArray(n.models)
            ? n.models
            : [];
      const cleaned = raw.filter((m) => typeof m === "string" && m.trim() && m !== "*");
      if (!map.has(nm) || map.get(nm).length === 0) {
        map.set(nm, cleaned);
      }
    }
    return map;
  }

  function populateWarmScheduleModels(nodeName, preferredModel) {
    const modelSel = document.getElementById("ws-model-select");
    if (!modelSel) return;
    const targets = getWarmScheduleTargetsList();
    const models = targets.get(nodeName) || [];
    clearNode(modelSel);
    if (models.length === 0) {
      modelSel.appendChild(el("option", { value: "", textContent: "(Use custom model ID below)" }));
    } else {
      for (const mid of models) {
        modelSel.appendChild(el("option", { value: mid, textContent: mid }));
      }
      modelSel.appendChild(el("option", { value: "", textContent: "Custom model ID…" }));
    }
    if (preferredModel && models.includes(preferredModel)) {
      modelSel.value = preferredModel;
    } else if (models.length > 0 && !preferredModel) {
      modelSel.value = models[0];
    } else {
      modelSel.value = "";
    }
  }

  function populateWarmScheduleTargets(preserveSelection) {
    const nodeSel = document.getElementById("ws-node-select");
    if (!nodeSel) return;
    const prevNode = preserveSelection ? nodeSel.value : "";
    const modelSel = document.getElementById("ws-model-select");
    const prevModel = preserveSelection && modelSel ? modelSel.value : "";
    const targets = getWarmScheduleTargetsList();
    const nodeNames = Array.from(targets.keys());
    if (prevNode && !targets.has(prevNode)) {
      nodeNames.unshift(prevNode);
    }
    clearNode(nodeSel);
    if (nodeNames.length === 0) {
      nodeSel.appendChild(el("option", { value: "", textContent: "No cluster nodes available" }));
    } else {
      for (const nm of nodeNames) {
        nodeSel.appendChild(el("option", { value: nm, textContent: nm }));
      }
    }
    const chosenNode = prevNode && nodeNames.includes(prevNode) ? prevNode : (nodeNames[0] || "");
    nodeSel.value = chosenNode;
    populateWarmScheduleModels(chosenNode, prevModel);
  }

  function resetWarmScheduleForm(closeEditor) {
    wsEditorDirty = false;
    wsEditingKey = null;
    const titleEl = document.getElementById("warm-schedule-editor-title");
    if (titleEl) titleEl.textContent = "Add warm / cold schedule";
    populateWarmScheduleTargets(false);
    const customInput = document.getElementById("ws-model-custom");
    if (customInput) customInput.value = "";
    const startEl = document.getElementById("ws-warm-start");
    if (startEl) startEl.value = "08:00";
    const endEl = document.getElementById("ws-warm-end");
    if (endEl) endEl.value = "23:00";
    const tzEl = document.getElementById("ws-timezone");
    if (tzEl) tzEl.value = "+07:00";
    const idleEl = document.getElementById("ws-cold-idle");
    if (idleEl) idleEl.value = "300";
    const enabledEl = document.getElementById("ws-enabled");
    if (enabledEl) enabledEl.checked = true;
    const unloadEl = document.getElementById("ws-unload-on-cold");
    if (unloadEl) unloadEl.checked = false;
    document.querySelectorAll('#warm-schedule-form input[name="ws-day"]').forEach((cb) => {
      cb.checked = true;
    });
    if (closeEditor) {
      const details = document.getElementById("warm-schedule-editor");
      if (details) details.open = false;
    }
  }

  function openWarmScheduleEditor(schedule) {
    const details = document.getElementById("warm-schedule-editor");
    const titleEl = document.getElementById("warm-schedule-editor-title");
    populateWarmScheduleTargets(false);
    if (!schedule) {
      resetWarmScheduleForm(false);
      if (details) details.open = true;
      return;
    }
    wsEditingKey = `${schedule.node_name}::${schedule.model_id}`;
    wsEditorDirty = true;
    if (titleEl) {
      titleEl.textContent = `Edit schedule: ${schedule.node_name} / ${schedule.model_id}`;
    }
    const nodeSel = document.getElementById("ws-node-select");
    if (nodeSel) {
      if (!Array.from(nodeSel.options).some((o) => o.value === schedule.node_name)) {
        nodeSel.appendChild(el("option", { value: schedule.node_name, textContent: schedule.node_name }));
      }
      nodeSel.value = schedule.node_name;
    }
    populateWarmScheduleModels(schedule.node_name, schedule.model_id);
    const modelSel = document.getElementById("ws-model-select");
    const customInput = document.getElementById("ws-model-custom");
    if (modelSel && modelSel.value === schedule.model_id) {
      if (customInput) customInput.value = "";
    } else if (customInput) {
      customInput.value = schedule.model_id || "";
    }
    const startEl = document.getElementById("ws-warm-start");
    if (startEl) startEl.value = schedule.warm_start || "08:00";
    const endEl = document.getElementById("ws-warm-end");
    if (endEl) endEl.value = schedule.warm_end || "23:00";
    const tzEl = document.getElementById("ws-timezone");
    if (tzEl) tzEl.value = schedule.timezone || "+07:00";
    const idleEl = document.getElementById("ws-cold-idle");
    if (idleEl) idleEl.value = String(schedule.cold_idle_timeout_sec ?? 300);
    const enabledEl = document.getElementById("ws-enabled");
    if (enabledEl) enabledEl.checked = Boolean(schedule.enabled);
    const unloadEl = document.getElementById("ws-unload-on-cold");
    if (unloadEl) unloadEl.checked = Boolean(schedule.unload_on_cold);
    const activeDays = new Set(Array.isArray(schedule.days) ? schedule.days.map((d) => String(d).toLowerCase()) : WS_ALL_DAYS);
    document.querySelectorAll('#warm-schedule-form input[name="ws-day"]').forEach((cb) => {
      cb.checked = activeDays.has(cb.value);
    });
    if (details) {
      details.open = true;
      details.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function renderWarmSchedules() {
    const tbody = document.getElementById("warm-schedules-tbody");
    const countEl = document.getElementById("warm-schedules-count");
    if (!tbody) return;
    const schedules = Array.isArray(state.warmSchedules) ? state.warmSchedules : [];
    if (countEl) {
      countEl.textContent = fmtInt(schedules.length) + (schedules.length === 1 ? " schedule" : " schedules");
    }

    const details = document.getElementById("warm-schedule-editor");
    const editorOpen = Boolean(details && details.open);
    if (!wsEditorDirty && !editorOpen) {
      populateWarmScheduleTargets(true);
    }

    clearNode(tbody);
    if (schedules.length === 0) {
      tbody.appendChild(
        el("tr", null, el("td", {
          colspan: "8",
          className: "empty-cell",
          textContent: "No warm/cold schedules configured.",
        }))
      );
      return;
    }

    for (const s of schedules) {
      const phase = String(s.phase || (s.enabled ? "cold" : "disabled")).toLowerCase();
      const phaseClass =
        phase === "warm"
          ? "badge badge-warm"
          : phase === "cold"
            ? "badge badge-cold"
            : "badge badge-disabled";
      const phaseText = phase.toUpperCase();
      const windowMain = `${s.warm_start || "08:00"}–${s.warm_end || "23:00"} ${s.timezone || "+07:00"}`;
      const nextSub = s.next_transition ? `next: ${s.next_transition}` : (s.local_time ? `local: ${s.local_time}` : "");
      const actionMain = s.last_action || "—";
      const actionTime = formatActionTime(s.last_action_at);
      const errText = s.last_error ? String(s.last_error) : "";

      const toggleBtn = el("button", {
        type: "button",
        className: "btn-outline btn-xs",
        textContent: s.enabled ? "Disable" : "Enable",
        onClick: (e) => handleToggleWarmSchedule(s, e.currentTarget),
      });
      const editBtn = el("button", {
        type: "button",
        className: "btn-outline btn-xs",
        textContent: "Edit",
        onClick: () => openWarmScheduleEditor(s),
      });
      const deleteBtn = el("button", {
        type: "button",
        className: "btn-danger-ghost btn-xs",
        textContent: "Delete",
        onClick: () => handleDeleteWarmSchedule(s),
      });

      const tr = el("tr", null, [
        el("td", null, el("span", { className: "user-cell-name", textContent: s.node_name || "—" })),
        el("td", { className: "mono-cell", textContent: s.model_id || "—" }),
        el("td", null, [
          el("div", { className: "ws-window-main", textContent: windowMain }),
          nextSub ? el("div", { className: "ws-sub", textContent: nextSub }) : null,
        ]),
        el("td", { className: "mono-cell", textContent: formatScheduleDays(s.days) }),
        el("td", { className: "num" }, [
          el("span", { textContent: fmtInt(s.cold_idle_timeout_sec ?? 300) + "s" }),
          s.unload_on_cold ? el("div", { className: "ws-sub", textContent: "unload on cold" }) : null,
        ]),
        el("td", null, [
          el("span", { className: phaseClass, textContent: phaseText }),
          s.node_online === false ? el("div", { className: "ws-sub", textContent: "node offline" }) : null,
        ]),
        el("td", null, [
          el("div", { className: "mono-cell", textContent: actionTime ? `${actionMain} (${actionTime})` : actionMain }),
          errText ? el("div", { className: "ws-sub ws-sub-err", title: errText, textContent: errText }) : null,
        ]),
        el("td", { className: "actions-col" }, el("div", { className: "row-actions" }, [editBtn, toggleBtn, deleteBtn])),
      ]);
      tbody.appendChild(tr);
    }
  }

  async function handleSaveWarmSchedule(e) {
    e.preventDefault();
    const nodeName = (document.getElementById("ws-node-select")?.value || "").trim();
    const customModel = (document.getElementById("ws-model-custom")?.value || "").trim();
    const selectedModel = (document.getElementById("ws-model-select")?.value || "").trim();
    const modelId = customModel || selectedModel;
    const warmStart = (document.getElementById("ws-warm-start")?.value || "").trim();
    const warmEnd = (document.getElementById("ws-warm-end")?.value || "").trim();
    const timezone = (document.getElementById("ws-timezone")?.value || "+07:00").trim();
    const coldIdle = Number(document.getElementById("ws-cold-idle")?.value ?? 300);
    const enabled = Boolean(document.getElementById("ws-enabled")?.checked);
    const unloadOnCold = Boolean(document.getElementById("ws-unload-on-cold")?.checked);
    const days = Array.from(document.querySelectorAll('#warm-schedule-form input[name="ws-day"]:checked')).map((cb) => cb.value);

    if (!nodeName) {
      showToast("Select a worker node.", "error");
      return;
    }
    if (!modelId) {
      showToast("Select a model or enter a model ID.", "error");
      return;
    }
    if (days.length === 0) {
      showToast("Select at least one day of the week.", "error");
      return;
    }
    const btn = document.getElementById("ws-save-btn");
    if (btn) btn.disabled = true;
    try {
      const url = `/admin/api/cluster/schedules/${encodeURIComponent(nodeName)}/${encodeURIComponent(modelId)}`;
      await apiRequest("PUT", url, {
        enabled,
        timezone,
        days,
        warm_start: warmStart,
        warm_end: warmEnd,
        cold_idle_timeout_sec: coldIdle,
        unload_on_cold: unloadOnCold,
      });
      showToast(`Saved warm/cold schedule for ${nodeName} / ${modelId}.`, "ok");
      resetWarmScheduleForm(true);
      await fetchWarmSchedules(undefined, true);
      renderWarmSchedules();
    } catch (err) {
      showToast("Save schedule failed: " + err.message, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function handleToggleWarmSchedule(schedule, btn) {
    if (!schedule) return;
    if (btn) btn.disabled = true;
    try {
      const url = `/admin/api/cluster/schedules/${encodeURIComponent(schedule.node_name)}/${encodeURIComponent(schedule.model_id)}`;
      await apiRequest("PUT", url, {
        enabled: !schedule.enabled,
        timezone: schedule.timezone,
        days: schedule.days,
        warm_start: schedule.warm_start,
        warm_end: schedule.warm_end,
        cold_idle_timeout_sec: schedule.cold_idle_timeout_sec,
        unload_on_cold: schedule.unload_on_cold,
      });
      showToast(`${!schedule.enabled ? "Enabled" : "Disabled"} schedule for ${schedule.node_name} / ${schedule.model_id}.`, "ok");
      await fetchWarmSchedules(undefined, true);
      renderWarmSchedules();
    } catch (err) {
      showToast("Toggle schedule failed: " + err.message, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function handleDeleteWarmSchedule(schedule) {
    if (!schedule) return;
    openConfirmModal({
      title: "Delete warm / cold schedule",
      body: `Remove schedule for ${schedule.node_name} / ${schedule.model_id} and unpin the model?`,
      confirmLabel: "Delete",
      onConfirm: async () => {
        const url = `/admin/api/cluster/schedules/${encodeURIComponent(schedule.node_name)}/${encodeURIComponent(schedule.model_id)}`;
        await apiRequest("DELETE", url);
        showToast(`Deleted schedule for ${schedule.node_name} / ${schedule.model_id}.`, "ok");
        await fetchWarmSchedules(undefined, true);
        renderWarmSchedules();
      },
    });
  }

  function initWorkers() {
    // Cluster panel & worker edit modal
    document.getElementById("probe-cluster-btn").addEventListener("click", handleProbeCluster);
    document.getElementById("add-node-form").addEventListener("submit", handleAddNode);
    const newWsBtn = document.getElementById("new-warm-schedule-btn");
    const wsForm = document.getElementById("warm-schedule-form");
    const wsCancelBtn = document.getElementById("ws-cancel-btn");
    const wsNodeSelect = document.getElementById("ws-node-select");
    if (newWsBtn) newWsBtn.addEventListener("click", () => openWarmScheduleEditor(null));
    if (wsCancelBtn) wsCancelBtn.addEventListener("click", () => resetWarmScheduleForm(true));
    if (wsNodeSelect) {
      wsNodeSelect.addEventListener("change", () => {
        wsEditorDirty = true;
        populateWarmScheduleModels(wsNodeSelect.value, "");
      });
    }
    if (wsForm) {
      wsForm.addEventListener("input", () => {
        wsEditorDirty = true;
      });
      wsForm.addEventListener("change", () => {
        wsEditorDirty = true;
      });
      wsForm.addEventListener("submit", handleSaveWarmSchedule);
    }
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

  }

  Object.assign(Z, { fetchCluster, fetchWarmSchedules, renderWarmSchedules, openWarmScheduleEditor, resetWarmScheduleForm, stopSysResPolling, syncSysResPolling, fetchSystemResources, fmtUptime, fmtNum1, barClassForPct, buildMetricRow, buildTelemetryCard, hostReportsMatch, groupTelemetryHosts, renderSystemResources, renderClusterPanel, handleClearNodeCooldown, handleProbeCluster, handleAddNode, handleToggleDrainNode, openNodeModal, closeNodeModal, handleNodeModalSubmit, confirmRemoveNode, opsMessage, refreshWorkerPolicies, opsEmpty, opsMutation, renderOperationNodes, initWorkers });
})();
