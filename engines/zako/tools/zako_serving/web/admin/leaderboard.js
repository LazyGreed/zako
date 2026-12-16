(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.leaderboard) return;
  Z._loaded.leaderboard = true;
  const { state, el, clearNode, fmtInt, fmtCompact, fmtTimeAgo } = Z;

  const METRICS = [
    { id: "total_tokens", label: "Total tokens" },
    { id: "completion_tokens", label: "Completion" },
    { id: "prompt_tokens", label: "Prompt" },
    { id: "requests", label: "Requests" },
    { id: "avg_latency", label: "Avg latency" },
  ];

  let activeMetric = "total_tokens";

  function num(v) {
    const n = Number(v);
    return Number.isFinite(n) ? n : 0;
  }

  function metricValue(row, metricId) {
    if (metricId === "completion_tokens") return row.completion_tokens;
    if (metricId === "prompt_tokens") return row.prompt_tokens;
    if (metricId === "requests") return row.requests;
    if (metricId === "avg_latency") return row.avg_latency_ms;
    return row.total_tokens;
  }

  function formatMetricValue(val, metricId) {
    if (metricId === "avg_latency") return val > 0 ? fmtInt(Math.round(val)) + " ms" : "—";
    return fmtCompact(val);
  }

  function fmtLastSeen(ts) {
    if (!ts) return "Never";
    if (typeof fmtTimeAgo === "function") return fmtTimeAgo(ts);
    const d = new Date(Number(ts) > 1e12 ? Number(ts) : Number(ts) * 1000);
    return Number.isNaN(d.getTime()) ? "—" : d.toLocaleString();
  }

  function buildUserRows() {
    const users = (state.summary && Array.isArray(state.summary.users)) ? state.summary.users : [];
    const byModel = (state.summary && Array.isArray(state.summary.usage_by_model)) ? state.summary.usage_by_model : [];
    const modelsByUser = new Map();
    byModel.forEach((m) => {
      const uid = String(m.user_id || "");
      if (!uid) return;
      const modelName = String(m.model || "unknown");
      const pt = num(m.total_prompt_tokens);
      const ct = num(m.total_completion_tokens);
      const toks = pt + ct;
      const reqs = num(m.total_requests);
      if (toks <= 0 && reqs <= 0) return;
      let list = modelsByUser.get(uid);
      if (!list) {
        list = [];
        modelsByUser.set(uid, list);
      }
      list.push({ model: modelName, tokens: toks, prompt_tokens: pt, completion_tokens: ct, requests: reqs });
    });

    return users.map((u) => {
      const uid = String(u.id || "");
      const prompt = num(u.total_prompt_tokens);
      const comp = num(u.total_completion_tokens);
      const total = prompt + comp;
      const reqs = num(u.total_requests);
      const errs = num(u.total_errors);
      const totLat = num(u.total_latency_ms);
      const avgLat = reqs > 0 ? (num(u.avg_latency_ms) || totLat / reqs) : 0;
      const maxLat = num(u.max_latency_ms);

      const userModels = (modelsByUser.get(uid) || []).slice().sort((a, b) => {
        if (activeMetric === "requests") {
          return b.requests - a.requests || b.tokens - a.tokens || a.model.localeCompare(b.model);
        }
        return b.tokens - a.tokens || b.requests - a.requests || a.model.localeCompare(b.model);
      });
      const fav = userModels.length > 0 ? userModels[0] : null;
      const favShare = fav
        ? (activeMetric === "requests"
            ? (reqs > 0 ? (fav.requests / reqs) * 100 : 0)
            : (total > 0 ? (fav.tokens / total) * 100 : (reqs > 0 ? (fav.requests / reqs) * 100 : 0)))
        : 0;
      const breakdown = userModels
        .map((m) => m.model + ": " + fmtCompact(m.tokens) + " tok (" + fmtCompact(m.requests) + " reqs)")
        .join("\n");

      return {
        id: uid,
        username: String(u.username || u.email || u.id || "unknown"),
        role: String(u.role || "user"),
        enabled: u.enabled !== false,
        prompt_tokens: prompt,
        completion_tokens: comp,
        total_tokens: total,
        requests: reqs,
        errors: errs,
        avg_latency_ms: avgLat,
        max_latency_ms: maxLat,
        last_seen_at: u.last_seen_at || null,
        top_model: fav ? fav.model : "—",
        top_model_requests: fav ? fav.requests : 0,
        top_model_tokens: fav ? fav.tokens : 0,
        top_model_share_pct: favShare,
        other_model_count: Math.max(0, userModels.length - 1),
        model_breakdown: breakdown,
      };
    });
  }

  function buildModelRows() {
    const byModel = (state.summary && Array.isArray(state.summary.usage_by_model)) ? state.summary.usage_by_model : [];
    const agg = new Map();
    byModel.forEach((r) => {
      const mid = String(r.model || "unknown");
      const cur = agg.get(mid) || {
        model: mid,
        prompt_tokens: 0,
        completion_tokens: 0,
        total_tokens: 0,
        requests: 0,
        errors: 0,
        total_latency_ms: 0,
        max_latency_ms: 0,
        users: new Set(),
      };
      const pt = num(r.total_prompt_tokens);
      const ct = num(r.total_completion_tokens);
      cur.prompt_tokens += pt;
      cur.completion_tokens += ct;
      cur.total_tokens += pt + ct;
      cur.requests += num(r.total_requests);
      cur.errors += num(r.total_errors);
      cur.total_latency_ms += num(r.total_latency_ms);
      cur.max_latency_ms = Math.max(cur.max_latency_ms, num(r.max_latency_ms));
      if (r.user_id) cur.users.add(String(r.user_id));
      agg.set(mid, cur);
    });
    return Array.from(agg.values()).map((m) => ({
      ...m,
      user_count: m.users.size,
      avg_latency_ms: m.requests > 0 ? m.total_latency_ms / m.requests : 0,
    }));
  }

  function bindControlsOnce() {
    const bar = document.getElementById("leaderboard-metric-tabs");
    if (!bar || bar.dataset.bound === "1") return;
    bar.dataset.bound = "1";
    clearNode(bar);
    METRICS.forEach((m) => {
      const btn = el("button", {
        type: "button",
        className: "btn-outline btn-xs lb-metric-btn" + (m.id === activeMetric ? " is-active" : ""),
        textContent: m.label,
        dataset: { lbMetric: m.id },
        onClick: () => {
          activeMetric = m.id;
          bar.querySelectorAll(".lb-metric-btn").forEach((b) => {
            b.classList.toggle("is-active", b.dataset.lbMetric === activeMetric);
          });
          renderLeaderboard();
        },
      });
      bar.appendChild(btn);
    });
  }

  function formatTopModelMeta(r) {
    if (!r.top_model || r.top_model === "—") return "";
    const parts = [fmtCompact(r.top_model_requests) + " reqs", r.top_model_share_pct.toFixed(0) + "%"];
    if (r.other_model_count > 0) parts.push("+" + r.other_model_count + " more");
    return parts.join(" · ");
  }

  function renderPodium(rows, totalSum) {
    const host = document.getElementById("leaderboard-podium");
    if (!host) return;
    clearNode(host);
    const top = rows.slice(0, 3);
    if (top.length === 0) {
      host.appendChild(el("div", { className: "empty-cell", textContent: "No usage recorded yet." }));
      return;
    }
    const maxVal = Math.max(1, ...top.map((r) => metricValue(r, activeMetric)));
    top.forEach((r, idx) => {
      const val = metricValue(r, activeMetric);
      const share = activeMetric === "avg_latency"
        ? (val / maxVal) * 100
        : (totalSum > 0 ? (val / totalSum) * 100 : 0);
      const rankNum = idx + 1;
      const hasTopModel = r.top_model && r.top_model !== "—";
      host.appendChild(
        el("div", { className: "lb-podium-card lb-rank-" + rankNum }, [
          el("div", { className: "lb-podium-top" }, [
            el("span", { className: "lb-rank-badge", textContent: "#" + rankNum }),
            el("span", { className: "lb-podium-share num", textContent: activeMetric === "avg_latency" ? (val > 0 ? fmtInt(Math.round(val)) + " ms" : "—") : share.toFixed(1) + "% share" }),
          ]),
          el("div", { className: "lb-podium-name", textContent: r.username, title: r.username }),
          el("div", { className: "lb-podium-value num", textContent: formatMetricValue(val, activeMetric) }),
          el("div", { className: "lb-podium-sub" }, [
            el("span", { className: "mono-cell", textContent: fmtCompact(r.prompt_tokens) + " in / " + fmtCompact(r.completion_tokens) + " out" }),
            el("span", { className: "muted", textContent: fmtCompact(r.requests) + " reqs" }),
          ]),
          el("div", { className: "lb-podium-model", title: r.model_breakdown || "No model usage yet" }, [
            el("span", { className: "lb-podium-model-name", textContent: hasTopModel ? r.top_model : "No model usage" }),
            hasTopModel ? el("span", { className: "lb-podium-model-meta muted", textContent: formatTopModelMeta(r) }) : null,
          ]),
          el("div", { className: "lb-bar-track" }, [
            el("div", { className: "lb-bar-fill", style: "width:" + Math.max(2, Math.min(100, share)).toFixed(1) + "%" }),
          ]),
        ])
      );
    });
  }

  function renderLeaderboard() {
    bindControlsOnce();
    const tbody = document.getElementById("leaderboard-users-tbody");
    const mtbody = document.getElementById("leaderboard-models-tbody");
    if (!tbody) return;

    const rows = buildUserRows().sort((a, b) => {
      const diff = metricValue(b, activeMetric) - metricValue(a, activeMetric);
      if (diff !== 0) return diff;
      return b.total_tokens - a.total_tokens || a.username.localeCompare(b.username);
    });

    const totalSum = rows.reduce((acc, r) => acc + metricValue(r, activeMetric), 0);
    const maxVal = Math.max(1, ...rows.map((r) => metricValue(r, activeMetric)));
    renderPodium(rows, totalSum);

    clearNode(tbody);
    if (rows.length === 0) {
      tbody.appendChild(
        el("tr", null, el("td", { colSpan: 7, className: "empty-cell", textContent: "No users yet." }))
      );
    } else {
      rows.forEach((r, idx) => {
        const val = metricValue(r, activeMetric);
        const pct = activeMetric === "avg_latency"
          ? (val / maxVal) * 100
          : (totalSum > 0 ? (val / totalSum) * 100 : 0);
        const rankBadgeClass = idx < 3 ? "lb-rank-badge lb-rank-top" : "lb-rank-badge";
        const hasTopModel = r.top_model && r.top_model !== "—";
        tbody.appendChild(
          el("tr", null, [
            el("td", { className: "num" }, [el("span", { className: rankBadgeClass, textContent: "#" + (idx + 1) })]),
            el("td", null, [
              el("div", { className: "lb-user-cell" }, [
                el("span", { className: "mono-cell", textContent: r.username }),
                el("span", { className: "badge badge-muted", textContent: r.role }),
              ]),
            ]),
            el("td", { className: "num" }, [
              el("div", { className: "lb-token-cell" }, [
                el("span", { textContent: fmtCompact(r.total_tokens), title: fmtInt(r.total_tokens) + " tokens" }),
                el("div", { className: "lb-bar-track lb-bar-inline" }, [
                  el("div", { className: "lb-bar-fill", style: "width:" + Math.max(val > 0 ? 3 : 0, Math.min(100, pct)).toFixed(1) + "%" }),
                ]),
              ]),
            ]),
            el("td", { className: "num", title: fmtInt(r.prompt_tokens) + " prompt / " + fmtInt(r.completion_tokens) + " completion" }, [
              el("span", { textContent: fmtCompact(r.prompt_tokens) + " / " + fmtCompact(r.completion_tokens) }),
            ]),
            el("td", { className: "num" }, [
              fmtCompact(r.requests) + " / ",
              el("span", { className: r.errors > 0 ? "err-count" : "", textContent: fmtInt(r.errors) }),
            ]),
            el("td", { className: "num" }, [
              el("span", { textContent: r.avg_latency_ms > 0 ? fmtInt(Math.round(r.avg_latency_ms)) + " / " + fmtInt(Math.round(r.max_latency_ms)) + " ms" : "—" }),
            ]),
            el("td", { title: r.model_breakdown || "" }, [
              hasTopModel
                ? el("div", { className: "lb-model-cell" }, [
                    el("span", { className: "lb-model-name mono-cell", textContent: r.top_model }),
                    el("span", { className: "lb-model-meta muted", textContent: formatTopModelMeta(r) }),
                  ])
                : el("span", { className: "muted", textContent: "—" }),
            ]),
          ])
        );
      });
    }

    if (mtbody) {
      clearNode(mtbody);
      const mrows = buildModelRows().sort((a, b) => b.total_tokens - a.total_tokens);
      const mSum = mrows.reduce((acc, m) => acc + m.total_tokens, 0);
      if (mrows.length === 0) {
        mtbody.appendChild(
          el("tr", null, el("td", { colSpan: 6, className: "empty-cell", textContent: "No model usage recorded yet." }))
        );
      } else {
        mrows.forEach((m, idx) => {
          const share = mSum > 0 ? (m.total_tokens / mSum) * 100 : 0;
          mtbody.appendChild(
            el("tr", null, [
              el("td", { className: "num" }, [el("span", { className: idx < 3 ? "lb-rank-badge lb-rank-top" : "lb-rank-badge", textContent: "#" + (idx + 1) })]),
              el("td", { className: "mono-cell", textContent: m.model }),
              el("td", { className: "num" }, [
                el("div", { className: "lb-token-cell" }, [
                  el("span", { textContent: fmtCompact(m.total_tokens) + " (" + share.toFixed(1) + "%)" }),
                  el("div", { className: "lb-bar-track lb-bar-inline" }, [
                    el("div", { className: "lb-bar-fill", style: "width:" + Math.max(m.total_tokens > 0 ? 3 : 0, Math.min(100, share)).toFixed(1) + "%" }),
                  ]),
                ]),
              ]),
              el("td", { className: "num", textContent: fmtCompact(m.prompt_tokens) + " / " + fmtCompact(m.completion_tokens) }),
              el("td", { className: "num" }, [
                fmtCompact(m.requests) + " / ",
                el("span", { className: m.errors > 0 ? "err-count" : "", textContent: fmtInt(m.errors) }),
              ]),
              el("td", { className: "num", textContent: m.avg_latency_ms > 0 ? fmtInt(Math.round(m.avg_latency_ms)) + " ms" : "—" }),
            ])
          );
        });
      }
    }
  }

  Object.assign(Z, { renderLeaderboard });
})();
