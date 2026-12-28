(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.requests) return;
  Z._loaded.requests = true;
  const { state, el, clearNode, apiRequest, fmtInt, fmtCompact, fmtTimeAgo, showToast, openConfirmModal } = Z;

  let initialized = false;
  let refreshInFlight = false;
  let filterTimer = null;
  let selectedId = null;
  let selectedEntry = null;
  let rawMode = false;
  let statusFilter = "";
  let currentPage = 1;
  let pageSize = 25;
  let lastData = { active_count: 0, active: [], items: [] };
  const knownUsers = new Set();
  const knownKeys = new Set();
  const knownModels = new Set();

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
      status: statusFilter,
    };
  }

  function hasActiveFilters() {
    const f = getFilters();
    return Boolean(f.q || f.user || f.key || f.model || f.status);
  }

  function buildQuery() {
    const f = getFilters();
    const params = new URLSearchParams();
    params.set("limit", "200");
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

  function fmtClockTime(ts) {
    if (!ts) return "—";
    const d = new Date(Number(ts) > 1e12 ? Number(ts) : Number(ts) * 1000);
    return Number.isNaN(d.getTime()) ? "—" : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function fmtRelative(ts) {
    if (!ts) return "—";
    const ms = Number(ts) > 1e12 ? Number(ts) : Number(ts) * 1000;
    const diffSec = Math.max(0, Math.floor((Date.now() - ms) / 1000));
    if (diffSec < 5) return "just now";
    if (diffSec < 60) return diffSec + "s ago";
    if (diffSec < 3600) return Math.floor(diffSec / 60) + "m ago";
    if (diffSec < 86400) return Math.floor(diffSec / 3600) + "h ago";
    return Math.floor(diffSec / 86400) + "d ago";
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

  function fmtBytes(n) {
    const num = Number(n || 0);
    if (num < 1024) return num + " B";
    return (num / 1024).toFixed(1) + " KiB";
  }

  function fmtPrefix(p) {
    if (!p) return "";
    return /[.…]$/.test(p) ? p : p + "…";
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

  function syncSelectOptions(selectId, valuesSet, defaultLabel) {
    const sel = document.getElementById(selectId);
    if (!sel) return;
    const prev = sel.value;
    const sorted = Array.from(valuesSet).filter(Boolean).sort((a, b) => a.localeCompare(b));
    clearNode(sel);
    sel.appendChild(el("option", { value: "" }, defaultLabel));
    sorted.forEach((v) => {
      sel.appendChild(el("option", { value: v }, v));
    });
    if (prev && sorted.includes(prev)) sel.value = prev;
  }

  function harvestFilterOptions(rows) {
    rows.forEach((r) => {
      if (r.username) knownUsers.add(r.username);
      if (r.key_name) knownKeys.add(r.key_name);
      if (r.model) knownModels.add(r.model);
    });
    syncSelectOptions("req-filter-user", knownUsers, "All users");
    syncSelectOptions("req-filter-key", knownKeys, "All API keys");
    syncSelectOptions("req-filter-model", knownModels, "All models");
  }

  function allRows() {
    const active = Array.isArray(lastData.active) ? lastData.active : [];
    const items = Array.isArray(lastData.items) ? lastData.items : [];
    return active.concat(items);
  }

  function renderKpis(active, items, activeCount) {
    const setTxt = (id, val) => {
      const node = document.getElementById(id);
      if (node) node.textContent = String(val);
    };
    const liveCard = document.getElementById("req-kpi-live-card");
    if (liveCard) liveCard.classList.toggle("kpi-accent", activeCount > 0);
    setTxt("req-kpi-live", fmtInt(activeCount));
    setTxt("req-kpi-live-sub", activeCount > 0 ? "Active streams & completions" : "Cluster idle");

    let okCount = 0;
    let errCount = 0;
    let totalIn = 0;
    let totalOut = 0;
    let latSum = 0;
    let latN = 0;
    items.forEach((r) => {
      if (r.status === "ok") okCount++;
      else if (r.status !== "in_flight") errCount++;
      totalIn += Number(r.prompt_tokens || 0);
      totalOut += Number(r.completion_tokens || 0);
      const ms = Number(r.latency_ms || 0);
      if (ms > 0) {
        latSum += ms;
        latN++;
      }
    });
    setTxt("req-kpi-total", fmtInt(items.length));
    setTxt("req-kpi-total-sub", fmtInt(okCount) + " ok · " + fmtInt(errCount) + " error");
    const fmtTok = typeof fmtCompact === "function" ? fmtCompact : fmtInt;
    setTxt("req-kpi-tokens", fmtTok(totalIn + totalOut));
    setTxt("req-kpi-tokens-sub", fmtTok(totalIn) + " in · " + fmtTok(totalOut) + " out");
    if (latN > 0) {
      const avg = latSum / latN;
      setTxt("req-kpi-latency", avg >= 1000 ? (avg / 1000).toFixed(2) + "s" : Math.round(avg) + " ms");
    } else {
      setTxt("req-kpi-latency", "—");
    }
  }

  function formatKeyCell(row) {
    const wrap = el("div", { className: "req-cell-stack" });
    if (row.key_name || row.key_prefix) {
      if (row.key_name) wrap.appendChild(el("span", { className: "req-primary req-trunc", title: row.key_name }, row.key_name));
      if (row.key_prefix) wrap.appendChild(el("code", { className: "req-mono-sub req-trunc" }, fmtPrefix(row.key_prefix)));
    } else if (row.key_id) {
      wrap.appendChild(el("code", { className: "req-mono-sub" }, row.key_id));
    } else {
      wrap.appendChild(el("span", { className: "req-muted" }, row.auth_method || "session"));
    }
    return wrap;
  }

  function formatCallerCell(row) {
    const wrap = el("div", { className: "req-cell-stack" });
    wrap.appendChild(el("span", { className: "req-primary req-trunc" }, row.username || row.user_id || "anonymous"));
    if (row.auth_method) wrap.appendChild(el("span", { className: "req-muted" }, row.auth_method));
    return wrap;
  }

  function formatModelCell(row) {
    const wrap = el("div", { className: "req-cell-stack" });
    wrap.appendChild(el("code", { className: "req-model-code req-trunc", title: row.model || "" }, row.model || "—"));
    const metaParts = [];
    if (row.node) metaParts.push(row.node);
    if (row.stream) metaParts.push("SSE");
    if (row.endpoint && row.endpoint !== "/v1/chat/completions") metaParts.push(row.endpoint);
    if (metaParts.length) wrap.appendChild(el("span", { className: "req-muted req-trunc" }, metaParts.join(" · ")));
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
      wrap.appendChild(el("div", { className: "req-preview-reply req-streaming-txt" }, "→ streaming…"));
    }
    return wrap;
  }

  function renderRequestsTable() {
    const tbody = document.getElementById("requests-tbody");
    const countMeta = document.getElementById("requests-count-meta");
    const navPill = document.getElementById("nav-count-requests");
    const resetBtn = document.getElementById("req-filter-reset");
    if (!tbody) return;

    if (resetBtn) resetBtn.hidden = !hasActiveFilters();

    const active = Array.isArray(lastData.active) ? lastData.active : [];
    const items = Array.isArray(lastData.items) ? lastData.items : [];
    const activeCount = Number(lastData.active_count || active.length || 0);

    renderKpis(active, items, activeCount);

    if (navPill) {
      navPill.textContent = String(activeCount > 0 ? activeCount : items.length);
      navPill.classList.toggle("is-live", activeCount > 0);
    }
    if (countMeta) {
      countMeta.textContent = activeCount + " in flight · " + items.length + " recent";
    }

    const rows = active.concat(items);
    const totalPages = Math.max(1, Math.ceil(rows.length / pageSize));
    if (currentPage > totalPages) currentPage = totalPages;
    if (currentPage < 1) currentPage = 1;

    const start = (currentPage - 1) * pageSize;
    const pageRows = rows.slice(start, start + pageSize);

    const prevBtn = document.getElementById("req-page-prev");
    const nextBtn = document.getElementById("req-page-next");
    const pageInfo = document.getElementById("req-page-info");
    if (prevBtn) prevBtn.disabled = currentPage <= 1;
    if (nextBtn) nextBtn.disabled = currentPage >= totalPages;
    if (pageInfo) pageInfo.textContent = currentPage + " / " + totalPages;

    clearNode(tbody);
    if (!pageRows.length) {
      const tr = el("tr");
      tr.appendChild(el("td", { colSpan: "7", className: "table-empty" }, "No matching requests logged yet."));
      tbody.appendChild(tr);
      return;
    }

    pageRows.forEach((row) => {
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

      const tdTime = el("td", { title: fmtExactTime(row.created_at) }, el("div", { className: "req-cell-stack" }, [
        el("span", { className: "req-primary req-mono-time" }, fmtClockTime(row.created_at)),
        el("span", { className: "req-muted" }, fmtRelative(row.created_at)),
      ]));
      const tdCaller = el("td", {}, formatCallerCell(row));
      const tdKey = el("td", {}, formatKeyCell(row));
      const tdModel = el("td", {}, formatModelCell(row));
      const tdStatus = el("td", {}, statusBadge(row));

      const tokText = (row.prompt_tokens || row.completion_tokens)
        ? (fmtInt(row.prompt_tokens || 0) + " → " + fmtInt(row.completion_tokens || 0))
        : "—";
      const tdMetrics = el("td", {}, el("div", { className: "req-cell-stack" }, [
        el("span", { className: "req-primary req-mono-time" }, tokText),
        el("span", { className: "req-muted" }, fmtLatency(row)),
      ]));
      const tdPreview = el("td", { className: "req-preview-col" }, formatPreviewCell(row));

      tr.append(tdTime, tdCaller, tdKey, tdModel, tdStatus, tdMetrics, tdPreview);
      tbody.appendChild(tr);
    });
  }

  function parseRoleBlocks(text) {
    if (!text) return [];
    const re = /^\[(system|user|assistant|tool|tool_calls|developer|reasoning|response|error)\]\s*/gim;
    const matches = [];
    let m;
    while ((m = re.exec(text)) !== null) {
      matches.push({ role: m[1].toLowerCase(), idx: m.index, end: m.index + m[0].length });
    }
    if (!matches.length) return [];
    const blocks = [];
    for (let i = 0; i < matches.length; i++) {
      const start = matches[i].end;
      const stop = i + 1 < matches.length ? matches[i + 1].idx : text.length;
      const body = text.slice(start, stop).trim();
      blocks.push({ role: matches[i].role, body });
    }
    return blocks;
  }

  function appendInlineMarkdown(parent, text) {
    const s = String(text || "");
    const re = /(`[^`\n]+`|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*)/g;
    let last = 0;
    let m;
    while ((m = re.exec(s)) !== null) {
      if (m.index > last) parent.appendChild(document.createTextNode(s.slice(last, m.index)));
      const tok = m[0];
      if (tok.startsWith("`")) {
        parent.appendChild(el("code", { className: "req-md-inline-code" }, tok.slice(1, -1)));
      } else if (tok.startsWith("**")) {
        parent.appendChild(el("strong", {}, tok.slice(2, -2)));
      } else {
        parent.appendChild(el("em", {}, tok.slice(1, -1)));
      }
      last = m.index + tok.length;
    }
    if (last < s.length) parent.appendChild(document.createTextNode(s.slice(last)));
  }

  function makeCodeBlock(lang, source) {
    let display = source;
    const normLang = (lang || "").toLowerCase();
    if (normLang === "json" || (!normLang && /^\s*[\[{]/.test(source))) {
      try {
        display = JSON.stringify(JSON.parse(source), null, 2);
      } catch (_) {
        // Keep original text when JSON is truncated (e.g. finish_reason=length)
      }
    }
    const copyBtn = el("button", { className: "req-msg-copy-btn", type: "button" }, "Copy");
    copyBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      copyText(display, (normLang || "Code") + " block");
    });
    return el("div", { className: "req-md-code-block" }, [
      el("div", { className: "req-md-code-head" }, [
        el("span", {}, normLang || "code"),
        copyBtn,
      ]),
      el("pre", { className: "req-md-code-pre" }, display),
    ]);
  }

  function splitTableRow(line) {
    return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  }

  function isTableSep(line) {
    return /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(line);
  }

  function renderFormattedBody(text) {
    const trimmed = String(text || "").trim();
    const wrap = el("div", { className: "req-md" });
    if (!trimmed) {
      wrap.appendChild(el("span", { className: "req-muted" }, "(empty)"));
      return wrap;
    }

    // Standalone JSON payload (e.g. tool_calls or structured JSON output without fences)
    if ((trimmed.startsWith("{") && trimmed.endsWith("}")) || (trimmed.startsWith("[") && trimmed.endsWith("]"))) {
      try {
        JSON.parse(trimmed);
        wrap.appendChild(makeCodeBlock("json", trimmed));
        return wrap;
      } catch (_) {}
    }

    const lines = trimmed.replace(/\r\n/g, "\n").split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }

      // Fenced code block
      const fence = line.match(/^\s*```([A-Za-z0-9_+-]*)\s*$/);
      if (fence) {
        const lang = fence[1] || "";
        const buf = [];
        i++;
        while (i < lines.length && !/^\s*```\s*$/.test(lines[i])) {
          buf.push(lines[i++]);
        }
        if (i < lines.length) i++;
        wrap.appendChild(makeCodeBlock(lang, buf.join("\n")));
        continue;
      }

      // Headings
      const hMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        const h = el("h" + hMatch[1].length);
        appendInlineMarkdown(h, hMatch[2].trim());
        wrap.appendChild(h);
        i++;
        continue;
      }

      // Markdown table
      if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const headers = splitTableRow(line);
        i += 2;
        const thead = el("thead");
        const htr = el("tr");
        headers.forEach((cell) => {
          const th = el("th");
          appendInlineMarkdown(th, cell);
          htr.appendChild(th);
        });
        thead.appendChild(htr);
        const tbody = el("tbody");
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          const cells = splitTableRow(lines[i++]);
          const tr = el("tr");
          for (let c = 0; c < Math.max(headers.length, cells.length); c++) {
            const td = el("td");
            appendInlineMarkdown(td, cells[c] || "");
            tr.appendChild(td);
          }
          tbody.appendChild(tr);
        }
        wrap.appendChild(el("div", { className: "req-md-table-wrap" }, el("table", { className: "req-md-table" }, [thead, tbody])));
        continue;
      }

      // Blockquote
      if (/^\s*>\s?/.test(line)) {
        const bqLines = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          bqLines.push(lines[i++].replace(/^\s*>\s?/, ""));
        }
        const bq = el("blockquote");
        appendInlineMarkdown(bq, bqLines.join(" "));
        wrap.appendChild(bq);
        continue;
      }

      // Unordered list
      if (/^\s*[-*•]\s+/.test(line)) {
        const ul = el("ul");
        while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
          const li = el("li");
          appendInlineMarkdown(li, lines[i++].replace(/^\s*[-*•]\s+/, ""));
          ul.appendChild(li);
        }
        wrap.appendChild(ul);
        continue;
      }

      // Ordered list
      if (/^\s*\d+\.\s+/.test(line)) {
        const ol = el("ol");
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          const li = el("li");
          appendInlineMarkdown(li, lines[i++].replace(/^\s*\d+\.\s+/, ""));
          ol.appendChild(li);
        }
        wrap.appendChild(ol);
        continue;
      }

      // Paragraph (accumulate until blank or structural line)
      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^\s*```/.test(lines[i]) &&
        !/^#{1,4}\s+/.test(lines[i]) &&
        !/^\s*[-*•]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !/^\s*>\s?/.test(lines[i]) &&
        !(lines[i].includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1]))
      ) {
        pLines.push(lines[i++]);
      }
      const p = el("p");
      pLines.forEach((pl, idx) => {
        if (idx > 0) p.appendChild(document.createElement("br"));
        appendInlineMarkdown(p, pl);
      });
      wrap.appendChild(p);
    }
    return wrap;
  }

  function renderContentPane(containerId, text, emptyMsg) {
    const box = document.getElementById(containerId);
    if (!box) return;
    clearNode(box);
    if (!text) {
      box.appendChild(el("div", { className: "req-empty-pane" }, emptyMsg));
      return;
    }
    if (rawMode) {
      box.appendChild(el("pre", { className: "req-content-pre" }, text));
      return;
    }
    let blocks = parseRoleBlocks(text);
    if (!blocks.length) {
      blocks = [{ role: containerId === "req-insp-response-view" ? "response" : "user", body: text }];
    }
    const list = el("div", { className: "req-msg-list" });
    blocks.forEach((b) => {
      const body = b.body || "";
      const label = b.role === "response" ? "OUTPUT" : b.role.replace("_", " ").toUpperCase();
      const copyBtn = el("button", { className: "req-msg-copy-btn", type: "button" }, "Copy");
      copyBtn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        copyText(body, label);
      });
      if (b.role === "reasoning") {
        list.appendChild(el("details", { className: "req-msg-block req-role-reasoning req-msg-details", open: true }, [
          el("summary", { className: "req-msg-role" }, [
            el("span", {}, "REASONING · " + fmtBytes(body.length)),
            el("span", { className: "req-msg-role-actions" }, [
              el("span", { className: "req-msg-summary-meta" }, "toggle"),
              copyBtn,
            ]),
          ]),
          renderFormattedBody(body),
        ]));
      } else {
        list.appendChild(el("div", { className: "req-msg-block req-role-" + b.role }, [
          el("div", { className: "req-msg-role" }, [
            el("span", {}, label + " · " + fmtBytes(body.length)),
            copyBtn,
          ]),
          renderFormattedBody(body),
        ]));
      }
    });
    box.appendChild(list);
  }

  function renderInspector(entry) {
    const overlay = document.getElementById("request-drawer-overlay");
    if (!overlay) return;
    selectedEntry = entry || null;
    if (!entry) {
      overlay.hidden = true;
      document.body.classList.remove("req-drawer-open");
      return;
    }
    overlay.hidden = false;
    document.body.classList.add("req-drawer-open");

    const title = document.getElementById("req-insp-title");
    const idEl = document.getElementById("req-insp-id");
    const statusSlot = document.getElementById("req-insp-status-slot");
    const meta = document.getElementById("req-insp-meta");
    const modeBtn = document.getElementById("req-insp-mode");
    const reqSize = document.getElementById("req-insp-req-size");
    const resSize = document.getElementById("req-insp-res-size");

    if (title) title.textContent = (entry.username || entry.user_id || "anonymous") + " · " + (entry.model || "unknown");
    if (idEl) idEl.textContent = entry.id || "";
    if (statusSlot) {
      clearNode(statusSlot);
      statusSlot.appendChild(statusBadge(entry));
    }
    if (modeBtn) modeBtn.textContent = rawMode ? "Formatted" : "Raw";

    const rows = allRows();
    const pos = rows.findIndex((r) => r.id === entry.id);
    const prevBtn = document.getElementById("req-insp-prev");
    const nextBtn = document.getElementById("req-insp-next");
    if (prevBtn) prevBtn.disabled = pos <= 0;
    if (nextBtn) nextBtn.disabled = pos < 0 || pos >= rows.length - 1;

    if (meta) {
      clearNode(meta);
      const keyVal = entry.key_name
        ? (entry.key_name + (entry.key_prefix ? " (" + fmtPrefix(entry.key_prefix) + ")" : ""))
        : (fmtPrefix(entry.key_prefix) || entry.auth_method || "session");
      const chips = [
        ["API Key", keyVal],
        ["Endpoint", entry.endpoint || "—"],
        ["Node", entry.node || "—"],
        ["Mode", entry.stream ? "Streaming (SSE)" : "Non-streaming"],
        ["Tokens", fmtInt(entry.prompt_tokens || 0) + " in / " + fmtInt(entry.completion_tokens || 0) + " out"],
        ["Latency", fmtLatency(entry)],
        ["Timestamp", fmtExactTime(entry.created_at)],
      ];
      chips.forEach(([k, v]) => {
        meta.appendChild(el("div", { className: "req-meta-chip" }, [
          el("span", { className: "req-meta-k" }, k),
          el("span", { className: "req-meta-v", title: String(v) }, String(v)),
        ]));
      });
    }

    const reqText = entry.request_content || "";
    const resText = entry.response_content || "";
    if (reqSize) reqSize.textContent = fmtBytes(reqText.length);
    if (resSize) resSize.textContent = fmtBytes(resText.length);

    renderContentPane("req-insp-request-view", reqText, "(empty request content)");
    renderContentPane(
      "req-insp-response-view",
      resText,
      entry.status === "in_flight" ? "Streaming in progress — waiting for completion…" : "(empty response content)",
    );
  }

  function closeInspector() {
    selectedId = null;
    renderInspector(null);
    renderRequestsTable();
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

  function stepInspector(delta) {
    if (!selectedId) return;
    const rows = allRows();
    const pos = rows.findIndex((r) => r.id === selectedId);
    if (pos < 0) return;
    const next = rows[pos + delta];
    if (next) selectRequest(next.id);
  }

  async function refreshRequests(silent) {
    if (!state.authenticated || refreshInFlight) return;
    refreshInFlight = true;
    try {
      const data = await apiRequest("GET", buildQuery());
      lastData = data || { active_count: 0, active: [], items: [] };
      harvestFilterOptions(allRows());
      renderRequestsTable();
      if (selectedId) {
        const stillLive = (lastData.active || []).some((r) => r.id === selectedId);
        if (stillLive || (selectedEntry && selectedEntry.status === "in_flight")) {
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
    currentPage = 1;
    if (filterTimer) window.clearTimeout(filterTimer);
    filterTimer = window.setTimeout(() => refreshRequests(true), 160);
  }

  function copyText(text, label) {
    if (!navigator.clipboard) return;
    navigator.clipboard.writeText(text || "").then(
      () => showToast(label + " copied.", "ok"),
      () => showToast("Copy failed.", "error"),
    );
  }

  function initRequests() {
    if (initialized) return;
    initialized = true;

    const searchInp = document.getElementById("req-filter-q");
    if (searchInp) searchInp.addEventListener("input", scheduleFilterRefresh);

    ["req-filter-user", "req-filter-key", "req-filter-model"].forEach((id) => {
      const sel = document.getElementById(id);
      if (sel) sel.addEventListener("change", () => { currentPage = 1; refreshRequests(false); });
    });

    const tabs = document.getElementById("req-status-tabs");
    if (tabs) {
      tabs.addEventListener("click", (e) => {
        const btn = e.target.closest(".req-seg-btn");
        if (!btn) return;
        statusFilter = btn.dataset.status || "";
        tabs.querySelectorAll(".req-seg-btn").forEach((b) => b.classList.toggle("is-active", b === btn));
        currentPage = 1;
        refreshRequests(false);
      });
    }

    const resetBtn = document.getElementById("req-filter-reset");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        statusFilter = "";
        ["req-filter-q", "req-filter-user", "req-filter-key", "req-filter-model"].forEach((id) => {
          const node = document.getElementById(id);
          if (node) node.value = "";
        });
        if (tabs) {
          tabs.querySelectorAll(".req-seg-btn").forEach((b) => b.classList.toggle("is-active", (b.dataset.status || "") === ""));
        }
        currentPage = 1;
        refreshRequests(false);
      });
    }

    const pageSizeSel = document.getElementById("req-page-size");
    if (pageSizeSel) {
      pageSizeSel.addEventListener("change", () => {
        pageSize = Math.max(10, Number(pageSizeSel.value) || 25);
        currentPage = 1;
        renderRequestsTable();
      });
    }
    const prevPage = document.getElementById("req-page-prev");
    if (prevPage) prevPage.addEventListener("click", () => { currentPage--; renderRequestsTable(); });
    const nextPage = document.getElementById("req-page-next");
    if (nextPage) nextPage.addEventListener("click", () => { currentPage++; renderRequestsTable(); });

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
              knownUsers.clear();
              knownKeys.clear();
              knownModels.clear();
              for (const fid of ["req-filter-user", "req-filter-key", "req-filter-model"]) {
                const el = document.getElementById(fid);
                if (el) el.value = "";
              }
              closeInspector();
              showToast("Cleared " + fmtInt((res && res.cleared) || 0) + " logged requests.", "ok");
              await refreshRequests(true);
            } catch (err) {
              showToast("Clear failed: " + err.message, "error");
            }
          },
        });
      });
    }

    const overlay = document.getElementById("request-drawer-overlay");
    if (overlay) {
      overlay.addEventListener("click", (e) => {
        if (e.target === overlay) closeInspector();
      });
    }
    const closeBtn = document.getElementById("req-insp-close");
    if (closeBtn) closeBtn.addEventListener("click", closeInspector);

    const prevInsp = document.getElementById("req-insp-prev");
    if (prevInsp) prevInsp.addEventListener("click", () => stepInspector(-1));
    const nextInsp = document.getElementById("req-insp-next");
    if (nextInsp) nextInsp.addEventListener("click", () => stepInspector(1));

    const modeBtn = document.getElementById("req-insp-mode");
    if (modeBtn) {
      modeBtn.addEventListener("click", () => {
        rawMode = !rawMode;
        if (selectedEntry) renderInspector(selectedEntry);
      });
    }

    const copyReq = document.getElementById("req-insp-copy-req");
    if (copyReq) copyReq.addEventListener("click", () => copyText(selectedEntry && selectedEntry.request_content, "Request content"));
    const copyRes = document.getElementById("req-insp-copy-res");
    if (copyRes) copyRes.addEventListener("click", () => copyText(selectedEntry && selectedEntry.response_content, "Response content"));

    document.addEventListener("keydown", (e) => {
      if (!selectedId) return;
      if (e.key === "Escape") {
        e.preventDefault();
        closeInspector();
      } else if (e.key === "ArrowUp" && !e.target.matches("input,select,textarea")) {
        e.preventDefault();
        stepInspector(-1);
      } else if (e.key === "ArrowDown" && !e.target.matches("input,select,textarea")) {
        e.preventDefault();
        stepInspector(1);
      }
    });
  }

  Object.assign(Z, { initRequests, refreshRequests });
})();
