(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.piSetup) return;
  Z._loaded.piSetup = true;
  const { state, el, clearNode, fmtInt, normalizeUserId, copyText: copyToClipboard, showToast, apiRequest } = Z;

  const DEFAULT_BASE_URL = "https://dgx.tail00ea52.ts.net/v1";
  const QUINTET_INSTALL_SH = "https://raw.githubusercontent.com/LazyGreed/quintet/main/install.sh";

  let draft = {
    provider: "zako",
    baseUrl: DEFAULT_BASE_URL,
    apiKey: "",
    mintUserId: "",
    mintLabel: "pi-setup",
    models: {}, // model_id -> { selected, contextWindow, maxTokens, reasoning, inputText, inputImage, thinkingLevelMapText, maxCtxLimit, maxTokensLimit }
  };
  let bundleState = {
    token: "",
    url: "",
    command: "",
    expiresAt: 0,
    timerId: null,
  };
  let controlsBound = false;

  function num(v, fallback) {
    const n = Number(v);
    return Number.isFinite(n) && n > 0 ? Math.floor(n) : fallback;
  }

  function defaultProfileForModel(modelId) {
    const low = String(modelId || "").toLowerCase();
    if (low.includes("qwen4") || low.includes("qwen3")) {
      return {
        reasoning: true,
        inputText: true,
        inputImage: true,
        thinkingLevelMap: { low: "low", high: "high", xhigh: "xhigh" },
      };
    }
    if (low.includes("gemma-4") || low.includes("gemma4")) {
      return {
        reasoning: true,
        inputText: true,
        inputImage: true,
        thinkingLevelMap: { off: "off", low: "low", medium: "medium", high: "high" },
      };
    }
    return {
      reasoning: true,
      inputText: true,
      inputImage: false,
      thinkingLevelMap: { low: "low", high: "high" },
    };
  }

  function collectCatalogModels() {
    const byId = new Map();
    const configs = (state.summary && Array.isArray(state.summary.models)) ? state.summary.models : [];
    const observed = (state.cluster && Array.isArray(state.cluster.observed_models)) ? state.cluster.observed_models : [];

    configs.forEach((m) => {
      const id = String(m.model_id || "").trim();
      if (!id) return;
      byId.set(id, {
        id,
        enabled: m.enabled !== false,
        tier: String(m.tier || ""),
        quant: String(m.quant || ""),
        maxCtx: num(m.max_ctx, 131072),
        maxTokens: num(m.max_tokens, 32768),
      });
    });

    observed.forEach((o) => {
      const id = String(o.model_id || "").trim();
      if (!id) return;
      const cur = byId.get(id) || { id, enabled: true, tier: "", quant: String(o.kv_mode || ""), maxCtx: 131072, maxTokens: 32768 };
      const obsSeq = num(o.max_seq, 0);
      const obsTok = num(o.max_tokens, 0);
      if (obsSeq > 0) cur.maxCtx = Math.min(cur.maxCtx, obsSeq);
      if (obsTok > 0) cur.maxTokens = Math.min(cur.maxTokens, obsTok);
      byId.set(id, cur);
    });

    return Array.from(byId.values());
  }

  function syncDraftModels() {
    const catalog = collectCatalogModels();
    catalog.forEach((m) => {
      const existing = draft.models[m.id];
      const prof = defaultProfileForModel(m.id);
      if (!existing) {
        draft.models[m.id] = {
          id: m.id,
          tier: m.tier,
          quant: m.quant,
          selected: m.enabled,
          maxCtxLimit: m.maxCtx,
          maxTokensLimit: m.maxTokens,
          contextWindow: m.maxCtx,
          maxTokens: Math.min(m.maxTokens, m.maxCtx),
          reasoning: prof.reasoning,
          inputText: prof.inputText,
          inputImage: prof.inputImage,
          thinkingLevelMapText: JSON.stringify(prof.thinkingLevelMap),
        };
      } else {
        existing.tier = m.tier;
        existing.quant = m.quant;
        existing.maxCtxLimit = m.maxCtx;
        existing.maxTokensLimit = m.maxTokens;
        if (existing.contextWindow > m.maxCtx) existing.contextWindow = m.maxCtx;
        if (existing.maxTokens > m.maxTokens) existing.maxTokens = m.maxTokens;
        if (existing.maxTokens > existing.contextWindow) existing.maxTokens = existing.contextWindow;
      }
    });
    return catalog;
  }

  function parseThinkingMap(text) {
    const trimmed = String(text || "").trim();
    if (!trimmed) return null;
    try {
      const obj = JSON.parse(trimmed);
      if (obj && typeof obj === "object" && !Array.isArray(obj)) return obj;
    } catch (_) {
      return undefined;
    }
    return undefined;
  }

  function buildModelsJsonObject(maskKey) {
    const catalog = collectCatalogModels();
    const selectedModels = [];
    catalog.forEach((m) => {
      const row = draft.models[m.id];
      if (!row || !row.selected) return;
      const input = [];
      if (row.inputText) input.push("text");
      if (row.inputImage) input.push("image");
      if (input.length === 0) input.push("text");

      const ctx = Math.max(1, Math.min(row.maxCtxLimit, num(row.contextWindow, row.maxCtxLimit)));
      const maxTok = Math.max(1, Math.min(ctx, row.maxTokensLimit, num(row.maxTokens, row.maxTokensLimit)));

      const entry = {
        id: row.id,
        reasoning: Boolean(row.reasoning),
      };
      const tmap = parseThinkingMap(row.thinkingLevelMapText);
      if (tmap && Object.keys(tmap).length > 0) {
        entry.thinkingLevelMap = tmap;
      }
      entry.input = input;
      entry.contextWindow = ctx;
      entry.maxTokens = maxTok;
      selectedModels.push(entry);
    });

    const providerKey = String(draft.provider || "zako").trim() || "zako";
    const baseUrl = String(draft.baseUrl || DEFAULT_BASE_URL).trim() || DEFAULT_BASE_URL;
    const rawKey = String(draft.apiKey || "").trim();
    const shownKey = rawKey || "<YOUR_ZAKO_API_KEY>";

    return {
      $schema: "https://pi.dev/schemas/models.schema.json",
      providers: {
        [providerKey]: {
          baseUrl,
          apiKey: maskKey && rawKey ? rawKey.slice(0, 10) + "..." : shownKey,
          api: "openai-completions",
          models: selectedModels,
        },
      },
    };
  }

  function updatePreview() {
    const pre = document.getElementById("pi-models-preview");
    if (!pre) return;
    const obj = buildModelsJsonObject(false);
    pre.textContent = JSON.stringify(obj, null, 2);
  }

  function updateCountdown() {
    const badge = document.getElementById("pi-cmd-ttl");
    if (!badge) return;
    if (!bundleState.expiresAt) {
      badge.textContent = "Not generated yet";
      return;
    }
    const rem = Math.max(0, Math.floor(bundleState.expiresAt - Date.now() / 1000));
    if (rem <= 0) {
      badge.textContent = "Expired — regenerate";
      if (bundleState.timerId) {
        clearInterval(bundleState.timerId);
        bundleState.timerId = null;
      }
      return;
    }
    const mins = Math.floor(rem / 60);
    const secs = rem % 60;
    badge.textContent = `One-time use · expires in ${mins}:${String(secs).padStart(2, "0")}`;
  }

  function renderUsersSelect() {
    const sel = document.getElementById("pi-mint-user");
    if (!sel) return;
    const users = (state.summary && Array.isArray(state.summary.users)) ? state.summary.users : [];
    const prev = draft.mintUserId || sel.value;
    clearNode(sel);
    if (users.length === 0) {
      sel.appendChild(el("option", { value: "", textContent: "No users" }));
      return;
    }
    users.forEach((u) => {
      const uid = String(normalizeUserId(u));
      const baseName = String(u.username || u.display_name || u.name || u.email || uid).trim();
      const role = String(u.role || "").trim();
      const label = role && role.toLowerCase() !== "user" && role.toLowerCase() !== baseName.toLowerCase()
        ? `${baseName} (${role})`
        : baseName;
      sel.appendChild(el("option", {
        value: uid,
        textContent: label,
      }));
    });
    if (prev && users.some((u) => String(normalizeUserId(u)) === prev)) {
      sel.value = prev;
    } else {
      sel.value = String(normalizeUserId(users[0]));
    }
    draft.mintUserId = sel.value;
  }

  function renderModelCards() {
    const host = document.getElementById("pi-models-list");
    if (!host) return;
    const catalog = syncDraftModels();
    clearNode(host);

    if (catalog.length === 0) {
      host.appendChild(el("div", { className: "empty-cell", textContent: "No models configured in cluster." }));
      return;
    }

    catalog.forEach((m) => {
      const row = draft.models[m.id];
      const tmapInvalid = parseThinkingMap(row.thinkingLevelMapText) === undefined;

      const chk = el("input", {
        type: "checkbox",
        checked: row.selected,
        onChange: (e) => {
          row.selected = Boolean(e.target.checked);
          updatePreview();
        },
      });

      const ctxInput = el("input", {
        type: "number",
        className: "input pi-num-input",
        min: 1024,
        max: row.maxCtxLimit,
        step: 1024,
        value: String(row.contextWindow),
        onInput: (e) => {
          const val = num(e.target.value, row.maxCtxLimit);
          row.contextWindow = Math.min(val, row.maxCtxLimit);
          if (row.maxTokens > row.contextWindow) {
            row.maxTokens = row.contextWindow;
            maxTokInput.value = String(row.maxTokens);
          }
          updatePreview();
        },
        onBlur: (e) => {
          e.target.value = String(row.contextWindow);
        },
      });

      const maxTokInput = el("input", {
        type: "number",
        className: "input pi-num-input",
        min: 256,
        max: Math.min(row.maxTokensLimit, row.contextWindow),
        step: 256,
        value: String(row.maxTokens),
        onInput: (e) => {
          const cap = Math.min(row.maxTokensLimit, row.contextWindow);
          row.maxTokens = Math.min(num(e.target.value, cap), cap);
          updatePreview();
        },
        onBlur: (e) => {
          e.target.value = String(row.maxTokens);
        },
      });

      const reasonChk = el("input", {
        type: "checkbox",
        checked: row.reasoning,
        onChange: (e) => {
          row.reasoning = Boolean(e.target.checked);
          updatePreview();
        },
      });

      const textChk = el("input", {
        type: "checkbox",
        checked: row.inputText,
        onChange: (e) => {
          row.inputText = Boolean(e.target.checked);
          updatePreview();
        },
      });

      const imgChk = el("input", {
        type: "checkbox",
        checked: row.inputImage,
        onChange: (e) => {
          row.inputImage = Boolean(e.target.checked);
          updatePreview();
        },
      });

      const tmapInput = el("input", {
        type: "text",
        className: "input mono-cell" + (tmapInvalid ? " is-invalid" : ""),
        value: row.thinkingLevelMapText,
        placeholder: '{"low":"low","high":"high"}',
        onInput: (e) => {
          row.thinkingLevelMapText = e.target.value;
          const ok = parseThinkingMap(row.thinkingLevelMapText) !== undefined;
          e.target.classList.toggle("is-invalid", !ok);
          updatePreview();
        },
      });

      host.appendChild(
        el("div", { className: "pi-model-card" }, [
          el("div", { className: "pi-model-head" }, [
            el("label", { className: "pi-model-title-label" }, [
              chk,
              el("span", { className: "mono-cell pi-model-id", textContent: row.id }),
              row.tier ? el("span", { className: "badge badge-muted", textContent: row.tier }) : null,
              row.quant ? el("span", { className: "badge badge-muted", textContent: row.quant }) : null,
            ]),
            el("span", {
              className: "muted pi-model-limits mono-cell",
              textContent: `Limit: ${fmtInt(row.maxCtxLimit)} ctx · ${fmtInt(row.maxTokensLimit)} max_tokens`,
            }),
          ]),
          el("div", { className: "pi-model-fields" }, [
            el("label", { className: "pi-field" }, [
              el("span", { className: "pi-field-label", textContent: "contextWindow" }),
              ctxInput,
            ]),
            el("label", { className: "pi-field" }, [
              el("span", { className: "pi-field-label", textContent: "maxTokens" }),
              maxTokInput,
            ]),
            el("div", { className: "pi-field pi-field-checks" }, [
              el("span", { className: "pi-field-label", textContent: "Capabilities" }),
              el("div", { className: "pi-checks-row" }, [
                el("label", { className: "pi-inline-chk" }, [reasonChk, el("span", { textContent: "reasoning" })]),
                el("label", { className: "pi-inline-chk" }, [textChk, el("span", { textContent: "text" })]),
                el("label", { className: "pi-inline-chk" }, [imgChk, el("span", { textContent: "image" })]),
              ]),
            ]),
            el("label", { className: "pi-field pi-field-wide" }, [
              el("span", { className: "pi-field-label", textContent: "thinkingLevelMap (JSON)" }),
              tmapInput,
            ]),
          ]),
        ])
      );
    });
  }

  async function copyText(text, label) {
    if (!text) return;
    const ok = await copyToClipboard(text);
    if (ok) {
      showToast(`${label} copied.`, "ok");
    } else {
      showToast(`Copy failed — select and copy ${label} manually.`, "error");
    }
  }

  function bindControlsOnce() {
    if (controlsBound) return;
    controlsBound = true;

    const provIn = document.getElementById("pi-provider-name");
    const urlIn = document.getElementById("pi-base-url");
    const keyIn = document.getElementById("pi-api-key");
    const userSel = document.getElementById("pi-mint-user");
    const labelIn = document.getElementById("pi-mint-label");
    const mintBtn = document.getElementById("pi-mint-key-btn");
    const toggleKeyBtn = document.getElementById("pi-toggle-key-btn");
    const genBtn = document.getElementById("pi-generate-cmd-btn");
    const copyCmdBtn = document.getElementById("pi-copy-cmd-btn");
    const copyJsonBtn = document.getElementById("pi-copy-json-btn");
    const dlJsonBtn = document.getElementById("pi-download-json-btn");

    if (provIn) {
      provIn.value = draft.provider;
      provIn.addEventListener("input", () => {
        draft.provider = provIn.value;
        updatePreview();
      });
    }
    if (urlIn) {
      urlIn.value = draft.baseUrl;
      urlIn.addEventListener("input", () => {
        draft.baseUrl = urlIn.value;
        updatePreview();
      });
    }
    if (keyIn) {
      keyIn.addEventListener("input", () => {
        draft.apiKey = keyIn.value;
        updatePreview();
      });
    }
    if (userSel) {
      userSel.addEventListener("change", () => {
        draft.mintUserId = userSel.value;
      });
    }
    if (labelIn) {
      labelIn.value = draft.mintLabel;
      labelIn.addEventListener("input", () => {
        draft.mintLabel = labelIn.value;
      });
    }
    if (toggleKeyBtn && keyIn) {
      toggleKeyBtn.addEventListener("click", () => {
        const isPwd = keyIn.type === "password";
        keyIn.type = isPwd ? "text" : "password";
        toggleKeyBtn.textContent = isPwd ? "Hide" : "Show";
      });
    }
    if (mintBtn) {
      mintBtn.addEventListener("click", async () => {
        const userId = draft.mintUserId || (userSel && userSel.value);
        if (!userId) {
          showToast("Select a user first.", "error");
          return;
        }
        mintBtn.disabled = true;
        try {
          const res = await apiRequest("POST", "/admin/api/keys", {
            user_id: userId,
            name: (draft.mintLabel || "pi-setup").trim() || "pi-setup",
          });
          const mintedKey = res && (res.raw_key || res.api_key);
          if (mintedKey) {
            draft.apiKey = mintedKey;
            if (keyIn) keyIn.value = mintedKey;
            updatePreview();
            showToast("Minted new API key for Pi Setup.", "ok");
            if (typeof Z.refreshSummary === "function") {
              Z.refreshSummary(true).catch(() => {});
            }
          } else {
            showToast("Mint succeeded but server did not return a key.", "error");
          }
        } catch (err) {
          showToast("Mint failed: " + (err && err.message ? err.message : String(err)), "error");
        } finally {
          mintBtn.disabled = false;
        }
      });
    }

    if (genBtn) {
      genBtn.addEventListener("click", async () => {
        const payload = buildModelsJsonObject(false);
        const provName = Object.keys(payload.providers)[0];
        const prov = payload.providers[provName];
        if (!draft.apiKey.trim()) {
          showToast("Mint or paste an API key first.", "error");
          return;
        }
        if (!prov.models || prov.models.length === 0) {
          showToast("Select at least one model.", "error");
          return;
        }
        genBtn.disabled = true;
        try {
          const res = await apiRequest("POST", "/admin/api/pi-setup/bundle", {
            provider: provName,
            baseUrl: prov.baseUrl,
            apiKey: prov.apiKey,
            api: prov.api,
            models: prov.models,
          });
          let origin = DEFAULT_BASE_URL.replace(/\/v1\/?$/, "");
          try {
            const parsed = new URL(prov.baseUrl);
            origin = parsed.origin;
          } catch (_) {}
          const bundleUrl = origin + res.path;
          const cmd = `curl -fsSL ${QUINTET_INSTALL_SH} | sh -s -- --models-url "${bundleUrl}"`;
          bundleState.token = res.token;
          bundleState.url = bundleUrl;
          bundleState.command = cmd;
          bundleState.expiresAt = Number(res.expires_at) || (Date.now() / 1000 + 900);

          const cmdOut = document.getElementById("pi-install-cmd");
          if (cmdOut) cmdOut.textContent = cmd;
          if (copyCmdBtn) copyCmdBtn.disabled = false;
          if (bundleState.timerId) clearInterval(bundleState.timerId);
          updateCountdown();
          bundleState.timerId = setInterval(updateCountdown, 1000);
          showToast("Generated 15-min one-time Pi install command.", "ok");
        } catch (err) {
          showToast("Bundle failed: " + (err && err.message ? err.message : String(err)), "error");
        } finally {
          genBtn.disabled = false;
        }
      });
    }

    if (copyCmdBtn) {
      copyCmdBtn.addEventListener("click", () => copyText(bundleState.command, "Install command"));
    }
    if (copyJsonBtn) {
      copyJsonBtn.addEventListener("click", () => {
        const txt = JSON.stringify(buildModelsJsonObject(false), null, 2);
        copyText(txt, "models.json");
      });
    }
    if (dlJsonBtn) {
      dlJsonBtn.addEventListener("click", () => {
        const txt = JSON.stringify(buildModelsJsonObject(false), null, 2) + "\n";
        const blob = new Blob([txt], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "models.json";
        a.click();
        URL.revokeObjectURL(url);
      });
    }
  }

  function renderPiSetup() {
    bindControlsOnce();
    renderUsersSelect();
    renderModelCards();
    updatePreview();
  }

  Object.assign(Z, { renderPiSetup });
})();
