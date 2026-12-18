(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.piSetup) return;
  Z._loaded.piSetup = true;
  const { state, el, clearNode, fmtInt, normalizeUserId, copyText: copyToClipboard, showToast, apiRequest } = Z;

  function resolveDefaultBaseUrl() {
    try {
      const origin = window.location && window.location.origin;
      if (origin && origin !== "null" && /^https?:\/\//i.test(origin)) {
        return origin.replace(/\/+$/, "") + "/v1";
      }
    } catch (_) {}
    return "http://127.0.0.1:8990/v1";
  }

  function normalizeBaseUrl(raw) {
    const trimmed = String(raw || "").trim().replace(/\/+$/, "");
    return trimmed || DEFAULT_BASE_URL;
  }

  const DEFAULT_BASE_URL = resolveDefaultBaseUrl();
  const QUINTET_INSTALL_SH = "https://raw.githubusercontent.com/LazyGreed/quintet/main/install.sh";

  let draft = {
    provider: "zako",
    baseUrl: DEFAULT_BASE_URL,
    apiKey: "",
    mintUserId: "",
    mintLabel: "pi-setup",
    agentTab: "claude-code",
    agentModel: "",
    models: {}, // model_id -> { selected, contextWindow, maxTokens, reasoning, inputText, inputImage, inputAudio, thinkingLevelMapText, maxCtxLimit, maxTokensLimit, capsSource, detectedVision, detectedAudio, userEditedImage, userEditedAudio }
  };
  let bundleState = {
    token: "",
    url: "",
    command: "",
    expiresAt: 0,
    timerId: null,
  };
  let controlsBound = false;
  let previewInitialized = false;
  const openThinkingMaps = new Set();

  function num(v, fallback) {
    const n = Number(v);
    return Number.isFinite(n) && n > 0 ? Math.floor(n) : fallback;
  }

  function extractBool(obj, keys) {
    if (!obj || typeof obj !== "object") return null;
    for (let i = 0; i < keys.length; i += 1) {
      const val = obj[keys[i]];
      if (typeof val === "boolean") return val;
    }
    return null;
  }

  function mergeCapability(current, incoming) {
    if (typeof incoming !== "boolean") return current;
    if (current === true || incoming === true) return true;
    return false;
  }

  function extractCapabilitiesFromEntry(entry) {
    let supportsVision = null;
    let supportsAudio = null;
    if (!entry || typeof entry !== "object") {
      return { supportsVision, supportsAudio };
    }

    const directVision = extractBool(entry, [
      "supports_vision",
      "supportsVision",
      "supports_images",
      "supportsImages",
      "vision",
    ]);
    const directAudio = extractBool(entry, [
      "supports_audio",
      "supportsAudio",
      "audio",
    ]);
    supportsVision = mergeCapability(supportsVision, directVision);
    supportsAudio = mergeCapability(supportsAudio, directAudio);

    if (entry.capabilities && typeof entry.capabilities === "object") {
      supportsVision = mergeCapability(
        supportsVision,
        extractBool(entry.capabilities, ["vision", "image", "supports_vision", "supports_images"])
      );
      supportsAudio = mergeCapability(
        supportsAudio,
        extractBool(entry.capabilities, ["audio", "supports_audio"])
      );
    }

    if (Array.isArray(entry.input) && entry.input.length > 0) {
      const lowered = entry.input.map((x) => String(x || "").toLowerCase());
      supportsVision = mergeCapability(supportsVision, lowered.includes("image"));
      supportsAudio = mergeCapability(supportsAudio, lowered.includes("audio"));
    }

    if (entry.observed && typeof entry.observed === "object") {
      const obsCaps = extractCapabilitiesFromEntry(entry.observed);
      supportsVision = mergeCapability(supportsVision, obsCaps.supportsVision);
      supportsAudio = mergeCapability(supportsAudio, obsCaps.supportsAudio);
    }

    if (Array.isArray(entry.nodes) && entry.nodes.length > 0) {
      const eligible = entry.nodes.filter((n) => n && (n.routing_eligible || n.eligible || n.healthy));
      const pool = eligible.length > 0 ? eligible : entry.nodes;
      pool.forEach((n) => {
        const nc = extractCapabilitiesFromEntry(n);
        supportsVision = mergeCapability(supportsVision, nc.supportsVision);
        supportsAudio = mergeCapability(supportsAudio, nc.supportsAudio);
      });
    }

    return { supportsVision, supportsAudio };
  }

  function defaultProfileForModel(modelId, meta) {
    const low = String(modelId || "").toLowerCase();
    const isQwen = low.includes("qwen4") || low.includes("qwen3");
    const isGemma4 = low.includes("gemma-4") || low.includes("gemma4");
    const hasVisionName = /(?:^|[-_])(vl|vision)(?:$|[-_])/.test(low);
    const hasAudioName = /(?:^|[-_])(audio|omni)(?:$|[-_])/.test(low);
    const gemma4HasAudio = isGemma4 && /(?:^|[-_])(e2b|e4b|12b)(?:$|[-_])/.test(low);

    const inferredVision = isGemma4 ? true : hasVisionName;
    const inferredAudio = gemma4HasAudio || hasAudioName;

    const liveVision = meta && typeof meta.supportsVision === "boolean" ? meta.supportsVision : null;
    const liveAudio = meta && typeof meta.supportsAudio === "boolean" ? meta.supportsAudio : null;

    let thinkingLevelMap = { low: "low", high: "high" };
    if (isQwen) {
      thinkingLevelMap = { low: "low", high: "high", xhigh: "xhigh" };
    } else if (isGemma4) {
      thinkingLevelMap = { off: "off", low: "low", medium: "medium", high: "high" };
    }

    return {
      reasoning: true,
      inputText: true,
      inputImage: liveVision !== null ? liveVision : inferredVision,
      inputAudio: liveAudio !== null ? liveAudio : inferredAudio,
      capsSource: liveVision !== null || liveAudio !== null ? "live" : "inferred",
      thinkingLevelMap,
    };
  }

  function collectCatalogModels() {
    const byId = new Map();
    const stateModels = Array.isArray(state.models) ? state.models : [];
    const configs = state.summary && Array.isArray(state.summary.models) ? state.summary.models : [];
    const observedSources = [
      Array.isArray(state.observedModels) ? state.observedModels : [],
      state.summary && Array.isArray(state.summary.observed_models) ? state.summary.observed_models : [],
      state.cluster && Array.isArray(state.cluster.observed_models) ? state.cluster.observed_models : [],
    ];
    const clusterNodes = state.cluster && Array.isArray(state.cluster.nodes) ? state.cluster.nodes : [];

    function upsertBase(raw) {
      if (!raw || typeof raw !== "object") return;
      const id = String(raw.model_id || raw.id || "").trim();
      if (!id || id === "*") return;
      const prev = byId.get(id);
      const caps = extractCapabilitiesFromEntry(raw);
      const nextCtx = num(raw.max_ctx || raw.context_window || raw.max_seq, 0);
      const nextTok = num(raw.max_tokens || raw.max_output_tokens || raw.max_output, 0);
      const nextTier = String(raw.tier || "").trim();
      const nextQuant = String(raw.quant || raw.kv_mode || raw.kv || "").trim();
      if (!prev) {
        byId.set(id, {
          id,
          enabled: raw.enabled !== false,
          tier: nextTier,
          quant: nextQuant,
          maxCtx: nextCtx > 0 ? nextCtx : 131072,
          maxTokens: nextTok > 0 ? nextTok : 32768,
          supportsVision: caps.supportsVision,
          supportsAudio: caps.supportsAudio,
        });
      } else {
        if (typeof raw.enabled === "boolean") prev.enabled = raw.enabled;
        if (nextTier && !prev.tier) prev.tier = nextTier;
        if (nextQuant && !prev.quant) prev.quant = nextQuant;
        if (nextCtx > 0) prev.maxCtx = nextCtx;
        if (nextTok > 0) prev.maxTokens = nextTok;
        prev.supportsVision = mergeCapability(prev.supportsVision, caps.supportsVision);
        prev.supportsAudio = mergeCapability(prev.supportsAudio, caps.supportsAudio);
      }
    }

    function mergeObserved(o) {
      if (!o || typeof o !== "object") return;
      const id = String(o.model_id || o.id || "").trim();
      if (!id || id === "*") return;
      const caps = extractCapabilitiesFromEntry(o);
      const cur = byId.get(id) || {
        id,
        enabled: true,
        tier: String(o.tier || "").trim(),
        quant: String(o.kv_mode || o.kv || "").trim(),
        maxCtx: 131072,
        maxTokens: 32768,
        supportsVision: null,
        supportsAudio: null,
      };
      const obsSeq = num(o.max_seq || o.context_window, 0);
      const obsTok = num(o.max_output || o.max_output_tokens || o.max_tokens, 0);
      if (obsSeq > 0) cur.maxCtx = Math.min(cur.maxCtx, obsSeq);
      if (obsTok > 0) cur.maxTokens = Math.min(cur.maxTokens, obsTok);
      if (!cur.quant) {
        const q = String(o.kv_mode || o.kv || "").trim();
        if (q) cur.quant = q;
      }
      cur.supportsVision = mergeCapability(cur.supportsVision, caps.supportsVision);
      cur.supportsAudio = mergeCapability(cur.supportsAudio, caps.supportsAudio);
      byId.set(id, cur);
    }

    stateModels.forEach(upsertBase);
    configs.forEach(upsertBase);
    observedSources.forEach((list) => list.forEach(mergeObserved));

    clusterNodes.forEach((node) => {
      if (!node || typeof node !== "object") return;
      const details = Array.isArray(node.model_details) ? node.model_details : [];
      details.forEach((d) => {
        if (!d || typeof d !== "object") return;
        const id = String(d.id || d.model_id || "").trim();
        if (!id || !byId.has(id)) return;
        const cur = byId.get(id);
        const caps = extractCapabilitiesFromEntry(d);
        cur.supportsVision = mergeCapability(cur.supportsVision, caps.supportsVision);
        cur.supportsAudio = mergeCapability(cur.supportsAudio, caps.supportsAudio);
      });
      if (node.discovered_metadata && typeof node.discovered_metadata === "object") {
        Object.entries(node.discovered_metadata).forEach(([mid, meta]) => {
          if (!byId.has(mid) || !meta || typeof meta !== "object") return;
          const cur = byId.get(mid);
          const caps = extractCapabilitiesFromEntry(meta);
          cur.supportsVision = mergeCapability(cur.supportsVision, caps.supportsVision);
          cur.supportsAudio = mergeCapability(cur.supportsAudio, caps.supportsAudio);
        });
      }
    });

    return Array.from(byId.values());
  }

  function syncDraftModels() {
    const catalog = collectCatalogModels();
    catalog.forEach((m) => {
      const existing = draft.models[m.id];
      const prof = defaultProfileForModel(m.id, m);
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
          inputAudio: prof.inputAudio,
          capsSource: prof.capsSource,
          detectedVision: prof.inputImage,
          detectedAudio: prof.inputAudio,
          userEditedImage: false,
          userEditedAudio: false,
          thinkingLevelMapText: JSON.stringify(prof.thinkingLevelMap),
        };
      } else {
        existing.tier = m.tier;
        existing.quant = m.quant;
        existing.maxCtxLimit = m.maxCtx;
        existing.maxTokensLimit = m.maxTokens;
        existing.capsSource = prof.capsSource;
        existing.detectedVision = prof.inputImage;
        existing.detectedAudio = prof.inputAudio;
        if (!existing.userEditedImage && typeof m.supportsVision === "boolean") {
          existing.inputImage = m.supportsVision;
        }
        if (!existing.userEditedAudio && typeof m.supportsAudio === "boolean") {
          existing.inputAudio = m.supportsAudio;
        }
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

  function summarizeThinkingMap(text) {
    const parsed = parseThinkingMap(text);
    if (parsed === undefined) {
      return { text: "Invalid JSON", invalid: true };
    }
    if (!parsed) {
      return { text: "None", invalid: false };
    }
    const keys = Object.keys(parsed);
    if (keys.length === 0) {
      return { text: "None", invalid: false };
    }
    return { text: `${keys.length} levels: ${keys.join(", ")}`, invalid: false };
  }

  function effectiveLimits(row) {
    if (!row) return { ctx: 131072, maxTok: 32768 };
    const ctx = Math.max(1, Math.min(row.maxCtxLimit, num(row.contextWindow, row.maxCtxLimit)));
    const maxTok = Math.max(1, Math.min(ctx, row.maxTokensLimit, num(row.maxTokens, row.maxTokensLimit)));
    return { ctx, maxTok };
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
      if (row.inputAudio) input.push("audio");
      if (input.length === 0) input.push("text");

      const { ctx, maxTok } = effectiveLimits(row);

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
    const baseUrl = normalizeBaseUrl(draft.baseUrl);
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

  function getAgentSnippetMeta(agentId) {
    const baseUrl = normalizeBaseUrl(draft.baseUrl);
    const rawKey = String(draft.apiKey || "").trim();
    const apiKey = rawKey || "<YOUR_ZAKO_API_KEY>";
    const providerKey = String(draft.provider || "zako").trim() || "zako";
    const catalog = collectCatalogModels();
    const fallbackModel = (catalog[0] && catalog[0].id) || "zako-default";
    const modelId = String(draft.agentModel || fallbackModel).trim() || fallbackModel;
    const row = draft.models[modelId];
    const { ctx: maxCtx, maxTok } = effectiveLimits(row);

    switch (agentId) {
      case "claude-code":
        return {
          label: "Claude Code",
          hint: "Shell environment (OpenAI/Anthropic-compatible gateway endpoint)",
          snippet: [
            `export ANTHROPIC_BASE_URL="${baseUrl}"`,
            `export ANTHROPIC_AUTH_TOKEN="${apiKey}"`,
            `export ANTHROPIC_MODEL="${modelId}"`,
            `export OPENAI_BASE_URL="${baseUrl}"`,
            `export OPENAI_API_KEY="${apiKey}"`,
            `claude --model "${modelId}"`,
          ].join("\n"),
        };
      case "codex-cli":
        return {
          label: "Codex CLI",
          hint: "~/.codex/config.toml (export ZAKO_API_KEY in shell)",
          snippet: [
            `# export ZAKO_API_KEY="${apiKey}"`,
            `model_provider = "${providerKey}"`,
            `model = "${modelId}"`,
            "",
            `[model_providers.${providerKey}]`,
            `name = "Zako"`,
            `base_url = "${baseUrl}"`,
            `env_key = "ZAKO_API_KEY"`,
            `wire_api = "chat"`,
          ].join("\n"),
        };
      case "opencode":
        return {
          label: "OpenCode",
          hint: "opencode.json (project root or ~/.config/opencode/opencode.json)",
          snippet: JSON.stringify(
            {
              $schema: "https://opencode.ai/config.json",
              model: `${providerKey}/${modelId}`,
              provider: {
                [providerKey]: {
                  npm: "@ai-sdk/openai-compatible",
                  name: "Zako",
                  options: {
                    baseURL: baseUrl,
                    apiKey,
                  },
                  models: {
                    [modelId]: {
                      name: modelId,
                      limit: { context: maxCtx, output: maxTok },
                    },
                  },
                },
              },
            },
            null,
            2
          ),
        };
      case "cline":
        return {
          label: "Cline",
          hint: "Cline VS Code extension — API Provider: OpenAI Compatible",
          snippet: JSON.stringify(
            {
              apiProvider: "openai",
              openAiBaseUrl: baseUrl,
              openAiApiKey: apiKey,
              openAiModelId: modelId,
              openAiModelInfo: {
                contextWindow: maxCtx,
                maxTokens: maxTok,
                supportsImages: Boolean(row && row.inputImage),
                supportsPromptCache: true,
              },
            },
            null,
            2
          ),
        };
      case "kilo-code":
        return {
          label: "Kilo Code",
          hint: "Kilo Code settings — Provider: OpenAI Compatible",
          snippet: JSON.stringify(
            {
              apiProvider: "openai",
              openAiBaseUrl: baseUrl,
              openAiApiKey: apiKey,
              openAiModelId: modelId,
              openAiCustomModelInfo: {
                contextWindow: maxCtx,
                maxTokens: maxTok,
                supportsImages: Boolean(row && row.inputImage),
                supportsPromptCache: true,
              },
            },
            null,
            2
          ),
        };
      case "zed":
        return {
          label: "Zed",
          hint: "~/.config/zed/settings.json (export OPENAI_API_KEY in shell)",
          snippet: [
            `// export OPENAI_API_KEY="${apiKey}"`,
            JSON.stringify(
              {
                language_models: {
                  openai_compatible: {
                    [providerKey]: {
                      api_url: baseUrl,
                      available_models: [
                        {
                          name: modelId,
                          display_name: modelId,
                          max_tokens: maxCtx,
                          max_output_tokens: maxTok,
                        },
                      ],
                    },
                  },
                },
              },
              null,
              2
            ),
          ].join("\n"),
        };
      default:
        return getAgentSnippetMeta("claude-code");
    }
  }

  function renderAgentModelSelect() {
    const sel = document.getElementById("pi-agent-model");
    if (!sel) return;
    const catalog = collectCatalogModels();
    const prev = draft.agentModel || sel.value;
    clearNode(sel);
    if (catalog.length === 0) {
      sel.appendChild(el("option", { value: "", textContent: "No models loaded" }));
      draft.agentModel = "";
      return;
    }
    catalog.forEach((m) => {
      sel.appendChild(el("option", { value: m.id, textContent: m.id }));
    });
    if (prev && catalog.some((m) => m.id === prev)) {
      sel.value = prev;
    } else {
      sel.value = catalog[0].id;
    }
    draft.agentModel = sel.value;
  }

  function updateAgentSnippet(opts) {
    const pre = document.getElementById("pi-agent-snippet");
    const hint = document.getElementById("pi-agent-hint");
    const tabs = document.getElementById("pi-agent-tabs");
    if (tabs) {
      tabs.querySelectorAll(".pi-agent-tab").forEach((btn) => {
        const active = btn.getAttribute("data-agent") === draft.agentTab;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      });
    }
    const meta = getAgentSnippetMeta(draft.agentTab);
    if (hint) hint.textContent = meta.hint;
    if (pre) {
      pre.textContent = meta.snippet;
      if (opts && opts.resetScroll) {
        pre.scrollTop = 0;
        pre.scrollLeft = 0;
      }
    }
  }

  function updateModelsSummary() {
    const badge = document.getElementById("pi-models-summary");
    if (!badge) return;
    const catalog = collectCatalogModels();
    const selectedCount = catalog.filter((m) => draft.models[m.id] && draft.models[m.id].selected).length;
    badge.textContent = `${selectedCount} of ${catalog.length} selected`;
  }

  function updatePreview(opts) {
    const pre = document.getElementById("pi-models-preview");
    const metaEl = document.getElementById("pi-preview-meta");
    const obj = buildModelsJsonObject(false);
    const provKey = Object.keys(obj.providers)[0];
    const modelCount = provKey && obj.providers[provKey] && Array.isArray(obj.providers[provKey].models)
      ? obj.providers[provKey].models.length
      : 0;
    const text = JSON.stringify(obj, null, 2);
    const lines = text.split("\n").length;

    if (metaEl) {
      metaEl.textContent = `${modelCount} ${modelCount === 1 ? "model" : "models"} · ${lines} lines`;
    }
    if (pre) {
      pre.textContent = text;
      if (!previewInitialized || (opts && opts.resetScroll)) {
        pre.scrollTop = 0;
        pre.scrollLeft = 0;
        previewInitialized = true;
      }
    }
    updateModelsSummary();
    updateAgentSnippet(opts);
  }

  function updateCountdown() {
    const badge = document.getElementById("pi-cmd-ttl");
    const copyCmdBtn = document.getElementById("pi-copy-cmd-btn");
    if (!badge) return;
    if (!bundleState.expiresAt) {
      badge.textContent = "Not generated yet";
      if (copyCmdBtn) copyCmdBtn.disabled = true;
      return;
    }
    const rem = Math.max(0, Math.floor(bundleState.expiresAt - Date.now() / 1000));
    if (rem <= 0) {
      badge.textContent = "Expired — regenerate";
      if (copyCmdBtn) copyCmdBtn.disabled = true;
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
    const users = state.summary && Array.isArray(state.summary.users) ? state.summary.users : [];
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

  function buildCapabilityBadge(row) {
    const mods = [];
    if (row.inputImage) mods.push("vision");
    if (row.inputAudio) mods.push("audio");
    const label = mods.length > 0 ? mods.join(" · ") : "text-only";
    const sourceNote = row.capsSource === "live"
      ? "Detected from live worker metadata"
      : "Defaulted from model family";
    return el("span", {
      className: "pi-cap-badge" + (mods.length > 0 ? " is-multimodal" : ""),
      title: sourceNote,
      textContent: label,
    });
  }

  function renderModelCards() {
    const host = document.getElementById("pi-models-list");
    if (!host) return;
    const catalog = syncDraftModels();
    clearNode(host);

    if (catalog.length === 0) {
      host.appendChild(el("div", { className: "empty-cell", textContent: "No models configured in cluster." }));
      updateModelsSummary();
      return;
    }

    catalog.forEach((m) => {
      const row = draft.models[m.id];
      const tmapSummary = summarizeThinkingMap(row.thinkingLevelMapText);
      let capBadgeEl = buildCapabilityBadge(row);
      let cardEl = null;

      function refreshCapBadge() {
        const nextBadge = buildCapabilityBadge(row);
        if (capBadgeEl && capBadgeEl.parentNode) {
          capBadgeEl.parentNode.replaceChild(nextBadge, capBadgeEl);
        }
        capBadgeEl = nextBadge;
      }

      const chk = el("input", {
        type: "checkbox",
        checked: row.selected,
        onChange: (e) => {
          row.selected = Boolean(e.target.checked);
          if (cardEl) cardEl.classList.toggle("is-deselected", !row.selected);
          updatePreview();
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
          const nextMaxTokCap = Math.min(row.maxTokensLimit, row.contextWindow);
          maxTokInput.max = String(nextMaxTokCap);
          if (row.maxTokens > nextMaxTokCap) {
            row.maxTokens = nextMaxTokCap;
            maxTokInput.value = String(row.maxTokens);
          }
          updatePreview();
        },
        onBlur: (e) => {
          e.target.value = String(row.contextWindow);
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
          row.userEditedImage = true;
          refreshCapBadge();
          updatePreview();
        },
      });

      const audioChk = el("input", {
        type: "checkbox",
        checked: row.inputAudio,
        onChange: (e) => {
          row.inputAudio = Boolean(e.target.checked);
          row.userEditedAudio = true;
          refreshCapBadge();
          updatePreview();
        },
      });

      const tmapSummaryVal = el("span", {
        className: "mono-cell pi-tmap-summary-val" + (tmapSummary.invalid ? " is-invalid" : ""),
        textContent: tmapSummary.text,
      });

      const tmapInput = el("input", {
        type: "text",
        className: "input mono-cell" + (tmapSummary.invalid ? " is-invalid" : ""),
        value: row.thinkingLevelMapText,
        placeholder: '{"low":"low","high":"high"}',
        onInput: (e) => {
          row.thinkingLevelMapText = e.target.value;
          const nextSum = summarizeThinkingMap(row.thinkingLevelMapText);
          e.target.classList.toggle("is-invalid", nextSum.invalid);
          tmapSummaryVal.textContent = nextSum.text;
          tmapSummaryVal.classList.toggle("is-invalid", nextSum.invalid);
          updatePreview();
        },
      });

      const tmapDetails = el(
        "details",
        {
          className: "pi-tmap-disclosure",
          open: openThinkingMaps.has(row.id) || tmapSummary.invalid,
          onToggle: (e) => {
            if (e.target.open) openThinkingMaps.add(row.id);
            else openThinkingMaps.delete(row.id);
          },
        },
        [
          el("summary", null, [
            el("span", { className: "pi-tmap-summary-left" }, [
              el("span", { className: "pi-tmap-caret", "aria-hidden": "true" }),
              el("span", { className: "pi-field-label", textContent: "Thinking map" }),
            ]),
            tmapSummaryVal,
          ]),
          el("div", { className: "pi-tmap-body" }, [
            el("label", { className: "pi-field" }, [
              el("span", { className: "sr-only", textContent: "thinkingLevelMap (JSON)" }),
              tmapInput,
            ]),
          ]),
        ]
      );

      cardEl = el("div", { className: "pi-model-card" + (row.selected ? "" : " is-deselected") }, [
        el("div", { className: "pi-model-head" }, [
          el("label", { className: "pi-model-title-label" }, [
            chk,
            el("span", { className: "mono-cell pi-model-id", textContent: row.id }),
            row.tier ? el("span", { className: "badge badge-muted", textContent: row.tier }) : null,
            row.quant ? el("span", { className: "badge badge-muted", textContent: row.quant }) : null,
            capBadgeEl,
          ]),
          el("span", {
            className: "muted-text pi-model-limits mono-cell",
            textContent: `Limit: ${fmtInt(row.maxCtxLimit)} ctx · ${fmtInt(row.maxTokensLimit)} max_tokens`,
          }),
        ]),
        el("div", { className: "pi-model-fields" }, [
          el("label", { className: "pi-field" }, [
            el("span", { className: "pi-field-label", textContent: "Context window" }),
            ctxInput,
          ]),
          el("label", { className: "pi-field" }, [
            el("span", { className: "pi-field-label", textContent: "Max tokens" }),
            maxTokInput,
          ]),
          el("div", { className: "pi-field pi-field-checks" }, [
            el("span", { className: "pi-field-label", textContent: "Capabilities" }),
            el("div", { className: "pi-checks-row" }, [
              el("label", { className: "pi-inline-chk" }, [reasonChk, el("span", { textContent: "reasoning" })]),
              el("label", { className: "pi-inline-chk" }, [textChk, el("span", { textContent: "text" })]),
              el("label", { className: "pi-inline-chk" }, [imgChk, el("span", { textContent: "image" })]),
              el("label", { className: "pi-inline-chk" }, [audioChk, el("span", { textContent: "audio" })]),
            ]),
          ]),
        ]),
        tmapDetails,
      ]);

      host.appendChild(cardEl);
    });
    updateModelsSummary();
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

  function copyModelsJson() {
    const txt = JSON.stringify(buildModelsJsonObject(false), null, 2);
    copyText(txt, "models.json");
  }

  function downloadModelsJson() {
    const txt = JSON.stringify(buildModelsJsonObject(false), null, 2) + "\n";
    const blob = new Blob([txt], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "models.json";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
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
    const previewCopyBtn = document.getElementById("pi-preview-copy-btn");
    const previewDlBtn = document.getElementById("pi-preview-download-btn");
    const agentTabs = document.getElementById("pi-agent-tabs");
    const agentModelSel = document.getElementById("pi-agent-model");
    const agentCopyBtn = document.getElementById("pi-agent-copy-btn");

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
        const trimmed = urlIn.value.trim();
        urlIn.classList.toggle("is-invalid", Boolean(trimmed) && !/^https?:\/\/\S+/i.test(trimmed));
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
        toggleKeyBtn.setAttribute("aria-pressed", isPwd ? "true" : "false");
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
          if (keyIn) keyIn.focus();
          return;
        }
        if (!/^https?:\/\/\S+/i.test(prov.baseUrl)) {
          showToast("Base URL must start with http:// or https://.", "error");
          if (urlIn) urlIn.focus();
          return;
        }
        if (!prov.models || prov.models.length === 0) {
          showToast("Select at least one model.", "error");
          return;
        }
        const badThinking = prov.models.find((entry) => {
          const row = draft.models[entry.id];
          return row && parseThinkingMap(row.thinkingLevelMapText) === undefined;
        });
        if (badThinking) {
          showToast(`Invalid thinkingLevelMap JSON on ${badThinking.id}.`, "error");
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
    if (copyJsonBtn) copyJsonBtn.addEventListener("click", copyModelsJson);
    if (dlJsonBtn) dlJsonBtn.addEventListener("click", downloadModelsJson);
    if (previewCopyBtn) previewCopyBtn.addEventListener("click", copyModelsJson);
    if (previewDlBtn) previewDlBtn.addEventListener("click", downloadModelsJson);

    if (agentTabs) {
      agentTabs.addEventListener("click", (e) => {
        const btn = e.target && e.target.closest ? e.target.closest(".pi-agent-tab") : null;
        if (!btn) return;
        const nextAgent = btn.getAttribute("data-agent");
        if (!nextAgent) return;
        draft.agentTab = nextAgent;
        updateAgentSnippet({ resetScroll: true });
      });
      agentTabs.addEventListener("keydown", (e) => {
        if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
        const btns = Array.from(agentTabs.querySelectorAll(".pi-agent-tab"));
        const idx = btns.indexOf(document.activeElement);
        if (idx < 0 || btns.length === 0) return;
        e.preventDefault();
        const nextIdx = (idx + (e.key === "ArrowRight" ? 1 : -1) + btns.length) % btns.length;
        const nextBtn = btns[nextIdx];
        const nextAgent = nextBtn.getAttribute("data-agent");
        if (nextAgent) {
          draft.agentTab = nextAgent;
          updateAgentSnippet({ resetScroll: true });
          nextBtn.focus();
        }
      });
    }
    if (agentModelSel) {
      agentModelSel.addEventListener("change", () => {
        draft.agentModel = agentModelSel.value;
        updateAgentSnippet({ resetScroll: true });
      });
    }
    if (agentCopyBtn) {
      agentCopyBtn.addEventListener("click", () => {
        const meta = getAgentSnippetMeta(draft.agentTab);
        copyText(meta.snippet, `${meta.label} config`);
      });
    }
  }

  function renderPiSetup() {
    bindControlsOnce();
    renderUsersSelect();
    renderModelCards();
    renderAgentModelSelect();
    updatePreview({ resetScroll: !previewInitialized });
  }

  Object.assign(Z, { renderPiSetup });
})();
