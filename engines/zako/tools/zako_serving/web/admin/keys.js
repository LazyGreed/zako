(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.keys) return;
  Z._loaded.keys = true;
  const { state, el, clearNode, fmtInt, fmtCompact, parseTimestamp, fmtTime, normalizeUserId, normalizeKeyId, parseOptionalPositiveInt, copyText, showToast, apiRequest, openConfirmModal } = Z;

  function collectAvailableModelIds() {
    const ids = new Set();
    const addModel = (m) => {
      if (!m) return;
      if (typeof m === "string") {
        const s = m.trim();
        if (s && s !== "*") ids.add(s);
        return;
      }
      if (typeof m === "object") {
        const s = String(m.model_id || m.id || "").trim();
        if (s && s !== "*") ids.add(s);
      }
    };
    if (Array.isArray(state.models)) state.models.forEach(addModel);
    if (Array.isArray(state.observedModels)) state.observedModels.forEach(addModel);
    if (Array.isArray(state.plannedModels)) state.plannedModels.forEach(addModel);
    if (Array.isArray(state.cluster?.nodes)) {
      for (const n of state.cluster.nodes) {
        if (Array.isArray(n?.models)) n.models.forEach(addModel);
        if (n?.model_slots && typeof n.model_slots === "object" && !Array.isArray(n.model_slots)) {
          Object.keys(n.model_slots).forEach(addModel);
        }
      }
    }
    if (Array.isArray(state.routingGroupNames)) {
      state.routingGroupNames.forEach(addModel);
    }
    return [...ids].sort((a, b) => a.localeCompare(b));
  }

  function renderKeyPolicyModelsPicker() {
    const listEl = document.getElementById("key-policy-models-list");
    const allCb = document.getElementById("key-policy-models-all");
    if (!listEl) return;

    const checkedBefore = new Set(
      Array.from(listEl.querySelectorAll("input.key-policy-model-cb:checked")).map((cb) => cb.value)
    );
    const modelIds = collectAvailableModelIds();
    clearNode(listEl);

    if (!modelIds.length) {
      listEl.appendChild(
        el("span", { className: "model-picker-empty", textContent: "No cluster models detected yet." })
      );
      if (allCb) allCb.checked = true;
      return;
    }

    const useAll = !allCb || allCb.checked;
    for (const mid of modelIds) {
      const cb = el("input", {
        type: "checkbox",
        className: "key-policy-model-cb",
        value: mid,
      });
      cb.checked = !useAll && checkedBefore.has(mid);
      cb.addEventListener("change", () => {
        if (!allCb) return;
        const anyChecked = Boolean(listEl.querySelector("input.key-policy-model-cb:checked"));
        allCb.checked = !anyChecked;
      });
      listEl.appendChild(
        el("label", { className: "model-picker-option", title: mid }, [
          cb,
          el("span", { textContent: mid }),
        ])
      );
    }
  }

  function wireKeyPolicyModelsPicker() {
    const allCb = document.getElementById("key-policy-models-all");
    const listEl = document.getElementById("key-policy-models-list");
    if (allCb && listEl) {
      allCb.addEventListener("change", () => {
        if (allCb.checked) {
          listEl.querySelectorAll("input.key-policy-model-cb").forEach((cb) => {
            cb.checked = false;
          });
        } else {
          const anyChecked = Boolean(listEl.querySelector("input.key-policy-model-cb:checked"));
          if (!anyChecked) {
            const first = listEl.querySelector("input.key-policy-model-cb");
            if (first) first.checked = true;
            else allCb.checked = true;
          }
        }
      });
    }
    renderKeyPolicyModelsPicker();
  }

  function renderKeyUserSelectors() {
    const users = Array.isArray(state.summary.users) ? state.summary.users : [];
    const filterSel = document.getElementById("keys-user-filter");
    const createSel = document.getElementById("key-user-select");

    const prevFilter = filterSel.value;
    const prevCreate = createSel.value;

    clearNode(filterSel);
    filterSel.appendChild(el("option", { value: "", textContent: "All users" }));

    clearNode(createSel);
    createSel.appendChild(el("option", { value: "", textContent: "Select user…" }));

    for (const u of users) {
      const uid = String(normalizeUserId(u));
      const label = u.username ? u.username : uid;
      filterSel.appendChild(el("option", { value: uid, textContent: label }));
      createSel.appendChild(el("option", { value: uid, textContent: label }));
    }

    if ([...filterSel.options].some((o) => o.value === prevFilter)) {
      filterSel.value = prevFilter;
    }
    if ([...createSel.options].some((o) => o.value === prevCreate)) {
      createSel.value = prevCreate;
    } else if (users.length === 1) {
      createSel.value = String(normalizeUserId(users[0]));
    }
  }

  function getKeyStatus(k) {
    if (k.revoked === true || k.revoked_at) return "revoked";
    if (k.is_active === false || k.active === false || k.enabled === false) return "revoked";
    if (k.status) {
      const s = String(k.status).toLowerCase();
      if (s === "revoked" || s === "inactive" || s === "disabled") return "revoked";
      if (s === "expired") return "expired";
    }
    if (k.expires_at) {
      const exp = parseTimestamp(k.expires_at);
      if (exp && exp.getTime() <= Date.now()) return "expired";
    }
    return "active";
  }

  function buildKeyPolicyBadges(policy) {
    if (!policy || typeof policy !== "object") return null;
    const pills = [];
    if (Array.isArray(policy.allowed_models) && policy.allowed_models.length > 0) {
      const cleaned = policy.allowed_models.map((m) => String(m).trim()).filter(Boolean);
      if (cleaned.length > 0 && !(cleaned.length === 1 && cleaned[0] === "*")) {
        const preview = cleaned.length > 2 ? `${cleaned.slice(0, 2).join(", ")} +${cleaned.length - 2}` : cleaned.join(", ");
        pills.push(el("span", {
          className: "key-policy-badge",
          title: "Allowed models: " + cleaned.join(", "),
          textContent: "models: " + preview,
        }));
      }
    }
    if (policy.rpm_limit !== undefined && policy.rpm_limit !== null && Number.isFinite(Number(policy.rpm_limit))) {
      pills.push(el("span", { className: "key-policy-badge", textContent: "RPM " + fmtInt(policy.rpm_limit) }));
    }
    if (policy.tpm_limit !== undefined && policy.tpm_limit !== null && Number.isFinite(Number(policy.tpm_limit))) {
      pills.push(el("span", { className: "key-policy-badge", textContent: "TPM " + fmtCompact(policy.tpm_limit) }));
    }
    if (policy.max_total_tokens !== undefined && policy.max_total_tokens !== null && Number.isFinite(Number(policy.max_total_tokens))) {
      pills.push(el("span", { className: "key-policy-badge", textContent: "Cap " + fmtCompact(policy.max_total_tokens) + " tok" }));
    }
    if (!pills.length) return null;
    return el("div", { className: "key-policy-badges" }, pills);
  }

  function renderKeysTable() {
    const tbody = document.getElementById("keys-tbody");
    const badge = document.getElementById("keys-count-badge");
    const filterUid = document.getElementById("keys-user-filter").value;
    const searchEl = document.getElementById("keys-search");
    const query = searchEl ? searchEl.value.trim().toLowerCase() : "";
    const users = Array.isArray(state.summary.users) ? state.summary.users : [];
    const keys = Array.isArray(state.summary.keys) ? state.summary.keys : [];

    const userMap = new Map();
    for (const u of users) {
      userMap.set(String(normalizeUserId(u)), u.username || String(normalizeUserId(u)));
    }

    const filtered = keys.filter((k) => {
      if (filterUid && String(k.user_id) !== filterUid) return false;
      if (query) {
        const name = String(k.name || "").toLowerCase();
        const prefix = String(k.key_prefix || k.prefix || "").toLowerCase();
        const owner = String(k.username || userMap.get(String(k.user_id)) || k.user_id || "").toLowerCase();
        if (!name.includes(query) && !prefix.includes(query) && !owner.includes(query)) return false;
      }
      return true;
    });

    const hasFilter = Boolean(filterUid || query);
    badge.textContent = hasFilter ? filtered.length + " / " + keys.length : String(keys.length);
    clearNode(tbody);

    if (filtered.length === 0) {
      tbody.appendChild(
        el(
          "tr",
          null,
          el("td", {
            colspan: "8",
            className: "empty-cell",
            textContent: query
              ? "No API keys match your search."
              : filterUid
                ? "No API keys for this user."
                : "No API keys created yet.",
          })
        )
      );
      return;
    }

    for (const k of filtered) {
      const prefix = k.key_prefix || k.prefix || "zako_…";
      const owner = k.username || userMap.get(String(k.user_id)) || String(k.user_id || "—");
      const label = k.name || "—";
      const status = getKeyStatus(k);
      const created = fmtTime(k.created_at);
      const lastUsed = fmtTime(k.last_used_at);
      const reqCount = Number(k.total_requests ?? k.request_count ?? 0);

      const statusBadgeClass =
        status === "active"
          ? "badge-active"
          : status === "expired"
            ? "badge-expired"
            : "badge-revoked";

      const revokeBtn = el("button", {
        type: "button",
        className: "btn-danger-ghost btn-xs",
        textContent: status === "revoked" ? "Revoked" : "Revoke",
        disabled: status === "revoked",
        onClick: () => confirmRevokeKey(k, owner),
      });

      const policyBadges = buildKeyPolicyBadges(k.policy);
      const labelCell = policyBadges
        ? el("td", null, [el("div", { textContent: label }), policyBadges])
        : el("td", { textContent: label });

      const tr = el("tr", null, [
        el("td", { className: "mono-cell", textContent: prefix }),
        el("td", { textContent: owner }),
        labelCell,
        el("td", null, el("span", { className: "badge " + statusBadgeClass, textContent: status })),
        el("td", { className: "muted-cell", title: created.title, textContent: created.text }),
        el("td", { className: "muted-cell", title: lastUsed.title, textContent: lastUsed.text }),
        el("td", { className: "num", textContent: fmtInt(reqCount) }),
        el("td", { className: "actions-col" }, revokeBtn),
      ]);
      tbody.appendChild(tr);
    }
  }

  function jumpToCreateKeyForUser(uid) {
    Z.setActiveView("keys", { updateHash: true, scrollTop: true });
    const sel = document.getElementById("key-user-select");
    const nameInput = document.getElementById("key-name-input");
    if (sel) sel.value = String(uid);
    if (nameInput) nameInput.focus();
  }

  function showKeyRevealBanner(rawKey) {
    const banner = document.getElementById("key-reveal-banner");
    const code = document.getElementById("key-reveal-value");
    const copyBtn = document.getElementById("key-reveal-copy");
    code.textContent = rawKey;
    copyBtn.textContent = "Copy key";
    banner.hidden = false;
    if (banner.scrollIntoView) {
      banner.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function hideKeyRevealBanner() {
    const banner = document.getElementById("key-reveal-banner");
    const code = document.getElementById("key-reveal-value");
    if (code) code.textContent = "";
    if (banner) banner.hidden = true;
  }

  function selectNodeText(node) {
    if (!node || !window.getSelection) return;
    try {
      const range = document.createRange();
      range.selectNodeContents(node);
      const sel = window.getSelection();
      if (sel) {
        sel.removeAllRanges();
        sel.addRange(range);
      }
    } catch {
      // Ignore selection errors
    }
  }

  async function copyRevealedKey() {
    const codeEl = document.getElementById("key-reveal-value");
    const rawKey = (codeEl ? codeEl.textContent : "").trim();
    const copyBtn = document.getElementById("key-reveal-copy");
    if (!rawKey) {
      showToast("No API key available to copy.", "error");
      return;
    }

    const copied = await copyText(rawKey);

    if (copied) {
      if (copyBtn) copyBtn.textContent = "Copied";
      showToast("API key copied to clipboard.", "ok");
      window.setTimeout(() => {
        if (copyBtn) copyBtn.textContent = "Copy key";
      }, 2000);
    } else {
      selectNodeText(codeEl);
      showToast("Clipboard blocked — key selected, tap Copy.", "error");
    }
  }

  async function handleCreateKey(e) {
    e.preventDefault();
    const userSel = document.getElementById("key-user-select");
    const nameInput = document.getElementById("key-name-input");
    const expiresInput = document.getElementById("key-expires-input");
    const btn = document.getElementById("create-key-btn");

    const userId = userSel.value;
    const name = nameInput.value.trim();
    const expiresRaw = expiresInput.value.trim();

    if (!userId) {
      showToast("Select a user first.", "error");
      userSel.focus();
      return;
    }
    if (!name) {
      showToast("Enter a key label.", "error");
      nameInput.focus();
      return;
    }

    let expiresAt = null;
    if (expiresRaw) {
      const d = new Date(expiresRaw);
      if (Number.isNaN(d.getTime())) {
        showToast("Invalid expiration date.", "error");
        return;
      }
      expiresAt = d.toISOString();
    }

    const policyModelsAll = document.getElementById("key-policy-models-all");
    const policyModelsList = document.getElementById("key-policy-models-list");
    const policyRpmInput = document.getElementById("key-policy-rpm-input");
    const policyTpmInput = document.getElementById("key-policy-tpm-input");
    const policyMaxTokensInput = document.getElementById("key-policy-max-tokens-input");

    const policy = {};
    if (policyModelsList && (!policyModelsAll || !policyModelsAll.checked)) {
      const selectedModels = Array.from(
        policyModelsList.querySelectorAll("input.key-policy-model-cb:checked")
      )
        .map((cb) => cb.value.trim())
        .filter(Boolean);
      if (selectedModels.length > 0) {
        policy.allowed_models = selectedModels;
      }
    }
    if (policyRpmInput && policyRpmInput.value.trim() !== "") {
      const rpm = parseOptionalPositiveInt(policyRpmInput.value);
      if (Number.isNaN(rpm)) {
        showToast("RPM limit must be a positive integer.", "error");
        policyRpmInput.focus();
        return;
      }
      if (rpm !== null) policy.rpm_limit = rpm;
    }
    if (policyTpmInput && policyTpmInput.value.trim() !== "") {
      const tpm = parseOptionalPositiveInt(policyTpmInput.value);
      if (Number.isNaN(tpm)) {
        showToast("TPM limit must be a positive integer.", "error");
        policyTpmInput.focus();
        return;
      }
      if (tpm !== null) policy.tpm_limit = tpm;
    }
    if (policyMaxTokensInput && policyMaxTokensInput.value.trim() !== "") {
      const maxTok = parseOptionalPositiveInt(policyMaxTokensInput.value);
      if (Number.isNaN(maxTok)) {
        showToast("Max total tokens must be a positive integer.", "error");
        policyMaxTokensInput.focus();
        return;
      }
      if (maxTok !== null) policy.max_total_tokens = maxTok;
    }

    const payload = {
      user_id: userId,
      name,
      expires_at: expiresAt,
    };
    if (Object.keys(policy).length > 0) {
      payload.policy = policy;
    }

    btn.disabled = true;
    btn.textContent = "Creating…";
    try {
      const res = await apiRequest("POST", "/admin/api/keys", payload);
      nameInput.value = "";
      expiresInput.value = "";
      if (policyModelsAll) policyModelsAll.checked = true;
      if (policyModelsList) {
        policyModelsList.querySelectorAll("input.key-policy-model-cb").forEach((cb) => {
          cb.checked = false;
        });
      }
      if (policyRpmInput) policyRpmInput.value = "";
      if (policyTpmInput) policyTpmInput.value = "";
      if (policyMaxTokensInput) policyMaxTokensInput.value = "";
      const mintedKey = res && (res.raw_key || res.api_key);
      if (mintedKey) {
        showKeyRevealBanner(mintedKey);
      }
      showToast("API key created.", "ok");
      await Z.refreshSummary(true);
    } catch (err) {
      showToast("Failed to create key: " + err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Create Key";
    }
  }

  function confirmRevokeKey(keyObj, ownerName) {
    const kid = normalizeKeyId(keyObj);
    const label = keyObj.name || keyObj.key_prefix || keyObj.prefix || String(kid);
    openConfirmModal({
      title: "Revoke API key?",
      body: "Key \"" + label + "\" belonging to " + ownerName + " will immediately stop working for all inference requests.",
      confirmLabel: "Revoke key",
      onConfirm: async () => {
        await apiRequest("DELETE", "/admin/api/keys/" + encodeURIComponent(kid));
        showToast("API key revoked.", "ok");
        await Z.refreshSummary(true);
      },
    });
  }

  function initKeys() {
    // Keys panel
    const keysSearchEl = document.getElementById("keys-search");
    if (keysSearchEl) keysSearchEl.addEventListener("input", renderKeysTable);
    document.getElementById("keys-user-filter").addEventListener("change", renderKeysTable);
    document.getElementById("create-key-form").addEventListener("submit", handleCreateKey);
    document.getElementById("key-reveal-copy").addEventListener("click", copyRevealedKey);
    document.getElementById("key-reveal-dismiss").addEventListener("click", hideKeyRevealBanner);
    const revealCodeEl = document.getElementById("key-reveal-value");
    if (revealCodeEl) {
      revealCodeEl.addEventListener("click", () => selectNodeText(revealCodeEl));
    }


    wireKeyPolicyModelsPicker();
  }

  Object.assign(Z, { collectAvailableModelIds, renderKeyPolicyModelsPicker, wireKeyPolicyModelsPicker, renderKeyUserSelectors, getKeyStatus, buildKeyPolicyBadges, renderKeysTable, jumpToCreateKeyForUser, showKeyRevealBanner, hideKeyRevealBanner, copyRevealedKey, handleCreateKey, confirmRevokeKey, initKeys });
})();
