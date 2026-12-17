(() => {
  "use strict";
  const Z = window.ZakoAdmin;
  if (!Z || Z._loaded.users) return;
  Z._loaded.users = true;
  const { state, el, clearNode, fmtInt, fmtCompact, normalizeUserId, normalizeAllowedModels, parseAllowedModelsInput, parseOptionalPositiveInt, showToast, apiRequest, openConfirmModal, isSuperAdminActor } = Z;

  function renderQuotaCell(overrideVal, defaultVal) {
    const td = el("td", { className: "num" });
    const hasOverride = overrideVal !== null && overrideVal !== undefined && overrideVal !== "";
    const effective = hasOverride ? overrideVal : defaultVal;
    td.appendChild(
      el("span", { className: "quota-cell-wrap" }, [
        el("span", {
          className: hasOverride ? "quota-override" : "quota-inherited",
          textContent: effective !== undefined && effective !== null ? fmtInt(effective) : "—",
        }),
        el("span", {
          className: "quota-tag" + (hasOverride ? " quota-tag-override" : ""),
          textContent: hasOverride ? "override" : "default",
        }),
      ])
    );
    return td;
  }

  function renderUsersTable() {
    const tbody = document.getElementById("users-tbody");
    const badge = document.getElementById("users-count-badge");
    const searchEl = document.getElementById("users-search");
    const query = searchEl ? searchEl.value.trim().toLowerCase() : "";
    const users = Array.isArray(state.summary.users) ? state.summary.users : [];
    const settings = state.summary.settings || {};

    const filtered = query
      ? users.filter((u) => {
          const uname = String(u.username || "").toLowerCase();
          const email = String(u.email || "").toLowerCase();
          const role = String(u.role || "user").toLowerCase();
          return uname.includes(query) || email.includes(query) || role.includes(query);
        })
      : users;

    badge.textContent = query ? filtered.length + " / " + users.length : String(users.length);
    clearNode(tbody);

    if (filtered.length === 0) {
      tbody.appendChild(
        el("tr", null, el("td", {
          colspan: "10",
          className: "empty-cell",
          textContent: query ? "No users match your search." : "No users yet.",
        }))
      );
      return;
    }

    for (const u of filtered) {
      const uid = normalizeUserId(u);
      const role = String(u.role || "user").toLowerCase();
      const enabled = u.enabled !== undefined ? Boolean(u.enabled) : true;
      const modelsStr = normalizeAllowedModels(u.allowed_models);
      const activeReqs = Number(u.active_requests || 0);
      const totalReqs = Number(u.total_requests || 0);
      const totalTok =
        Number(u.total_tokens !== undefined
          ? u.total_tokens
          : Number(u.total_prompt_tokens || 0) + Number(u.total_completion_tokens || 0));

      const userCell = el("td", { className: "user-account-cell" }, [
        el("div", { className: "user-cell-name", textContent: u.username || String(uid) }),
        modelsStr !== "*"
          ? el("div", { className: "user-cell-sub", textContent: "models: " + modelsStr })
          : null,
      ]);

      const roleBadgeClass =
        role === "super_admin"
          ? "badge-super-admin"
          : role === "admin"
            ? "badge-admin"
            : "badge-user";
      const roleCell = el(
        "td",
        null,
        el("span", {
          className: "badge " + roleBadgeClass,
          textContent: role,
        })
      );

      const toggleInput = el("input", {
        type: "checkbox",
        className: "switch-input",
        "aria-label": "Enable user " + (u.username || uid),
      });
      toggleInput.checked = enabled;
      toggleInput.addEventListener("change", () => handleToggleUserEnabled(u, toggleInput));

      const enabledCell = el(
        "td",
        null,
        el("label", { className: "switch switch-sm" }, [
          toggleInput,
          el("span", { className: "switch-track" }),
        ])
      );

      const totalErrs = Number(u.total_errors ?? u.error_count ?? u.errors ?? 0);
      const reqsCell = el("td", {
        className: "num",
        title: fmtInt(totalReqs) + " requests · " + fmtInt(totalErrs) + " errors · " + fmtInt(totalTok) + " tokens",
      }, [
        el("div", { className: "user-reqs-main", textContent: fmtCompact(totalReqs) + " reqs · " + fmtCompact(totalErrs) + " err" }),
        el("div", { className: "user-cell-sub", textContent: fmtCompact(totalTok) + " tok" }),
      ]);

      const actionsCell = el(
        "td",
        { className: "actions-col" },
        el("div", { className: "row-actions" }, [
          el("button", {
            type: "button",
            className: "btn-outline btn-xs",
            textContent: "Edit",
            onClick: () => openUserModal(u),
          }),
          el("button", {
            type: "button",
            className: "btn-outline btn-xs",
            textContent: "+ Key",
            onClick: () => Z.jumpToCreateKeyForUser(uid),
          }),
          isSuperAdminActor() && role !== "super_admin"
            ? el("button", {
                type: "button",
                className: "btn-outline btn-xs",
                textContent: "Promote",
                title: "Promote & Link Super Admin",
                "aria-label": "Promote & Link Super Admin",
                onClick: () => confirmPromoteSuperAdmin(u),
              })
            : null,
          el("button", {
            type: "button",
            className: "btn-danger-ghost btn-xs",
            textContent: "Delete",
            onClick: () => confirmDeleteUser(u),
          }),
        ])
      );

      const tr = el("tr", null, [
        userCell,
        roleCell,
        enabledCell,
        renderQuotaCell(u.max_ctx, settings.default_max_ctx),
        renderQuotaCell(u.max_tokens, settings.default_max_tokens),
        renderQuotaCell(u.max_rpm, settings.default_max_rpm),
        renderQuotaCell(u.max_concurrent, settings.default_max_concurrent),
        el("td", { className: "num", textContent: fmtInt(activeReqs) }),
        reqsCell,
        actionsCell,
      ]);
      tbody.appendChild(tr);
    }
  }

  async function handleToggleUserEnabled(user, checkbox) {
    const uid = normalizeUserId(user);
    const desired = checkbox.checked;
    checkbox.disabled = true;

    try {
      await apiRequest("PATCH", "/admin/api/users/" + encodeURIComponent(uid), {
        role: user.role || "user",
        max_ctx: user.max_ctx ?? null,
        max_tokens: user.max_tokens ?? null,
        max_rpm: user.max_rpm ?? null,
        max_concurrent: user.max_concurrent ?? null,
        allowed_models: Array.isArray(user.allowed_models)
          ? user.allowed_models
          : parseAllowedModelsInput(user.allowed_models),
        enabled: desired,
      });
      showToast(
        (user.username || uid) + (desired ? " enabled." : " disabled."),
        "ok"
      );
      await Z.refreshSummary(true);
    } catch (err) {
      checkbox.checked = !desired;
      showToast("Failed to update user: " + err.message, "error");
    } finally {
      checkbox.disabled = false;
    }
  }


  function collectUserSelectableModelIds(extraModels) {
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
    if (Array.isArray(state.routingGroupNames)) state.routingGroupNames.forEach(addModel);
    if (Array.isArray(extraModels)) extraModels.forEach(addModel);
    return [...ids].sort((a, b) => a.localeCompare(b));
  }

  let _userModelsAllWired = false;
  function renderUserAllowedModelsPicker(rawAllowed) {
    const listEl = document.getElementById("u-allowed-models-list");
    const allCb = document.getElementById("u-allowed-models-all");
    if (!listEl) return;

    if (allCb && !_userModelsAllWired) {
      _userModelsAllWired = true;
      allCb.addEventListener("change", () => {
        if (allCb.checked) {
          listEl.querySelectorAll("input.user-allowed-model-cb").forEach((cb) => {
            cb.checked = false;
          });
        } else {
          const anyChecked = Boolean(listEl.querySelector("input.user-allowed-model-cb:checked"));
          if (!anyChecked) {
            const first = listEl.querySelector("input.user-allowed-model-cb");
            if (first) first.checked = true;
            else allCb.checked = true;
          }
        }
      });
    }

    const parsed = Array.isArray(rawAllowed)
      ? rawAllowed.map((s) => String(s || "").trim()).filter(Boolean)
      : parseAllowedModelsInput(rawAllowed);
    const useAll = !parsed.length || parsed.includes("*");
    const selectedSet = new Set(useAll ? [] : parsed);
    const modelIds = collectUserSelectableModelIds(parsed);

    clearNode(listEl);
    if (allCb) allCb.checked = useAll || !modelIds.length;

    if (!modelIds.length) {
      listEl.appendChild(
        el("span", { className: "model-picker-empty", textContent: "No cluster models detected yet." })
      );
      return;
    }

    for (const mid of modelIds) {
      const cb = el("input", {
        type: "checkbox",
        className: "user-allowed-model-cb",
        value: mid,
      });
      cb.checked = !useAll && selectedSet.has(mid);
      cb.addEventListener("change", () => {
        if (!allCb) return;
        const anyChecked = Boolean(listEl.querySelector("input.user-allowed-model-cb:checked"));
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

  function readUserAllowedModelsPicker() {
    const allCb = document.getElementById("u-allowed-models-all");
    const listEl = document.getElementById("u-allowed-models-list");
    if (!listEl || (allCb && allCb.checked)) return ["*"];
    const picked = Array.from(listEl.querySelectorAll("input.user-allowed-model-cb:checked"))
      .map((cb) => cb.value.trim())
      .filter(Boolean);
    return picked.length ? picked : ["*"];
  }

  function openUserModal(user) {
    const overlay = document.getElementById("user-modal-overlay");
    const kicker = document.getElementById("user-modal-kicker");
    const title = document.getElementById("user-modal-title");
    const submitBtn = document.getElementById("user-modal-submit");
    const errEl = document.getElementById("user-modal-error");
    const usernameInput = document.getElementById("u-username");

    errEl.hidden = true;
    errEl.textContent = "";

    if (user) {
      state.editingUserId = normalizeUserId(user);
      kicker.textContent = "Edit user";
      title.textContent = user.username || String(state.editingUserId);
      submitBtn.textContent = "Save changes";
      usernameInput.value = user.username || "";
      usernameInput.disabled = true;
      const emailInput = document.getElementById("u-email");
      if (emailInput) emailInput.value = user.email || "";
      const pwField = document.getElementById("u-password-field");
      const pwInput = document.getElementById("u-password");
      if (pwField) pwField.hidden = true;
      if (pwInput) pwInput.value = "";
      document.getElementById("u-role").value = (user.role || "user").toLowerCase();
      document.getElementById("u-enabled").checked = user.enabled !== undefined ? Boolean(user.enabled) : true;
      document.getElementById("u-max-ctx").value = user.max_ctx ?? "";
      document.getElementById("u-max-tokens").value = user.max_tokens ?? "";
      document.getElementById("u-max-rpm").value = user.max_rpm ?? "";
      document.getElementById("u-max-concurrent").value = user.max_concurrent ?? "";
      renderUserAllowedModelsPicker(user.allowed_models);
    } else {
      state.editingUserId = null;
      kicker.textContent = "New user";
      title.textContent = "Create user";
      submitBtn.textContent = "Create user";
      usernameInput.value = "";
      usernameInput.disabled = false;
      const emailInput = document.getElementById("u-email");
      if (emailInput) emailInput.value = "";
      const pwField = document.getElementById("u-password-field");
      const pwInput = document.getElementById("u-password");
      if (pwField) pwField.hidden = false;
      if (pwInput) pwInput.value = "";
      document.getElementById("u-role").value = "user";
      document.getElementById("u-enabled").checked = true;
      document.getElementById("u-max-ctx").value = "";
      document.getElementById("u-max-tokens").value = "";
      document.getElementById("u-max-rpm").value = "";
      document.getElementById("u-max-concurrent").value = "";
      renderUserAllowedModelsPicker(["*"]);
    }

    overlay.hidden = false;
    if (user) {
      document.getElementById("u-role").focus();
    } else {
      usernameInput.focus();
    }
  }

  function closeUserModal() {
    document.getElementById("user-modal-overlay").hidden = true;
    state.editingUserId = null;
  }

  async function handleUserModalSubmit(e) {
    e.preventDefault();
    const errEl = document.getElementById("user-modal-error");
    const submitBtn = document.getElementById("user-modal-submit");
    errEl.hidden = true;

    const username = document.getElementById("u-username").value.trim();
    const role = document.getElementById("u-role").value;
    const enabled = document.getElementById("u-enabled").checked;
    const maxCtx = parseOptionalPositiveInt(document.getElementById("u-max-ctx").value);
    const maxTokens = parseOptionalPositiveInt(document.getElementById("u-max-tokens").value);
    const maxRpm = parseOptionalPositiveInt(document.getElementById("u-max-rpm").value);
    const maxConcurrent = parseOptionalPositiveInt(document.getElementById("u-max-concurrent").value);
    const allowedModels = readUserAllowedModelsPicker();

    if (!state.editingUserId && !username) {
      errEl.textContent = "Username is required.";
      errEl.hidden = false;
      return;
    }

    if ([maxCtx, maxTokens, maxRpm, maxConcurrent].some((v) => Number.isNaN(v))) {
      errEl.textContent = "Quota overrides must be positive integers or left blank.";
      errEl.hidden = false;
      return;
    }

    const emailRaw = ((document.getElementById("u-email") || {}).value || "").trim();
    const body = {
      email: emailRaw || null,
      role,
      max_ctx: maxCtx,
      max_tokens: maxTokens,
      max_rpm: maxRpm,
      max_concurrent: maxConcurrent,
      allowed_models: allowedModels,
      enabled,
    };

    submitBtn.disabled = true;
    const prevLabel = submitBtn.textContent;
    submitBtn.textContent = "Saving…";

    try {
      if (state.editingUserId !== null) {
        await apiRequest(
          "PATCH",
          "/admin/api/users/" + encodeURIComponent(state.editingUserId),
          body
        );
        showToast("User updated.", "ok");
      } else {
        const rawPw = ((document.getElementById("u-password") || {}).value || "");
        if (rawPw && rawPw.length < 6) {
          errEl.textContent = "Initial password must be at least 6 characters (or leave blank for default).";
          errEl.hidden = false;
          return;
        }
        body.username = username;
        if (rawPw) body.password = rawPw;
        await apiRequest("POST", "/admin/api/users", body);
        showToast(
          rawPw ? "User " + username + " created." : "User " + username + " created (default password: zako666).",
          "ok"
        );
      }
      closeUserModal();
      await Z.refreshSummary(true);
    } catch (err) {
      errEl.textContent = err.message || "Failed to save user.";
      errEl.hidden = false;
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = prevLabel;
    }
  }

  function confirmDeleteUser(user) {
    const uid = normalizeUserId(user);
    const uname = user.username || String(uid);
    openConfirmModal({
      title: "Delete user " + uname + "?",
      body: "This removes the user and revokes or deletes their associated API keys. This action cannot be undone.",
      confirmLabel: "Delete user",
      onConfirm: async () => {
        await apiRequest("DELETE", "/admin/api/users/" + encodeURIComponent(uid));
        showToast("Deleted user " + uname + ".", "ok");
        await Z.refreshSummary(true);
      },
    });
  }

  function confirmPromoteSuperAdmin(user) {
    const uid = normalizeUserId(user);
    const uname = user.username || String(uid);
    openConfirmModal({
      title: "Promote & Link Super Admin?",
      body: "Promote " + uname + " to super_admin and link them to super-admin privileges?",
      confirmLabel: "Promote & Link",
      onConfirm: async () => {
        await apiRequest("POST", "/admin/api/super-admin/link", {
          user_id: uid,
          username: user.username,
        });
        showToast("Promoted & linked " + uname + " as super_admin.", "ok");
        await Z.refreshSummary(true);
      },
    });
  }

  function initUsers() {
    // Users panel & modal
    const usersSearchEl = document.getElementById("users-search");
    if (usersSearchEl) usersSearchEl.addEventListener("input", renderUsersTable);
    document.getElementById("new-user-btn").addEventListener("click", () => openUserModal(null));
    document.getElementById("user-modal-close").addEventListener("click", closeUserModal);
    document.getElementById("user-modal-cancel").addEventListener("click", closeUserModal);
    document.getElementById("user-modal-form").addEventListener("submit", handleUserModalSubmit);
    document.getElementById("user-modal-overlay").addEventListener("click", (e) => {
      if (e.target === e.currentTarget) closeUserModal();
    });

  }

  Object.assign(Z, { renderQuotaCell, renderUsersTable, handleToggleUserEnabled, openUserModal, closeUserModal, handleUserModalSubmit, confirmDeleteUser, confirmPromoteSuperAdmin, initUsers });
})();
