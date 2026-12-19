(() => {
  const KEY = "zako.theme";
  const VALID = ["system", "light", "dark"];
  const root = document.documentElement;

  function resolvePref(raw) {
    return VALID.includes(raw) ? raw : "system";
  }

  let pref = "system";
  try {
    const saved = localStorage.getItem(KEY) || localStorage.getItem("zako.chat.theme");
    pref = resolvePref(saved);
  } catch {
    pref = "system";
  }
  root.dataset.theme = pref;

  window.zakoEffectiveTheme = function () {
    const p = root.dataset.theme;
    if (p === "light" || p === "dark") return p;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  };

  window.addEventListener("storage", (ev) => {
    if (ev.key === KEY || ev.key === null) {
      const next = resolvePref(ev.key === null ? "system" : ev.newValue);
      root.dataset.theme = next;
      document.querySelectorAll('[data-theme-group] input[type="radio"], #theme-preference input[name="theme"]').forEach((el) => {
        el.checked = el.value === next;
      });
      document.querySelectorAll("[data-theme-value]").forEach((btn) => {
        btn.setAttribute("aria-pressed", String(btn.dataset.themeValue === next));
      });
      document.querySelectorAll("[data-theme-choice]").forEach((btn) => {
        btn.setAttribute("aria-pressed", String(btn.dataset.themeChoice === next));
      });
    }
  });
})();
