(() => {
  const key = "zako.theme";
  const valid = ["system", "light", "dark"];
  let preference = "system";
  try {
    const saved = localStorage.getItem(key) || localStorage.getItem("zako.chat.theme");
    if (valid.includes(saved)) preference = saved;
  } catch {
    // Storage unavailable: System remains default.
  }
  document.documentElement.dataset.theme = preference;
})();
