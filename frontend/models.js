/* ============================================================================
   VeriGuard AI — model record page
   Only one job: the theme switch. The numbers on this page are static on
   purpose, read from models/evaluation_report.json, so the record still reads
   when the backend is down.
   ========================================================================== */
(function () {
  "use strict";

  const THEMES = ["paper", "studio", "night", "bloom"];
  const THEME_COLOR = {
    paper: "#F3EFE5",
    studio: "#F4F6F8",
    night: "#0D1117",
    bloom: "#FBF3F1",
  };

  const root = document.documentElement;
  const buttons = Array.from(document.querySelectorAll(".theme-btn"));
  const meta = document.getElementById("meta-theme-color");

  function currentTheme() {
    const theme = root.getAttribute("data-theme");
    return THEMES.includes(theme) ? theme : "paper";
  }

  function syncControls(theme) {
    buttons.forEach((btn) => {
      const on = btn.dataset.themeChoice === theme;
      btn.setAttribute("aria-checked", on ? "true" : "false");
      btn.tabIndex = on ? 0 : -1;
    });
    if (meta && THEME_COLOR[theme]) meta.setAttribute("content", THEME_COLOR[theme]);
  }

  function applyTheme(theme, options) {
    const opts = options || {};
    const next = THEMES.includes(theme) ? theme : "paper";
    const animate = opts.animate !== false && opts.persist !== false;

    if (animate && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      root.classList.add("theme-fade");
      void root.offsetWidth;
      clearTimeout(applyTheme._timer);
      applyTheme._timer = setTimeout(() => root.classList.remove("theme-fade"), 320);
    }

    root.setAttribute("data-theme", next);
    if (opts.persist !== false) {
      try {
        localStorage.setItem("veriguard-theme", next);
      } catch (_) {
        /* private mode: the choice just will not survive the tab */
      }
    }
    syncControls(next);
  }

  buttons.forEach((btn, index) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
    btn.addEventListener("keydown", (event) => {
      const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
      let nextIndex = null;
      if (step) {
        nextIndex = (index + step + buttons.length) % buttons.length;
      } else if (event.key === "Home") {
        nextIndex = 0;
      } else if (event.key === "End") {
        nextIndex = buttons.length - 1;
      }
      if (nextIndex === null) return;
      event.preventDefault();
      const next = buttons[nextIndex];
      applyTheme(next.dataset.themeChoice);
      next.focus();
    });
  });

  syncControls(currentTheme());

  try {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", (event) => {
      if (!localStorage.getItem("veriguard-theme")) {
        applyTheme(event.matches ? "night" : "paper", { animate: false, persist: false });
      }
    });
  } catch (_) {
    /* older browser without addEventListener on MediaQueryList */
  }
})();
