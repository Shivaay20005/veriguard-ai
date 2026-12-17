/* ============================================================================
   VeriGuard AI — frontend engine
   Pure vanilla ES6. No build step, no framework, no chart library.
   Works from file:// with a client-side heuristic engine and upgrades itself
   to the Python model ensemble the moment the FastAPI backend is reachable.
   ========================================================================== */
(() => {
  "use strict";

  /* The API is same-origin when FastAPI serves this file (production), so the
     default must be relative. Only a page opened straight from disk talks to
     the local dev server. */
  const API = window.VERIGUARD_API ?? (
    location.protocol === "file:" ? "http://127.0.0.1:8000" : ""
  );
  const HEALTH_TIMEOUT = 1600;

  /* Single source of truth for every colour that reaches a canvas or inline style.
     Values mirror the CSS custom properties in styles.css. A canvas cannot read a
     custom property, so this object is refreshed from the live theme on every
     switch — never cached across themes. */
  const INK = {
    ink: "#17150f",
    ink2: "#3b362b",
    muted: "#6b6351",
    dim: "#7c7462",
    rule: "#d5ccb8",
    ruleStrong: "#bdb39b",
    oxide: "#a63c22",
    moss: "#2e6b4f",
    ochre: "#a9761b",
    slate: "#2a4a6b",
    paper: "#f3efe5",
    sheet: "#fbf8f0",
    chartFill: "rgba(23,21,15,0.055)",
  };

  function refreshInk() {
    const cs = getComputedStyle(document.documentElement);
    const v = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
    INK.ink = v("--ink", INK.ink);
    INK.ink2 = v("--ink-2", INK.ink2);
    INK.muted = v("--muted", INK.muted);
    INK.dim = v("--dim", INK.dim);
    INK.rule = v("--rule", INK.rule);
    INK.ruleStrong = v("--rule-2", INK.ruleStrong);
    INK.oxide = v("--oxide", INK.oxide);
    INK.moss = v("--moss", INK.moss);
    INK.ochre = v("--ochre", INK.ochre);
    INK.slate = v("--slate", INK.slate);
    INK.paper = v("--paper", INK.paper);
    INK.sheet = v("--sheet", INK.sheet);
    INK.chartFill = v("--chart-fill", INK.chartFill);
  }

  const state = {
    backend: false,
    ready: false,
    mode: "auto",
    text: "",
    result: null,
    metrics: null,
    calibration: null,
    compressionCalibration: null,
    forensicCalibration: null,
    codeTellCalibration: null,
    benchMode: "essay",
    scanning: false,
    sampleIndex: 0,
    rafId: null,
    tooltipTarget: null,
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  /* ────────────────────────────── small utilities ───────────────────────────── */
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const round = (v, d = 2) => Math.round(v * 10 ** d) / 10 ** d;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const fmtInt = (n) => (n == null ? "—" : Number(n).toLocaleString("en-US"));
  const fmtPct = (p, d = 1) => (p == null ? "—" : `${(p * 100).toFixed(d)}%`);

  function toneFor(prob) {
    if (prob >= 0.8) return "crimson";
    if (prob >= 0.65) return "amber";
    return "emerald";
  }

  function toneColor(tone) {
    return { crimson: INK.oxide, amber: INK.ochre, emerald: INK.moss }[tone] || INK.dim;
  }

  function debounce(fn, ms) {
    let t;
    return (...args) => {
      clearTimeout(t);
      t = setTimeout(() => fn(...args), ms);
    };
  }

  function toast(message, tone = "info", ttl = 4200) {
    const stack = $("#toast-stack");
    const el = document.createElement("div");
    el.className = "toast";
    el.dataset.tone = tone;
    const icon = document.createElement("span");
    icon.className = "toast-icon";
    icon.textContent = tone === "error" ? "⚠" : tone === "success" ? "✓" : "•";
    const text = document.createElement("span");
    text.textContent = message;
    el.append(icon, text);
    stack.appendChild(el);
    setTimeout(() => {
      el.classList.add("is-out");
      setTimeout(() => el.remove(), 260);
    }, ttl);
  }

  async function sha256Hex(text) {
    try {
      if (window.crypto && crypto.subtle) {
        const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
        return Array.from(new Uint8Array(buf))
          .map((b) => b.toString(16).padStart(2, "0"))
          .join("");
      }
    } catch (_) {
      /* file:// in some browsers blocks subtle crypto — fall through */
    }
    let h1 = 0x811c9dc5;
    let h2 = 0x01000193;
    for (let i = 0; i < text.length; i++) {
      const c = text.charCodeAt(i);
      h1 = ((h1 ^ c) * 0x01000193) >>> 0;
      h2 = ((h2 + c * (i + 7)) * 0x85ebca6b) >>> 0;
    }
    const hex = (n) => n.toString(16).padStart(8, "0");
    return `fnv-${hex(h1)}${hex(h2)}${hex((h1 ^ h2) >>> 0)}${hex((h1 + h2) >>> 0)}`;
  }

  /* ────────────────────────────── paper, not particles ───────────────────────── */
  /* The old build drew a drifting particle network behind the glass. It was the most
     generic thing on the page, so it is gone: the paper ground and its 4% grain are
     static CSS, and the only motion on load is the masthead rule drawing itself. */
  function initPaper() {
    const stamp = $("#dateline");
    if (!stamp) return;
    try {
      stamp.textContent = new Date().toLocaleDateString("en-GB", {
        day: "2-digit",
        month: "short",
        year: "numeric",
      });
    } catch (_) {
      /* keep the static fallback */
    }
  }

  /* ────────────────────────────── theme layer ───────────────────────────── */
  /* Four complete materials share one layout. The switch writes data-theme on
     <html>; styles.css owns everything visual, so no component needs to know
     which theme is running. Only the canvas palette needs a nudge. */
  const THEMES = ["paper", "studio", "night", "bloom"];
  const THEME_COLOR = {
    paper: "#F3EFE5",
    studio: "#F4F6F8",
    night: "#0D1117",
    bloom: "#FBF3F1",
  };

  function currentTheme() {
    const theme = document.documentElement.getAttribute("data-theme");
    return THEMES.includes(theme) ? theme : "paper";
  }

  function syncThemeControls(theme) {
    $$(".theme-btn").forEach((btn) => {
      const on = btn.dataset.themeChoice === theme;
      btn.setAttribute("aria-checked", on ? "true" : "false");
      btn.tabIndex = on ? 0 : -1;
    });
    const meta = $("#meta-theme-color");
    if (meta && THEME_COLOR[theme]) meta.setAttribute("content", THEME_COLOR[theme]);
  }

  function applyTheme(theme, { animate = true, persist = true } = {}) {
    const next = THEMES.includes(theme) ? theme : "paper";
    const root = document.documentElement;
    if (animate && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      root.classList.add("theme-fade");
      void root.offsetWidth; // flush the transition rule before the colours change
      clearTimeout(applyTheme._timer);
      applyTheme._timer = setTimeout(() => root.classList.remove("theme-fade"), 320);
    }
    root.setAttribute("data-theme", next);
    if (persist) {
      try { localStorage.setItem("veriguard-theme", next); } catch (_) { /* private mode */ }
    }
    syncThemeControls(next);
    refreshInk();
    if (state.metrics) renderUnitCharts();
    if (state.result) {
      renderConsensus(state.result);
      if (state.result.features?.length) renderFeatures(state.result);
    }
  }

  function initTheme() {
    syncThemeControls(currentTheme());
    refreshInk();

    const buttons = $$(".theme-btn");
    buttons.forEach((btn, i) => {
      btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
      btn.addEventListener("keydown", (e) => {
        const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
        if (!step) return;
        e.preventDefault();
        const next = buttons[(i + step + buttons.length) % buttons.length];
        next.focus();
        applyTheme(next.dataset.themeChoice);
      });
    });

    /* A visitor with no saved choice follows the OS once, at load. If they pick
       a theme explicitly, the OS is ignored from then on. */
    try {
      if (!localStorage.getItem("veriguard-theme") && window.matchMedia) {
        const mq = window.matchMedia("(prefers-color-scheme: dark)");
        mq.addEventListener?.("change", (e) => {
          try {
            if (!localStorage.getItem("veriguard-theme")) {
              applyTheme(e.matches ? "night" : "paper", { persist: false });
            }
          } catch (_) { /* storage blocked */ }
        });
      }
    } catch (_) { /* storage blocked */ }
  }

  /* ────────────────────────────── editor plumbing ───────────────────────────── */
  function syncGutter() {
    const editor = $("#editor");
    const gutter = $("#gutter");
    const lines = editor.value.split("\n").length;
    gutter.textContent = Array.from({ length: lines }, (_, i) => i + 1).join("\n");
    gutter.scrollTop = editor.scrollTop;
  }

  function updateMeta() {
    const text = $("#editor").value;
    state.text = text;
    const words = text.trim() ? text.trim().split(/\s+/).length : 0;
    const lines = text.split("\n").length;
    $("#meta-chars").textContent = `${fmtInt(text.length)} ${text.length === 1 ? "char" : "chars"}`;
    $("#meta-words").textContent = `${fmtInt(words)} ${words === 1 ? "word" : "words"}`;
    $("#meta-lines").textContent = `${fmtInt(lines)} ${lines === 1 ? "line" : "lines"}`;
    syncGutter();
    autoGrowEditor();
    updateRouteChip();
  }

  function autoGrowEditor() {
    const editor = $("#editor");
    if (!editor) return;
    editor.style.height = "auto";
    const cap = Math.max(336, Math.min(Math.round(window.innerHeight * 0.52), 620));
    editor.style.height = `${Math.min(Math.max(editor.scrollHeight + 2, 336), cap)}px`;
  }

  const updateRouteChip = debounce(() => {
    const chip = $("#meta-route");
    const text = $("#editor").value;
    if (text.trim().length < 40 || state.mode !== "auto") {
      chip.hidden = true;
      applyEditorMode(state.mode);
      return;
    }
    const route = detectMode(text, null);
    chip.hidden = false;
    chip.textContent = `Auto → ${route.mode === "code" ? "Code" : "Essay"}`;
    applyEditorMode(route.mode);
  }, 320);

  function applyEditorMode(routeMode) {
    const wrap = $(".editor-wrap");
    if (wrap) wrap.dataset.mode = routeMode === "code" ? "code" : "essay";
  }

  function setMode(mode) {
    state.mode = mode;
    applyEditorMode(mode);
    $$(".mode-btn").forEach((b) => {
      const active = b.dataset.mode === mode;
      b.classList.toggle("is-active", active);
      b.setAttribute("aria-checked", String(active));
    });
    updateRouteChip();
  }

  /* ────────────────────────────── local router (offline) ───────────────────────── */
  const CODE_HINTS = [
    /\bdef\s+\w+\s*\(/, /\bclass\s+\w+\s*[\(:]/, /^\s*(import|from)\s+\w+/m,
    /#include\s*</, /\bpublic\s+(static\s+)?(void|int|class)\b/,
    /\b(function|const|let|var)\s+\w+\s*[=(]/, /\b(if|for|while)\s*\([^)]*\)\s*\{/,
    /console\.log\s*\(/, /System\.out\.print/, /\bstdio\.h\b/,
  ];

  function detectMode(text, filename) {
    let score = 0;
    const ext = filename ? `.${filename.split(".").pop().toLowerCase()}` : "";
    if ([".py", ".java", ".cpp", ".c", ".js", ".ts", ".cs"].includes(ext)) score += 4;
    if (ext === ".txt" || ext === ".pdf" || ext === ".docx" || ext === ".md") score -= 0.6;

    const sample = text.slice(0, 20000);
    let hits = 0;
    for (const re of CODE_HINTS) if (re.test(sample)) hits += 1;
    score += Math.min(hits, 5) * 1.15;

    const tokens = sample.split(/\s+/);
    const keywordRe = /^(def|class|import|from|return|function|const|let|var|public|private|static|void|int|struct|namespace|using|#include|printf|console\.log|System\.out\.print)$/;
    const kw = tokens.filter((t) => keywordRe.test(t.replace(/[(){}[\];:,]/g, ""))).length;
    score += Math.min(kw / Math.max(30, tokens.length) * 60, 4.5);

    const punctLines = sample.split("\n").filter((l) => /[{};]\s*$/.test(l.trim())).length;
    score += Math.min((punctLines / Math.max(1, sample.split("\n").length)) * 6, 4);

    const prose = (sample.match(/[.!?]\s+[A-Z]/g) || []).length;
    score -= Math.min(prose * 0.16, 4);

    const probability = 1 / (1 + Math.exp(-score / 2.4));
    return {
      mode: probability >= 0.5 ? "code" : "essay",
      confidence: Math.abs(probability - 0.5) * 2,
      code_score: probability,
    };
  }

  /* ────────────────────────────── offline stylometry ───────────────────────────── */
  const BUZZWORDS = {
    delve: 2, delves: 2, delving: 2, crucial: 1.2, testament: 2, moreover: 1,
    furthermore: 0.8, tapestry: 2.5, landscape: 0.8, paradigm: 1.6, holistic: 1.6,
    foster: 1, fostering: 1.2, leveraging: 1.6, leverage: 1, underscore: 1.6,
    underscores: 1.6, pivotal: 1.8, intricate: 1.4, meticulous: 1.4,
    multifaceted: 2, nuanced: 1.4, profound: 1.2, realm: 1.4, myriad: 1.6,
    plethora: 1.8, embark: 1.2, navigating: 1.2,
    "in conclusion": 0.8, "it is important to note": 1.4, "it is worth noting": 1.2,
    "plays a vital role": 1.4, "plays a crucial role": 1.4,
    "in today's fast-paced": 2, "ever-evolving": 1.6, "cutting-edge": 1,
    seamless: 0.8, robust: 0.6,
  };

  const REFERENCE = {
    /* REFERENCE-BEGIN */
    essay: {
      human: {
        sentence_count: 19.24, avg_sentence_length: 27.26, burstiness_std: 11.63, type_token_ratio: 0.4456, hapax_legomena_ratio: 0.277, avg_word_length: 4.444, punctuation_density: 0.01979, ai_buzzword_score: 0.05626, avg_syllables_per_word: 1.451, polysyllable_ratio: 0.1079, flesch_reading_ease: 61.16, function_word_ratio: 0.5326, pronoun_ratio: 0.09579, auxiliary_ratio: 0.09618, coord_conjunction_ratio: 0.03606, preposition_ratio: 0.1278
      },
      ai: {
        sentence_count: 16.87, avg_sentence_length: 21.03, burstiness_std: 7.733, type_token_ratio: 0.473, hapax_legomena_ratio: 0.3036, avg_word_length: 4.907, punctuation_density: 0.02244, ai_buzzword_score: 0.2638, avg_syllables_per_word: 1.621, polysyllable_ratio: 0.1669, flesch_reading_ease: 49.19, function_word_ratio: 0.486, pronoun_ratio: 0.08168, auxiliary_ratio: 0.08179, coord_conjunction_ratio: 0.04225, preposition_ratio: 0.1334
      },
      weights: {
        sentence_count: -0.24, avg_sentence_length: -0.42, burstiness_std: -0.945, type_token_ratio: 0.284, hapax_legomena_ratio: 0.26, avg_word_length: 1.145, punctuation_density: 0.341, ai_buzzword_score: 0.915, avg_syllables_per_word: 1.2, polysyllable_ratio: 1.195, flesch_reading_ease: -0.949, function_word_ratio: -0.955, pronoun_ratio: -0.438, auxiliary_ratio: -0.656, coord_conjunction_ratio: 0.472, preposition_ratio: 0.273
      },
    },
    code: {
      human: {
        comment_to_code_ratio: 0.03756, avg_line_length: 21.46, blank_line_ratio: 0.09979, indentation_consistency: 0.9895
      },
      ai: {
        comment_to_code_ratio: 0.06354, avg_line_length: 23.7, blank_line_ratio: 0.1086, indentation_consistency: 0.9902
      },
      weights: {
        comment_to_code_ratio: 0.05, avg_line_length: 0.386, blank_line_ratio: 0.115, indentation_consistency: 0.078
      },
    },
    /* REFERENCE-END */
  };

  const FEATURE_LABELS = {
    sentence_count: "Sentence Count", avg_sentence_length: "Avg Sentence Length",
    burstiness_std: "Burstiness (Sentence StdDev)", type_token_ratio: "Type-Token Ratio",
    hapax_legomena_ratio: "Hapax Legomena Ratio", avg_word_length: "Avg Word Length",
    punctuation_density: "Punctuation Density", ai_buzzword_score: "LLM Buzzword Density",
    avg_syllables_per_word: "Avg Syllables per Word", polysyllable_ratio: "Polysyllable Ratio",
    flesch_reading_ease: "Flesch Reading Ease", function_word_ratio: "Function-Word Ratio",
    pronoun_ratio: "Pronoun Ratio", auxiliary_ratio: "Auxiliary Ratio",
    coord_conjunction_ratio: "Coord. Conjunction Ratio", preposition_ratio: "Preposition Ratio",
    comment_to_code_ratio: "Comment-to-Code Ratio", avg_line_length: "Avg Line Length",
    blank_line_ratio: "Blank Line Ratio", indentation_consistency: "Indent Alignment",
  };

  function splitSentences(text) {
    return (text || "")
      .replace(/\s+/g, " ")
      .trim()
      .split(/(?<=[.!?])\s+(?=[A-Z"'(\[])/)
      .map((s) => s.trim())
      .filter((s) => s.length > 1);
  }

  function buzzwordHits(text) {
    const lower = (text || "").toLowerCase();
    const out = [];
    for (const [term, weight] of Object.entries(BUZZWORDS)) {
      const safe = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const count = (lower.match(new RegExp(`\\b${safe}\\b`, "g")) || []).length;
      if (count) out.push({ term, count, weight });
    }
    return out.sort((a, b) => b.count * b.weight - a.count * a.weight);
  }

  /* ── lexical profile — mirrors src/linguistic.py ────────────────────────
     Closed classes only; no tagger is available in the browser, and a word
     joins a class only when its part of speech is unambiguous in prose. */
  const VOWEL_GROUPS = /[aeiouy]{1,2}/g;
  const COORD_CONJ = new Set(["and", "but", "or", "nor", "yet"]);
  const PRONOUNS = new Set([
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "mine", "yours", "hers", "ours",
    "theirs", "myself", "yourself", "himself", "herself", "itself", "ourselves",
    "themselves", "this", "these", "those", "who", "whom", "whose", "which",
    "someone", "something", "anyone", "anything", "everyone", "everything",
    "nobody", "nothing", "anybody", "everybody",
  ]);
  const AUXILIARIES = new Set([
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
  ]);
  const PREPOSITIONS = new Set([
    "of", "to", "in", "for", "on", "with", "at", "by", "from", "about", "as",
    "into", "through", "over", "between", "against", "during", "without",
    "before", "after", "under", "above", "across", "behind", "beyond", "within",
    "upon", "toward", "towards", "among", "around", "along", "beside", "despite",
    "except", "since", "until", "via", "per", "off", "out", "up", "down",
  ]);
  const DETERMINERS = new Set([
    "the", "a", "an", "this", "that", "these", "those", "some", "any", "no",
    "every", "each", "either", "neither", "both", "all", "few", "many", "much",
    "more", "most", "other", "another", "such", "what", "whatever", "whichever",
  ]);
  const FUNCTION_WORDS = new Set([
    ...COORD_CONJ, ...PRONOUNS, ...AUXILIARIES, ...PREPOSITIONS, ...DETERMINERS,
    "if", "because", "than", "then", "so", "though", "although", "while",
    "where", "when", "unless", "whether", "not", "very", "too", "also",
    "just", "only", "own", "same", "there", "here", "now", "still", "even",
  ]);

  function syllables(word) {
    let total = 0;
    for (const part of String(word).toLowerCase().split(/[-']/)) {
      const token = part.replace(/[^a-z]/g, "");
      if (!token) continue;
      if (token.length <= 3) { total += 1; continue; }
      const stripped = token.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, "");
      let count = (stripped.match(VOWEL_GROUPS) || []).length;
      if (stripped.endsWith("le") && stripped.length > 2 && !"aeiouy".includes(stripped[stripped.length - 3])) {
        count += 1;
      }
      total += Math.max(1, count);
    }
    return Math.max(1, total);
  }

  function lexicalProfile(text, words) {
    const n = words.length;
    if (!n) {
      return {
        avg_syllables_per_word: 0, polysyllable_ratio: 0, flesch_reading_ease: 0,
        function_word_ratio: 0, pronoun_ratio: 0, auxiliary_ratio: 0,
        coord_conjunction_ratio: 0, preposition_ratio: 0,
      };
    }
    let syllableSum = 0;
    let polysyllables = 0;
    const hits = { fn: 0, pronoun: 0, aux: 0, coord: 0, prep: 0 };
    for (const w of words) {
      const c = syllables(w);
      syllableSum += c;
      if (c >= 3) polysyllables += 1;
      if (FUNCTION_WORDS.has(w)) hits.fn += 1;
      if (PRONOUNS.has(w)) hits.pronoun += 1;
      if (AUXILIARIES.has(w)) hits.aux += 1;
      if (COORD_CONJ.has(w)) hits.coord += 1;
      if (PREPOSITIONS.has(w)) hits.prep += 1;
    }
    const sentences = Math.max(1, (text.match(/[.!?]+(?:\s|$)/g) || []).length);
    const wordsPerSentence = n / sentences;
    const syllablesPerWord = syllableSum / n;
    const flesch = 206.835 - 1.015 * wordsPerSentence - 84.6 * syllablesPerWord;
    return {
      avg_syllables_per_word: syllablesPerWord,
      polysyllable_ratio: polysyllables / n,
      flesch_reading_ease: clamp(flesch, -60, 120),
      function_word_ratio: hits.fn / n,
      pronoun_ratio: hits.pronoun / n,
      auxiliary_ratio: hits.aux / n,
      coord_conjunction_ratio: hits.coord / n,
      preposition_ratio: hits.prep / n,
    };
  }

  /* ── surface tells — mirrors src/ai_tells.py ───────────────────────────
     Source: https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing
     The page itself says these are signs, not proof, and that human writing
     shows them too. Counted and quoted; never a verdict. */
  const TELL_LEXICONS = {
    ai_vocab_2023: {
      label: "AI vocabulary · 2023-24 (GPT-4)",
      anchor: "Language and grammar § High density of \u201cAI vocabulary\u201d words",
      note: "The GPT-4 era list. The page records that delve fell away in 2025.",
      phrases: [
        "boasts", "bolstered", "crucial", "delve", "delves", "emphasizing", "enduring",
        "garner", "garnered", "intricate", "intricacies", "interplay", "meticulously",
        "pivotal", "underscore", "underscores", "underscoring", "tapestry", "testament",
        "vibrant",
      ],
    },
    ai_vocab_2024: {
      label: "AI vocabulary · 2024-25 (GPT-4o)",
      anchor: "Language and grammar § High density of \u201cAI vocabulary\u201d words",
      note: "The GPT-4o era list: align with, fostering, showcasing.",
      phrases: [
        "align with", "aligns with", "bolstered", "crucial", "emphasizing", "enhance",
        "enhances", "enduring", "fostering", "highlighting", "pivotal", "showcasing",
        "underscore", "vibrant",
      ],
    },
    ai_vocab_2025: {
      label: "AI vocabulary · 2025-26 (GPT-5)",
      anchor: "Language and grammar § High density of \u201cAI vocabulary\u201d words",
      note: "The GPT-5 era list: emphasizing, enhance, highlighting, showcasing.",
      phrases: ["emphasizing", "enhance", "highlighting", "showcasing"],
    },
    ai_vocab_2026: {
      label: "AI vocabulary · 2026+ (GPT-6)",
      anchor: "Language and grammar § High density of \u201cAI vocabulary\u201d words",
      note: "The current list. Only its distinctive members are scored.",
      phrases: [
        "dependable", "echoed", "multifaceted", "prioritize", "prioritizes",
        "universally", "leverage", "leveraging",
      ],
    },
    copula_avoidance: {
      label: "Copula avoidance",
      anchor: "Language and grammar § Avoidance of basic copulatives",
      note: '"serves as" where a human would write "is".',
      phrases: [
        "serves as", "serve as", "stands as", "stand as", "marks a", "marking a",
        "functions as", "operates as", "represents a", "boasts a", "features a",
        "refers to", "holds the distinction",
      ],
    },
    vague_attribution: {
      label: "Vague attribution",
      anchor: "Content § Vague attributions and overgeneralization of opinions",
      note: "Opinions pinned on unnamed experts or studies.",
      phrases: [
        "experts argue", "experts say", "observers have", "critics argue",
        "studies show", "research suggests", "research shows", "industry reports",
        "many believe", "it is widely", "scholars note", "sources say",
        "has been described as", "is considered by many", "some argue",
      ],
    },
    formulaic_framing: {
      label: "Formulaic framing",
      anchor: "Content § Undue emphasis on significance, legacy, and broader trends",
      note: '"in today\'s…", "it is important to note…" openers.',
      phrases: [
        "in today's", "in the realm of", "when it comes to", "it is important to note",
        "it's important to note", "it is worth noting", "it's worth noting",
        "at the end of the day", "let's dive", "dive into", "in an era of",
        "as we navigate", "plays a crucial role", "plays a vital role",
        "a testament to", "rich tapestry",
      ],
    },
  };

  const EM_DASH_RE = /[\u2014\u2013]|(?:\s--\s)/g;
  const MARKDOWN_RE = /(\*\*|__|^#{1,6}\s|^\s*[-*+]\s|^\s*\d+\.\s|`{1,3})/gm;
  const EMOJI_RE = /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{1F1E6}-\u{1F1FF}]/gu;
  const CURLY_QUOTE_RE = /[\u2018\u2019\u201C\u201D]/g;

  /* Pattern detectors, mirrored from src/ai_tells.py. Sources are kept as
     strings so every call builds a fresh RegExp: a shared /g object carries
     lastIndex state and would silently under-count on the second document. */
  const TELL_PATTERNS = {
    negative_parallelism: {
      label: "Negative parallelism",
      anchor: "Language and grammar § Negative parallelisms",
      note: "\u201cnot only X but also Y\u201d, \u201cnot X, but Y\u201d, \u201cY rather than X\u201d.",
      unit: "per100",
      sources: [
        "\\bnot\\s+(?:only|just|merely|simply)\\b[^.!?]{0,180}?\\bbut\\b",
        "\\b(?:it|this|that|they|he|she)(?:'s|\\s+is|\\s+are|\\s+was|\\s+were)\\s+not\\s+(?:just|only|merely)?[^.!?]{0,100}?[,;:\\u2014-]\\s*(?:it|this|that|they)(?:'s|\\s+is)\\b",
        "\\bnot\\s+[^.!?]{0,100}?,\\s*but\\s+(?:rather\\s+)?",
        "\\brather\\s+than\\b",
        "\\b(?:isn't|aren't|wasn't|weren't|doesn't|don't)\\s+(?:just|only|merely)\\b",
      ],
    },
    participial_tail: {
      label: "Superficial -ing tail",
      anchor: "Content § Superficial analyses",
      note: "A comma then a participle asserting significance, closing the sentence.",
      unit: "per_sentence",
      sources: [
        ",\\s+(?:highlighting|underscoring|emphasi[sz]ing|fostering|showcasing|reflecting|symboli[sz]ing|ensuring|enabling|allowing|contributing|demonstrating|illustrating|cementing|solidifying|shaping|driving|serving|creating|offering|providing|paving|marking|underscored|highlighted)\\b[^.!?]{0,160}[.!?]",
      ],
    },
    rule_of_three: {
      label: "Rule of three",
      anchor: "Language and grammar § Rule of three",
      note: "\u201cX, Y, and Z\u201d — three coordinated items.",
      unit: "per_sentence",
      sources: [
        "\\b[a-z][\\w'-]*(?:\\s+[\\w'-]+){0,2},\\s+[a-z][\\w'-]*(?:\\s+[\\w'-]+){0,2},\\s+(?:and|or)\\s+[a-z][\\w'-]*(?:\\s+[\\w'-]+){0,2}",
      ],
    },
  };

  /* §11 signs of human writing. Same five families as src/ai_tells.py. */
  const HUMAN_FAMILIES = {
    qualifiers: {
      label: "Qualifiers and intensifiers",
      anchor: "Signs of human writing § Syntax",
      note: "\u201cvery\u201d, \u201cperhaps\u201d, \u201ctends to\u201d — listed as human-side.",
      unit: "per100",
      phrases: ["very", "perhaps", "tends to", "tend to", "honestly", "kind of", "sort of"],
    },
    simple_copula: {
      label: "Simple is/has phrases",
      anchor: "Signs of human writing § Syntax",
      note: "\u201cthere is a\u201d, \u201cit has a\u201d — the construction LLMs avoid.",
      unit: "per100",
      sources: ["\\bthere\\s+(?:is|are)\\s+(?:a|an|the)\\b", "\\bit\\s+(?:has|had)\\s+(?:a|an)\\b"],
    },
    plain_verbs: {
      label: "Plain verbs over stiff synonyms",
      anchor: "Signs of human writing § Syntax",
      note: "\u201cwrote\u201d not \u201cauthored\u201d, \u201cused\u201d not \u201cutilized\u201d.",
      unit: "per100",
      phrases: ["wrote", "moved", "used", "tried", "died", "helped"],
    },
    wordy: {
      label: "Wordy constructions",
      anchor: "Signs of human writing § Syntax",
      note: "\u201cin order to\u201d, \u201cthe fact that\u201d — human-side padding.",
      unit: "per100",
      phrases: ["as a result of", "in order to", "all of the", "a part of", "the fact that"],
    },
    superlatives: {
      label: "Superlative and definitive statements",
      anchor: "Signs of human writing § Syntax",
      note: "\u201cone of the best\u201d, \u201cis the only\u201d — listed as human-side.",
      unit: "per100",
      sources: [
        "\\b(?:one\\s+of\\s+the\\s+(?:best|most|greatest|finest|largest|oldest|leading)|(?:is|was)\\s+the\\s+only|(?:is|was)\\s+the\\s+first|the\\s+only\\s+one)\\b",
      ],
    },
  };

  /* Paste trails. Evidence only — the API never feeds these to a model. */
  const ARTIFACT_GROUPS = [
    {
      key: "chatbot_preamble",
      label: "Chatbot preamble",
      anchor: "Communication intended for the user § Collaborative communication",
      note: "A reply wrapper travelled with the text: the chat was pasted, not an essay.",
      phrases: [
        "certainly!", "certainly,", "of course!", "here is a", "here's a",
        "i hope this helps", "i hope this message finds you well",
        "you're absolutely right", "is there anything else", "would you like me to",
        "let me know if", "more detailed breakdown", "as an ai language model",
        "i cannot browse", "i don't have access to real-time",
      ],
    },
    {
      key: "hedging_disclaimer",
      label: "Hedging disclaimer",
      anchor: "Communication intended for the user § Hedging disclaimers",
      note: "A source-availability disclaimer an essay has no reason to contain.",
      phrases: [
        "while specific details are limited", "while specific information",
        "not widely available", "not widely documented", "not widely disclosed",
        "based on available information", "does not by itself establish",
        "in the provided sources", "in the available sources",
        "should be treated as", "should not be confused with",
        "the information provided does not",
      ],
    },
    {
      key: "source_tracking",
      label: "Source-tracking parameter",
      anchor: "Citations § utm_source=",
      note: "A UTM or referrer parameter copied from a chatbot's link.",
      phrases: [
        "utm_source=openai", "utm_source=chatgpt.com", "utm_source=copilot.com",
        "referrer=grok.com",
      ],
    },
  ];
  const TEMPLATE_SLOT_SOURCE =
    "\\[(?:your|article|enter|insert|topic|specific|name|date|company|reason|brief)[^\\]\\n]{0,40}\\]";

  /* Mirrors src/config.py HUMAN_RELIEF. Kept here so the offline path applies
     the same bounded relief the API applies. */
  const HUMAN_RELIEF = { fullAtPer100: 2.0, maxRelative: 0.4, maxAbsolute: 0.05 };

  /* ────────────────────── zero-shot compression reading ──────────────────────
     Mirrors src/compression.py. The browser exposes CompressionStream("deflate")
     (zlib format) and ("gzip"), the same algorithm family Python's zlib uses.
     The two builds can differ by a handful of bytes, so this reading is shown
     as evidence and is never fed to the verdict. */
  async function compressedRatio(bytes, format) {
    if (typeof CompressionStream !== "function") return null;
    try {
      const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream(format));
      const packed = new Uint8Array(await new Response(stream).arrayBuffer());
      return packed.length / bytes.length;
    } catch (_) {
      return null;
    }
  }

  function shannonBitsPerByte(bytes) {
    if (!bytes.length) return 0;
    const counts = new Uint32Array(256);
    for (let i = 0; i < bytes.length; i += 1) counts[bytes[i]] += 1;
    let bits = 0;
    for (let i = 0; i < counts.length; i += 1) {
      const c = counts[i];
      if (!c) continue;
      const p = c / bytes.length;
      bits -= p * Math.log2(p);
    }
    return bits;
  }

  async function compressionMetrics(text) {
    const encoder = new TextEncoder();
    const bytes = encoder.encode(text);
    const words = (text.match(/[A-Za-z0-9][A-Za-z0-9'_-]*/g) || []).length;
    const unavailable = (reason) => ({
      available: false, reason, bytes: bytes.length, chars: text.length, words,
    });
    if (bytes.length < 64) return unavailable("text shorter than 64 bytes");

    const zlibRatio = await compressedRatio(bytes, "deflate");
    if (zlibRatio == null) return unavailable("CompressionStream unavailable in this browser");
    const gzipRatio = await compressedRatio(bytes, "gzip");
    const prefixChars = Math.min(1200, text.length);
    const prefix = encoder.encode(text.slice(0, prefixChars));
    const prefixRatio = prefix.length >= 64 ? await compressedRatio(prefix, "deflate") : null;
    const packedBytes = Math.round(zlibRatio * bytes.length);

    return {
      available: true,
      bytes: bytes.length,
      chars: text.length,
      words,
      zlib_ratio: round(zlibRatio, 4),
      zlib_ratio_level9: null,
      gzip_ratio: gzipRatio == null ? null : round(gzipRatio, 4),
      zlib_prefix_chars: prefixChars,
      zlib_prefix_ratio: prefixRatio == null ? null : round(prefixRatio, 4),
      entropy_bits_per_byte: round(shannonBitsPerByte(bytes), 4),
      compressed_bytes_per_100_words: words ? round((packedBytes / words) * 100, 2) : null,
      saved_percent: round((1 - zlibRatio) * 100, 2),
      engine: "CompressionStream deflate (browser)",
    };
  }

  function escapePattern(phrase) {
    return phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s+");
  }

  /* Mirrors src.ai_tells._phrase: a leading boundary only when the phrase starts
     alphanumeric, a trailing one only when it ends alphanumeric. Without this,
     "here is a" matches inside "There is a". */
  function phraseSource(phrase) {
    const lead = /^[A-Za-z0-9]/.test(phrase) ? "\\b" : "";
    const tail = /[A-Za-z0-9]$/.test(phrase) ? "\\b" : "";
    return `${lead}${escapePattern(phrase)}${tail}`;
  }

  function countMatches(text, source) {
    const hits = text.match(new RegExp(source, "gi"));
    return hits ? hits.length : 0;
  }

  function snippets(text, sources, limit) {
    const out = [];
    for (const source of sources) {
      const re = new RegExp(source, "gi");
      let match;
      while ((match = re.exec(text)) !== null) {
        let span = match[0].trim();
        if (span.length > 70) span = `${span.slice(0, 67).trimEnd()}…`;
        const low = span.toLowerCase();
        if (!out.includes(low)) out.push(low);
        if (out.length >= limit) return out;
        if (match.index === re.lastIndex) re.lastIndex += 1;
      }
    }
    return out;
  }

  function humanSignals(text, limit = 3) {
    const wordCount = Math.max(1, (text.match(/[A-Za-z][A-Za-z'-]*/g) || []).length);
    const perHundred = 100 / wordCount;
    const families = [];
    let total = 0;
    for (const [key, spec] of Object.entries(HUMAN_FAMILIES)) {
      const sources = spec.phrases
        ? spec.phrases.map((p) => phraseSource(p))
        : spec.sources;
      const count = sources.reduce((sum, s) => sum + countMatches(text, s), 0);
      if (!count) continue;
      total += count;
      families.push({
        key, label: spec.label, anchor: spec.anchor, note: spec.note,
        count, density: round(count * perHundred, 3), examples: snippets(text, sources, limit),
      });
    }
    const per100 = total * perHundred;
    const boost = per100 > 0 ? Math.min(1, per100 / HUMAN_RELIEF.fullAtPer100) : 0;
    return {
      total,
      per_100_words: round(per100, 3),
      boost: round(boost, 3),
      relative_drop: round(HUMAN_RELIEF.maxRelative * boost, 4),
      families,
    };
  }

  function artifactFlags(text) {
    const found = [];
    for (const group of ARTIFACT_GROUPS) {
      let total = 0;
      const examples = [];
      for (const phrase of group.phrases) {
        const hits = (text.match(new RegExp(phraseSource(phrase), "gi")) || []).length;
        if (hits) {
          total += hits;
          if (!examples.includes(phrase)) examples.push(phrase);
        }
      }
      if (total) {
        found.push({
          key: group.key, label: group.label, anchor: group.anchor, note: group.note,
          count: total, density: null, examples: examples.slice(0, 4),
        });
      }
    }
    const slots = text.match(new RegExp(TEMPLATE_SLOT_SOURCE, "gi")) || [];
    if (slots.length) {
      found.push({
        key: "template_slot", label: "Unfilled template slot",
        anchor: "Communication intended for the user § Phrasal templates and placeholder text",
        note: "A fill-in-the-blank the user was supposed to replace.",
        count: slots.length, density: null,
        examples: Array.from(new Set(slots.map((s) => s.toLowerCase()))).slice(0, 4),
      });
    }
    return found;
  }

  /* ────────────── formulaic structure (mirrors src/formulaic.py) ──────────────
     A pasted chat reply is not a style problem. It arrives with a wrapper, a
     numbered skeleton and one repeated sentence frame; the stylometric model
     reads the short lines as learner prose. These readings identify the
     skeleton, and a narrow rule-based floor keeps the score honest. The floor
     only raises a score, and the raw model number stays visible. */
  const MIN_ESSAY_WORDS = 30;
  const SHORT_TEXT_CODE_BYPASS = 0.75;
  const FORMULAIC_POLICY = {
    minWords: 120,
    minSentences: 8,
    numberedMinLines: 10,
    numberedMinRatio: 0.30,
    numberedMinRun: 0.60,
    starterMinRatio: 0.30,
    headersMinCount: 2,
    floorWithPreamble: 0.80,
    floorStructural: 0.75,
  };
  const F_ENUM_DOT = /^\s{0,8}(\d{1,3})\s*[.)\]:]\s+(?=\S)/;
  const F_ENUM_DASH = /^\s{0,8}(\d{1,3})\s*[-–—]\s+(?=\S)/;
  const F_BULLET = /^\s{0,8}[-*•·]\s+(?=\S)/;
  const F_HEADER_HASH = /^\s{0,3}#{1,6}\s+/;
  const F_URL = /https?:\/\/\S+|www\.\S+/g;
  const F_IMAGE = /!\[[^\]]*\]\([^)]*\)/g;
  const F_FENCE = /^\s*```/;
  const F_HEADER = /^\s{0,6}(?:part|section|chapter|step)\s+(\d{1,2})\b\s*[-–—:.)]?/gim;
  const F_PREAMBLE = [
    ["detailed_essay", /\bhere(?:'s|\s+is)\s+(?:a|an|the)\s+(?:detailed|comprehensive|short|simple|brief|long|structured|well[- ]structured|complete)\s+(?:essay|explanation|answer|response|overview|note|summary|guide)\b/gi],
    ["simple_english", /\b(?:written|explained|presented|described)\s+in\s+(?:simple|plain|easy|basic)\s+(?:english|language|words)\b/gi],
    ["as_requested", /^\s*(?:as\s+(?:requested|you\s+asked)|per\s+your\s+request)\b/gim],
    ["sure_here", /^\s*(?:sure|certainly|of\s+course)\s*[,!:]\s*(?:here|below|this)\b/gim],
  ];
  const F_PRONOUN_STARTERS = new Set(["it", "this", "that", "they", "he", "she", "we", "you"]);
  const F_NON_LATIN = /[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0900-\u097F\u0980-\u0DFF\u0E00-\u0E7F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]/g;
  const F_EMOJI = /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{1F1E6}-\u{1F1FF}]/gu;

  function fWords(text) {
    return (String(text || "").match(/[A-Za-z][A-Za-z'\-]*/g) || []);
  }

  function stripLineMarkers(text) {
    return String(text || "").replace(/\r\n?/g, "\n").split("\n").map((raw) => {
      let line = raw.replace(F_IMAGE, " ").replace(F_URL, " ").replace(F_HEADER_HASH, "");
      for (const re of [F_ENUM_DOT, F_ENUM_DASH, F_BULLET]) {
        const match = line.match(re);
        if (match) { line = line.slice(match[0].length); break; }
      }
      return line.trim();
    }).join("\n");
  }

  function fRamp(value, low, high) {
    if (high <= low) return value >= high ? 1 : 0;
    return Math.max(0, Math.min(1, (value - low) / (high - low)));
  }

  function fPreamble(text) {
    const opening = String(text || "").replace(/\r\n?/g, "\n").split("\n")
      .filter((line) => line.trim()).slice(0, 6).join("\n").slice(0, 600);
    const kinds = [];
    const examples = [];
    let count = 0;
    for (const [key, re] of F_PREAMBLE) {
      const hits = Array.from(opening.matchAll(re));
      if (!hits.length) continue;
      count += hits.length;
      if (!kinds.includes(key)) kinds.push(key);
      hits.forEach((hit) => {
        const phrase = hit[0].trim().replace(/\s+/g, " ").toLowerCase();
        if (phrase && !examples.includes(phrase)) examples.push(phrase);
      });
    }
    return { count, kinds, examples: examples.slice(0, 4) };
  }

  function fHeaders(text) {
    const labels = Array.from(String(text || "").matchAll(F_HEADER)).map((m) => `part ${m[1]}`);
    return { count: labels.length, labels: labels.slice(0, 6) };
  }

  function fNumbered(text) {
    const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    const numbers = [];
    let contentLines = 0;
    lines.forEach((line) => {
      if (!line.trim() || F_FENCE.test(line)) return;
      if (fWords(stripLineMarkers(line)).length >= 3) contentLines += 1;
      const match = line.match(F_ENUM_DOT) || line.match(F_ENUM_DASH);
      if (match) numbers.push(Number(match[1]));
    });
    let longest = 0;
    let current = 0;
    let previous = null;
    numbers.forEach((value) => {
      current = previous !== null && value === previous + 1 ? current + 1 : 1;
      longest = Math.max(longest, current);
      previous = value;
    });
    return {
      lines: numbers.length,
      content_lines: contentLines,
      ratio: contentLines ? round(numbers.length / contentLines, 4) : 0,
      run_length: longest,
      run_ratio: numbers.length ? round(longest / numbers.length, 4) : 0,
    };
  }

  function fStarters(text) {
    const sentences = splitSentences(stripLineMarkers(text)).filter((s) => fWords(s).length >= 4);
    const counts = new Map();
    const frames = new Map();
    sentences.forEach((sentence) => {
      const words = fWords(sentence).map((w) => w.toLowerCase());
      if (words.length < 2) return;
      const key = `${words[0]} ${words[1]}`;
      counts.set(key, (counts.get(key) || 0) + 1);
      if (F_PRONOUN_STARTERS.has(words[0])) frames.set(key, (frames.get(key) || 0) + 1);
    });
    const total = sentences.length;
    let repeated = 0;
    counts.forEach((count) => { if (count >= 3) repeated += count; });
    let framed = 0;
    frames.forEach((count) => { if (count >= 3) framed += count; });
    const top = Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, 5)
      .map(([key, count]) => ({ key, count }));
    return {
      sentences: total,
      repeated,
      ratio: total ? round(repeated / total, 4) : 0,
      frame_ratio: total ? round(framed / total, 4) : 0,
      top,
    };
  }

  function fShape(text) {
    const sentences = splitSentences(stripLineMarkers(text)).filter((s) => fWords(s).length);
    const lengths = sentences.map((s) => fWords(s).length);
    const content = stripLineMarkers(text).split("\n")
      .filter((line) => line && !F_FENCE.test(line) && fWords(line).length);
    const lineLengths = content.map((line) => fWords(line).length);
    const base = lengths.length ? lengths : [0];
    const lineBase = lineLengths.length ? lineLengths : [0];
    return {
      sentences: sentences.length,
      mean_sentence_length: round(base.reduce((a, b) => a + b, 0) / base.length, 3),
      short_sentence_ratio: round(base.filter((n) => n < 8).length / base.length, 4),
      one_line_ratio: round(lineBase.filter((n) => n <= 12).length / lineBase.length, 4),
    };
  }

  function fScript(text) {
    const source = String(text || "");
    const nonLatin = (source.match(F_NON_LATIN) || []).length;
    const emoji = (source.match(F_EMOJI) || []).length;
    const latinWords = fWords(source).length;
    const visible = source.replace(/\s/g, "").length || 1;
    const tail = source.slice(Math.floor(source.length * 0.85));
    const tailCount = (tail.match(F_NON_LATIN) || []).length + (tail.match(F_EMOJI) || []).length;
    const total = nonLatin + emoji;
    const tailShare = total ? tailCount / total : 0;
    const share = total / visible;
    return {
      non_latin_chars: nonLatin,
      emoji,
      share: round(share, 4),
      tail_share: round(tailShare, 4),
      mixed_script_tail: latinWords >= 200 && total >= 6 && share < 0.25 && tailShare >= 0.8,
    };
  }

  function fSummarise(values) {
    if (!values.length) return { sentences: 0, mean: 0, std: 0 };
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length;
    return { sentences: values.length, mean: round(mean, 3), std: round(Math.sqrt(variance), 3) };
  }

  function fRhythm(text) {
    const raw = fSummarise(splitSentences(text).map((s) => fWords(s).length));
    const normalised = fSummarise(splitSentences(stripLineMarkers(text)).map((s) => fWords(s).length));
    return {
      raw,
      normalised,
      delta: {
        sentences: normalised.sentences - raw.sentences,
        mean: round(normalised.mean - raw.mean, 3),
        std: round(normalised.std - raw.std, 3),
      },
    };
  }

  function formulaicSignals(text) {
    const source = String(text || "");
    const words = fWords(source).length;
    const preamble = fPreamble(source);
    const headers = fHeaders(source);
    const numbered = fNumbered(source);
    const starters = fStarters(source);
    const shape = fShape(source);
    const script = fScript(source);
    const rhythm = fRhythm(source);

    const preambleFired = preamble.count >= 1 && words >= FORMULAIC_POLICY.minWords;
    const numberedFired = numbered.lines >= FORMULAIC_POLICY.numberedMinLines
      && numbered.ratio >= FORMULAIC_POLICY.numberedMinRatio
      && numbered.run_ratio >= FORMULAIC_POLICY.numberedMinRun;
    const starterFired = starters.sentences >= FORMULAIC_POLICY.minSentences
      && starters.ratio >= FORMULAIC_POLICY.starterMinRatio;
    const headersFired = headers.count >= FORMULAIC_POLICY.headersMinCount;

    const reasons = [];
    if (preambleFired) reasons.push("chatbot_preamble");
    if (headersFired) reasons.push("part_headers");
    if (numberedFired) reasons.push("numbered_list");
    if (starterFired) reasons.push("repeated_starters");
    const gate = preambleFired || headersFired || (numberedFired && starterFired);
    const floor = gate
      ? (preambleFired ? FORMULAIC_POLICY.floorWithPreamble : FORMULAIC_POLICY.floorStructural)
      : null;

    const components = {
      preamble: round(0.55 * Math.min(1, preamble.count), 4),
      headers: round(0.15 * Math.min(1, headers.count / 2), 4),
      numbered: round(0.20 * fRamp(numbered.ratio, 0.15, 0.50)
        * (numbered.run_ratio >= FORMULAIC_POLICY.numberedMinRun ? 1 : 0.5), 4),
      starters: round(0.10 * fRamp(starters.ratio, 0.15, 0.45), 4),
      shape: round(numbered.lines ? 0.05 * fRamp(shape.short_sentence_ratio, 0.55, 0.85) : 0, 4),
    };
    const score = round(Math.min(1, Object.values(components).reduce((a, b) => a + b, 0)), 4);

    return {
      words, preamble, headers, numbered, starters, shape, script, rhythm,
      components, score, gate, reasons, floor,
      policy: {
        min_words: FORMULAIC_POLICY.minWords,
        headers_min_count: FORMULAIC_POLICY.headersMinCount,
        floor_with_preamble: FORMULAIC_POLICY.floorWithPreamble,
        floor_structural: FORMULAIC_POLICY.floorStructural,
      },
    };
  }

  function applyFormulaicOverride(probability, signals) {
    const floor = Number(signals?.floor || 0);
    let final = Number(probability);
    let applied = 0;
    if (signals?.gate && floor > final) {
      applied = floor - final;
      final = floor;
    }
    return {
      probability: round(final, 6),
      block: {
        gate: Boolean(signals?.gate),
        reasons: signals?.reasons || [],
        score: signals?.score ?? null,
        floor: signals?.gate ? floor : null,
        pre_override_percent: round(Number(probability) * 100, 2),
        applied_points: round(applied * 100, 2),
        final_percent: round(final * 100, 2),
      },
    };
  }

  /* ─────────────── invisible-character provenance (mirrors src/provenance.py) ───────────────
     Exact counts of characters a reader cannot see. Presence is not authorship:
     zero-width presence scored AUC 0.505 on the held-out split and non-breaking
     space 0.393 (human-leaning), so this block is evidence and never scored. */
  const INVISIBLE_CLASSES = {
    zero_width: {
      "\u200b": "ZERO WIDTH SPACE",
      "\u200c": "ZERO WIDTH NON-JOINER",
      "\u200d": "ZERO WIDTH JOINER",
      "\u2060": "WORD JOINER",
      "\ufeff": "ZERO WIDTH NO-BREAK SPACE (BOM)",
      "\u180e": "MONGOLIAN VOWEL SEPARATOR",
    },
    bidi_control: {
      "\u061c": "ARABIC LETTER MARK",
      "\u200e": "LEFT-TO-RIGHT MARK",
      "\u200f": "RIGHT-TO-LEFT MARK",
      "\u202a": "LEFT-TO-RIGHT EMBEDDING",
      "\u202b": "RIGHT-TO-LEFT EMBEDDING",
      "\u202c": "POP DIRECTIONAL FORMATTING",
      "\u202d": "LEFT-TO-RIGHT OVERRIDE",
      "\u202e": "RIGHT-TO-LEFT OVERRIDE",
      "\u2066": "LEFT-TO-RIGHT ISOLATE",
      "\u2067": "RIGHT-TO-LEFT ISOLATE",
      "\u2068": "FIRST STRONG ISOLATE",
      "\u2069": "POP DIRECTIONAL ISOLATE",
    },
    narrow_space: {
      "\u00a0": "NO-BREAK SPACE",
      "\u202f": "NARROW NO-BREAK SPACE",
      "\u2007": "FIGURE SPACE",
    },
    exotic_space: {
      "\u2000": "EN QUAD",
      "\u2001": "EM QUAD",
      "\u2002": "EN SPACE",
      "\u2003": "EM SPACE",
      "\u2004": "THREE-PER-EM SPACE",
      "\u2005": "FOUR-PER-EM SPACE",
      "\u2006": "SIX-PER-EM SPACE",
      "\u2008": "PUNCTUATION SPACE",
      "\u2009": "THIN SPACE",
      "\u200a": "HAIR SPACE",
      "\u205f": "MEDIUM MATHEMATICAL SPACE",
      "\u3000": "IDEOGRAPHIC SPACE",
    },
    soft_hyphen: { "\u00ad": "SOFT HYPHEN" },
  };
  const INVISIBLE_LOOKUP = {};
  Object.entries(INVISIBLE_CLASSES).forEach(([family, table]) => {
    Object.entries(table).forEach(([char, name]) => {
      INVISIBLE_LOOKUP[char] = { name, family };
    });
  });
  const RTL_RANGES = [
    [0x0590, 0x05ff], [0x0600, 0x06ff], [0x0700, 0x074f], [0x0750, 0x077f],
    [0x0780, 0x07bf], [0x07c0, 0x07ff], [0x0800, 0x083f], [0x0840, 0x085f],
    [0x0860, 0x086f], [0x0870, 0x089f], [0x08a0, 0x08ff], [0xfb1d, 0xfdff],
    [0xfe70, 0xfeff], [0x10800, 0x10fff], [0x1e800, 0x1efff],
  ];
  const CONTEXT_RADIUS = 18;
  const CONTEXT_LIMIT = 3;

  function invisibleScan(text) {
    const source = String(text || "");
    const chars = Array.from(source);
    const classCounts = {};
    Object.keys(INVISIBLE_CLASSES).forEach((family) => { classCounts[family] = 0; });
    const perChar = new Map();
    const firstIndex = new Map();
    const contexts = [];
    let total = 0;
    let inlineZeroWidth = 0;
    let bidiCount = 0;
    let hasRtl = false;

    for (let i = 0; i < chars.length; i++) {
      const char = chars[i];
      const info = INVISIBLE_LOOKUP[char];
      if (info) {
        total += 1;
        classCounts[info.family] += 1;
        perChar.set(char, (perChar.get(char) || 0) + 1);
        if (!firstIndex.has(char)) firstIndex.set(char, i);
        if (info.family === "bidi_control") bidiCount += 1;
        if (info.family === "zero_width") {
          const before = i > 0 ? chars[i - 1] : "";
          const after = i + 1 < chars.length ? chars[i + 1] : "";
          if (/^[A-Za-z0-9]$/.test(before) && /^[A-Za-z0-9]$/.test(after)) {
            inlineZeroWidth += 1;
          }
        }
        if (contexts.length < CONTEXT_LIMIT) {
          const start = Math.max(0, i - CONTEXT_RADIUS);
          const stop = Math.min(chars.length, i + CONTEXT_RADIUS + 1);
          contexts.push(chars.slice(start, stop).map((c) => {
            const hit = INVISIBLE_LOOKUP[c];
            if (hit) return `[U+${c.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")}]`;
            return c === "\n" ? " " : c;
          }).join(""));
        }
      }
      if (!hasRtl) {
        const code = char.codePointAt(0);
        if (code >= 0x0590 && /^\p{L}$/u.test(char)
            && RTL_RANGES.some(([low, high]) => code >= low && code <= high)) {
          hasRtl = true;
        }
      }
    }

    const codepoints = Array.from(perChar.entries())
      .sort((a, b) => (b[1] - a[1]) || (a[0].codePointAt(0) - b[0].codePointAt(0)))
      .map(([char, count]) => ({
        code: `U+${char.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")}`,
        name: INVISIBLE_LOOKUP[char].name,
        family: INVISIBLE_LOOKUP[char].family,
        count,
        first_index: firstIndex.get(char),
      }));
    const bidiWithoutRtl = hasRtl ? 0 : bidiCount;
    const verdict = total === 0 ? "none"
      : (inlineZeroWidth || bidiWithoutRtl) ? "suspicious" : "present";

    return {
      available: source.length > 0,
      total,
      classes: classCounts,
      codepoints,
      inline_zero_width: inlineZeroWidth,
      bidi_controls: bidiCount,
      bidi_without_rtl: bidiWithoutRtl,
      has_rtl: hasRtl,
      contexts,
      verdict,
      note: "Exact count of characters that are invisible in the editor. Presence is not authorship: on the held-out split zero-width presence scored AUC 0.505 and non-breaking-space presence 0.393 (human-leaning). Never scored.",
    };
  }

  /* ─────────────── pre-scoring normalizer (mirrors src/normalize.py) ───────────────
     Strips/records zero-width characters, stray bidi controls, soft hyphens,
     exotic spaces and Cyrillic/Greek/Latin look-alike letters inside tokens
     that contain an ASCII Latin letter. Pure-script words are left alone so
     the English gate still refuses them; Devanagari joiners and RTL bidi are
     preserved. Scoring reads the normalized text; sha256 and provenance keep
     describing the original submission. */
  const HOMOGLYPHS = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i",
    "\u0458": "j", "\u0455": "s", "\u0501": "d", "\u04bb": "h",
    "\u051b": "q", "\u051d": "w", "\u04cf": "l",
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
    "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0423": "Y", "\u0425": "X",
    "\u0406": "I", "\u0408": "J", "\u0405": "S", "\u0500": "D",
    "\u04ba": "H", "\u051a": "Q", "\u051c": "W", "\u04c0": "I",
    "\u03b1": "a", "\u03b2": "b", "\u03b5": "e", "\u03b9": "i",
    "\u03ba": "k", "\u03bd": "v", "\u03bf": "o", "\u03c1": "p",
    "\u03c4": "t", "\u03c5": "u", "\u03c7": "x", "\u03f2": "c",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z",
    "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
    "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
    "\u03a5": "Y", "\u03a7": "X", "\u03f9": "C",
    "\u0261": "g", "\u0251": "a", "\u026a": "i", "\u0280": "R",
    "\u0274": "N", "\u0299": "B", "\u1d04": "C", "\u1d07": "E",
    "\u1d0f": "O", "\u1d18": "P", "\u1d1b": "T",
  };
  const NORMALIZE_FAMILIES = [
    "zero_width", "bidi_control", "soft_hyphen", "homoglyph", "narrow_space", "exotic_space",
  ];
  const NORMALIZE_OFFSET_LIMIT = 200;
  const NORMALIZE_NOTE = "Scoring and segment flags read the normalized text; sha256, provenance and the invisible-character inventory describe the original submission. Normalization is deterministic and is not evidence of authorship.";

  function isRtlChar(char) {
    const code = char.codePointAt(0);
    if (code < 0x0590) return false;
    return RTL_RANGES.some(([low, high]) => code >= low && code <= high);
  }

  function normalizeForScoring(rawText) {
    const source = String(rawText || "");
    const chars = Array.from(source);
    const families = {};
    NORMALIZE_FAMILIES.forEach((family) => { families[family] = 0; });
    const offsets = [];
    let offsetsTotal = 0;
    let removedCount = 0;
    let replacedCount = 0;
    const hasRtl = chars.some((ch) => isRtlChar(ch) && /^\p{L}$/u.test(ch));
    const isAsciiAlpha = (ch) => /^[A-Za-z]$/.test(ch);
    const isNonAsciiLetter = (ch) => /\p{L}$/u.test(ch) && ch.codePointAt(0) > 0x7f;
    const keepJoiner = (index) => {
      const before = index > 0 ? chars[index - 1] : "";
      const after = index + 1 < chars.length ? chars[index + 1] : "";
      if ((before && isNonAsciiLetter(before)) || (after && isNonAsciiLetter(after))) return true;
      return Boolean(
        before && after
        && before.codePointAt(0) >= 0x1f000 && after.codePointAt(0) >= 0x1f000
      );
    };

    const filtered = [];
    chars.forEach((char, index) => {
      let family = null;
      let replacement = null;
      if (INVISIBLE_CLASSES.zero_width[char]) {
        const keep = (char === "\u200c" || char === "\u200d") && keepJoiner(index);
        if (!keep) { family = "zero_width"; replacement = ""; }
      } else if (INVISIBLE_CLASSES.bidi_control[char]) {
        if (!hasRtl) { family = "bidi_control"; replacement = ""; }
      } else if (INVISIBLE_CLASSES.soft_hyphen[char]) {
        family = "soft_hyphen"; replacement = "";
      } else if (INVISIBLE_CLASSES.narrow_space[char]) {
        family = "narrow_space"; replacement = " ";
      } else if (INVISIBLE_CLASSES.exotic_space[char]) {
        family = "exotic_space"; replacement = " ";
      }
      if (!family) {
        filtered.push({ ch: char, index, family: null });
        return;
      }
      families[family] += 1;
      offsetsTotal += 1;
      if (replacement === "") removedCount += 1;
      else replacedCount += 1;
      if (offsets.length < NORMALIZE_OFFSET_LIMIT) {
        offsets.push({
          index,
          family,
          original: `U+${char.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")}`,
          replacement,
        });
      }
      if (replacement) filtered.push({ ch: replacement, index, family });
    });

    const outChars = filtered.map((row) => row.ch);
    const mapSpan = (begin, end) => {
      let hasLatin = false;
      for (let pos = begin; pos < end; pos += 1) {
        if (isAsciiAlpha(outChars[pos])) { hasLatin = true; break; }
      }
      if (!hasLatin) return;
      for (let pos = begin; pos < end; pos += 1) {
        const char = outChars[pos];
        if (HOMOGLYPHS[char] === undefined) continue;
        const originalChar = char;
        const replacement = HOMOGLYPHS[char];
        outChars[pos] = replacement;
        families.homoglyph += 1;
        replacedCount += 1;
        offsetsTotal += 1;
        if (offsets.length < NORMALIZE_OFFSET_LIMIT) {
          offsets.push({
            index: filtered[pos].index,
            family: "homoglyph",
            original: `U+${originalChar.codePointAt(0).toString(16).toUpperCase().padStart(4, "0")}`,
            replacement,
          });
        }
      }
    };
    let spanStart = -1;
    for (let pos = 0; pos <= outChars.length; pos += 1) {
      const whitespace = pos === outChars.length || /\s/u.test(outChars[pos]);
      if (whitespace) {
        if (spanStart >= 0) { mapSpan(spanStart, pos); spanStart = -1; }
      } else if (spanStart < 0) {
        spanStart = pos;
      }
    }

    const normalized = outChars.join("");
    offsets.sort((a, b) => a.index - b.index);
    return {
      text: normalized,
      record: {
        changed: offsetsTotal > 0,
        removed_count: removedCount,
        replaced_count: replacedCount,
        families,
        offsets,
        offsets_total: offsetsTotal,
        offsets_truncated: offsetsTotal > offsets.length,
        rtl_present: hasRtl,
        original_length: chars.length,
        normalized_length: Array.from(normalized).length,
        note: NORMALIZE_NOTE,
      },
    };
  }

  /* ─────────────── character + discourse forensics (mirrors src/forensics.py) ───────────────
     These readings never touch the verdict. They are displayed because a
     paraphrase tool rewrites words before it rewrites punctuation, and because
     transport characters survive a copy-paste even when the prose is rewritten. */
  const PUNCT_CHARS = ",.;:!?()[]{}\"'’‘“”—–…/\\|-";
  const ZERO_WIDTH_RE = /[\u200b\u200c\u200d\u2060\ufeff\u180e]/g;
  const NBSP_RE = /[\u00a0\u202f\u2007]/g;
  const FORENSIC_TOKEN_RE = /[A-Za-z][A-Za-z'\-]*/g;

  function entropyFromCounts(counts) {
    let total = 0;
    counts.forEach((v) => { total += v; });
    if (!total) return 0;
    let bits = 0;
    counts.forEach((count) => {
      const p = count / total;
      bits -= p * Math.log2(p);
    });
    return bits;
  }

  function punctuationMetrics(text) {
    text = text || "";
    const words = (text.match(FORENSIC_TOKEN_RE) || []).length;
    const marks = [];
    for (const ch of text) if (PUNCT_CHARS.includes(ch)) marks.push(ch);
    if (marks.length < 20) {
      return { available: false, reason: "fewer than 20 punctuation marks", marks: marks.length, words };
    }
    const perHundred = 100 / Math.max(1, words);
    const counts = new Map();
    marks.forEach((ch) => counts.set(ch, (counts.get(ch) || 0) + 1));
    const sequence = marks.join("");
    const trigrams = new Map();
    for (let i = 0; i + 3 <= sequence.length; i += 1) {
      const tri = sequence.slice(i, i + 3);
      trigrams.set(tri, (trigrams.get(tri) || 0) + 1);
    }
    let triTotal = 0;
    trigrams.forEach((v) => { triTotal += v; });
    const straightQuotes = (text.match(/"/g) || []).length + (text.match(/'/g) || []).length;
    const smartQuotes = (text.match(/[‘’“”]/g) || []).length;
    const zeroWidth = (text.match(ZERO_WIDTH_RE) || []).length;
    const nbsp = (text.match(NBSP_RE) || []).length;
    const nonAscii = (text.match(/[^\x00-\x7F]/g) || []).length;
    const doubleSpaces = (text.match(/[^\S\n]{2,}/g) || []).length;
    const spaceBeforePunct = (text.match(/\s+[,.;:!?]/g) || []).length;
    const noSpaceAfter = (text.match(/[,;:][^\s\d]/g) || []).length;
    const count = (ch) => counts.get(ch) || 0;
    return {
      available: true, words, marks: marks.length,
      punct_per_100_words: round(marks.length * perHundred, 3),
      punct_entropy: round(entropyFromCounts(counts), 4),
      punct_ngram_entropy: round(entropyFromCounts(trigrams), 4),
      punct_ngram_reuse: round(1 - trigrams.size / Math.max(1, triTotal), 4),
      comma_per_100: round(count(",") * perHundred, 3),
      semicolon_per_100: round(count(";") * perHundred, 3),
      colon_per_100: round(count(":") * perHundred, 3),
      dash_per_100: round((count("\u2014") + count("\u2013") + count("-")) * perHundred, 3),
      paren_per_100: round((count("(") + count(")")) * perHundred, 3),
      quote_per_100: round((count('"') + count("'")) * perHundred, 3),
      question_per_100: round(count("?") * perHundred, 3),
      exclamation_per_100: round(count("!") * perHundred, 3),
      ellipsis_per_100: round(count("\u2026") * perHundred, 3),
      straight_quotes: straightQuotes,
      smart_quotes: smartQuotes,
      smart_quote_share: round(smartQuotes / Math.max(1, smartQuotes + straightQuotes), 4),
      smart_apostrophes: (text.match(/\u2019/g) || []).length,
      zero_width: zeroWidth,
      zero_width_per_10k: round(zeroWidth / Math.max(1, text.length) * 10000, 4),
      nbsp,
      nbsp_per_10k: round(nbsp / Math.max(1, text.length) * 10000, 4),
      non_ascii: nonAscii,
      non_ascii_share: round(nonAscii / Math.max(1, text.length), 4),
      double_spaces: doubleSpaces,
      double_space_per_1000: round(doubleSpaces / Math.max(1, text.length) * 1000, 4),
      space_before_punct: spaceBeforePunct,
      space_before_punct_per_1000: round(spaceBeforePunct / Math.max(1, text.length) * 1000, 4),
      no_space_after_punct: noSpaceAfter,
      no_space_after_punct_per_1000: round(noSpaceAfter / Math.max(1, text.length) * 1000, 4),
    };
  }

  function semanticDrift(text) {
    const sentences = splitSentences(text || "");
    const tokenised = [];
    sentences.forEach((sentence) => {
      const tokens = (sentence.match(FORENSIC_TOKEN_RE) || []).map((t) => t.toLowerCase());
      if (tokens.length >= 3) tokenised.push(tokens);
    });
    if (tokenised.length < 4) {
      return { available: false, reason: "fewer than 4 usable sentences", sentences: sentences.length };
    }
    const df = new Map();
    tokenised.forEach((tokens) => {
      new Set(tokens).forEach((token) => df.set(token, (df.get(token) || 0) + 1));
    });
    const n = tokenised.length;
    const idf = new Map();
    df.forEach((value, token) => idf.set(token, Math.log((1 + n) / (1 + value)) + 1));
    const vectors = tokenised.map((tokens) => {
      const tf = new Map();
      tokens.forEach((t) => tf.set(t, (tf.get(t) || 0) + 1));
      const vector = new Map();
      let norm = 0;
      tf.forEach((value, token) => {
        const weight = (value / tokens.length) * idf.get(token);
        vector.set(token, weight);
        norm += weight * weight;
      });
      norm = Math.sqrt(norm) || 1;
      vector.forEach((value, token) => vector.set(token, value / norm));
      return vector;
    });
    const cosine = (a, b) => {
      let total = 0;
      const [small, large] = a.size <= b.size ? [a, b] : [b, a];
      small.forEach((value, token) => { total += value * (large.get(token) || 0); });
      return total;
    };
    const cosines = [];
    for (let i = 0; i + 1 < vectors.length; i += 1) cosines.push(cosine(vectors[i], vectors[i + 1]));
    const sorted = [...cosines].sort((a, b) => a - b);
    const pairs = cosines.length;
    const mean = cosines.reduce((a, b) => a + b, 0) / pairs;
    const variance = cosines.reduce((a, b) => a + (b - mean) ** 2, 0) / pairs;
    const stdev = Math.sqrt(variance);
    const median = pairs % 2
      ? sorted[Math.floor(pairs / 2)]
      : (sorted[pairs / 2 - 1] + sorted[pairs / 2]) / 2;
    return {
      available: true, sentences: sentences.length, pairs,
      mean_cosine: round(mean, 4),
      stdev_cosine: round(stdev, 4),
      median_cosine: round(median, 4),
      min_cosine: round(Math.min(...cosines), 4),
      max_cosine: round(Math.max(...cosines), 4),
      range_cosine: round(Math.max(...cosines) - Math.min(...cosines), 4),
      jump_rate: round(cosines.filter((v) => v < 0.2).length / pairs, 4),
      smooth_rate: round(cosines.filter((v) => v > 0.5).length / pairs, 4),
      flatness: round(1 / (1 + stdev), 4),
    };
  }

  function forensicSignals(text) {
    return { punctuation: punctuationMetrics(text), drift: semanticDrift(text) };
  }

  function forensicTells(text, signals = null) {
    const data = signals || forensicSignals(text);
    const punct = data.punctuation;
    const drift = data.drift;
    const rows = [];
    if (punct.available) {
      if (punct.zero_width) {
        rows.push({
          key: "zero_width", kind: "format", label: "Zero-width characters",
          anchor: "Markup irregularities",
          note: `${punct.zero_width} invisible character(s) (${punct.zero_width_per_10k}/10k chars). Copy-paste residue, not authorship: document exports leave them too.`,
          count: punct.zero_width, density: null, examples: ["U+200B/U+200C/U+2060/U+FEFF"],
        });
      }
      if (punct.nbsp) {
        rows.push({
          key: "nbsp", kind: "format", label: "Non-breaking spaces",
          anchor: "Markup irregularities",
          note: `${punct.nbsp} non-breaking space(s). A web or chat copy often carries these; a keyboard rarely types them.`,
          count: punct.nbsp, density: null, examples: [`${punct.nbsp_per_10k}/10k chars`],
        });
      }
      if (punct.smart_quotes) {
        rows.push({
          key: "smart_quotes", kind: "format", label: "Smart quotes",
          anchor: "Markup irregularities",
          note: `${punct.smart_quotes} curly quote(s) against ${punct.straight_quotes} straight. Some editors auto-curl; a chat paste usually keeps them.`,
          count: punct.smart_quotes, density: null, examples: [`share ${punct.smart_quote_share.toFixed(2)}`],
        });
      }
      rows.push({
        key: "punctuation_skeleton", kind: "rhythm", label: "Punctuation skeleton",
        anchor: "Character-level rhythm",
        note: `${punct.marks} marks, ${punct.punct_per_100_words}/100 words, 3-mark entropy ${punct.punct_ngram_entropy.toFixed(2)}, reuse ${punct.punct_ngram_reuse.toFixed(2)}. Paraphrase changes words before it changes this shape.`,
        count: punct.marks, density: punct.punct_per_100_words,
        examples: [
          `comma ${punct.comma_per_100}/100`,
          `dash ${punct.dash_per_100}/100`,
          `paren ${punct.paren_per_100}/100`,
        ],
      });
    }
    if (drift.available) {
      rows.push({
        key: "semantic_drift", kind: "rhythm", label: "Sentence-to-sentence drift",
        anchor: "Discourse structure",
        note: `Adjacent-sentence cosine mean ${drift.mean_cosine.toFixed(2)}, spread ${drift.stdev_cosine.toFixed(2)}, range ${drift.range_cosine.toFixed(2)}. A low spread means every sentence is bridged the same way.`,
        count: drift.pairs, density: null,
        examples: [`jump rate ${drift.jump_rate.toFixed(2)}`, `smooth rate ${drift.smooth_rate.toFixed(2)}`],
      });
    }
    return rows;
  }

  /* ─────────────── code structure (mirrors src/code_tells.py) ─────────────── */
  const CODE_PY_IMPORT = /^\s*(?:import|from)\s+([A-Za-z_][\w.]*)/;
  const CODE_JAVA_IMPORT = /^\s*import\s+(?:static\s+)?([A-Za-z_][\w.*]*)/;
  const CODE_CPP_INCLUDE = /^\s*#\s*include\s*[<"]([^>"]+)[>"]/;
  const CODE_COMMENT_LINE = /^\s*(?:#|\/\/|\/\*|\*)/;
  const CODE_FUNCTION_DEF = /^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(/gm;
  const CODE_FUNCTION_DEF_BRACE = /^\s*(?:(?:public|private|protected|static|final|synchronized|abstract)\s+)*[A-Za-z_<>\[\],.]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*\{?\s*$/gm;
  const CODE_FUNCTION_KEYWORDS = new Set(["if", "for", "while", "switch", "catch"]);
  const CODE_GUARD_RAISE = /\b(?:raise|throw)\s+(?:new\s+)?([A-Za-z_][\w.]*)/g;
  const CODE_ISINSTANCE = /\bisinstance\s*\(/g;
  const CODE_ASSERT = /^\s*assert\s+/gm;
  const CODE_NONE_CHECK = /\bif\s+[^:\n]{0,80}\bis\s+None\b/g;
  const CODE_NEGATIVE_CHECK = /\bif\s+[^:\n]{0,40}(?:<\s*0|<=?\s*0)\b/g;
  const CODE_TRY_BLOCK = /^\s*try\s*[:{]/gm;
  const CODE_TYPE_HINT = /def\s+\w+\s*\([^)]*:\s*[A-Za-z_\[(]/g;
  const CODE_RETURN_HINT = /def\s+\w+\s*\([^)]*\)\s*->/g;
  const CODE_MAIN_GUARD = /if\s+__name__\s*==\s*['"]__main__['"]/;
  const CODE_DOCSTRING = /"""|'''/g;
  const CODE_BREAKPOINT = /\b(?:pdb\.set_trace|breakpoint|ipdb\.set_trace)\s*\(/g;
  const CODE_TODO = /\b(?:TODO|FIXME|XXX|HACK)\b/gi;
  const CODE_DEBUG_MARK = /^\s*(?:#|\/\/)\s*(?:print\s*\(|console\.log|System\.out\.print|printf\s*\(|cout\s*<<|debug(?:ger)?\b|pdb\b|breakpoint\s*\(|dbg!\s*\()/i;
  const CODE_COMMENTED_CODE = /^\s*(?:#|\/\/)\s*(?:return\b|if\b|for\b|while\b|def\b|import\b|from\b|[A-Za-z_]\w*\s*=|print\s*\(|console\.log|System\.out\.print)/;

  const codeMatchCount = (text, re) => (text.match(re) || []).length;

  function codeImportProfile(text) {
    const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
    const imports = [];
    let firstCode = null;
    let inDocstring = false;
    lines.forEach((line, index) => {
      const stripped = line.trim();
      if (inDocstring) {
        if (stripped.includes('"""') || stripped.includes("'''")) inDocstring = false;
        return;
      }
      const docMatch = stripped.match(/^[rRuUbB]{0,2}("""|''')/);
      if (docMatch) {
        const quote = docMatch[1];
        if (stripped.split(quote).length - 1 < 2) inDocstring = true;
        return;
      }
      let parsed = null;
      let kind = "";
      let match = line.match(CODE_PY_IMPORT);
      if (match) { parsed = match[1]; kind = "python"; }
      else {
        match = line.match(CODE_JAVA_IMPORT);
        if (match) { parsed = match[1]; kind = "java"; }
        else {
          match = line.match(CODE_CPP_INCLUDE);
          if (match) { parsed = match[1]; kind = "cpp"; }
        }
      }
      if (parsed) imports.push({ index, kind, name: parsed });
      else if (!line.trim() || CODE_COMMENT_LINE.test(line)) return;
      else if (firstCode === null) firstCode = index;
    });
    const blocks = [];
    let current = [];
    let previous = null;
    imports.forEach((item) => {
      if (previous !== null) {
        const between = lines.slice(previous + 1, item.index);
        if (between.some((gap) => gap.trim() && !CODE_COMMENT_LINE.test(gap))) {
          if (current.length) blocks.push(current);
          current = [];
        }
      }
      current.push(item.name);
      previous = item.index;
    });
    if (current.length) blocks.push(current);
    const sortedBlocks = blocks.filter((block) => {
      const copy = [...block].sort((a, b) => a.toLowerCase().localeCompare(b.toLowerCase()));
      return copy.every((value, i) => value === block[i]);
    }).length;
    const pythonNames = imports.filter((i) => i.kind === "python").map((i) => i.name);
    const stdlib = pythonNames.filter((name) => CODE_STDLIB.has(name.split(".")[0])).length;
    return {
      import_count: imports.length,
      import_blocks: blocks.length,
      import_sorted_blocks: sortedBlocks,
      import_sorted_ratio: blocks.length ? round(sortedBlocks / blocks.length, 4) : null,
      imports_after_code: firstCode === null ? 0 : imports.filter((i) => i.index > firstCode).length,
      import_star: imports.filter((i) => i.name.endsWith("*")).length,
      import_stdlib_share: pythonNames.length ? round(stdlib / pythonNames.length, 4) : null,
      import_names: imports.slice(0, 8).map((i) => i.name),
    };
  }

  function codeGuardProfile(text, lineCount) {
    const body = String(text || "");
    let functions = [...body.matchAll(CODE_FUNCTION_DEF)].map((m) => m[1]);
    if (!functions.length) {
      functions = [...body.matchAll(CODE_FUNCTION_DEF_BRACE)]
        .map((m) => m[1])
        .filter((name) => !CODE_FUNCTION_KEYWORDS.has(name));
    }
    const raises = [...body.matchAll(CODE_GUARD_RAISE)].map((m) => m[1]);
    const isinstanceHits = codeMatchCount(text, CODE_ISINSTANCE);
    const asserts = codeMatchCount(text, CODE_ASSERT);
    const noneChecks = codeMatchCount(text, CODE_NONE_CHECK);
    const negativeChecks = codeMatchCount(text, CODE_NEGATIVE_CHECK);
    const tryBlocks = codeMatchCount(text, CODE_TRY_BLOCK);
    const guards = raises.length + isinstanceHits + asserts + noneChecks + negativeChecks + tryBlocks;
    const nFunctions = functions.length;
    const raiseTypes = new Map();
    raises.forEach((name) => raiseTypes.set(name, (raiseTypes.get(name) || 0) + 1));
    const topTypes = [...raiseTypes.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4).map(([name]) => name);
    return {
      function_count: nFunctions,
      guard_count: guards,
      guard_per_function: nFunctions ? round(guards / nFunctions, 4) : null,
      guard_per_100_lines: round(guards / Math.max(1, lineCount) * 100, 4),
      raise_count: raises.length,
      raise_per_function: nFunctions ? round(raises.length / nFunctions, 4) : null,
      raise_value_or_type: (raiseTypes.get("ValueError") || 0) + (raiseTypes.get("TypeError") || 0),
      isinstance_count: isinstanceHits,
      assert_count: asserts,
      none_check_count: noneChecks,
      negative_check_count: negativeChecks,
      try_block_count: tryBlocks,
      guard_types: topTypes,
    };
  }

  function codeScaffoldingProfile(text) {
    const body = String(text || "").replace(/\r\n?/g, "\n");
    const lines = body.split("\n");
    const functions = [...body.matchAll(CODE_FUNCTION_DEF)].map((m) => m[1]);
    const docstrings = Math.floor(codeMatchCount(body, CODE_DOCSTRING) / 2);
    let documented = 0;
    lines.forEach((line, index) => {
      if (!CODE_FUNCTION_DEF.test(line)) return;
      CODE_FUNCTION_DEF.lastIndex = 0;
      for (let j = index + 1; j < Math.min(index + 4, lines.length); j += 1) {
        if (!lines[j].trim()) continue;
        if (lines[j].trimStart().startsWith('"""') || lines[j].trimStart().startsWith("'''")) documented += 1;
        break;
      }
    });
    const typeHints = codeMatchCount(body, CODE_TYPE_HINT) + codeMatchCount(body, CODE_RETURN_HINT);
    const commentedCode = lines.filter((line) => CODE_COMMENTED_CODE.test(line) && !CODE_DEBUG_MARK.test(line));
    const debugComments = lines.filter((line) => CODE_DEBUG_MARK.test(line));
    const todos = body.match(CODE_TODO) || [];
    const commentLines = lines.filter((line) => CODE_COMMENT_LINE.test(line)).length;
    const blankLines = lines.filter((line) => !line.trim()).length;
    const breakpoints = codeMatchCount(body, CODE_BREAKPOINT);
    return {
      line_count: lines.length,
      docstring_count: docstrings,
      documented_function_share: functions.length ? round(documented / functions.length, 4) : null,
      type_hint_count: typeHints,
      type_hint_share: functions.length ? round(typeHints / (2 * functions.length), 4) : null,
      main_guard: CODE_MAIN_GUARD.test(body) ? 1 : 0,
      breakpoint_count: breakpoints,
      commented_code_lines: commentedCode.length,
      commented_code_ratio: round(commentedCode.length / Math.max(1, lines.length), 4),
      debug_comment_count: debugComments.length,
      todo_count: todos.length,
      comment_ratio: round(commentLines / Math.max(1, lines.length), 4),
      blank_ratio: round(blankLines / Math.max(1, lines.length), 4),
      debug_examples: [...debugComments, ...commentedCode].slice(0, 4).map((line) => line.trim()),
    };
  }

  function codeSignals(text) {
    const lineCount = String(text || "").replace(/\r\n?/g, "\n").split("\n").length;
    return {
      imports: codeImportProfile(text),
      guards: codeGuardProfile(text, lineCount),
      scaffolding: codeScaffoldingProfile(text),
    };
  }

  function codeTells(text, signals = null) {
    const data = signals || codeSignals(text);
    const imports = data.imports;
    const guards = data.guards;
    const scaffold = data.scaffolding;
    const rows = [];
    if (imports.import_count) {
      const ratio = imports.import_sorted_ratio;
      let note = `${imports.import_count} import(s) in ${imports.import_blocks} block(s); `
        + `${imports.import_sorted_blocks} block(s) alphabetical`;
      if (ratio != null) note += ` (${ratio.toFixed(2)})`;
      if (imports.imports_after_code) note += `; ${imports.imports_after_code} below the first code line`;
      note += ". Sorted imports are a convention, not authorship.";
      rows.push({
        key: "import_order", kind: "code", label: "Import block order",
        anchor: "Code structure", note,
        count: imports.import_count, density: null,
        examples: imports.import_names.slice(0, 3),
      });
    }
    if (guards.guard_count) {
      rows.push({
        key: "defensive_guards", kind: "code", label: "Defensive guards",
        anchor: "Code structure",
        note: `${guards.guard_count} guard(s): ${guards.raise_count} raise/throw, ${guards.isinstance_count} isinstance, ${guards.assert_count} assert, ${guards.none_check_count} None-check, ${guards.try_block_count} try. A simple task rarely needs all of them.`,
        count: guards.guard_count, density: guards.guard_per_function,
        examples: guards.guard_types.slice(0, 3).length
          ? guards.guard_types.slice(0, 3)
          : [`${guards.guard_per_100_lines}/100 lines`],
      });
    }
    if (scaffold.docstring_count || scaffold.type_hint_count || scaffold.main_guard) {
      const count = scaffold.docstring_count + scaffold.type_hint_count + scaffold.main_guard;
      rows.push({
        key: "textbook_scaffolding", kind: "code", label: "Textbook scaffolding",
        anchor: "Code structure",
        note: `${scaffold.docstring_count} docstring(s), ${scaffold.type_hint_count} type hint(s), main guard ${scaffold.main_guard ? "present" : "absent"}. Tidy structure is evidence of care, not proof of a machine.`,
        count, density: null,
        examples: [
          scaffold.documented_function_share != null ? `documented functions ${scaffold.documented_function_share}` : "",
          scaffold.type_hint_share != null ? `hinted functions ${scaffold.type_hint_share}` : "",
        ].filter(Boolean).slice(0, 3),
      });
    }
    if (scaffold.debug_comment_count || scaffold.commented_code_lines || scaffold.todo_count) {
      const count = scaffold.debug_comment_count + scaffold.commented_code_lines + scaffold.todo_count;
      rows.push({
        key: "debug_residue", kind: "code", label: "Debug residue",
        anchor: "Code structure",
        note: `${scaffold.debug_comment_count} commented debug line(s), ${scaffold.commented_code_lines} commented-out code line(s), ${scaffold.todo_count} TODO/FIXME. Leftovers are a human habit.`,
        count, density: null, examples: scaffold.debug_examples.slice(0, 3),
      });
    }
    if (scaffold.breakpoint_count) {
      rows.push({
        key: "breakpoints", kind: "code", label: "Breakpoints left in",
        anchor: "Code structure",
        note: `${scaffold.breakpoint_count} pdb/breakpoint call(s) shipped in the file.`,
        count: scaffold.breakpoint_count, density: null,
        examples: ["pdb.set_trace / breakpoint()"],
      });
    }
    return rows;
  }

  const CODE_STDLIB = new Set([
    "sys", "os", "re", "math", "random", "time", "datetime", "collections",
    "itertools", "functools", "heapq", "bisect", "string", "typing", "copy",
    "decimal", "fractions", "statistics", "json", "csv", "io", "pathlib",
    "subprocess", "threading", "queue", "unittest", "pytest", "abc", "enum",
    "dataclasses", "logging", "warnings", "traceback", "inspect", "operator",
  ]);

  function surfaceTells(text, words) {
    const wordCount = Math.max(1, (words || text.match(/[A-Za-z][A-Za-z'-]*/g) || []).length);
    const perHundred = 100 / wordCount;
    const sentences = Math.max(1, splitSentences(text).length);
    const found = [];

    for (const [key, spec] of Object.entries(TELL_LEXICONS)) {
      let total = 0;
      const examples = [];
      for (const phrase of spec.phrases) {
        const hits = (text.match(new RegExp(phraseSource(phrase), "gi")) || []).length;
        if (hits) {
          total += hits;
          if (!examples.includes(phrase)) examples.push(phrase);
        }
      }
      if (total) {
        found.push({
          key, kind: "style", label: spec.label, anchor: spec.anchor, note: spec.note,
          count: total, density: round(total * perHundred, 3), examples: examples.slice(0, 3),
        });
      }
    }

    for (const [key, spec] of Object.entries(TELL_PATTERNS)) {
      const count = spec.sources.reduce((sum, s) => sum + countMatches(text, s), 0);
      if (!count) continue;
      const density = spec.unit === "per_sentence" ? count / sentences : count * perHundred;
      found.push({
        key, kind: "style", label: spec.label, anchor: spec.anchor, note: spec.note,
        count, density: round(density, 3), examples: snippets(text, spec.sources, 3),
      });
    }

    for (const family of humanSignals(text).families) {
      found.push({ ...family, kind: "human" });
    }

    for (const artifact of artifactFlags(text)) {
      found.push({ ...artifact, kind: "artifact" });
    }

    const markup = {
      markdown_marks: (text.match(MARKDOWN_RE) || []).length,
      emoji: (text.match(EMOJI_RE) || []).length,
      curly_quotes: (text.match(CURLY_QUOTE_RE) || []).length,
      em_dashes: (text.match(EM_DASH_RE) || []).length,
    };
    if (Object.values(markup).some(Boolean)) {
      found.push({
        key: "markup", kind: "format", label: "Markup and typography", anchor: "Markup irregularities",
        note: "Formatting artefacts a chat window leaves behind.",
        count: Object.values(markup).reduce((a, b) => a + b, 0),
        density: null,
        examples: Object.entries(markup).filter(([, v]) => v).map(([k, v]) => `${k.replace(/_/g, " ")} ×${v}`),
      });
    }

    found.sort((a, b) =>
      (a.kind === "artifact" ? 0 : 1) - (b.kind === "artifact" ? 0 : 1) ||
      b.count - a.count || a.key.localeCompare(b.key));
    return found;
  }

  function essayFeatures(text) {
    const sentences = splitSentences(text);
    const words = (text.match(/[A-Za-z][A-Za-z'-]*/g) || []).map((w) => w.toLowerCase());
    const n = words.length || 1;
    const lengths = sentences.map((s) => (s.match(/[A-Za-z][A-Za-z'-]*/g) || []).length);
    const mean = lengths.length ? lengths.reduce((a, b) => a + b, 0) / lengths.length : 0;
    const variance = lengths.length
      ? lengths.reduce((a, b) => a + (b - mean) ** 2, 0) / lengths.length
      : 0;
    const counts = new Map();
    words.forEach((w) => counts.set(w, (counts.get(w) || 0) + 1));
    const hapax = Array.from(counts.values()).filter((c) => c === 1).length;
    const punct = (text.match(/[^\w\s]/g) || []).length;
    const buzz = buzzwordHits(text).reduce((a, h) => a + h.count * h.weight, 0);

    return {
      sentence_count: sentences.length,
      avg_sentence_length: mean,
      burstiness_std: Math.sqrt(variance),
      type_token_ratio: counts.size / n,
      hapax_legomena_ratio: hapax / n,
      avg_word_length: words.length ? words.reduce((a, w) => a + w.length, 0) / words.length : 0,
      punctuation_density: punct / Math.max(1, text.length),
      ai_buzzword_score: buzz / Math.max(1, n / 100),
      ...lexicalProfile(text, words),
    };
  }

  /* Four line statistics — the same contract as src/code_features.py.
     No parser is involved on either side, so the fallback cannot claim an AST
     signal the trained model does not have. */
  function codeFeatures(code) {
    // Python's str.splitlines() drops the empty tail a trailing newline would
    // otherwise produce; matching it keeps blank_line_ratio identical to the
    // backend's count instead of one line short in the denominator.
    const lines = (code || "").split(/\r\n|\r|\n/);
    if (lines.length && lines[lines.length - 1] === "") lines.pop();
    const nonEmpty = lines.filter((l) => l.trim());
    const blank = lines.length - nonEmpty.length;
    const commentLines = nonEmpty.filter((l) => /^\s*(#|\/\/|\/\*|\*|<!--)/.test(l)).length;
    const codeLines = Math.max(1, nonEmpty.length - commentLines);

    const indents = nonEmpty.map((l) => l.length - l.trimStart().length);
    const indented = indents.filter((i) => i > 0);
    let consistent = 1;
    if (indents.length >= 3 && indented.length) {
      const steps = [];
      for (let i = 1; i < indents.length; i++) {
        if (indents[i] > indents[i - 1]) steps.push(indents[i] - indents[i - 1]);
      }
      let step = 4;
      if (steps.length) {
        const tally = new Map();
        steps.forEach((s) => tally.set(s, (tally.get(s) || 0) + 1));
        const modal = Array.from(tally.entries()).sort((a, b) => b[1] - a[1])[0][0];
        step = [2, 3, 4, 8].includes(modal) ? modal : 4;
      }
      consistent = indented.filter((i) => i % step === 0).length / indented.length;
    }

    return {
      comment_to_code_ratio: Math.min(commentLines / codeLines, 5),
      avg_line_length: nonEmpty.length
        ? nonEmpty.reduce((a, l) => a + l.length, 0) / nonEmpty.length
        : 0,
      blank_line_ratio: blank / Math.max(1, lines.length),
      indentation_consistency: consistent,
    };
  }

  /* ───────────────── Phase 5: coach hints + factual anchor diff ─────────────
     Mirrors src/coach.py. The coach reads only already-computed segments and
     surface tells; it never accepts or returns a score, so a suggestion cannot
     feed back into ai_probability. */
  const COACH_NOTE =
    "Pattern index, not a probability of authorship. Rewrite hints are reading " +
    "suggestions only; they never feed back into the detector score, and this " +
    "tool does not claim a revised draft will pass any check.";
  const COACH_DISCLAIMER = "Pattern index, not a probability of authorship.";
  const COACH_FLAG_AT = 0.8;
  const COACH_MAX_SENTENCES = 12;

  const COACH_HINTS = {
    ai_vocab_2023: [
      "Swap the showy word for the plain word you would say aloud (for example, 'show' instead of 'underscore').",
      "Keep it only if it is the exact word you mean; otherwise cut it.",
    ],
    ai_vocab_2024: [
      "Use the everyday verb or noun instead of the buzzword (for example, 'use' instead of 'leverage').",
      "If the sentence still means the same without the word, delete it.",
    ],
    ai_vocab_2025: [
      "Say plainly what is happening instead of using 'enhance', 'highlight' or 'showcase'.",
      "Name the specific effect or reader takeaway.",
    ],
    ai_vocab_2026: [
      "Ask whether the word carries information here; if not, replace it with a simpler verb.",
      "Read the sentence aloud and use the word you would actually speak.",
    ],
    copula_avoidance: [
      "Replace 'serves as', 'acts as' or 'represents' with plain 'is' or 'are' where that is what you mean.",
      "Put the subject and what it is in the same short clause.",
    ],
    vague_attribution: [
      "Name the specific study, author or source, or state the point as your own view.",
      "If you cannot name the source, drop the 'experts say' style claim.",
    ],
    formulaic_framing: [
      "Delete the opener ('It is important to note that…', 'When it comes to…') and start with the claim.",
      "Use plain 'in' or 'about' instead of 'in the realm of' or 'in today's…'.",
    ],
    negative_parallelism: [
      "Say the positive claim directly instead of 'not only X but also Y'.",
      "If the contrast matters, name both sides with concrete details.",
    ],
    participial_tail: [
      "Turn the closing '-ing' clause into its own sentence with a subject and verb.",
      "If the tail only adds praise ('highlighting the importance'), cut it.",
    ],
    rule_of_three: [
      "Cut the list to the one or two items you can actually support.",
      "If all three matter, give each one its own sentence with evidence.",
      "Check whether the third item is there only for rhythm.",
    ],
    chatbot_preamble: [
      "Remove the chat wrapper; start the essay with its own first sentence.",
      "Keep only text that belongs to the submitted draft.",
    ],
    hedging_disclaimer: [
      "Delete the source-availability disclaimer from the essay body.",
      "If a limitation matters, state it as a normal sentence about your evidence.",
    ],
    source_tracking: [
      "Remove the tracking parameter from the link and cite the source normally.",
      "Check that the link points to the source itself, not a chat share link.",
    ],
    template_slot: [
      "Replace the fill-in-the-blank placeholder with your actual topic or detail.",
      "Read for any other placeholders you still need to fill in.",
    ],
    markup: [
      "Keep essays as plain paragraphs: remove chat-style markdown marks and stray chat typography.",
      "Check that quotes and dashes are the ones you intended.",
    ],
    zero_width: [
      "Remove the invisible zero-width characters; a clean paste should have none inside words.",
      "Paste through a plain-text editor once and re-check the fingerprint.",
    ],
    nbsp: [
      "Replace non-breaking spaces with ordinary spaces so the sentence wraps naturally.",
      "Check that double spaces were not introduced while cleaning the paste.",
    ],
    smart_quotes: [
      "Use straight quotes and dashes if that is your style; otherwise keep them consistent.",
      "Remember smart quotes alone are common in Word and web exports, not proof of anything.",
    ],
  };
  const COACH_GENERIC_HINTS = [
    "Read the sentence aloud and say the same idea as if you were explaining it to a classmate.",
    "Replace an abstract noun with a concrete example, name or number you can support.",
    "Split the sentence at each new idea so each one has a clear subject and verb.",
  ];

  const COACH_SAFE_EDITS = [
    ["remove filler opener", /^\s*(?:It is important to note that|It's important to note that|It is worth noting that|It's worth noting that|Notably,)\s+/i, ""],
    ["replace 'in the realm of' with 'in'", /\bin the realm of\b/i, "in"],
    ["replace 'when it comes to' with 'about'", /\bwhen it comes to\b/i, "about"],
    ["replace \"In today's world,\" with \"Today,\"", /^\s*In today's world,\s*/i, "Today, "],
    ["replace 'In conclusion,' with 'In short,'", /^\s*In conclusion,\s*/i, "In short, "],
    ["replace 'serves as' with 'is'", /\bserves as\b/i, "is"],
    ["replace 'acts as' with 'is'", /\bacts as\b/i, "is"],
    ["replace 'stands as' with 'is'", /\bstands as\b/i, "is"],
  ];

  const COACH_NUMBER_RE = /(?<![A-Za-z])(?:\$?\d[\d,]*(?:\.\d+)?%?)(?![A-Za-z])/g;
  const COACH_NUMBER_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "twenty", "thirty", "forty", "fifty", "hundred", "thousand",
    "million", "billion", "first", "second", "third", "half", "double", "twice",
  ].sort((a, b) => b.length - a.length);
  const COACH_NUM_WORD_RE = new RegExp(`\\b(?:${COACH_NUMBER_WORDS.join("|")})\\b`, "gi");
  const COACH_CITATION_RES = [
    /\[[0-9]+\]/g,
    /\([A-Z][A-Za-z.'-]+(?:\s+(?:et al\.?|and\s+[A-Z][A-Za-z.'-]+))?,\s*\d{4}[a-z]?\)/g,
    /\bdoi:\S+/gi,
  ];
  const COACH_URL_RE = /https?:\/\/[^\s)]+/g;
  const COACH_NEGATION_RE =
    /\b(?:not|no|never|none|neither|nor|without|hardly|barely|rarely|scarcely)\b|\b\w+n't\b/gi;

  function coachNumbers(text) {
    const found = [];
    for (const match of String(text || "").matchAll(COACH_NUMBER_RE)) {
      found.push(match[0].toLowerCase());
    }
    for (const match of String(text || "").matchAll(COACH_NUM_WORD_RE)) {
      found.push(match[0].toLowerCase());
    }
    return found;
  }
  function coachCitations(text) {
    const found = [];
    for (const pattern of COACH_CITATION_RES) {
      for (const match of String(text || "").matchAll(pattern)) found.push(match[0]);
    }
    return found;
  }
  function coachNegations(text) {
    return Array.from(String(text || "").matchAll(COACH_NEGATION_RE), (m) => m[0].toLowerCase());
  }
  function coachCounts(list) {
    const map = new Map();
    list.forEach((item) => map.set(item, (map.get(item) || 0) + 1));
    return map;
  }
  function coachCounterDiff(a, b) {
    const ma = coachCounts(a), mb = coachCounts(b);
    const removed = [], added = [];
    ma.forEach((count, item) => {
      const extra = count - (mb.get(item) || 0);
      for (let i = 0; i < extra; i += 1) removed.push(item);
    });
    mb.forEach((count, item) => {
      const extra = count - (ma.get(item) || 0);
      for (let i = 0; i < extra; i += 1) added.push(item);
    });
    return { removed, added };
  }
  function coachPairs(text, open, close) {
    let depth = 0;
    for (const ch of String(text || "")) {
      if (ch === open) depth += 1;
      else if (ch === close) {
        depth -= 1;
        if (depth < 0) return false;
      }
    }
    return depth === 0;
  }
  function coachBalanced(text) {
    const count = (token) => String(text || "").split(token).length - 1;
    return {
      square_brackets: coachPairs(text, "[", "]"),
      parentheses: coachPairs(text, "(", ")"),
      curly_braces: coachPairs(text, "{", "}"),
      markdown_bold: count("**") % 2 === 0,
      backticks: count("`") % 2 === 0,
      dollar_math: count("$") % 2 === 0,
    };
  }
  function anchorDiff(original, revised) {
    original = String(original || "");
    revised = String(revised || "");
    const warnings = [];
    const originalNumbers = coachNumbers(original);
    const revisedNumbers = coachNumbers(revised);
    let diff = coachCounterDiff(originalNumbers, revisedNumbers);
    if (diff.removed.length || diff.added.length) {
      if (diff.removed.length) warnings.push("number(s) removed or changed: " + diff.removed.slice(0, 5).join(", "));
      if (diff.added.length) warnings.push("number(s) added or changed: " + diff.added.slice(0, 5).join(", "));
    }
    const originalCitations = coachCitations(original);
    const revisedCitations = coachCitations(revised);
    diff = coachCounterDiff(originalCitations, revisedCitations);
    if (diff.removed.length || diff.added.length) {
      if (diff.removed.length) warnings.push("citation(s) dropped or changed: " + diff.removed.slice(0, 5).join(", "));
      if (diff.added.length) warnings.push("citation(s) added: " + diff.added.slice(0, 5).join(", "));
    }
    const originalNegations = coachNegations(original);
    const revisedNegations = coachNegations(revised);
    diff = coachCounterDiff(originalNegations, revisedNegations);
    if (diff.removed.length || diff.added.length) {
      warnings.push(
        "negation changed: original had " + (originalNegations.length ? originalNegations.slice(0, 4).join(", ") : "none") +
        "; rewrite has " + (revisedNegations.length ? revisedNegations.slice(0, 4).join(", ") : "none")
      );
    }
    const originalLinks = coachCounts(original.match(COACH_URL_RE) || []);
    const revisedLinks = coachCounts(revised.match(COACH_URL_RE) || []);
    const linkDiff = coachCounterDiff(
      Array.from(originalLinks.entries()).flatMap(([url, count]) => Array(count).fill(url)),
      Array.from(revisedLinks.entries()).flatMap(([url, count]) => Array(count).fill(url))
    );
    if (linkDiff.removed.length) warnings.push("formatting: URL(s) removed or changed: " + linkDiff.removed.slice(0, 3).join(", "));
    if (linkDiff.added.length) warnings.push("formatting: URL(s) added: " + linkDiff.added.slice(0, 3).join(", "));
    const originalBalance = coachBalanced(original);
    const revisedBalance = coachBalanced(revised);
    const broken = Object.keys(revisedBalance).filter((name) => !revisedBalance[name] && originalBalance[name]);
    if (broken.length) warnings.push("formatting: unbalanced delimiter(s) in rewrite: " + broken.join(", "));
    return {
      ok: warnings.length === 0,
      warnings,
      anchors: {
        numbers: { original: originalNumbers, revised: revisedNumbers },
        citations: { original: originalCitations, revised: revisedCitations },
        negation: { original: originalNegations, revised: revisedNegations },
        formatting: {
          original_ok: Object.values(originalBalance).every(Boolean),
          revised_ok: Object.values(revisedBalance).every(Boolean),
        },
      },
    };
  }

  function coachHintsFor(tell) {
    const key = String(tell.key || "");
    let hints = COACH_HINTS[key] || [];
    if (!hints.length) hints = tell.kind === "format" ? COACH_HINTS.markup : COACH_GENERIC_HINTS;
    return Array.from(new Set(hints)).slice(0, 3);
  }
  function coachSafeEdits(sentence) {
    const edits = [];
    for (const [label, pattern, replacement] of COACH_SAFE_EDITS) {
      let candidate = sentence.replace(pattern, replacement).replace(/ {2,}/g, " ").trim();
      if (candidate && candidate[0] === candidate[0].toLowerCase() && sentence.trimStart()[0] === sentence.trimStart()[0].toUpperCase() && /[a-z]/.test(candidate[0])) {
        candidate = candidate[0].toUpperCase() + candidate.slice(1);
      }
      if (!candidate || candidate === sentence) continue;
      edits.push({
        label, original: sentence, revised: candidate,
        anchor_diff: anchorDiff(sentence, candidate),
      });
      if (edits.length >= 2) break;
    }
    return edits;
  }
  function coachReport(result) {
    result = result || {};
    const mode = result.mode || "essay";
    const segments = result.segments || [];
    const flagged = [];
    const eligible = [];
    if (mode === "essay") {
      for (const segment of segments) {
        if (!segment || typeof segment !== "object") continue;
        if (segment.is_prose === false) continue;
        if (segment.type === "line") continue;
        const prob = Number(segment.ai_probability || 0);
        if (!Number.isFinite(prob) || prob + 1e-9 < COACH_FLAG_AT) continue;
        const sentence = String(segment.text || "").trim();
        if (!sentence) continue;
        eligible.push(segment);
      }
    }
    const flaggedTotal = eligible.length;
    if (mode === "essay") {
      for (const segment of eligible.slice(0, COACH_MAX_SENTENCES)) {
        const prob = Number(segment.ai_probability || 0);
        const sentence = String(segment.text || "").trim();
        const tells = [];
        for (const tell of surfaceTells(sentence)) {
          if (tell.kind === "human") continue;
          if (!["style", "artifact", "format"].includes(tell.kind)) continue;
          tells.push({
            key: tell.key, kind: tell.kind, label: tell.label,
            count: Number(tell.count || 0),
            examples: (tell.examples || []).slice(0, 2),
            hints: coachHintsFor(tell),
          });
        }
        let hints = [];
        tells.forEach((tell) => { hints = hints.concat(tell.hints); });
        if (!hints.length) hints = COACH_GENERIC_HINTS.slice();
        hints = Array.from(new Set(hints)).slice(0, 3);
        flagged.push({
          index: segment.index, text: sentence,
          ai_probability: round(prob, 4),
          tells, hints,
          suggested_edits: coachSafeEdits(sentence),
        });
      }
    }
    let summary;
    if (mode !== "essay") {
      summary = "Coach hints are written for essay prose; code lines are not rewritten.";
    } else if (flaggedTotal > flagged.length) {
      summary = `Showing ${flagged.length} of ${flaggedTotal} flagged prose sentence(s) at ${Math.round(COACH_FLAG_AT * 100)}%+ — hints are patterns to review, not a score of the draft.`;
    } else {
      summary = `${flagged.length} flagged prose sentence(s) at ${Math.round(COACH_FLAG_AT * 100)}%+ — hints are patterns to review, not a score of the draft.`;
    }
    return {
      note: COACH_NOTE, disclaimer: COACH_DISCLAIMER,
      scope: mode === "essay" ? "essay" : "code",
      flag_at: COACH_FLAG_AT, score_independent: true,
      count: flagged.length, flagged_total: flaggedTotal,
      flagged_sentences: flagged, summary,
    };
  }

  async function offlineAnalyze(text, mode) {
    const rawText = String(text || "");
    const normalized = normalizeForScoring(rawText);
    const scoringText = normalized.text;
    const normalization = normalized.record;
    const detected = mode === "auto" ? detectMode(scoringText, null).mode : mode;
    const features = detected === "code" ? codeFeatures(scoringText) : essayFeatures(scoringText);
    const ref = REFERENCE[detected];
    const names = Object.keys(ref.weights);

    let logit = -0.35;
    const rows = [];
    for (const name of names) {
      const value = features[name] ?? 0;
      const human = ref.human[name] ?? 0;
      const ai = ref.ai[name] ?? 1;
      const spread = Math.abs(ai - human) || Math.abs(human) * 0.2 + 1;
      const normalized = clamp((value - human) / spread, -3, 3);
      const contribution = ref.weights[name] * normalized;
      logit += contribution;
      rows.push({
        key: name,
        label: FEATURE_LABELS[name] || name,
        value: round(value, 3),
        human_mean: human,
        ai_mean: ai,
        contribution: round(contribution, 3),
        share: 0,
        direction: contribution >= 0 ? "ai" : "human",
        reason: REASON_TEXT[name] || name,
      });
    }
    let prob = 1 / (1 + Math.exp(-logit));
    prob = clamp(prob, 0.02, 0.98);

    // Same bounded relief the API applies: below the high band, no paste
    // artifacts, at most maxAbsolute points. Raw stays visible in the payload.
    const relief = detected === "essay"
      ? humanSignals(scoringText)
      : { total: 0, per_100_words: 0, boost: 0, relative_drop: 0, families: [] };
    const artifacts = detected === "essay" ? artifactFlags(scoringText) : [];
    const modelProb = prob;
    let adjusted = prob;
    if (detected === "essay" && !artifacts.length && prob < 0.8) {
      adjusted = Math.max(prob * (1 - relief.relative_drop), prob - HUMAN_RELIEF.maxAbsolute);
    }
    const preOverride = adjusted;
    const formulaic = detected === "essay" ? formulaicSignals(scoringText) : {};
    let formulaicOverride = null;
    if (detected === "essay") {
      const appliedOverride = applyFormulaicOverride(adjusted, formulaic);
      adjusted = appliedOverride.probability;
      formulaicOverride = appliedOverride.block;
    }
    prob = adjusted;

    const totalAbs = rows.reduce((a, r) => a + Math.abs(r.contribution), 0) || 1;
    rows.forEach((r) => { r.share = round(Math.abs(r.contribution) / totalAbs, 4); });
    rows.sort((a, b) => b.share - a.share);

    const segments = buildOfflineSegments(scoringText, detected, prob);
    const high = segments.filter((s) => s.label === "ai-high").length;
    const medium = segments.filter((s) => s.label === "ai-medium").length;
    const proseSegments = segments.filter((s) => s.is_prose !== false);
    const flaggedProse = proseSegments.filter((s) => s.ai_probability >= SEGMENT_FLAG_AT - 1e-9).length;
    const proseRule = segmentRule(flaggedProse, proseSegments.length);
    const proseSource = String(scoringText || "").replace(F_URL, " ").replace(F_IMAGE, " ");
    const essayWords = (proseSource.match(/[A-Za-z][A-Za-z'-]*/g) || []).length;
    const codeLines = String(scoringText || "").split(/\r\n?|\n/).filter((line) => line.trim()).length;
    const wordCount = detected === "essay" ? essayWords : scoringText.split(/\s+/).filter(Boolean).length;
    const reliable = detected === "essay"
      ? essayWords >= RELIABLE_ESSAY_WORDS
      : codeLines >= RELIABLE_CODE_LINES;

    // Evidence mirrors: same numbers the API returns, so the panel cannot
    // disagree with the exported report about what was observed. Forensics,
    // surface tells, provenance and compression describe the original
    // submission (rawText); code readings score the normalized text.
    const forensics = detected === "essay" ? forensicSignals(rawText) : null;
    const codeReadings = detected === "code" ? codeSignals(scoringText) : null;
    const tells = detected === "essay"
      ? [
          ...surfaceTells(rawText, (rawText.match(/[A-Za-z][A-Za-z'-]*/g) || [])),
          ...forensicTells(rawText, forensics),
        ]
      : (codeReadings ? codeTells(scoringText, codeReadings) : []);

    const offlineResult = {
      submission_id: Math.random().toString(16).slice(2, 14),
      sha256: null,
      sha256_normalized: null,
      normalization,
      timestamp: new Date().toISOString(),
      engine: "offline-heuristic",
      mode: detected,
      routing: detectMode(scoringText, null),
      verdict: {
        label: verdictLabel(prob),
        risk: prob >= 0.8 ? "high" : prob >= 0.65 ? "medium" : "low",
        color: toneFor(prob),
        ai_probability: round(prob, 4),
        ai_percent: round(prob * 100, 2),
        model_probability: round(modelProb, 4),
        model_percent: round(modelProb * 100, 2),
        pre_override_probability: round(preOverride, 4),
        pre_override_percent: round(preOverride * 100, 2),
        human_relief: {
          applied_points: round((modelProb - adjusted) * 100, 2),
          relative_drop: relief.relative_drop,
          hits: relief.total,
          per_100_words: relief.per_100_words,
          families: relief.families.map((f) => f.key),
          max_points: HUMAN_RELIEF.maxAbsolute * 100,
          blocked_by_artifacts: artifacts.length > 0,
        },
        formulaic: formulaicOverride,
        confidence: round(Math.abs(prob - 0.5) * 200, 2),
        confidence_kind: "margin",
        margin: round(Math.abs(prob - 0.5) * 200, 2),
        model_agreement: {
          available: false, votes_ai: 0, votes_human: 0, total: 0,
          disagree: false, spread: null,
        },
        band_override: null,
        report_percent: proseRule.report_percent,
        flagged_percent: proseRule.flagged_percent,
        band: proseRule.band,
        reliable,
        words: wordCount,
        prose_sentences: proseSegments.length,
        total_sentences: segments.length,
      },
      models: [],
      features: rows,
      tells,
      forensics,
      code_signals: codeReadings,
      formulaic,
      provenance: invisibleScan(rawText),
      compression: await compressionMetrics(rawText),
      top_drivers: rows.slice(0, 4).map((r) => ({
        feature: r.label, reason: r.reason, share: r.share,
        direction: r.direction, value: r.value, human_mean: r.human_mean, ai_mean: r.ai_mean,
      })),
      segments,
      segment_summary: {
        total: segments.length, ai_high: high, ai_medium: medium,
        human_safe: segments.length - high - medium,
        flagged_ratio: round((high + medium * 0.5) / Math.max(1, segments.length), 4),
        prose: proseRule.prose,
        non_prose: segments.length - proseRule.prose,
        flagged_prose: proseRule.flagged_prose,
        flagged_percent: proseRule.flagged_percent,
        report_percent: proseRule.report_percent,
        band: proseRule.band,
        flag_at: proseRule.flag_at,
        doc_rule_percent: proseRule.doc_rule_percent,
      },
      telemetry: {
        elapsed_ms: 0, chars: rawText.length, words: rawText.split(/\s+/).filter(Boolean).length,
        lines: rawText.split("\n").length, normalized_chars: scoringText.length,
        sentences: detected === "essay" ? splitSentences(scoringText).length : scoringText.split("\n").length,
        models_evaluated: 0, feature_dim: Object.keys(features).length, selected_terms: [],
      },
      model_context: { training_rows: null, trained_at: null, best_model: null, dataset_rows: null },
    };
    /* Coach is attached after the score is final; it reads only segments and
       surface tells and never touches ai_probability. */
    offlineResult.coach = coachReport(offlineResult);
    return offlineResult;
  }

  const REASON_TEXT = {
    ai_buzzword_score: "LLM buzzword density",
    burstiness_std: "uniform sentence rhythm (low burstiness)",
    type_token_ratio: "low lexical diversity",
    hapax_legomena_ratio: "few one-off word choices",
    avg_sentence_length: "long, evenly sized sentences",
    sentence_count: "unusual sentence count",
    avg_word_length: "polysyllabic vocabulary",
    punctuation_density: "regular punctuation spacing",
    avg_syllables_per_word: "heavier syllables per word",
    polysyllable_ratio: "dense polysyllabic vocabulary",
    flesch_reading_ease: "harder reading level",
    function_word_ratio: "thin grammatical scaffolding",
    pronoun_ratio: "sparse pronoun reference",
    auxiliary_ratio: "few auxiliaries carrying tense",
    coord_conjunction_ratio: "conjunction-driven clause linking",
    preposition_ratio: "prepositional phrasing",
    comment_to_code_ratio: "comment-heavy structure",
    avg_line_length: "long horizontal lines",
    blank_line_ratio: "uniform blank-line spacing",
    indentation_consistency: "rigid indent alignment",
  };

  function logitOf(p) {
    const q = clamp(p, 0.001, 0.999);
    return Math.log(q / (1 - q));
  }

  function sigmoidOf(z) {
    return 1 / (1 + Math.exp(-z));
  }

  const SEGMENT_FLAG_AT = 0.80;
  const SEGMENT_HUMAN_MAX = 0.65;
  const SEGMENT_DOC_RULE = 0.20;
  const SEGMENT_WINDOW = 3;
  const RELIABLE_ESSAY_WORDS = 300;
  const RELIABLE_CODE_LINES = 12;
  const NON_PROSE_LINE = /^\s{0,8}(?:[-*+\u2022\u00b7]\s+|\d{1,3}[.)\]:]\s+|#{1,6}\s+|\||>|```|<[a-zA-Z][^>]*>)/;

  /* Guide §5.4, mirrored in the browser: bullets, headings, tables, quotes,
     fences, HTML, fragments under five words and inline-code lines never
     enter the prose denominator. */
  function isProseUnit(sentence) {
    const s = String(sentence || "");
    if (!s.trim()) return false;
    if (NON_PROSE_LINE.test(s)) return false;
    if (fWords(s).length < 5) return false;
    if ((s.match(/`/g) || []).length >= 2 || (s.match(/{/g) || []).length >= 2) return false;
    return true;
  }

  function lineBlockKind(line) {
    if (/^\s*```/.test(line)) return "fence";
    if (/^\s{0,8}[-*+\u2022\u00b7]\s+\S/.test(line)) return "bullet";
    if (/^\s{0,8}\d{1,3}[.)\]:]\s+\S/.test(line)) return "list_item";
    if (/^\s{0,3}#{1,6}\s+/.test(line)) return "heading";
    if (/^\s*\|/.test(line)) return "table";
    if (/^\s*>/.test(line)) return "quote";
    if (/^\s*<[a-zA-Z][^>]*>/.test(line)) return "html";
    return null;
  }

  /* Mirrors src/segment_model.py::segment_units: block lines stay their own
     non-prose units, paragraphs are buffered and split into sentences. */
  function segmentUnits(text) {
    const units = [];
    let buffer = [];
    let inFence = false;
    const flush = () => {
      if (!buffer.length) return;
      const paragraph = buffer.join(" ");
      buffer = [];
      splitSentences(paragraph).forEach((sentence) => units.push({
        text: sentence, kind: "sentence", is_prose: isProseUnit(sentence),
      }));
    };
    String(text || "").replace(/\r\n?/g, "\n").split("\n").forEach((raw) => {
      const stripped = raw.trim();
      if (!stripped) { flush(); return; }
      if (/^```/.test(stripped)) {
        flush();
        inFence = !inFence;
        units.push({ text: stripped, kind: "fence", is_prose: false });
        return;
      }
      if (inFence) {
        units.push({ text: stripped, kind: "code", is_prose: false });
        return;
      }
      const kind = lineBlockKind(stripped);
      if (kind) {
        flush();
        units.push({ text: stripped, kind, is_prose: false });
        return;
      }
      buffer.push(stripped);
    });
    flush();
    return units;
  }

  function segmentLabel(prob) {
    if (prob >= SEGMENT_FLAG_AT) return "ai-high";
    if (prob >= SEGMENT_HUMAN_MAX) return "ai-medium";
    return "human-safe";
  }

  /* Guide §5.2: numeric report percent only at or above the 20% rule. */
  function segmentRule(flagged, prose) {
    if (!prose) {
      return {
        flagged_prose: 0, prose: 0, flagged_percent: null, report_percent: null,
        band: "inconclusive", flag_at: SEGMENT_FLAG_AT,
        doc_rule_percent: SEGMENT_DOC_RULE * 100,
      };
    }
    const pct = round((100 * flagged) / prose, 2);
    const numeric = pct >= SEGMENT_DOC_RULE * 100 - 1e-9;
    return {
      flagged_prose: flagged, prose, flagged_percent: pct,
      report_percent: numeric ? pct : null,
      band: numeric ? "ai" : "inconclusive",
      flag_at: SEGMENT_FLAG_AT, doc_rule_percent: SEGMENT_DOC_RULE * 100,
    };
  }

  function buildOfflineSegments(text, mode, docProb) {
    const rows = [];
    if (mode === "essay") {
      const units = segmentUnits(text).slice(0, 400);
      const mean = (a) => a.reduce((s, v) => s + v, 0) / (a.length || 1);
      const sd = (a) => {
        const m = mean(a);
        return Math.sqrt(mean(a.map((v) => (v - m) * (v - m)))) || 1;
      };
      const scored = [];
      units.forEach((unit, i) => {
        if (!unit.is_prose) {
          rows.push({
            index: i, type: "sentence", kind: unit.kind, text: unit.text,
            local: clamp(docProb, 0.001, 0.999),
            reason: `non-prose (${unit.kind}) — excluded from the prose denominator`,
            drivers: [], buzzwords: buzzwordHits(unit.text).slice(0, 3).map((h) => h.term),
            is_prose: false,
          });
          return;
        }
        // The displayed sentence keeps its enumerator (the highlighter matches
        // source offsets); the features read it without the number.
        const f = essayFeatures(stripLineMarkers(unit.text));
        scored.push({ unit, index: i, f, hits: buzzwordHits(unit.text) });
      });
      const lens = scored.map((u) => u.f.avg_sentence_length || 0);
      const ttrs = scored.map((u) => (u.f.type_token_ratio ?? 1));
      const lm = mean(lens), ls = sd(lens), tm = mean(ttrs), ts = sd(ttrs);

      scored.forEach((u, pos) => {
        const drivers = [];
        if (u.hits.length) drivers.push(`LLM buzzwords (${u.hits.slice(0, 2).map((h) => h.term).join(", ")})`);
        if (lens[pos] > 24) drivers.push("long single sentence");
        if (ttrs[pos] < 0.55) drivers.push("narrow vocabulary");
        /* local score = standardised stylometry + cue hits, squashed.
           Every term is measured from this document, nothing invented. */
        const local = sigmoidOf(
          0.85 * ((lens[pos] - lm) / ls) +
          0.6 * (-(ttrs[pos] - tm) / ts) +
          u.hits.length * 0.85
        );
        rows.push({
          index: u.index, type: "sentence", kind: "sentence", text: u.unit.text,
          local: clamp(local, 0.06, 0.94),
          reason: drivers.join(" + ") || "statistically unremarkable",
          drivers, buzzwords: u.hits.slice(0, 3).map((h) => h.term),
          is_prose: true,
        });
      });

      /* Guide §5.1 Option A, mirrored: smooth over ±3 prose sentences, then
         shift every prose logit so the prose mean equals the document logit.
         Non-prose units stay at the document probability. */
      const proseRows = rows.filter((r) => r.is_prose);
      if (proseRows.length) {
        const smoothed = proseRows.map((_, pos) => {
          const lo = Math.max(0, pos - SEGMENT_WINDOW);
          const hi = Math.min(proseRows.length, pos + SEGMENT_WINDOW + 1);
          return mean(proseRows.slice(lo, hi).map((r) => r.local));
        });
        proseRows.forEach((r, i) => { r.local = smoothed[i]; });
        const meanZ = mean(proseRows.map((r) => logitOf(r.local)));
        const shift = logitOf(docProb) - meanZ;
        proseRows.forEach((r) => { r.local = sigmoidOf(logitOf(r.local) + shift); });
      }
      return rows
        .sort((a, b) => a.index - b.index)
        .slice(0, 400)
        .map((r) => ({
          index: r.index, type: r.type, kind: r.kind, text: r.text,
          ai_probability: round(r.is_prose ? r.local : docProb, 4),
          label: segmentLabel(r.is_prose ? r.local : docProb),
          reason: r.reason, drivers: r.drivers, buzzwords: r.buzzwords,
          is_prose: r.is_prose,
        }));
    }

    /* Same construction as the Python scan: score a nine-line window with the
       four measured line statistics, then let the document score set the level. */
    const units = [];
    text.split("\n").forEach((line, i) => {
      if (line.trim()) units.push({ index: i + 1, line });
    });
    const ref = REFERENCE.code;
    const names = Object.keys(ref.weights);
    const rowsRaw = units.map((unit, pos) => {
      const start = Math.max(0, pos - 4);
      const end = Math.min(units.length, pos + 5);
      const f = codeFeatures(units.slice(start, end).map((u) => u.line).join("\n"));
      let z = 0;
      const contribs = [];
      for (const name of names) {
        const human = ref.human[name] ?? 0;
        const ai = ref.ai[name] ?? 1;
        const spread = Math.abs(ai - human) || Math.abs(human) * 0.2 + 1;
        const contribution = ref.weights[name] * clamp((f[name] - human) / spread, -3, 3);
        z += contribution;
        contribs.push([name, contribution]);
      }
      const drivers = contribs
        .filter(([, c]) => Math.abs(c) > 0.25)
        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
        .slice(0, 2)
        .map(([n]) => REASON_TEXT[n] || n);
      return { index: unit.index, line: unit.line, z, drivers };
    });
    const meanZ = rowsRaw.reduce((s, k) => s + k.z, 0) / (rowsRaw.length || 1);
    const sdZ = Math.sqrt(
      rowsRaw.reduce((s, k) => s + (k.z - meanZ) * (k.z - meanZ), 0) / (rowsRaw.length || 1)
    ) || 1;
    rowsRaw.forEach((k) => {
      rows.push({
        index: k.index, type: "line", kind: "line", text: k.line,
        local: clamp(sigmoidOf((k.z - meanZ) / sdZ), 0.06, 0.94),
        reason: k.drivers.join(" + ") || "statistically unremarkable",
        drivers: k.drivers, buzzwords: k.drivers, is_prose: true,
      });
    });

    const capped = rows.slice(0, 120);
    if (!capped.length) return capped;

    /* Same alignment the Python head uses: shift every segment logit so the
       page mean equals the document logit. Ranking is local, the level is the
       document score — never an invented absolute number per sentence. */
    const docZ = logitOf(docProb);
    const segMeanZ = capped.reduce((sum, r) => sum + logitOf(r.local), 0) / capped.length;
    return capped.map((r) => {
      const p = sigmoidOf(docZ + logitOf(r.local) - segMeanZ);
      return {
        index: r.index, type: r.type, kind: r.kind, text: r.text,
        ai_probability: round(p, 4),
        label: segmentLabel(p),
        reason: r.reason, drivers: r.drivers, buzzwords: r.buzzwords,
        is_prose: true,
      };
    });
  }

  function verdictLabel(prob, result = null) {
    /* Phase 5: a split five-model vote is shown as "Not sure" without changing
       the probability. The backend sets the same override (MIXED / UNCERTAIN). */
    if (result && (result.verdict?.band_override === "model_disagreement" || result.verdict?.model_agreement?.disagree)) {
      return "Not sure";
    }
    if (prob < 0.65) return "Looks human";
    if (prob < 0.8) return "Not sure";
    return "Looks AI-written";
  }

  /* ────────────────────────────── backend health ───────────────────────────── */
  async function pingBackend() {
    const pill = $("#status-pill");
    pill.dataset.state = "checking";
    $(".status-label", pill).textContent = "Connecting…";
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), HEALTH_TIMEOUT);
      const res = await fetch(`${API}/health`, { signal: controller.signal, cache: "no-store" });
      clearTimeout(timer);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.backend = true;
      state.ready = !!data.ready;
      pill.dataset.state = data.ready ? "online" : "error";
      $(".status-label", pill).textContent = data.ready ? "Ready" : "Models not loaded";
      await loadMetrics();
      return true;
    } catch (_) {
      state.backend = false;
      state.ready = false;
      pill.dataset.state = "offline";
      $(".status-label", pill).textContent = "Browser mode";
      return false;
    }
  }

  async function loadMetrics() {
    try {
      const res = await fetch(`${API}/metrics`);
      if (!res.ok) throw new Error();
      state.metrics = await res.json();
      renderBenchmark();
      renderUnitCharts();
      renderSyllabus();
      renderColophon();
    } catch (_) {
      /* benchmark stays empty */
    }
    try {
      const res = await fetch(`${API}/compression-calibration`);
      if (res.ok) {
        state.compressionCalibration = await res.json();
        if (state.result) renderCompression(state.result.compression, state.result.mode);
      }
    } catch (_) {
      /* the calibration line is optional; the readings still render */
    }
    for (const [route, key] of [
      ["forensics-calibration", "forensicCalibration"],
      ["code-tell-calibration", "codeTellCalibration"],
      ["formulaic-calibration", "formulaicCalibration"],
    ]) {
      try {
        const res = await fetch(`${API}/${route}`);
        if (res.ok) state[key] = await res.json();
      } catch (_) {
        /* same: measured foot is optional */
      }
    }
    if (state.result) renderAdvanced(state.result);
  }

  /* Static copy of the measured AUCs for the Evidence jury tab, generated from
     models/*.json by tools/render_frontend_calibration.py. Works on the static
     deployment where the API calibration routes return 404. */
  async function loadStaticCalibration() {
    try {
      const res = await fetch("calibration.json", { cache: "no-store" });
      if (res.ok) {
        state.calibration = await res.json();
        if (state.result) renderJury(state.result);
      }
    } catch (_) {
      /* the jury still renders its counts and quotes without AUCs */
    }
  }

  // The colophon used to carry a hand-typed F1 from an older run. It now reads
  // the same evaluation report the benchmark tab does, so it cannot go stale.
  function renderColophon() {
    const el = $("#colophon-metrics");
    if (!el || !state.metrics) return;
    const bestF1 = (block) =>
      (block?.models || []).reduce((best, m) => (best == null || m.f1 > best ? m.f1 : best), null);
    const essay = bestF1(state.metrics.essay);
    const code = bestF1(state.metrics.code);
    if (essay == null || code == null) return;
    el.textContent = `On texts the models never saw — essay F1 ${essay.toFixed(3)} · code F1 ${code.toFixed(3)}`;
  }

  /* ────────────────────────────── scan flow ───────────────────────────── */
  const STEPS = [
    "Reading the text",
    "Measuring the writing style",
    "Comparing against 23,224 known texts",
    "Combining the five model votes",
  ];

  const OFFLINE_STEPS = [
    "Reading the text",
    "Measuring the writing style",
    "Scoring it in your browser",
    "Writing the result",
  ];

  function telemetryLine(label, status, timeText) {
    const box = $("#telemetry");
    let line = Array.from(box.children).find((el) => el.dataset.step === label);
    if (!line) {
      line = document.createElement("div");
      line.dataset.step = label;
      line.innerHTML = '<span class="tel-mark"></span><span class="tel-text"></span><span class="tel-time"></span>';
      $(".tel-text", line).textContent = label;
      box.appendChild(line);
    }
    line.className = `tel-line is-${status}`;
    if (status === "done") {
      $(".tel-mark", line).textContent = "✓";
    }
    $(".tel-time", line).textContent = timeText || "";
    return line;
  }

  /* Mirrors the API's prose floor: under 30 words (and not explicit code) the
     request is refused rather than scored. Exported for the parity harness. */
  function shortTextMessage(rawText, selectedMode) {
    const text = String(rawText || "").trim();
    const route = detectMode(text, null);
    const words = text.split(/\s+/).filter(Boolean).length;
    if (selectedMode !== "code" && words < MIN_ESSAY_WORDS && route.code_score < SHORT_TEXT_CODE_BYPASS) {
      return `Text too short for reliable analysis. Please enter at least ${MIN_ESSAY_WORDS} words.`;
    }
    return null;
  }

  async function runScan() {
    if (state.scanning) return;
    const text = $("#editor").value.trim();
    const shortMessage = shortTextMessage(text, state.mode);
    if (shortMessage) {
      toast(shortMessage, "error", 6000);
      clearResultView(shortMessage);
      $("#editor").focus();
      return;
    }
    if (text.length < 20) {
      toast("Paste at least 20 characters first.", "error");
      $("#editor").focus();
      return;
    }

    state.scanning = true;
    const btn = $("#scan-btn");
    btn.classList.add("is-busy");
    btn.querySelector("span").textContent = "Checking…";
    $("#telemetry").innerHTML = "";
    const sweep = $("#scan-sweep");
    const editorBox = $("#editor");
    if (sweep && editorBox) {
      /* the beam travels exactly one editor height — transform, never `top` */
      sweep.style.setProperty("--sweep", `${editorBox.clientHeight}px`);
      sweep.classList.add("is-active");
      sweep.classList.remove("is-settling");
    }

    const started = performance.now();
    const live = Boolean(state.backend && state.ready);
    const steps = live ? STEPS : OFFLINE_STEPS;
    const stepTimers = [];
    steps.forEach((step, i) => {
      stepTimers.push(setTimeout(() => {
        if (!state.scanning) return;
        if (i > 0) telemetryLine(steps[i - 1], "done");
        telemetryLine(step, "active");
      }, i * 300));
    });

    try {
      let result;
      if (state.backend && state.ready) {
        const res = await fetch(`${API}/analyze`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, mode: state.mode }),
        });
        if (!res.ok) {
          const detail = await res.json().catch(() => ({}));
          throw new Error(detail.detail || `Backend error ${res.status}`);
        }
        result = await res.json();
        result.engine = "python-ensemble";
      } else {
        await sleep(320); // let the scan sweep finish at least one pass
        result = await offlineAnalyze(text, state.mode);
        result.sha256 = await sha256Hex(text);
        result.sha256_normalized = await sha256Hex(normalizeForScoring(text).text);
      }
      result.sha256 = result.sha256 || (await sha256Hex(text));
      const clientMs = Math.round(performance.now() - started);
      result.telemetry.elapsed_ms = clientMs;

      steps.forEach((s, i) => {
        telemetryLine(s, "done", i === steps.length - 1 ? `${clientMs} ms` : "");
      });
      /* Collapse the step list to one quiet line once the result lands. */
      stepTimers.forEach(clearTimeout);
      const telemetry = $("#telemetry");
      if (telemetry) {
        telemetry.innerHTML = "";
        const line = document.createElement("p");
        line.className = "telemetry-done";
        line.textContent = `Checked in ${(clientMs / 1000).toFixed(1)} s`;
        telemetry.appendChild(line);
      }
      state.result = result;
      renderResult(result);
      toast(
        result.engine === "python-ensemble"
          ? `Checked · ${result.verdict.label} · ${result.verdict.ai_percent.toFixed(1)}% AI`
          : `Checked in your browser · ${result.verdict.label}`,
        "success"
      );
    } catch (err) {
      stepTimers.forEach(clearTimeout);
      telemetryLine(`That didn't work: ${err.message}`, "error");
      toast(`That didn't work: ${err.message}`, "error", 6000);
    } finally {
      state.scanning = false;
      btn.classList.remove("is-busy");
      btn.querySelector("span").textContent = "Check for AI";
      const sweep = $("#scan-sweep");
      sweep.classList.add("is-settling");
      setTimeout(() => sweep.classList.remove("is-active", "is-settling"), 750);
    }
  }

  async function handleFile(file) {
    if (!file) return;
    const name = file.name;
    const isPdf = /\.pdf$/i.test(name);
    const isDocx = /\.docx$/i.test(name);

    if (state.backend && state.ready) {
      const form = new FormData();
      form.append("file", file);
      form.append("mode", state.mode);
      try {
        const res = await fetch(`${API}/analyze-file`, { method: "POST", body: form });
        if (!res.ok) {
          const detail = await res.json().catch(() => ({}));
          throw new Error(detail.detail || `Upload failed ${res.status}`);
        }
        const result = await res.json();
        result.engine = "python-ensemble";
        const isText = /\.(txt|md|py|java|cpp|c|js|ts|json|csv)$/i.test(name);
        $("#editor").value = isText
          ? await file.text().catch(() => "")
          : `[uploaded ${name} — parsed server-side]\n\n${result.segments.map((s) => s.text).join("\n")}`;
        updateMeta();
        state.result = result;
        renderResult(result);
        const notes = result.file && result.file.notes;
        if (notes && notes.pages_failed && notes.pages_failed.length) {
          toast(
            `Checked ${name} — ${notes.pages_failed.length} of ${notes.pages_total} PDF pages were unreadable; the score covers the extracted text only.`,
            "info",
            9000
          );
        } else {
          toast(`Checked ${name}`, "success");
        }
        return;
      } catch (err) {
        toast(`Couldn't read that file: ${err.message}`, "error");
        return;
      }
    }

    if (isPdf || isDocx) {
      toast("PDF and DOCX need the full backend running. Start it, or paste the text instead.", "error", 6000);
      return;
    }
    const text = await file.text();
    $("#editor").value = text;
    updateMeta();
    toast(`Loaded ${name} · ${fmtInt(text.length)} characters`, "success");
  }

  /* ────────────────────────────── rendering ───────────────────────────── */
  function clearResultView(message) {
    state.result = null;
    const badge = $("#verdict-badge");
    badge.textContent = "No result";
    badge.dataset.tone = "idle";
    badge.classList.remove("is-stamped");
    const rail = $("#rail");
    if (rail) {
      rail.style.setProperty("--p", "0");
      rail.dataset.live = "false";
    }
    const number = $("#gauge-number");
    if (number) {
      number.textContent = "0";
      number.dataset.tone = "";
    }
    ["#stat-risk", "#stat-segments", "#stat-mode"].forEach((s) => {
      const el = $(s);
      if (el) el.textContent = "—";
    });
    $("#verdict-sub").textContent = message;
    $("#hash-block").hidden = true;
    $("#hash-value").textContent = "—";
    const fileDetails = $("#file-details");
    if (fileDetails) { fileDetails.hidden = true; fileDetails.open = false; }
    ["#export-txt", "#export-csv", "#copy-hash"].forEach((s) => { $(s).disabled = true; });
    $("#advanced-block").hidden = true;
    $("#advanced-grid").innerHTML = "";
    $("#advanced-foot").textContent = "";
    $("#compression-block").hidden = true;
    const telemetry = $("#telemetry");
    if (telemetry) telemetry.innerHTML = "";
    $("#tells-list").innerHTML = "";
    $("#consensus-list").innerHTML = "";
    const tbody = $("#feature-table tbody");
    if (tbody) tbody.innerHTML = "";
    const view = $("#document-view");
    if (view) view.innerHTML = '<div class="empty-state"><p>Nothing checked yet.</p></div>';
    $("#segment-summary").innerHTML = "";
  }

  function renderResult(result) {
    renderGauge(result.verdict.ai_probability);
    /* The backend ships its own classification string for API consumers. The
       page speaks plain English, so the label is derived here from the number
       and written back onto the result — the export reads the same field.
       A model-disagreement override is preserved as "Not sure". */
    result.verdict.label = verdictLabel(result.verdict.ai_probability, result);
    const badge = $("#verdict-badge");
    badge.textContent = result.verdict.label;
    badge.dataset.tone = result.verdict.color;
    badge.classList.remove("is-stamped");
    void badge.offsetWidth;
    badge.classList.add("is-stamped");
    const offline = result.engine !== "python-ensemble";
    const modeLabel = result.mode === "code" ? "Code" : "Essay";
    $("#verdict-sub").textContent = `${modeLabel} · ${offline ? "checked in your browser" : "checked on our server"}`;
    $("#stat-risk").textContent =
      { low: "Low", medium: "Unclear", high: "High" }[result.verdict.risk] || "—";
    const summary = result.segment_summary || {};
    const verdict = result.verdict || {};
    $("#stat-segments").textContent = summary.prose != null
      ? `${summary.flagged_prose ?? 0} of ${summary.prose} prose`
      : `${summary.ai_high} of ${summary.total}`;
    $("#stat-mode").textContent = modeLabel;

    /* Phase 1 report parity: two deliberately different numbers, labelled
       apart — the whole-document classifier vs the flagged-sentence aggregate. */
    const parity = $("#parity-grid");
    if (parity) {
      parity.hidden = false;
      $("#parity-document").textContent = `${Number(verdict.ai_percent ?? 0).toFixed(1)}%`;
      const numeric = verdict.band === "ai" && verdict.report_percent != null;
      $("#parity-flagged").textContent = numeric
        ? `${Number(verdict.report_percent).toFixed(1)}%`
        : "*%";
      const note = $("#parity-flagged-note");
      if (note) {
        const prose = summary.prose != null
          ? ` · ${summary.flagged_prose ?? 0}/${summary.prose} prose`
          : "";
        note.textContent = numeric
          ? `prose sentences at 80%+ · 20% rule${prose}`
          : `below the 20% rule — not a number${prose}`;
      }
    }
    const banner = $("#reliability-banner");
    if (banner) {
      const reliable = verdict.reliable !== false;
      banner.hidden = reliable;
      if (!reliable) {
        banner.textContent = result.mode === "code"
          ? `Under ${RELIABLE_CODE_LINES} lines: the line aggregate is not a file-level verdict.`
          : `Under ${RELIABLE_ESSAY_WORDS} words: the sentence aggregate is not a document verdict.`;
      }
    }
    const agreementBanner = $("#agreement-banner");
    if (agreementBanner) {
      const agreement = verdict.model_agreement || {};
      if (agreement.available) {
        const split = Boolean(agreement.disagree);
        agreementBanner.hidden = false;
        agreementBanner.dataset.tone = split ? "disagree" : "agree";
        agreementBanner.textContent = split
          ? `Models disagree: ${agreement.votes_ai} of ${agreement.total} call AI and ${agreement.votes_human} call human — shown as Not sure, score unchanged.`
          : `Models agree: all ${agreement.total} point the same way (${agreement.votes_ai} AI / ${agreement.votes_human} human).`;
      } else {
        agreementBanner.hidden = true;
        agreementBanner.textContent = "";
      }
    }
    const marginReadout = $("#margin-readout");
    if (marginReadout) {
      const margin = Number(verdict.margin ?? verdict.confidence);
      if (Number.isFinite(margin)) {
        marginReadout.hidden = false;
        marginReadout.textContent =
          `Margin above a coin flip: ${margin.toFixed(1)}% (2×|p − 0.5|) — a distance, not a calibrated probability.`;
      } else {
        marginReadout.hidden = true;
      }
    }

    const hashBlock = $("#hash-block");
    hashBlock.hidden = false;
    $("#hash-value").textContent = result.sha256 || "—";
    const fileDetails = $("#file-details");
    if (fileDetails) fileDetails.hidden = false;
    ["#export-txt", "#export-csv", "#copy-hash"].forEach((s) => { $(s).disabled = false; });

    renderSegments(result);
    renderJury(result);
    renderCoach(result);
    renderConsensus(result);
    renderFeatures(result);
    if (!state.metrics && result.engine === "offline-heuristic") renderBenchmark();
  }

  function renderGauge(prob) {
    const p = clamp(prob, 0, 1);
    const rail = $("#rail");
    if (rail) {
      rail.style.setProperty("--p", String(p));
      rail.dataset.live = "true";
    }
    const fill = $("#gauge-fill");
    if (fill) fill.dataset.tone = toneFor(prob);
    const number = $("#gauge-number");
    animateNumber(number, p * 100, 1100, 1);
    number.dataset.tone = toneFor(prob);
  }

  function animateNumber(el, target, duration = 900, decimals = 0) {
    // A counting numeral is decoration. Users who ask the OS for reduced motion
    // get the final value immediately, and so does any headless renderer whose
    // frame clock is throttled.
    if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      el.textContent = Number(target).toFixed(decimals);
      return;
    }
    const start = parseFloat(el.textContent.replace(/[^\d.]/g, "")) || 0;
    const t0 = performance.now();
    function tick(now) {
      const p = clamp((now - t0) / duration, 0, 1);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = (start + (target - start) * eased).toFixed(decimals);
      if (p < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  function renderSegments(result) {
    const view = $("#document-view");
    view.innerHTML = "";
    view.classList.toggle("code-view", result.mode === "code");
    const grid = view.closest(".attribution-grid");
    if (grid) grid.classList.toggle("is-code", result.mode === "code");
    const summary = $("#segment-summary");
    const segStats = result.segment_summary || {};
    const proseNote = segStats.prose != null
      ? ` · <strong>${segStats.flagged_prose ?? 0}</strong> flagged of <strong>${segStats.prose}</strong> prose`
      : "";
    summary.innerHTML = `<strong>${segStats.ai_high}</strong> strong · <strong>${segStats.ai_medium}</strong> some · <strong>${segStats.human_safe}</strong> nothing notable${proseNote}`;

    if (!result.segments.length) {
      view.innerHTML = '<div class="empty-state"><p>No segments extracted.</p></div>';
      return;
    }

    if (result.mode === "code") {
      result.segments.forEach((seg, i) => {
        const row = document.createElement("div");
        row.style.whiteSpace = "pre";
        const num = document.createElement("span");
        num.className = "seg-num";
        num.textContent = String(seg.index);
        const span = document.createElement("span");
        span.className = `seg ${seg.label}`;
        span.textContent = seg.text;
        span.style.animationDelay = `${Math.min(i * 9, 220)}ms`;
        attachSegmentTooltip(span, seg);
        row.append(num, span);
        view.appendChild(row);
      });
    } else {
      layoutEssaySegments(view, result);
    }
    void view.offsetHeight;
  }

  /* Rebuild the paragraph structure the model normalised away.
     Segments are contiguous slices of the source, so a whitespace-collapsed
     index lets us recover where the line and paragraph breaks were and put
     them back — without guessing at content. */
  function buildWhitespaceIndex(source) {
    let norm = "";
    const map = [];
    let inRun = false;
    for (let i = 0; i < source.length; i++) {
      const ch = source[i];
      if (ch === " " || ch === "\n" || ch === "\r" || ch === "\t") {
        if (!inRun) {
          norm += " ";
          map.push(i);
          inRun = true;
        }
      } else {
        norm += ch;
        map.push(i);
        inRun = false;
      }
    }
    map.push(source.length);
    return { norm, map };
  }

  function layoutEssaySegments(view, result) {
    const source = result.text || state.text || "";
    const index = source ? buildWhitespaceIndex(source) : null;
    let cursor = 0;
    let para = document.createElement("p");
    view.appendChild(para);

    result.segments.forEach((seg, i) => {
      if (index) {
        const needle = seg.text.replace(/\s+/g, " ").trim();
        const at = index.norm.indexOf(needle, cursor);
        if (at >= 0) {
          const start = index.map[at];
          const gap = source.slice(index.map[cursor] ?? 0, start);
          if (/\n[ \t]*\n/.test(gap)) {
            para = document.createElement("p");
            view.appendChild(para);
          } else if (/\n/.test(gap)) {
            para.appendChild(document.createElement("br"));
          }
          cursor = at + needle.length;
        }
      }

      const span = document.createElement("span");
      span.className = `seg ${seg.label}`;
      span.textContent = seg.text;
      span.style.animationDelay = `${Math.min(i * 11, 260)}ms`;
      attachSegmentTooltip(span, seg);
      para.appendChild(span);
      para.appendChild(document.createTextNode(" "));
    });
  }

  function attachSegmentTooltip(el, seg) {
    const show = (event) => {
      const tooltip = $("#tooltip");
      tooltip.innerHTML = "";
      const head = document.createElement("div");
      head.className = "tt-head";
      const title = document.createElement("span");
      title.className = "tt-title";
      title.textContent = seg.type === "line" ? `Line ${seg.index}` : `Sentence ${seg.index + 1}`;
      const prob = document.createElement("span");
      prob.className = "tt-prob";
      prob.textContent = `${(seg.ai_probability * 100).toFixed(1)}% AI`;
      head.append(title, prob);
      const reason = document.createElement("div");
      reason.className = "tt-reason";
      reason.textContent = seg.reason || "statistically unremarkable";
      tooltip.append(head, reason);
      if (seg.drivers && seg.drivers.length) {
        const tags = document.createElement("div");
        tags.className = "tt-tags";
        seg.drivers.forEach((d) => {
          const tag = document.createElement("span");
          tag.className = "tt-tag";
          tag.textContent = d;
          tags.appendChild(tag);
        });
        tooltip.appendChild(tags);
      }
      tooltip.hidden = false;
      tooltip.classList.add("is-visible");
      positionTooltip(event);
      state.tooltipTarget = el;
      el.classList.add("is-focus");
    };
    const hide = () => {
      const tooltip = $("#tooltip");
      tooltip.classList.remove("is-visible");
      tooltip.hidden = true;
      el.classList.remove("is-focus");
    };
    el.addEventListener("mouseenter", show);
    el.addEventListener("mousemove", positionTooltip);
    el.addEventListener("mouseleave", hide);
    el.addEventListener("click", (e) => { e.stopPropagation(); show(e); });
  }

  function positionTooltip(event) {
    const tooltip = $("#tooltip");
    if (!tooltip.classList.contains("is-visible")) return;
    const pad = 14;
    const rect = tooltip.getBoundingClientRect();
    let x = event.clientX + 16;
    let y = event.clientY + 18;
    if (x + rect.width > window.innerWidth - pad) x = event.clientX - rect.width - 16;
    if (y + rect.height > window.innerHeight - pad) y = event.clientY - rect.height - 14;
    tooltip.style.left = `${Math.max(pad, x)}px`;
    tooltip.style.top = `${Math.max(pad, y)}px`;
  }

  const MODEL_LABEL = {
    LogReg: "Linear model",
    Tree: "Decision tree",
    NB: "Naive Bayes",
    GNB: "Gaussian Bayes",
    KNN: "Nearest neighbours"
  };

  /* ──────────────── Phase 5: Evidence jury + Coach renderers ──────────────── */
  function juryBest(signals, prefix = null) {
    const entries = Object.entries(signals || {}).filter(([signal, row]) =>
      row && typeof row.auc === "number" && (!prefix || signal.startsWith(prefix + ".")));
    if (!entries.length) return null;
    entries.sort((a, b) =>
      Math.max(b[1].auc, 1 - b[1].auc) - Math.max(a[1].auc, 1 - a[1].auc));
    const [signal, row] = entries[0];
    return { signal, auc: row.auc, orientation: row.orientation || "ai" };
  }
  function juryTellCal(key, kind) {
    const cal = state.calibration || {};
    const tells = cal.tells || {};
    const candidates = kind === "human"
      ? [`human:${key}`]
      : [key === "copula_avoidance" ? "copula_avoidance_ratio" : null, `${key}_density`, `${key}_ratio`, key];
    for (const signal of candidates) {
      if (!signal) continue;
      const row = tells[signal];
      if (row && typeof row.auc === "number") {
        return { signal, auc: row.auc, orientation: row.orientation || "ai" };
      }
    }
    return null;
  }
  function buildJuryRows(result) {
    if (!result) return [];
    const rows = [];
    const cal = state.calibration || {};
    const mode = result.mode === "code" ? "code" : "essay";
    const verdict = result.verdict || {};
    const agreement = verdict.model_agreement || {};
    const add = (family, tone, directionLabel, count, quote, auc, aucSub, meaning) => {
      rows.push({ family, tone, directionLabel, count, quote, auc, aucSub, meaning });
    };
    const models = result.models || [];
    if (models.length) {
      const aucs = models.map((m) => m.roc_auc).filter((v) => typeof v === "number");
      const maxAuc = aucs.length ? Math.max(...aucs) : null;
      const bestModel = models.find((m) => m.roc_auc === maxAuc);
      add(
        "Five trained models",
        agreement.disagree ? "neutral" : (verdict.ai_probability >= 0.5 ? "ai" : "human"),
        agreement.available
          ? (agreement.disagree
            ? `split jury · ${agreement.votes_ai} AI / ${agreement.votes_human} human`
            : `${agreement.votes_ai} AI / ${agreement.votes_human} human`)
          : "model votes",
        `${models.length} votes`,
        models.map((m) => `${m.short} ${(m.ai_probability * 100).toFixed(1)}%`).join(" · "),
        maxAuc != null ? maxAuc.toFixed(3) : null,
        bestModel ? `${bestModel.short} ROC-AUC · held-out` : "held-out ROC-AUC",
        agreement.disagree
          ? "The models split on the call, so the label is forced to Not sure without changing the score."
          : "Five estimators read different feature views of the same text; agreement is evidence, not proof."
      );
    } else {
      const top = (result.top_drivers || []).slice(0, 3).map((d) => d.feature).join(" · ");
      add(
        "Browser heuristic",
        verdict.ai_probability >= 0.5 ? "ai" : "human",
        "single formula · no per-model votes",
        `${(result.features || []).length} measurements`,
        top || "no feature rows",
        null,
        "model votes need the backend",
        "Browser mode runs one transparent weighted formula, not the five trained estimators. Start the backend for model-by-model votes."
      );
    }

    if (mode === "essay") {
      const tells = result.tells || [];
      const styleTells = tells.filter((t) => t.kind === "style");
      if (styleTells.length) {
        const count = styleTells.reduce((sum, t) => sum + (t.count || 0), 0);
        let best = null;
        for (const tell of styleTells) {
          const entry = juryTellCal(tell.key, tell.kind);
          if (entry && (!best || Math.abs(entry.auc - 0.5) > Math.abs(best.auc - 0.5))) {
            best = { ...entry, key: tell.key };
          }
        }
        const quotes = styleTells.flatMap((t) => (t.examples || []).slice(0, 1)).slice(0, 3);
        add(
          "Style phrase families", "neutral", "evidence only · never scored",
          `${count} hit(s) across ${styleTells.length} families`,
          quotes.length ? `“${quotes.join("” · “")}”` : styleTells.map((t) => t.label).join(" · "),
          best ? best.auc.toFixed(3) : null,
          best ? `${best.signal.replace(/_(density|ratio)$/, "")} · ${best.orientation}` : "no calibrated family",
          "Counted phrases from public AI-writing guides. Human writers use them too; the measured separation is weak and none of these hits changes the score."
        );
      }
      const artifacts = tells.filter((t) => t.kind === "artifact" || t.kind === "format");
      if (artifacts.length) {
        const count = artifacts.reduce((sum, t) => sum + (t.count || 0), 0);
        const hasArtifact = artifacts.some((t) => t.kind === "artifact");
        const quotes = artifacts.flatMap((t) => (t.examples || []).slice(0, 1)).slice(0, 3);
        add(
          "Paste artifacts & formatting",
          hasArtifact ? "ai" : "neutral",
          hasArtifact ? "paste-shaped · strong context" : "formatting · context only",
          `${count} hit(s) in ${artifacts.length} group(s)`,
          quotes.join(" · "),
          null, "exact strings, not an AUC",
          "Chat wrappers, placeholders, smart quotes and markdown are paste evidence; a Word export can also leave smart quotes."
        );
      }
      const humanTells = tells.filter((t) => t.kind === "human");
      const relief = verdict.human_relief || {};
      if ((relief.hits || 0) > 0 || humanTells.length) {
        let best = null;
        for (const tell of humanTells) {
          const entry = juryTellCal(tell.key, tell.kind);
          if (entry && (!best || Math.abs(entry.auc - 0.5) > Math.abs(best.auc - 0.5))) best = entry;
        }
        const quotes = humanTells.flatMap((t) => (t.examples || []).slice(0, 1)).slice(0, 3);
        add(
          "Human-side phrasing", "human", "lowers score slightly",
          `${relief.hits ?? 0} hit(s)`,
          quotes.length ? quotes.join(" · ") : (relief.families || []).join(", "),
          best ? best.auc.toFixed(3) : null,
          best ? `${best.signal.replace(/_(density|ratio)$/, "")} · ${best.orientation}` : "human-leaning",
          "Everyday qualifiers, plain verbs and wordiness lower the score a little (capped, never in the high band). They are not proof of authorship either."
        );
      }
      const forensic = result.forensics || {};
      const punct = forensic.punctuation || {};
      if (punct.available) {
        const pBest = juryBest(cal.forensics?.signals, "punctuation");
        add(
          "Punctuation skeleton", "neutral", "evidence only",
          `${fmtInt(punct.marks)} mark(s)`,
          `${punct.comma_per_100}/100 words commas · ${punct.dash_per_100}/100 dashes · 3-mark entropy ${Number(punct.punct_ngram_entropy).toFixed(2)}`,
          pBest ? pBest.auc.toFixed(3) : null,
          pBest ? `${pBest.signal.split(".").pop()} · ${pBest.orientation}` : "not calibrated",
          "Punctuation rhythm separates moderately on average (comma density is the best single signal) and never moves the score."
        );
      }
      if (punct.available && ((punct.zero_width || 0) + (punct.nbsp || 0) + (punct.smart_quotes || 0) > 0)) {
        const transport = (punct.zero_width || 0) + (punct.nbsp || 0);
        const zEntry = cal.forensics?.signals?.["punctuation.zero_width"] || null;
        add(
          "Transport characters", "neutral", "exact inventory",
          `${fmtInt(transport)} char(s)`,
          `zero-width ${punct.zero_width} · nbsp ${punct.nbsp} · smart quotes ${punct.smart_quotes} vs straight ${punct.straight_quotes}`,
          zEntry && typeof zEntry.auc === "number" ? zEntry.auc.toFixed(3) : null,
          zEntry ? `zero_width · ${zEntry.orientation}` : "not calibrated",
          "Invisible characters are stripped before scoring; the SHA-256 and this inventory still describe the original submission. Word exports leave them too."
        );
      }
      const drift = forensic.drift || {};
      if (drift.available) {
        const dBest = juryBest(cal.forensics?.signals, "drift");
        const fcal = cal.forensics || {};
        add(
          "Sentence-to-sentence drift", "neutral", "evidence only",
          `jump rate ${Number(drift.jump_rate).toFixed(2)}`,
          `adjacent cosine ${Number(drift.mean_cosine).toFixed(3)} · spread ${Number(drift.stdev_cosine).toFixed(3)} · flatness ${Number(drift.flatness).toFixed(3)}`,
          dBest ? dBest.auc.toFixed(3) : null,
          dBest ? `${dBest.signal.split(".").pop()} · ${dBest.orientation}` : "not calibrated",
          fcal.cv_auc != null
            ? `How smoothly topics follow each other. Adding this block to the models did not help (out-of-fold AUC ${Number(fcal.cv_auc).toFixed(4)}).`
            : "How smoothly topics follow each other; human essays often jump more."
        );
      }
      const formulaic = result.formulaic || {};
      if (formulaic.words) {
        const gate = Boolean(formulaic.gate);
        const fcal = cal.formulaic || {};
        add(
          "Formulaic structure", gate ? "ai" : "neutral",
          gate ? "raises score (floor only)" : "rule that can raise · not fired",
          `score ${Number(formulaic.score || 0).toFixed(2)}`,
          gate
            ? `${(formulaic.reasons || []).join(", ") || "structural gate"} · floor ${Number(formulaic.floor || 0).toFixed(2)}`
            : "no chat wrapper or numbered-list skeleton",
          null,
          fcal.human_rate != null
            ? `${fcal.human_rate}% human / ${fcal.ai_rate}% AI gate rate`
            : "gate rate not loaded",
          "The only rule-based reading that can change the score: it only raises, to 0.80 with a chat wrapper or 0.75 with a list skeleton and repeated starters."
        );
      }
    } else {
      const readings = result.code_signals || {};
      const imports = readings.imports || {};
      const guards = readings.guards || {};
      const scaffold = readings.scaffolding || {};
      if (Object.keys(imports).length) {
        const best = cal.code_tells?.best?.imports || null;
        add(
          "Import layout", "neutral", "evidence only",
          `${imports.import_count ?? 0} import(s)`,
          `${imports.import_blocks ?? 0} block(s) · sorted ratio ${imports.import_sorted_ratio == null ? "—" : Number(imports.import_sorted_ratio).toFixed(2)} · after first code ${imports.imports_after_code ?? 0}`,
          best && typeof best.auc === "number" ? best.auc.toFixed(3) : null,
          best ? `${best.signal.split(".").pop()} · ${best.orientation}` : "not calibrated",
          "Import order and count are weak readings on held-out code; all code readings stay inside noise, so they are shown and never scored."
        );
      }
      if (Object.keys(guards).length) {
        const best = cal.code_tells?.best?.guards || null;
        add(
          "Defensive guards", "neutral", "evidence only",
          `${guards.guard_count ?? 0} guard(s)`,
          `${guards.guard_per_100_lines ?? 0}/100 lines · ${guards.raise_count ?? 0} raise · ${guards.isinstance_count ?? 0} isinstance`,
          best && typeof best.auc === "number" ? best.auc.toFixed(3) : null,
          best ? `${best.signal.split(".").pop()} · ${best.orientation}` : "not calibrated",
          "Defensive checks are a style reading, not a verdict; the strongest guard signal stays close to chance."
        );
      }
      if (Object.keys(scaffold).length) {
        const best = cal.code_tells?.best?.scaffolding || null;
        add(
          "Scaffolding & debug residue", "neutral", "evidence only",
          `${(scaffold.docstring_count || 0) + (scaffold.type_hint_count || 0)} scaffold(s)`,
          `${scaffold.docstring_count ?? 0} docstring(s) · ${scaffold.type_hint_count ?? 0} type hint(s) · main guard ${scaffold.main_guard ? "present" : "absent"} · debug residue ${scaffold.debug_comment_count ?? 0}`,
          best && typeof best.auc === "number" ? best.auc.toFixed(3) : null,
          best ? `${best.signal.split(".").pop()} · ${best.orientation}` : "not calibrated",
          "Docstrings, type hints and comments are context; the held-out code split shows the block adds almost nothing over the ensemble."
        );
      }
      const codeTellsList = (result.tells || []).filter((t) => t.kind === "code");
      if (codeTellsList.length) {
        const count = codeTellsList.reduce((sum, t) => sum + (t.count || 0), 0);
        const quotes = codeTellsList.flatMap((t) => (t.examples || []).slice(0, 1)).slice(0, 3);
        add(
          "Code surface tells", "neutral", "evidence only",
          `${count} hit(s)`,
          quotes.join(" · ") || codeTellsList.map((t) => t.label).join(" · "),
          null, "not separately calibrated",
          "Named code-shape clues such as import order or debug residue; context only."
        );
      }
    }

    const provenance = result.provenance || {};
    if (provenance.available) {
      const classes = provenance.classes || {};
      const codepoints = (provenance.codepoints || []).slice(0, 3).map((row) => `${row.code} x${row.count}`).join(" · ");
      add(
        "Invisible-character inventory",
        "neutral",
        provenance.total > 0 ? "exact count · inspect" : "exact count · clean paste",
        `${fmtInt(provenance.total || 0)} char(s)`,
        codepoints || `zero-width ${classes.zero_width || 0} · bidi ${classes.bidi_control || 0} · narrow ${classes.narrow_space || 0}`,
        null, "not a classifier",
        "A count, not a probability: zero invisible characters proves a clean paste, not a human author."
      );
    }
    const comp = result.compression || {};
    if (comp.available) {
      const cBest = cal.compression?.best || null;
      add(
        "Compression / repetition", "neutral", "context only",
        `${Number(comp.saved_percent || 0).toFixed(1)}% saved`,
        `zlib ratio ${Number(comp.zlib_ratio || 0).toFixed(3)} · entropy ${Number(comp.entropy_bits_per_byte || 0).toFixed(2)} bits/byte`,
        cBest && typeof cBest.auc === "number" ? cBest.auc.toFixed(3) : null,
        cBest && cBest.signal ? `${cBest.signal} · ${cBest.orientation}` : "not calibrated",
        "A repetition reading; AI text compresses slightly better in length bands, but the effect is far below the ensemble and never scores."
      );
    }
    return rows;
  }

  function renderJury(result) {
    const list = $("#jury-list");
    if (!list) return;
    const count = $("#jury-count");
    const foot = $("#jury-foot");
    const rows = buildJuryRows(result);
    if (count) count.textContent = rows.length ? `${rows.length} family row(s)` : "—";
    if (!rows.length) {
      list.innerHTML = `<div class="empty-state" role="status">
        <p>No evidence yet.</p>
        <small>Check a text and this jury lists each signal family with what it counted,
        which way it points, a literal quote, and the AUC it measured on held-out texts.</small>
      </div>`;
      if (foot) foot.textContent = "";
      return;
    }
    list.innerHTML = rows.map((row) => `
      <div class="jury-row" role="listitem">
        <div class="jury-family">
          <strong>${escapeHtml(row.family)}</strong>
          <span class="jury-direction" data-tone="${escapeHtml(row.tone)}">${escapeHtml(row.directionLabel)}</span>
        </div>
        <div class="jury-body">
          <span class="jury-count-line">${escapeHtml(row.count)}</span>
          ${row.quote ? `<span class="jury-quote">${escapeHtml(row.quote)}</span>` : ""}
          <span class="jury-meaning">${escapeHtml(row.meaning)}</span>
        </div>
        <div class="jury-auc">
          <b>${row.auc ? escapeHtml(row.auc) : "—"}</b>
          <span>${escapeHtml(row.aucSub || "not a classifier")}</span>
        </div>
      </div>`).join("");
    if (foot) {
      const cal = state.calibration || {};
      const gen = cal.generated_at ? `calibration snapshot ${String(cal.generated_at).slice(0, 10)} · ` : "";
      foot.textContent =
        `${gen}AUC 0.5 is chance and 1.0 ranks every AI text above every human one on the grouped held-out split. ` +
        "The jury does not vote the score up: only the five models and the formulaic floor move the number.";
    }
  }

  function renderCoach(result) {
    const list = $("#coach-list");
    const summary = $("#coach-summary");
    const note = $("#coach-note");
    if (!list) return;
    const coach = result ? (result.coach || coachReport(result)) : null;
    if (note && coach?.note) note.textContent = coach.note;
    if (!coach) {
      if (summary) summary.textContent = "—";
      list.innerHTML = `<div class="empty-state" role="status">
        <p>No coach hints yet.</p>
        <small>Check a text: flagged prose sentences at 80%+ will show the specific tell,
        plain-language rewrite hints, and a factual-anchor check for any mechanical edit.</small>
      </div>`;
      return;
    }
    if (summary) summary.textContent = coach.summary;
    if (!coach.flagged_sentences.length) {
      list.innerHTML = `<p class="coach-empty-note" role="status">${escapeHtml(
        coach.scope === "code"
          ? "Code mode: line windows are not rewritten here. Coach hints are written for essay prose."
          : "No prose sentence crossed the 80% flag line — nothing to coach on this draft."
      )}</p>`;
      return;
    }
    list.innerHTML = coach.flagged_sentences.map((item, index) => {
      const tells = (item.tells || []).map((tell) => {
        const quotes = (tell.examples || []).map((e) => `<q>${escapeHtml(e)}</q>`).join(" ");
        return `<li><strong>${escapeHtml(tell.label)}</strong> ×${escapeHtml(tell.count)}${quotes ? ` — ${quotes}` : ""}</li>`;
      }).join("");
      const hints = (item.hints || []).map((hint) => `<li>${escapeHtml(hint)}</li>`).join("");
      const edits = (item.suggested_edits || []).map((edit) => {
        const diff = edit.anchor_diff || {};
        const warnings = diff.warnings || [];
        const anchorText = diff.ok
          ? "Factual anchors preserved: numbers, citations, negation and formatting unchanged."
          : `Check before using: ${warnings.join("; ")}`;
        return `<div class="coach-edit">
          <span class="coach-edit-label">Suggested edit · ${escapeHtml(edit.label)}</span>
          <p class="coach-edit-revised">${escapeHtml(edit.revised)}</p>
          <p class="coach-anchor${diff.ok ? "" : " is-warn"}">${escapeHtml(anchorText)}</p>
        </div>`;
      }).join("");
      return `<article class="coach-item" aria-label="Flagged sentence ${index + 1}">
        <div class="coach-head">
          <span class="coach-kicker">Flagged prose sentence ${index + 1} of ${coach.flagged_total || coach.count}</span>
          <span class="coach-prob">${(Number(item.ai_probability) * 100).toFixed(1)}% sentence signal</span>
        </div>
        <p class="coach-sentence">${escapeHtml(item.text)}</p>
        ${tells
          ? `<div class="coach-block"><h4>Specific tells in this sentence</h4><ul class="coach-tells">${tells}</ul></div>`
          : `<div class="coach-block"><h4>Specific tells in this sentence</h4><p class="jury-meaning">No surface phrase matched; the hints below are generic reading suggestions.</p></div>`}
        <div class="coach-block"><h4>Rewrite hints (choose, do not auto-apply)</h4><ul class="coach-hints">${hints}</ul></div>
        ${edits
          ? `<div class="coach-block"><h4>Mechanical edit candidates · anchor check</h4><div class="coach-edits">${edits}</div></div>`
          : ""}
      </article>`;
    }).join("");
  }

  function renderConsensus(result) {
    const list = $("#consensus-list");
    list.innerHTML = "";
    const agreement = result.verdict.model_agreement || {};
    const agreementText = agreement.available
      ? agreement.disagree
        ? ` · ${agreement.votes_ai} AI / ${agreement.votes_human} human — split, shown as unsure`
        : ` · all ${agreement.total} agree (${agreement.votes_ai} AI / ${agreement.votes_human} human)`
      : "";
    $("#ensemble-readout").innerHTML = `Overall <strong>${(result.verdict.ai_probability * 100).toFixed(1)}%</strong> AI${escapeHtml(agreementText)}`;

    if (!result.models || !result.models.length) {
      list.innerHTML = `<div class="empty-state">
        <p>Model-by-model votes need the full backend.</p>
        <small>Browser mode gives one combined score. Start <code>uvicorn backend.main:app</code> and check again to see all five models side by side.</small>
      </div>`;
      return;
    }

    result.models.forEach((m, i) => {
      const row = document.createElement("div");
      row.className = "consensus-row";
      row.style.animationDelay = `${i * 45}ms`;

      const name = document.createElement("div");
      name.className = "consensus-name";
      const strong = document.createElement("strong");
      strong.textContent = MODEL_LABEL[m.short] || m.short;
      const small = document.createElement("small");
      const vote = m.ai_probability >= 0.5 ? "calls AI" : "calls human";
      small.textContent = `${fmtPct(m.accuracy, 0)} accurate on tests · ${vote}`;
      name.append(strong, small);

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = "0%";
      const mid = document.createElement("div");
      mid.className = "bar-mid";
      track.append(fill, mid);
      const tone = toneFor(m.ai_probability);
      fill.style.background = toneColor(tone);

      const pct = document.createElement("div");
      pct.className = "consensus-pct";
      pct.dataset.tone = tone;
      pct.textContent = `${(m.ai_probability * 100).toFixed(1)}%`;

      row.append(name, track, pct);
      list.appendChild(row);
      requestAnimationFrame(() => {
        setTimeout(() => { fill.style.width = `${m.ai_probability * 100}%`; }, 60 + i * 45);
      });
    });
  }

  function renderFeatures(result) {
    const tbody = $("#feature-table tbody");
    tbody.innerHTML = "";
    if (!result.features || !result.features.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="muted center">No features.</td></tr>';
      return;
    }
    result.features.forEach((f) => {
      const tr = document.createElement("tr");
      const tone = f.direction === "ai" ? "crimson" : "emerald";
      tr.innerHTML = `
        <td>${escapeHtml(f.label)}</td>
        <td class="num">${formatValue(f.value)}</td>
        <td class="num">${formatValue(f.human_mean)}</td>
        <td class="num">${formatValue(f.ai_mean)}</td>
        <td><span class="mini-bar" style="width:${Math.max(4, Math.round(f.share * 120))}px"></span> <span class="num" style="color:var(--dim)">${(f.share * 100).toFixed(0)}%</span></td>
        <td><span style="color:${toneColor(tone)};font-size:11px;font-weight:600">${f.direction === "ai" ? "AI" : "HUMAN"}</span></td>`;
      tbody.appendChild(tr);
    });
    renderCompression(result.compression);
    renderAdvanced(result);
    renderTells(result.tells || []);
  }

  /* Surface tells are counted evidence, never a verdict. Each row names the
     source section so a reader can check the claim instead of trusting it. */
  const TELL_KIND_LABEL = {
    artifact: "Paste artifacts — strongest evidence",
    style: "Style signals",
    human: "Human-side signals (these lower the score)",
    rhythm: "Character and discourse rhythm",
    format: "Formatting",
    code: "Code structure",
  };

  /* Panel-foot names. The API keys stay stable; the sentence stays readable. */
  const SIGNAL_LABEL = {
    comma_per_100: "comma density",
    punct_per_100_words: "punctuation density",
    punct_ngram_entropy: "3-mark entropy",
    punct_ngram_reuse: "punctuation reuse",
    mean_cosine: "adjacent-sentence similarity",
    stdev_cosine: "drift spread",
    max_cosine: "max adjacent similarity",
    range_cosine: "drift range",
    flatness: "drift flatness",
    jump_rate: "topic-jump rate",
    "guards.function_count": "function count",
    "imports.import_count": "import count",
    "scaffolding.residue_score": "debug residue",
  };

  function sentenceCase(text) {
    const value = String(text || "");
    return value ? value.charAt(0).toUpperCase() + value.slice(1) : value;
  }

  function renderCompression(comp) {
    const block = $("#compression-block");
    const grid = $("#compression-grid");
    const foot = $("#compression-foot");
    if (!block || !grid || !foot) return;
    if (!comp) {
      block.hidden = true;
      return;
    }
    block.hidden = false;
    if (!comp.available) {
      grid.innerHTML = `<p class="compression-empty">${escapeHtml(comp.reason || "not enough text to compress")}</p>`;
      foot.textContent = "";
      return;
    }
    const pct = (v) => `${(v * 100).toFixed(1)}%`;
    const cells = [
      ["Compression ratio", comp.zlib_ratio.toFixed(3), `zlib · ${pct(comp.zlib_ratio)} of original size`],
      ["Bytes removed", `${comp.saved_percent.toFixed(1)}%`, "more repetition compresses harder"],
      ["Entropy", comp.entropy_bits_per_byte.toFixed(2), "bits per UTF-8 byte, maximum 8"],
      ["Compressed / 100 words", comp.compressed_bytes_per_100_words == null ? "—" : comp.compressed_bytes_per_100_words.toFixed(0), "length-normalised size"],
    ];
    grid.innerHTML = cells.map(([label, value, note]) => `
      <div class="compression-cell">
        <span class="compression-value">${escapeHtml(value)}</span>
        <span class="compression-label">${escapeHtml(label)}</span>
        <span class="compression-note">${escapeHtml(note)}</span>
      </div>`).join("");

    const extras = [];
    if (comp.zlib_prefix_ratio != null) {
      extras.push(`first ${comp.zlib_prefix_chars} chars ${comp.zlib_prefix_ratio.toFixed(3)}`);
    }
    if (comp.gzip_ratio != null) extras.push(`gzip ${comp.gzip_ratio.toFixed(3)}`);
    if (comp.zlib_ratio_level9 != null) extras.push(`zlib-9 ${comp.zlib_ratio_level9.toFixed(3)}`);
    if (comp.words) extras.push(`${comp.words} words, ${comp.bytes} bytes`);

    const cal = state.compressionCalibration;
    let line = extras.length ? `${extras.join(" · ")}. ` : "";
    if (cal && cal.available && cal.best_signal) {
      const best = cal.best_signal;
      line += `On ${fmtInt(cal.documents)} held-out essays this reading's ROC-AUC was ${best.auc.toFixed(3)}`;
      if (cal.length_matched && cal.length_matched.auc != null) {
        line += ` overall, ${cal.length_matched.auc.toFixed(3)} inside the `
          + `${cal.length_matched.words_low}–${cal.length_matched.words_high}-word band`;
      }
      line += `. ${cal.verdict}.`;
    } else {
      line += "Zero-shot reading computed in the browser; not part of the score.";
    }
    foot.textContent = line;
  }

  /* Advanced readings live beside compression: measured, quotable, never scored.
     The foot line quotes the calibration run so a number in the panel and a
     number in README §10 cannot drift apart. */
  function renderAdvanced(result) {
    const block = $("#advanced-block");
    const grid = $("#advanced-grid");
    const foot = $("#advanced-foot");
    if (!block || !grid || !foot) return;
    grid.innerHTML = "";
    foot.textContent = "";
    if (!result) {
      block.hidden = true;
      return;
    }
    const num = (value, digits = 2) =>
      value == null || Number.isNaN(Number(value)) ? "—" : Number(value).toFixed(digits);
    const cells = [];
    const provenance = result.provenance || {};

    if (result.mode === "essay") {
      const forensics = result.forensics || {};
      const punct = forensics.punctuation || {};
      const drift = forensics.drift || {};
      const formulaic = result.formulaic || {};
      if (!punct.available && !drift.available && !formulaic.words && !provenance.available) {
        block.hidden = true;
        return;
      }
      if (punct.available) {
        cells.push([
          "Punctuation marks",
          fmtInt(punct.marks),
          `${num(punct.punct_per_100_words)}/100 words · 3-mark entropy ${num(punct.punct_ngram_entropy)} · reuse ${num(punct.punct_ngram_reuse)}`,
        ]);
        cells.push([
          "Transport characters",
          fmtInt(punct.zero_width + punct.nbsp),
          `zero-width ${punct.zero_width} · nbsp ${punct.nbsp} · smart quotes ${punct.smart_quotes}`,
        ]);
      }
      if (drift.available) {
        cells.push([
          "Adjacent-sentence similarity",
          num(drift.mean_cosine),
          `spread ${num(drift.stdev_cosine)} · range ${num(drift.range_cosine)}`,
        ]);
        cells.push([
          "Topic jumps",
          num(drift.jump_rate),
          `pairs below 0.20 · smooth share ${num(drift.smooth_rate)}`,
        ]);
      }
      if (formulaic.words) {
        const reasons = (formulaic.reasons || []).join(", ");
        cells.push([
          "Formulaic structure",
          num(formulaic.score),
          formulaic.gate
            ? `${reasons} · floor ${num(formulaic.floor)}`
            : "no wrapper, list skeleton or repeated frame",
        ]);
        const raw = formulaic.rhythm?.raw || {};
        const normalised = formulaic.rhythm?.normalised || {};
        const delta = formulaic.rhythm?.delta || {};
        const sign = Number(delta.std) >= 0 ? "+" : "";
        cells.push([
          "Rhythm, markers removed",
          `${num(raw.std)} → ${num(normalised.std)}`,
          `Δ std ${sign}${num(delta.std)} · Δ sentences ${delta.sentences ?? 0}`,
        ]);
      }
      const cal = state.forensicCalibration;
      if ((punct.available || drift.available) && cal && cal.available && (cal.top_signals || []).length) {
        const parts = cal.top_signals.slice(0, 3).map((s) => {
          const short = s.signal.replace(/^(punctuation|drift|guards|imports|scaffolding)\./, "");
          const name = SIGNAL_LABEL[s.signal] || SIGNAL_LABEL[short] || short;
          const controlled = s.auc_within_length_quartiles == null
            ? ""
            : `, ${num(s.auc_within_length_quartiles, 3)} length-controlled`;
          return `${name} ${num(s.auc, 3)}${controlled}`;
        });
        const gain = cal.cv_auc == null ? "" :
          ` Stacked out-of-fold ${num(cal.ensemble_auc, 4)} → ${num(cal.cv_auc, 4)}, i.e. no gain.`;
        foot.textContent = `On ${fmtInt(cal.documents)} held-out essays: ${parts.join("; ")}.${gain} ${sentenceCase(cal.verdict)}. Evidence only for these readings.`;
      } else if (punct.available || drift.available) {
        foot.textContent = formulaic.words
          ? "Punctuation, transport and drift are measured evidence and never scored; the formulaic floor is the one exception, and it only raises."
          : "Measured on the held-out split before shipping; these readings never move the score.";
      } else if (formulaic.words) {
        foot.textContent = "Formulaic structure is the one reading here that can move a score, and only upward.";
      }
      const fcal = state.formulaicCalibration;
      if (fcal && fcal.available && fcal.trigger) {
        const bits = [
          `Formulaic floor on ${fmtInt(fcal.documents)} held-out essays: gate fired on `
          + `${num(fcal.trigger.human_rate)}% of human and ${num(fcal.trigger.ai_rate)}% of AI.`,
        ];
        if (fcal.moved) {
          bits.push(`Human docs moved ${fcal.moved.human_documents}, AI docs moved ${fcal.moved.ai_documents}.`);
        }
        if (formulaic.gate) {
          bits.push(`This document is pasted-style: ${(formulaic.reasons || []).join(", ")}.`);
        }
        foot.textContent = [foot.textContent, bits.join(" ")].filter(Boolean).join(" ");
      }
    } else {
      const readings = result.code_signals || {};
      const imports = readings.imports || {};
      const guards = readings.guards || {};
      const scaffold = readings.scaffolding || {};
      if (!readings.imports && !readings.guards && !readings.scaffolding && !provenance.available) {
        block.hidden = true;
        return;
      }
      cells.push([
        "Imports",
        fmtInt(imports.import_count || 0),
        `${imports.import_blocks || 0} block(s) · sorted ratio ${imports.import_sorted_ratio == null ? "—" : num(imports.import_sorted_ratio)} · after code ${imports.imports_after_code || 0}`,
      ]);
      cells.push([
        "Defensive guards",
        fmtInt(guards.guard_count || 0),
        `${num(guards.guard_per_100_lines)}/100 lines · ${guards.raise_count || 0} raise · ${guards.isinstance_count || 0} isinstance`,
      ]);
      cells.push([
        "Scaffolding",
        fmtInt((scaffold.docstring_count || 0) + (scaffold.type_hint_count || 0)),
        `${scaffold.docstring_count || 0} docstring(s) · ${scaffold.type_hint_count || 0} type hint(s) · main guard ${scaffold.main_guard ? "present" : "absent"}`,
      ]);
      cells.push([
        "Debug residue",
        fmtInt((scaffold.debug_comment_count || 0) + (scaffold.commented_code_lines || 0) + (scaffold.todo_count || 0)),
        `${scaffold.debug_comment_count || 0} debug · ${scaffold.commented_code_lines || 0} commented-out · ${scaffold.todo_count || 0} TODO`,
      ]);
      const cal = state.codeTellCalibration;
      if (cal && cal.available && (cal.top_signals || []).length) {
        const top = cal.top_signals[0];
        const short = top.signal.replace(/^(guards|imports|scaffolding)\./, "");
        const label = SIGNAL_LABEL[top.signal] || SIGNAL_LABEL[short] || short;
        const gain = cal.cv_auc == null ? "" :
          ` Stacked out-of-fold ${num(cal.ensemble_auc, 4)} → ${num(cal.cv_auc, 4)}, i.e. no gain.`;
        foot.textContent = `On ${fmtInt(cal.documents)} held-out submissions the strongest reading (${label}) reached ROC-AUC ${num(top.auc, 3)} — inside noise.${gain} ${sentenceCase(cal.verdict)}. Evidence only.`;
      } else {
        foot.textContent = "Measured on the held-out code split before shipping; these readings never move the score.";
      }
    }

    if (provenance.available) {
      const classes = provenance.classes || {};
      const flags = [];
      if (provenance.inline_zero_width) flags.push(`${provenance.inline_zero_width} inside a word`);
      if (provenance.bidi_without_rtl) flags.push(`${provenance.bidi_without_rtl} bidi without RTL`);
      const codepoints = (provenance.codepoints || []).slice(0, 4)
        .map((row) => `${row.code} x${row.count}`).join(" · ");
      cells.push([
        "Invisible characters",
        fmtInt(provenance.total || 0),
        `${sentenceCase(provenance.verdict || "none")}${flags.length ? ` · ${flags.join(" · ")}` : ""}`
          + ` · zero-width ${classes.zero_width || 0} · bidi ${classes.bidi_control || 0}`
          + ` · narrow ${classes.narrow_space || 0}${codepoints ? ` · ${codepoints}` : ""}`,
      ]);
    }
    if (provenance.available) {
      foot.textContent = [
        foot.textContent,
        provenance.total > 0
          ? "Invisible characters are an exact inventory, not a probability: a Word or web export leaves them too."
          : "Zero invisible characters proves a clean paste, not a human author.",
      ].filter(Boolean).join(" ");
    }

    if (!cells.length) {
      block.hidden = true;
      return;
    }
    block.hidden = false;
    grid.innerHTML = cells.map(([label, value, note]) => `
      <div class="compression-cell${label === "Invisible characters" ? " is-provenance" : ""}">
        <span class="compression-value">${escapeHtml(value)}</span>
        <span class="compression-label">${escapeHtml(label)}</span>
        <span class="compression-note">${escapeHtml(note)}</span>
      </div>`).join("");
  }

  function renderTells(tells) {
    const block = $("#tells-block");
    const list = $("#tells-list");
    if (!block || !list) return;
    list.innerHTML = "";
    if (!tells.length) {
      block.hidden = false;
      list.innerHTML = '<li class="tell-empty">No surface tells matched this document.</li>';
      return;
    }
    block.hidden = false;
    const order = ["artifact", "style", "human", "rhythm", "format", "code"];
    const byKind = new Map();
    tells.forEach((t) => {
      const kind = t.kind || "style";
      if (!byKind.has(kind)) byKind.set(kind, []);
      byKind.get(kind).push(t);
    });
    const kinds = [...order.filter((k) => byKind.has(k)), ...byKind.keys()].filter(
      (k, i, all) => all.indexOf(k) === i
    );
    kinds.forEach((kind) => {
      const heading = document.createElement("li");
      heading.className = `tell-group tell-group--${kind}`;
      heading.textContent = TELL_KIND_LABEL[kind] || "Signals";
      list.appendChild(heading);
      byKind.get(kind).forEach((t) => {
        const li = document.createElement("li");
        li.className = "tell-row";
        const quotes = (t.examples || []).map((e) => `<q>${escapeHtml(e)}</q>`).join(" ");
        const density = t.density == null ? "" : `<span class="tell-density">${t.density.toFixed(2)}/100w</span>`;
        li.innerHTML = `
        <span class="tell-count">${t.count}</span>
        <span class="tell-body">
          <strong>${escapeHtml(t.label)}</strong>
          <span class="tell-note">${escapeHtml(t.note)}</span>
          ${quotes ? `<span class="tell-quotes">${quotes}</span>` : ""}
          <span class="tell-anchor">${escapeHtml(t.anchor)}</span>
        </span>
        ${density}`;
        list.appendChild(li);
      });
    });
  }

  function formatValue(v) {
    if (v == null || Number.isNaN(v)) return "—";
    const abs = Math.abs(v);
    if (abs >= 100) return v.toFixed(0);
    if (abs >= 10) return v.toFixed(1);
    return v.toFixed(3);
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  /* ────────────────────────────── benchmark table ───────────────────────────── */
  function renderBenchmark() {
    const tbody = $("#benchmark-table tbody");
    const toolbar = $("#benchmark-best");
    if (toolbar) toolbar.innerHTML = "";

    if (!state.metrics) {
      if (tbody) tbody.innerHTML = `<tr><td colspan="6" class="muted center">
        Benchmark requires the backend. Run <code>python src/train.py</code> then <code>uvicorn backend.main:app</code>.
      </td></tr>`;
      const provEl = $("#benchmark-provenance");
      if (provEl) provEl.textContent = "No evaluation report loaded.";
      const essayAcc = $("#bench-essay-acc");
      const codeAcc = $("#bench-code-acc");
      if (essayAcc) essayAcc.textContent = "-";
      if (codeAcc) codeAcc.textContent = "-";
      const benchNote = $("#bench-note");
      if (benchNote) benchNote.textContent = "Accuracy needs the local backend.";
      return;
    }

    /* Two plain numbers for the page; every model score stays in the disclosure. */
    const bestAcc = (modality) => {
      const block = state.metrics[modality];
      if (!block) return null;
      const best = block.models.find((m) => m.key === block.best_model);
      return best ? best.accuracy : null;
    };
    $("#bench-essay-acc").textContent = fmtPct(bestAcc("essay"), 0);
    $("#bench-code-acc").textContent = fmtPct(bestAcc("code"), 0);
    const essayTest = state.metrics.essay?.rows?.test;
    const codeTest = state.metrics.code?.rows?.test;
    $("#bench-note").textContent = essayTest && codeTest
      ? `Measured on ${fmtInt(essayTest)} essays and ${fmtInt(codeTest)} code files the models never saw during training.`
      : "Measured on texts the models never saw during training.";

    const noteCount = $("#bench-note-count");
    if (noteCount && essayTest && codeTest) {
      noteCount.textContent = `${fmtInt(essayTest)} essays and ${fmtInt(codeTest)} code files`;
    }

    /* The main page keeps the two numbers and the charts; the full benchmark
       table lives on models.html. Nothing below runs when the table is absent. */
    if (!tbody || !toolbar) return;

    const switchWrap = document.createElement("div");
    switchWrap.className = "mode-switch";
    ["essay", "code"].forEach((m) => {
      const b = document.createElement("button");
      b.className = `mode-btn ${state.benchMode === m ? "is-active" : ""}`;
      b.textContent = m === "essay" ? "Essay" : "Code";
      b.onclick = () => { state.benchMode = m; renderBenchmark(); };
      switchWrap.appendChild(b);
    });
    toolbar.appendChild(switchWrap);

    const block = state.metrics[state.benchMode];
    if (!block) {
      tbody.innerHTML = '<tr><td colspan="6" class="muted center">No metrics for this modality.</td></tr>';
      return;
    }

    const best = block.best_model;
    tbody.innerHTML = "";
    block.models.forEach((m) => {
      const tr = document.createElement("tr");
      if (m.key === best) tr.className = "best-row";
      tr.innerHTML = `
        <td><strong>${escapeHtml(MODEL_LABEL[m.short] || m.short)}</strong>${m.key === best ? ' <span style="color:var(--moss);font-size:10px;letter-spacing:.08em">BEST</span>' : ""}</td>
        <td class="num">${fmtPct(m.accuracy)}</td>
        <td class="num">${fmtPct(m.precision)}</td>
        <td class="num">${fmtPct(m.recall)}</td>
        <td class="num">${m.f1.toFixed(3)}</td>
        <td>${confusionGrid(m.confusion_matrix)}</td>`;
      tbody.appendChild(tr);
    });

    const prov = state.metrics.dataset_provenance || {};
    const e = prov.essay || {};
    const c = prov.code || {};
    const provEl = $("#benchmark-provenance");
    if (provEl) {
      provEl.innerHTML =
        `Real public data · ${fmtInt(e.balanced_rows)} essays · ${fmtInt(c.balanced_rows)} code files · trained in ${Math.round(state.metrics.training_seconds || 0)} s`;
    }
  }

  function confusionGrid(cm) {
    if (!cm) return "—";
    const [[tn, fp], [fn, tp]] = cm;
    return `<span class="confusion">
      <span class="c-ok" title="true human">${tn}</span>
      <span class="c-bad" title="false AI">${fp}</span>
      <span class="c-bad" title="missed AI">${fn}</span>
      <span class="c-ok" title="true AI">${tp}</span>
    </span>`;
  }

  /* ────────────────────────────── unit 3 charts ───────────────────────────── */
  function setupCanvas(canvas, ratio = 0.42) {
    const parent = canvas.parentElement;
    const width = Math.max(260, parent.clientWidth - 26);
    const height = Math.round(width * ratio);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = INK.sheet;
    ctx.fillRect(0, 0, width, height);
    return { ctx, width, height };
  }

  function drawLineSeries(canvas, series, { labels = null, yMin = null, yMax = null } = {}) {
    if (!canvas) return;
    const { ctx, width, height } = setupCanvas(canvas);
    const pad = { l: 34, r: 12, t: 10, b: 20 };
    const W = width - pad.l - pad.r;
    const H = height - pad.t - pad.b;
    const all = series.flatMap((s) => s.values);
    const lo = yMin ?? Math.min(...all);
    const hi = yMax ?? Math.max(...all);
    const span = hi - lo || 1;

    ctx.strokeStyle = INK.rule;
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (H / 4) * i;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + W, y); ctx.stroke();
    }

    series.forEach((s) => {
      ctx.beginPath();
      s.values.forEach((v, i) => {
        const x = pad.l + (i / Math.max(1, s.values.length - 1)) * W;
        const y = pad.t + H - ((v - lo) / span) * H;
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      });
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.8;
      ctx.stroke();
      if (s.fill) {
        ctx.lineTo(pad.l + W, pad.t + H);
        ctx.lineTo(pad.l, pad.t + H);
        ctx.closePath();
        ctx.fillStyle = s.fill;
        ctx.fill();
      }
    });

    ctx.fillStyle = INK.dim;
    ctx.font = '9px "IBM Plex Mono", monospace';
    ctx.textAlign = "left";
    ctx.fillText(hi.toFixed(2), 2, pad.t + 8);
    ctx.fillText(lo.toFixed(2), 2, pad.t + H);
    if (labels) {
      ctx.textAlign = "center";
      labels.forEach((l, i) => {
        const x = pad.l + (i / Math.max(1, labels.length - 1)) * W;
        ctx.textAlign = i === 0 ? "left" : i === labels.length - 1 ? "right" : "center";
        ctx.fillText(l, x, height - 5);
      });
    }
  }

  function drawGroupedBars(canvas, groups, series) {
    if (!canvas) return;
    const { ctx, width, height } = setupCanvas(canvas);
    const pad = { l: 30, r: 10, t: 10, b: 22 };
    const W = width - pad.l - pad.r;
    const H = height - pad.t - pad.b;
    const groupW = W / groups.length;
    const barW = Math.min(16, (groupW - 8) / series.length);

    series.forEach((s, si) => {
      s.values.forEach((v, gi) => {
        const x = pad.l + gi * groupW + groupW / 2 - (series.length * barW) / 2 + si * barW;
        const h = Math.max(1, v * H);
        ctx.fillStyle = s.color;
        ctx.fillRect(x, pad.t + H - h, barW - 2, h);
      });
    });

    ctx.fillStyle = INK.dim;
    ctx.font = '9px "IBM Plex Mono", monospace';
    ctx.textAlign = "center";
    groups.forEach((g, i) => {
      ctx.fillText(g, pad.l + i * groupW + groupW / 2, height - 6);
    });
    ctx.textAlign = "left";
    ctx.fillText("1.0", 2, pad.t + 8);
    ctx.fillText("0.0", 2, pad.t + H);
  }

  function renderUnitCharts() {
    if (!state.metrics) return;
    const block = state.metrics[state.benchMode];
    const other = state.metrics[state.benchMode === "essay" ? "code" : "essay"];
    const use = block || other;
    if (!use || !use.unit3) return;
    const u3 = use.unit3;

    drawLineSeries($("#gd-canvas"), [
      { values: u3.gradient_descent.train_loss, color: INK.ink, fill: INK.chartFill },
      { values: u3.gradient_descent.val_loss, color: INK.oxide },
    ], { labels: ["epoch 1", `epoch ${u3.gradient_descent.epochs}`] });

    drawGroupedBars(
      $("#reg-canvas"),
      u3.regularization_sweep.map((r) => String(r.C)),
      [
        { values: u3.regularization_sweep.map((r) => r.l1_train ?? r.train_accuracy), color: "rgba(42,74,107,0.32)" },
        { values: u3.regularization_sweep.map((r) => r.l1_test ?? r.test_accuracy), color: INK.slate },
        { values: u3.regularization_sweep.map((r) => r.l2_train ?? r.train_accuracy), color: "rgba(169,118,27,0.3)" },
        { values: u3.regularization_sweep.map((r) => r.l2_test ?? r.test_accuracy), color: INK.ochre },
      ]
    );

    drawLineSeries($("#tree-canvas"), [
      { values: u3.overfitting_curve.map((r) => r.train_accuracy), color: INK.ink },
      { values: u3.overfitting_curve.map((r) => r.test_accuracy), color: INK.oxide },
    ], {
      labels: u3.overfitting_curve.map((r) => String(r.max_depth)),
      yMin: 0.4,
      yMax: 1.0,
    });
  }

  function renderSyllabus() {
    const target = $("#syllabus-provenance");
    if (!target) return;
    if (!state.metrics) {
      target.textContent = "Load metrics from the backend to see real dataset counts.";
      return;
    }
    const p = state.metrics.dataset_provenance || {};
    const e = p.essay || {};
    const c = p.code || {};
    target.innerHTML = `${fmtInt(e.total_available)} real essay records available (${fmtInt(e.human)} human / ${fmtInt(e.ai)} AI), balanced to ${fmtInt(e.balanced_rows)}; ${fmtInt(c.total_available)} code records balanced to ${fmtInt(c.balanced_rows)}. Built ${escapeHtml(p.built_at || "—")}.`;
  }

  /* ────────────────────────────── report export ───────────────────────────── */
  function buildReportText(r) {
    const norm = r.normalization || {};
    const normFamilies = norm.families || {};
    const normPresent = ["zero_width", "bidi_control", "soft_hyphen", "homoglyph", "narrow_space", "exotic_space"]
      .filter((key) => normFamilies[key]).map((key) => `${key} ${normFamilies[key]}`).join(", ");
    const normLine = norm.changed
      ? `Normalization : ${norm.removed_count || 0} removed · ${norm.replaced_count || 0} replaced (${normPresent}) · scoring used the normalized text`
      : "Normalization : no changes (scoring text = submission)";
    const lines = [
      "=".repeat(78),
      "VERIGUARD AI — AI WRITING CHECK REPORT",
      "=".repeat(78),
      `Report ID     : ${r.submission_id}`,
      `Checked at    : ${r.timestamp}`,
      `Text fingerprint: ${r.sha256}`,
      normLine,
      `Checked by    : ${r.engine === "python-ensemble" ? "five trained models" : "your browser (no backend)"}`,
      `Type          : ${r.mode === "code" ? "Code" : "Essay"}`,
      "",
      "RESULT",
      "-".repeat(78),
      `Result         : ${r.verdict.label}`,
      `AI likelihood  : ${r.verdict.ai_percent.toFixed(2)}%`,
      `Document model : ${r.verdict.ai_percent.toFixed(2)}% (whole-text classifier, ai_percent)`,
      `Flagged prose  : ${r.segment_summary.flagged_prose ?? 0}/${r.segment_summary.prose ?? r.segment_summary.total} prose sentences at 80%+`
        + (r.verdict.band === "ai" && r.verdict.report_percent != null
          ? ` -> report ${r.verdict.report_percent.toFixed(1)}%`
          : " -> report *% (below the 20% rule)"),
      `Reliability    : ${r.verdict.reliable === false
        ? (r.mode === "code"
          ? `short code sample — under ${RELIABLE_CODE_LINES} lines`
          : `UNDER ${RELIABLE_ESSAY_WORDS} words — the sentence aggregate is not a document verdict`)
        : `reliable (${r.verdict.words ?? r.telemetry.words} ${r.mode === "code" ? "words" : "words"})`}`,
      `Model raw P(AI): ${r.verdict.model_percent != null ? r.verdict.model_percent.toFixed(2) : r.verdict.ai_percent.toFixed(2)}%`,
      ...(r.verdict.human_relief && r.verdict.human_relief.applied_points > 0
        ? [`Human phrases  : lowered the score by ${r.verdict.human_relief.applied_points.toFixed(2)} points`
          + ` (${r.verdict.human_relief.hits} human-side signal(s), capped at `
          + `${r.verdict.human_relief.max_points.toFixed(0)} points)`]
        : []),
      ...(r.verdict.formulaic && r.verdict.formulaic.gate
        ? [`Formulaic floor: ${r.verdict.formulaic.pre_override_percent.toFixed(2)}% -> `
          + `${r.verdict.formulaic.final_percent.toFixed(2)}% · floor `
          + `${r.verdict.formulaic.floor.toFixed(2)} · `
          + `${(r.verdict.formulaic.reasons || []).join(", ")}`]
        : []),
      `Level          : ${{ low: "Low", medium: "Unclear", high: "High" }[r.verdict.risk] || r.verdict.risk}`,
      `Margin         : ${Number(r.verdict.margin ?? r.verdict.confidence ?? 0).toFixed(1)}% (2×|p − 0.5|, not a calibrated probability)`,
      ...(r.verdict.model_agreement && r.verdict.model_agreement.available
        ? [`Agreement      : ${r.verdict.model_agreement.votes_ai}/${r.verdict.model_agreement.total} models call AI (>=50%), `
          + `${r.verdict.model_agreement.votes_human} human`
          + (r.verdict.model_agreement.disagree ? " -> MODELS DISAGREE: shown as Not sure" : " -> models agree")]
        : []),
      "How to read    : under 65 looks human · 65-79 not sure · 80+ looks AI-written",
      ...(r.verdict.model_agreement && r.verdict.model_agreement.disagree
        ? ["Model split    : some models call AI, some call human — the label is held at Not sure without changing the score."]
        : []),
      "",
      "HOW EACH MODEL VOTED",
      "-".repeat(78),
    ];
    if (r.models.length) {
      lines.push("Model".padEnd(26) + "AI prob".padStart(9) + "Accuracy".padStart(10) + "F1".padStart(8) + "ROC-AUC".padStart(9));
      r.models.forEach((m) => {
        lines.push(
          m.short.padEnd(26) +
          `${(m.ai_probability * 100).toFixed(2)}%`.padStart(9) +
          `${(m.accuracy * 100).toFixed(2)}%`.padStart(10) +
          m.f1.toFixed(3).padStart(8) +
          m.roc_auc.toFixed(3).padStart(9)
        );
      });
    } else {
      lines.push("Browser mode — no per-model votes available.");
    }
    lines.push("", "TOP FEATURE DRIVERS", "-".repeat(78));
    r.top_drivers.forEach((d) => {
      lines.push(`  ${d.feature.padEnd(32)} value=${Number(d.value).toFixed(3)} human=${d.human_mean} ai=${d.ai_mean} (${d.direction.toUpperCase()})`);
    });
    if ((r.tells || []).length) {
      lines.push("", "SURFACE TELLS (counted evidence, never a verdict)", "-".repeat(78));
      r.tells.forEach((t) => {
        lines.push(`  [${String(t.kind).padEnd(8)}] ${t.label.padEnd(34)} x${t.count}`);
        if ((t.examples || []).length) lines.push(`             ${t.examples.slice(0, 3).join(", ")}`);
      });
    }
    const provenance = r.provenance || {};
    if (norm.changed) {
      lines.push(
        "", "PRE-SCORING NORMALIZATION (submission SHA-256 unchanged)", "-".repeat(78),
        `  removed     ${norm.removed_count || 0} char(s) · zero-width ${normFamilies.zero_width || 0} · bidi ${normFamilies.bidi_control || 0} · soft hyphen ${normFamilies.soft_hyphen || 0}`,
        `  replaced    ${norm.replaced_count || 0} char(s) · homoglyph ${normFamilies.homoglyph || 0} · narrow space ${normFamilies.narrow_space || 0} · exotic space ${normFamilies.exotic_space || 0}`,
        `  offsets     ${norm.offsets_total || 0} change(s) recorded${norm.offsets_truncated ? " (first 200 in JSON offsets)" : ""} · length ${norm.original_length || 0} -> ${norm.normalized_length || 0}`,
        `  ${norm.note || ""}`,
      );
    }
    if (provenance.available) {
      const classes = provenance.classes || {};
      lines.push("", "INVISIBLE CHARACTER INVENTORY (exact count, never scored)", "-".repeat(78));
      lines.push(
        `  total       ${provenance.total} character(s) · verdict ${String(provenance.verdict).toUpperCase()} · inline zero-width ${provenance.inline_zero_width} · bidi without RTL ${provenance.bidi_without_rtl}`,
        `  classes     zero-width ${classes.zero_width || 0} · bidi ${classes.bidi_control || 0} · narrow space ${classes.narrow_space || 0} · exotic space ${classes.exotic_space || 0} · soft hyphen ${classes.soft_hyphen || 0}`,
      );
      (provenance.codepoints || []).slice(0, 8).forEach((row) => {
        lines.push(`  ${row.code}  ${String(row.name).padEnd(36)} x${row.count}  at char ${row.first_index}`);
      });
      (provenance.contexts || []).slice(0, 2).forEach((context) => lines.push(`  context     ${context}`));
      lines.push(`  ${provenance.note}`);
    }
    const comp = r.compression || {};
    if (comp.available) {
      lines.push(
        "",
        "COMPRESSION / ENTROPY (zero-shot reading, not scored)",
        "-".repeat(78),
        `  zlib ratio ${comp.zlib_ratio.toFixed(4)} · ${comp.saved_percent.toFixed(1)}% of bytes redundant · entropy ${comp.entropy_bits_per_byte.toFixed(4)} bits/byte`,
        `  gzip ${comp.gzip_ratio != null ? comp.gzip_ratio.toFixed(4) : "—"} · first ${comp.zlib_prefix_chars} chars ${comp.zlib_prefix_ratio != null ? comp.zlib_prefix_ratio.toFixed(4) : "—"} · ${comp.compressed_bytes_per_100_words != null ? comp.compressed_bytes_per_100_words : "—"} compressed bytes/100 words`,
        "  Repetition, not authorship: the held-out calibration in README §10 shows how little it separates.",
      );
    }
    const forensic = r.forensics || {};
    const punct = forensic.punctuation || {};
    const drift = forensic.drift || {};
    if (punct.available || drift.available) {
      lines.push("", "ADVANCED TEXT SIGNALS (character + discourse, not scored)", "-".repeat(78));
      if (punct.available) {
        lines.push(
          `  punctuation ${punct.marks} marks · ${punct.punct_per_100_words}/100 words · 3-mark entropy ${punct.punct_ngram_entropy.toFixed(2)} · reuse ${punct.punct_ngram_reuse.toFixed(2)}`,
          `  transport   zero-width ${punct.zero_width} · nbsp ${punct.nbsp} · smart quotes ${punct.smart_quotes} vs straight ${punct.straight_quotes} · double spaces ${punct.double_spaces}`,
        );
      }
      if (drift.available) {
        lines.push(
          `  drift       adjacent cosine mean ${drift.mean_cosine.toFixed(3)} · spread ${drift.stdev_cosine.toFixed(3)} · range ${drift.range_cosine.toFixed(3)} · jump rate ${drift.jump_rate.toFixed(2)}`,
        );
      }
      lines.push("  Readings only: the calibration in README §10 shows they add nothing to the score.");
    }
    const formulaic = r.formulaic || {};
    if (formulaic.words) {
      const pre = formulaic.preamble || {};
      const headers = formulaic.headers || {};
      const numbered = formulaic.numbered || {};
      const starters = formulaic.starters || {};
      const shape = formulaic.shape || {};
      const rhythm = formulaic.rhythm || {};
      const script = formulaic.script || {};
      const top = (starters.top || [])[0];
      lines.push(
        "",
        "FORMULAIC STRUCTURE (measured floor, not a style score)",
        "-".repeat(78),
        `  preamble    ${pre.count || 0} hit(s)${(pre.examples || []).length ? ` · ${pre.examples.join(", ")}` : ""}`,
        `  headers     ${headers.count || 0}${(headers.labels || []).length ? ` · ${headers.labels.join(", ")}` : ""}`,
        `  numbered    ${numbered.lines || 0}/${numbered.content_lines || 0} lines (${((numbered.ratio || 0) * 100).toFixed(1)}%) · consecutive run ${numbered.run_length || 0}`,
        `  starters    ${starters.repeated || 0}/${starters.sentences || 0} sentences (${((starters.ratio || 0) * 100).toFixed(1)}%)${top ? ` · top "${top.key}" x${top.count}` : ""}`,
        `  shape       ${((shape.short_sentence_ratio || 0) * 100).toFixed(1)}% short sentences · ${((shape.one_line_ratio || 0) * 100).toFixed(1)}% one-line paragraphs`,
        `  rhythm      std ${rhythm.raw?.std ?? "—"} raw → ${rhythm.normalised?.std ?? "—"} with line markers removed (Δ ${rhythm.delta?.std ?? "—"})`,
        `  script      mixed-script tail ${script.mixed_script_tail ? "yes" : "no"} · ${script.non_latin_chars || 0} non-Latin char(s) · ${script.emoji || 0} emoji (displayed, not scored)`,
      );
      if (formulaic.gate) {
        lines.push(
          `  gate        ${(formulaic.reasons || []).join(", ")} · floor ${Number(formulaic.floor).toFixed(2)} · structural score ${Number(formulaic.score).toFixed(2)}`,
        );
      } else {
        lines.push("  gate        not fired: no chat wrapper and no numbered-list + repeated-starter pair.");
      }
    }
    const readings = r.code_signals || {};
    if (readings.imports || readings.guards || readings.scaffolding) {
      const imports = readings.imports || {};
      const guards = readings.guards || {};
      const scaffold = readings.scaffolding || {};
      lines.push(
        "",
        "CODE STRUCTURE (not scored)",
        "-".repeat(78),
        `  imports     ${imports.import_count || 0} in ${imports.import_blocks || 0} block(s) · sorted ratio ${imports.import_sorted_ratio == null ? "—" : Number(imports.import_sorted_ratio).toFixed(2)} · after first code ${imports.imports_after_code || 0}`,
        `  guards      ${guards.guard_count || 0} total · ${guards.guard_per_100_lines || 0}/100 lines · ${guards.raise_count || 0} raise/throw · ${guards.isinstance_count || 0} isinstance`,
        `  scaffolding ${scaffold.docstring_count || 0} docstring(s) · ${scaffold.type_hint_count || 0} type hint(s) · main guard ${scaffold.main_guard || 0} · debug residue ${scaffold.debug_comment_count || 0}`,
        "  Readings only: the held-out code split shows no single reading above noise (README §10).",
      );
    }
    lines.push(
      "",
      "SEGMENT ATTRIBUTION",
      "-".repeat(78),
      `${r.segment_summary.ai_high} high · ${r.segment_summary.ai_medium} medium · ${r.segment_summary.human_safe} clean of ${r.segment_summary.total}`,
      ...(r.segment_summary.prose != null
        ? [`prose ${r.segment_summary.prose} · non-prose ${r.segment_summary.non_prose} (excluded from the denominator) · flagged prose ${r.segment_summary.flagged_prose}`
          + ` (${r.segment_summary.flagged_percent == null ? "—" : r.segment_summary.flagged_percent.toFixed(1) + "%"})`
          + ` · band ${r.segment_summary.band}`]
        : []),
    );
    r.segments.filter((s) => s.label !== "human-safe").slice(0, 20).forEach((s) => {
      lines.push(`  [${(s.ai_probability * 100).toFixed(1)}%] ${s.text.slice(0, 96).replace(/\n/g, " ")}`);
      if (s.reason) lines.push(`           -> ${s.reason}`);
    });
    const coach = r.coach || coachReport(r);
    if (coach) {
      lines.push(
        "", "COACH HINTS (pattern index, not a probability of authorship)", "-".repeat(78),
        `Note          : ${coach.note}`,
        `Flagged prose : ${coach.count || 0} sentence(s) at 80%+ · suggestions never re-score the text`,
      );
      (coach.flagged_sentences || []).slice(0, 12).forEach((item) => {
        lines.push(`  [${(Number(item.ai_probability) * 100).toFixed(1)}%] ${item.text}`);
        (item.tells || []).forEach((tell) => {
          const examples = (tell.examples || []).join(", ");
          lines.push(`      tell: ${tell.label} x${tell.count}${examples ? ` (${examples})` : ""}`);
        });
        (item.hints || []).forEach((hint) => lines.push(`      hint: ${hint}`));
        (item.suggested_edits || []).forEach((edit) => {
          const diff = edit.anchor_diff || {};
          lines.push(`      edit (${edit.label}): ${edit.revised}`);
          if (!diff.ok) (diff.warnings || []).forEach((w) => lines.push(`        warning: ${w}`));
        });
      });
    }
    lines.push(
      "",
      "TELEMETRY",
      "-".repeat(78),
      `chars ${r.telemetry.chars} · words ${r.telemetry.words} · lines ${r.telemetry.lines} · feature dim ${r.telemetry.feature_dim} · ${r.telemetry.elapsed_ms} ms`,
      "",
      "DISCLAIMER: probabilistic signal, not proof of misconduct. Human review required.",
      "=".repeat(78),
    );
    return lines.join("\n");
  }

  function buildReportCsv(r) {
    const rows = [["section", "key", "value"]];
    const push = (s, k, v) => rows.push([s, k, String(v)]);
    push("meta", "submission_id", r.submission_id);
    push("meta", "timestamp", r.timestamp);
    push("meta", "sha256", r.sha256);
    push("meta", "sha256_normalized", r.sha256_normalized || "");
    push("meta", "engine", r.engine);
    push("meta", "mode", r.mode);
    const csvNorm = r.normalization || {};
    const csvNormFamilies = csvNorm.families || {};
    push("normalization", "changed", Boolean(csvNorm.changed));
    push("normalization", "removed_count", csvNorm.removed_count || 0);
    push("normalization", "replaced_count", csvNorm.replaced_count || 0);
    ["zero_width", "bidi_control", "soft_hyphen", "homoglyph", "narrow_space", "exotic_space"]
      .forEach((family) => push("normalization", `family.${family}`, csvNormFamilies[family] || 0));
    push("verdict", "label", r.verdict.label);
    push("verdict", "ai_probability", r.verdict.ai_probability);
    if (r.verdict.report_percent !== undefined) {
      push("verdict", "report_percent", r.verdict.report_percent == null ? "" : r.verdict.report_percent);
    }
    if (r.verdict.band !== undefined) push("verdict", "band", r.verdict.band);
    if (r.verdict.reliable !== undefined) push("verdict", "reliable", r.verdict.reliable);
    if (r.verdict.words !== undefined) push("verdict", "words", r.verdict.words);
    if (r.verdict.model_probability != null) push("verdict", "model_probability", r.verdict.model_probability);
    if (r.verdict.human_relief) {
      push("verdict", "human_relief_points", r.verdict.human_relief.applied_points);
      push("verdict", "human_relief_hits", r.verdict.human_relief.hits);
    }
    if (r.verdict.pre_override_probability != null) {
      push("verdict", "pre_override_probability", r.verdict.pre_override_probability);
    }
    const formulaic = r.verdict.formulaic || {};
    push("verdict", "formulaic_gate", Boolean(formulaic.gate));
    push("verdict", "formulaic_reasons", (formulaic.reasons || []).join(","));
    push("verdict", "formulaic_floor", formulaic.floor);
    push("verdict", "risk", r.verdict.risk);
    push("verdict", "confidence_kind", r.verdict.confidence_kind || "margin");
    push("verdict", "margin", r.verdict.margin ?? r.verdict.confidence);
    const csvAgreement = r.verdict.model_agreement || {};
    push("verdict", "agreement.available", Boolean(csvAgreement.available));
    push("verdict", "agreement.votes_ai", csvAgreement.votes_ai || 0);
    push("verdict", "agreement.votes_human", csvAgreement.votes_human || 0);
    push("verdict", "agreement.disagree", Boolean(csvAgreement.disagree));
    push("verdict", "band_override", r.verdict.band_override || "");
    r.models.forEach((m) => push("model", m.short, m.ai_probability));
    r.top_drivers.forEach((d) => push("driver", d.feature, `${d.value} | share ${d.share}`));
    if (r.segment_summary.prose !== undefined) {
      push("segments", "total", r.segment_summary.total);
      push("segments", "prose", r.segment_summary.prose);
      push("segments", "non_prose", r.segment_summary.non_prose);
      push("segments", "flagged_prose", r.segment_summary.flagged_prose);
      push("segments", "flagged_percent", r.segment_summary.flagged_percent == null ? "" : r.segment_summary.flagged_percent);
      push("segments", "report_percent", r.segment_summary.report_percent == null ? "" : r.segment_summary.report_percent);
      push("segments", "band", r.segment_summary.band);
    }
    r.segments.forEach((s) => push("segment", s.index, `${s.ai_probability} | ${s.label} | ${s.is_prose === false ? "non-prose" : "prose"} | ${s.reason}`));
    (r.tells || []).forEach((t) => push("tell", `${t.kind}:${t.label}`, `count=${t.count} | ${(t.examples || []).slice(0, 3).join(", ")}`));
    const provenance = r.provenance || {};
    if (provenance.available) {
      push("provenance", "total", provenance.total);
      push("provenance", "verdict", provenance.verdict);
      push("provenance", "inline_zero_width", provenance.inline_zero_width);
      push("provenance", "bidi_without_rtl", provenance.bidi_without_rtl);
      Object.entries(provenance.classes || {}).forEach(([family, count]) => {
        push("provenance", `class.${family}`, count);
      });
      push("provenance", "codepoints", (provenance.codepoints || []).map((row) => row.code).join(","));
    }
    const comp = r.compression || {};
    if (comp.available) {
      ["zlib_ratio", "gzip_ratio", "zlib_prefix_ratio", "entropy_bits_per_byte",
        "compressed_bytes_per_100_words", "saved_percent"].forEach((k) => {
        if (comp[k] != null) push("compression", k, comp[k]);
      });
    }
    const forensic = r.forensics || {};
    const punct = forensic.punctuation || {};
    const drift = forensic.drift || {};
    if (punct.available) {
      ["marks", "punct_per_100_words", "punct_entropy", "punct_ngram_entropy",
        "punct_ngram_reuse", "comma_per_100", "dash_per_100", "smart_quotes",
        "straight_quotes", "zero_width", "nbsp", "double_spaces"].forEach((k) => {
        if (punct[k] != null) push("forensics", `punct.${k}`, punct[k]);
      });
    }
    if (drift.available) {
      ["mean_cosine", "stdev_cosine", "range_cosine", "jump_rate", "smooth_rate", "flatness"].forEach((k) => {
        if (drift[k] != null) push("forensics", `drift.${k}`, drift[k]);
      });
    }
    const formulaicReadings = r.formulaic || {};
    if (formulaicReadings.words) {
      push("formulaic", "score", formulaicReadings.score);
      push("formulaic", "preamble.count", formulaicReadings.preamble.count);
      push("formulaic", "headers.count", formulaicReadings.headers.count);
      push("formulaic", "numbered.ratio", formulaicReadings.numbered.ratio);
      push("formulaic", "numbered.run_ratio", formulaicReadings.numbered.run_ratio);
      push("formulaic", "starters.ratio", formulaicReadings.starters.ratio);
      push("formulaic", "shape.short_sentence_ratio", formulaicReadings.shape.short_sentence_ratio);
      push("formulaic", "rhythm.std_raw", formulaicReadings.rhythm.raw.std);
      push("formulaic", "rhythm.std_normalised", formulaicReadings.rhythm.normalised.std);
      push("formulaic", "script.mixed_tail", formulaicReadings.script.mixed_script_tail);
    }
    const csvCodeReadings = r.code_signals || {};
    [["imports", csvCodeReadings.imports], ["guards", csvCodeReadings.guards], ["scaffolding", csvCodeReadings.scaffolding]]
      .forEach(([family, block]) => {
        if (!block) return;
        Object.entries(block).forEach(([key, value]) => {
          if (typeof value === "number" || typeof value === "boolean") {
            push("code_signals", `${family}.${key}`, value);
          }
        });
      });
    const csvCoach = r.coach || coachReport(r);
    if (csvCoach) {
      push("coach", "note", csvCoach.note);
      push("coach", "disclaimer", csvCoach.disclaimer);
      push("coach", "score_independent", Boolean(csvCoach.score_independent));
      push("coach", "count", csvCoach.count || 0);
      (csvCoach.flagged_sentences || []).forEach((item) => {
        push("coach_sentence", item.index, `${item.ai_probability} | ${item.text}`);
        (item.tells || []).forEach((tell) => {
          push("coach_tell", tell.key, `count=${tell.count} | ${(tell.examples || []).join(", ")}`);
        });
        (item.hints || []).forEach((hint) => push("coach_hint", item.index, hint));
        (item.suggested_edits || []).forEach((edit) => {
          const diff = edit.anchor_diff || {};
          push("coach_edit", edit.label,
            `revised=${edit.revised} | anchors_ok=${Boolean(diff.ok)} | ${(diff.warnings || []).join("; ")}`);
        });
      });
    }
    return rows.map((row) => row.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\r\n");
  }

  function download(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }

  function exportReport(kind) {
    if (!state.result) return;
    const r = state.result;
    const stem = `veriguard-${r.submission_id}`;
    if (kind === "txt") {
      download(`${stem}.txt`, buildReportText(r), "text/plain;charset=utf-8");
    } else {
      download(`${stem}.csv`, buildReportCsv(r), "text/csv;charset=utf-8");
    }
    toast(`Report exported as .${kind}`, "success");
  }

  /* ────────────────────────────── samples ───────────────────────────── */
  const EMBEDDED_SAMPLES = [
    {
      label: "Human essay",
      mode: "essay",
      file: "sample_essay.txt",
      text: "Dear Principal,\n\nYou want only students with a grade average of at least a B to be able to play sports. Some students aren't good at, for an example, math so they might be getting say a C they are really good and love the sport.\n\nAre you going to kick them off the team? Or say they can't play? They might not be the smartest in the class but why can't they play? Maybe they could get a touter but are you still going to say no if no improvements are made? Well think of it this way if you loved basketball and you were trying out for the team. You had made it but on your next report card you got an average of C. The coach says you can't play unless you get your grades to a B. So you get a touter. No improvements are made. None! You still have a C. You get kicked off. You feel horrible. So I am just asking if you let it be an average of C. Some students have difficulty learning I know I do.\n\nPlease, because if it were you how would you feel?\n\nMost students have a grade average of C. If they can get it up to a B\n\nthan great. What about the ones who can't? Are you going to say no to sports and other school activities? Think about it. What if they are doing their best but can't get a B average? I am asking that you let it be C. Please don't change the school policy. It would be a great if you could leave it.\n\nThanks a lot and remember \"What if it was you?\".\n\nSincerely,\n\nSTUDENT_NAME\n",
    },
    {
      label: "AI-style essay",
      mode: "essay",
      file: "sample_essay_ai.txt",
      text: "It's important that you engage in physical activities that are enjoyable, such as soccer. I believe that people should participate in sports like soccer.\n\nSoccer is a fun sport that allows you to work together with others and have a good time. In today's world, people often communicate through text messages rather than face-to-face conversations. By playing soccer, you can communicate with others in person and learn how to work with people you may not necessarily get along with. This skill will be valuable in the future as you navigate through different social situations.\n\nPlaying soccer also allows you to spend time with your friends and potentially meet new people. It's a great way to bond with others and form new friendships. In life, it's not just about winning; it's about having fun and enjoying the process. Playing soccer with others can be a fun and fulfilling experience.\n\nAdditionally, playing soccer can be beneficial for your health. It's a great way to get some exercise and improve your physical fitness. It's also a great way to stay active and healthy, which can have positive effects on your overall well-being.\n\nIn conclusion, soccer is a fun and enjoyable sport that has many benefits for both your physical and mental health. I encourage everyone to participate in sports like soccer and make physical activity a regular part of their daily routine. It's a great way to stay active, healthy, and happy.\n",
    },
    {
      label: "Human code",
      mode: "code",
      file: "sample_code.py",
      text: "import sys\nfrom collections import defaultdict\n\n\ndef dfs(root, links):\n    status = {}\n    ans = 0\n    q = [(r, 0, 1) for r in root]\n    while q:\n        node = q.pop()\n        if node[1] == 0:\n            v, _, d = node\n            ans = max(ans, d)\n            q.append((v, 1))\n            status[v] = 1\n            d += 1\n            for u in links[v]:\n                if u in status:\n                    if status[u] == 1:\n                        return False\n                else:\n                    q.append((u, 0, d))\n        else:\n            status[node[0]] = 2\n    return ans\n\n\nn = int(input())\nlinks = defaultdict(set)\nmay_root = set()\nin_cnt = defaultdict(lambda: 0)\nfor i, line in enumerate(sys.stdin):\n    aaa = list(map(int, line.split()))\n    j = aaa[0] - 1\n    a, b = (i, j) if i < j else (j, i)\n    prev = a * 1000 + b\n    may_root.add(prev)\n\n    for j in aaa[1:]:\n        j -= 1\n        a, b = (i, j) if i < j else (j, i)\n        key = a * 1000 + b\n        links[prev].add(key)\n        in_cnt[key] += 1\n        prev = key\nmay_root = {r for r in may_root if in_cnt[r] == 0}\n\nif not may_root:\n    print(-1)\n    exit()\n\nans = dfs(may_root, links)\nif ans == False:\n    print(-1)\n    exit()\n\nprint(ans)\n",
    },
    {
      label: "AI-style code",
      mode: "code",
      file: "sample_code_ai.py",
      text: "def main():\n    import sys\n    import time\n    input = sys.stdin.buffer.readline\n    start = time.time()\n    N = int(input())\n    A = [tuple(map(int, input().split())) for i in range(N)]\n\n    id = [0]*N\n    Lock = [-1]*N\n    ans = 0\n    min_id = 0\n    M = (N*(N-1)) // 2\n\n    while(min_id < N-1):\n        now = time.time()\n        if now - start > 2:\n            ans = M+1\n            break\n        ans += 1\n        if ans > M:\n            break\n        tmp = set()\n        for i in range(N):\n            if id[i] >= N-1:\n                continue\n            else:\n                if Lock[i] >= 0:\n                    continue\n                else:\n                    a = A[i][id[i]]\n                    if Lock[a-1] == i and id[a-1] < N-1 and A[a-1][id[a-1]] == i+1 and i not in tmp:\n                        Lock[a-1] = -1\n                        id[a-1] += 1\n                        tmp.add(a-1)\n                        id[i] += 1\n                    else:\n                        if i not in tmp:\n                            Lock[i] = A[i][id[i]]-1\n        min_id = min(id)\n    if ans > M:\n        print(-1)\n    else:\n        print(ans)\n\nmain()\n",
    },
  ];

  async function loadSample() {
    const sample = EMBEDDED_SAMPLES[state.sampleIndex % EMBEDDED_SAMPLES.length];
    state.sampleIndex += 1;
    let text = sample.text;
    let source = "embedded";
    if (state.backend && state.ready) {
      try {
        const res = await fetch(`${API}/samples/${sample.file}`);
        if (res.ok) {
          const body = await res.text();
          if (body.trim().length > 20) {
            text = body.replace(/\r\n/g, "\n");
            source = "corpus";
          }
        }
      } catch (_) {
        /* keep the embedded fallback */
      }
    }
    $("#editor").value = text;
    setMode(sample.mode);
    updateMeta();
    $("#editor").scrollTop = 0;
    toast(`Loaded ${sample.label.toLowerCase()} · ${source === "corpus" ? "real corpus row" : "bundled fallback"}`, "success", 2600);
  }

  /* ────────────────────────────── wiring ───────────────────────────── */
  function initTabs() {
    const tabs = $$(".tab");
    const panels = $$(".tab-panel");

    function select(tab, moveFocus = false) {
      tabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle("is-active", active);
        t.setAttribute("aria-selected", String(active));
        t.tabIndex = active ? 0 : -1;
      });
      panels.forEach((p) => {
        p.classList.toggle("is-active", p.dataset.panel === tab.dataset.tab);
      });
      if (moveFocus) tab.focus();
      /* Narrow viewports scroll the rail; keep the chosen tab in view. */
      tab.scrollIntoView({ block: "nearest", inline: "nearest" });
      if (tab.dataset.tab === "benchmark") {
        renderBenchmark();
        renderUnitCharts();
      }
    }

    tabs.forEach((tab, i) => {
      tab.addEventListener("click", () => select(tab));
      tab.addEventListener("keydown", (e) => {
        const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        let nextIndex = null;
        if (step) nextIndex = (i + step + tabs.length) % tabs.length;
        if (e.key === "Home") nextIndex = 0;
        if (e.key === "End") nextIndex = tabs.length - 1;
        if (nextIndex === null) return;
        e.preventDefault();
        select(tabs[nextIndex], true);
      });
    });
  }

  function initDropzone() {
    const zone = $("#dropzone");
    const input = $("#file-input");
    zone.addEventListener("click", () => input.click());
    zone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); }
    });
    input.addEventListener("change", () => {
      if (input.files && input.files[0]) handleFile(input.files[0]);
      input.value = "";
    });
    ["dragenter", "dragover"].forEach((evt) =>
      zone.addEventListener(evt, (e) => { e.preventDefault(); zone.classList.add("is-dragging"); })
    );
    ["dragleave", "drop"].forEach((evt) =>
      zone.addEventListener(evt, (e) => { e.preventDefault(); zone.classList.remove("is-dragging"); })
    );
    zone.addEventListener("drop", (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (file) handleFile(file);
    });
    // Allow dropping anywhere on the editor
    const editor = $("#editor");
    editor.addEventListener("dragover", (e) => e.preventDefault());
    editor.addEventListener("drop", (e) => {
      e.preventDefault();
      const file = e.dataTransfer?.files?.[0];
      if (file) handleFile(file);
    });
  }

  function init() {
    initTheme();
    initPaper();
    initTabs();
    initDropzone();

    const editor = $("#editor");
    editor.addEventListener("input", updateMeta);
    editor.addEventListener("scroll", syncGutter);
    editor.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); runScan(); }
      if (e.key === "Tab") {
        e.preventDefault();
        const start = editor.selectionStart;
        editor.value = `${editor.value.slice(0, start)}    ${editor.value.slice(editor.selectionEnd)}`;
        editor.selectionStart = editor.selectionEnd = start + 4;
        updateMeta();
      }
    });

    $$(".mode-btn").forEach((btn) => btn.addEventListener("click", () => setMode(btn.dataset.mode)));
    $("#scan-btn").addEventListener("click", runScan);
    $("#sample-btn").addEventListener("click", loadSample);
    $("#clear-btn").addEventListener("click", () => {
      editor.value = "";
      updateMeta();
      editor.focus();
    });
    $("#export-txt").addEventListener("click", () => exportReport("txt"));
    $("#export-csv").addEventListener("click", () => exportReport("csv"));
    $("#copy-hash").addEventListener("click", async () => {
      if (!state.result) return;
      try {
        await navigator.clipboard.writeText(state.result.sha256);
        toast("SHA-256 copied", "success");
      } catch (_) {
        toast("Clipboard blocked — select the hash manually", "error");
      }
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".seg") && !e.target.closest("#tooltip")) {
        const tooltip = $("#tooltip");
        tooltip.classList.remove("is-visible");
        tooltip.hidden = true;
      }
    });

    window.addEventListener("resize", debounce(() => { autoGrowEditor(); syncGutter(); }, 180));

    updateMeta();
    loadStaticCalibration();
    pingBackend().then((ok) => {
      if (!ok) {
        toast("Backend not running — offline heuristic engine active. Start `uvicorn backend.main:app` for the trained ensemble.", "info", 7000);
      } else if (!state.ready) {
        toast("Backend is up but models are missing. Run `python src/train.py`.", "error", 8000);
      }
    });
  }

  document.addEventListener("DOMContentLoaded", init);

  /* Pure measurement functions, exposed so a harness can compare them against
     the Python implementation without scraping the UI. */
  window.__VG_METRICS__ = {
    syllables, lexicalProfile, surfaceTells, essayFeatures, codeFeatures,
    humanSignals, artifactFlags, punctuationMetrics, semanticDrift, codeSignals,
    stripLineMarkers, formulaicSignals, applyFormulaicOverride, invisibleScan,
    normalizeForScoring, offlineAnalyze, detectMode, splitSentences, segmentUnits, segmentRule,
    buildOfflineSegments, shortTextMessage,
    anchorDiff, coachReport, verdictLabel, buildReportText, buildReportCsv,
  };
})();
