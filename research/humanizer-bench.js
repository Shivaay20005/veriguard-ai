/* Humanizer benchmark probe.
 *
 * Runs inside the VeriGuard dashboard page (same origin as /analyze) so every
 * document is scored by the shipped API, not by a re-implementation.
 *
 * Source data: wasitaigenerated/ai-text-detection-benchmark, 2026-09 edition
 * (CC-BY-4.0 texts, MIT code). 2,572 rows, six humanizers, third-party detector
 * scores published per row. Nothing is edited after a score comes back.
 *
 * Usage from the MCP tool:
 *   { sourcePath: "research/humanizer-bench.js", format: "script" }
 *   then evaluate: __hb.load(10); __hb.plan(); __hb.score(45); __hb.report()
 */
(() => {
  const S = (window.__hb = window.__hb || {
    rows: null,
    page: 0,
    queue: [],
    done: [],
    failed: [],
    meta: null,
  });

  const DATA = "wasitaigeneratedcom/ai-detector-benchmark-2026-09";
  const ENC = encodeURIComponent(DATA);

  async function getJSON(url) {
    let last = "";
    for (let attempt = 0; attempt < 6; attempt += 1) {
      try {
        const r = await fetch(url);
        if (r.ok) return await r.json();
        last = "http " + r.status;
      } catch (e) {
        last = String((e && e.message) || e);
      }
      await new Promise((res) => setTimeout(res, 200 * (attempt + 1)));
    }
    throw new Error("fetch failed: " + last);
  }

  function thin(r) {
    return {
      id: r.id,
      arm: r.group,
      humanizer: r.humanizer || null,
      generator: r.generator || null,
      label: r.label,
      words: r.words,
      text: r.text,
      their_tropa3: typeof r.tropa3_display === "number" ? r.tropa3_display : null,
      their_zerogpt: typeof r.zerogpt_ai_pct === "number" ? r.zerogpt_ai_pct : null,
    };
  }

  S.load = async (pages) => {
    S.rows = S.rows || [];
    for (let i = 0; i < pages; i += 1) {
      const off = S.page * 100;
      const j = await getJSON(
        "https://datasets-server.huggingface.co/rows?dataset=" + ENC +
        "&config=default&split=train&offset=" + off + "&length=100"
      );
      if (!j.rows || !j.rows.length) break;
      for (const x of j.rows) S.rows.push(x.row);
      S.page += 1;
      if (j.rows.length < 100) break;
    }
    return { rows: S.rows.length, page: S.page };
  };

  // Deterministic even sample over id-sorted rows: same rows on every run.
  function sample(rows, cap) {
    if (rows.length <= cap) return rows.slice();
    const step = rows.length / cap;
    const out = [];
    for (let i = 0; i < cap; i += 1) out.push(rows[Math.floor(i * step)]);
    return out;
  }
  const byId = (a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

  S.plan = (capHumanized = 300, capRaw = 120, capHuman = 120) => {
    const rows = S.rows || [];
    const usable = rows.filter((r) => r.text_available && typeof r.text === "string" && r.text.trim().length > 0);
    const hz = sample(usable.filter((r) => !!r.humanizer).sort(byId), capHumanized);
    const raw = sample(usable.filter((r) => !r.humanizer && r.label === "ai").sort(byId), capRaw);
    const hum = sample(usable.filter((r) => r.label === "human").sort(byId), capHuman);
    S.queue = [
      ...hz.map((r) => ({ ...thin(r), group: "humanized" })),
      ...raw.map((r) => ({ ...thin(r), group: "ai_raw" })),
      ...hum.map((r) => ({ ...thin(r), group: "human" })),
    ];
    S.done = [];
    S.failed = [];
    S.meta = {
      dataset: DATA,
      edition: "2026-09",
      total_rows: rows.length,
      usable: usable.length,
      humanized_available: usable.filter((r) => !!r.humanizer).length,
      ai_raw_available: usable.filter((r) => !r.humanizer && r.label === "ai").length,
      human_available: usable.filter((r) => r.label === "human").length,
    };
    return {
      ...S.meta,
      queued: S.queue.length,
      humanized: hz.length,
      ai_raw: raw.length,
      human: hum.length,
    };
  };

  S.score = async (n = 40) => {
    const batch = S.queue.splice(0, n);
    for (const item of batch) {
      const text = item.text.trim();
      try {
        const res = await fetch("/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, mode: "auto" }),
        });
        const body = await res.json();
        S.done.push({
          id: item.id,
          group: item.group,
          arm: item.arm,
          humanizer: item.humanizer,
          generator: item.generator,
          words: item.words,
          status: res.status,
          ai: body && body.verdict ? body.verdict.ai_percent : null,
          label: body && body.verdict ? body.verdict.label : null,
          gate: body && body.formulaic ? body.formulaic.gate : null,
          detail: res.status >= 400 ? body && body.detail : null,
        });
      } catch (e) {
        S.failed.push({ id: item.id, error: String((e && e.message) || e).slice(0, 160) });
      }
    }
    return { done: S.done.length, left: S.queue.length, failed: S.failed.length };
  };

  const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : null);
  const median = (a) => {
    if (!a.length) return null;
    const s = [...a].sort((x, y) => x - y);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  };
  const r1 = (x) => (x === null ? null : Math.round(x * 10) / 10);

  function describe(rows) {
    const scored = rows.filter((r) => typeof r.ai === "number");
    const refused = rows.filter((r) => r.status === 400);
    const failed = rows.filter((r) => r.status && r.status >= 500);
    const vals = scored.map((r) => r.ai);
    return {
      n: rows.length,
      scored: scored.length,
      refused_short: refused.length,
      failed,
      mean: r1(mean(vals)),
      median: r1(median(vals)),
      band_human: scored.filter((r) => r.ai < 65).length,
      band_mixed: scored.filter((r) => r.ai >= 65 && r.ai < 80).length,
      band_ai: scored.filter((r) => r.ai >= 80).length,
      pct_flagged_ai: scored.length ? r1((100 * scored.filter((r) => r.ai >= 80).length) / scored.length) : null,
    };
  }

  S.report = () => {
    const done = S.done;
    const groups = ["human", "ai_raw", "humanized"].map((g) => ({
      group: g,
      ...describe(done.filter((r) => r.group === g)),
    }));
    const byHumanizer = {};
    for (const r of done.filter((x) => x.group === "humanized")) {
      const k = r.humanizer || "?";
      (byHumanizer[k] = byHumanizer[k] || []).push(r);
    }
    const humanizers = Object.entries(byHumanizer)
      .map(([k, v]) => ({ humanizer: k, ...describe(v) }))
      .sort((a, b) => (a.mean ?? 999) - (b.mean ?? 999));
    const theirSide = {};
    for (const r of S.rows || []) {
      if (!r.text_available) continue;
      const k = r.humanizer ? "humanized" : r.label === "ai" ? "ai_raw" : "human";
      const o = theirSide[k] || (theirSide[k] = { t3: [], zg: [] });
      if (typeof r.tropa3_display === "number") o.t3.push(r.tropa3_display);
      if (typeof r.zerogpt_ai_pct === "number") o.zg.push(r.zerogpt_ai_pct);
    }
    return {
      meta: S.meta,
      path: location.origin,
      groups,
      humanizers,
      their_detectors: Object.fromEntries(
        Object.entries(theirSide).map(([k, v]) => [k, { n: v.t3.length, tropa3: r1(mean(v.t3)), zerogpt: r1(mean(v.zg)) }])
      ),
      failed: S.failed,
      items: done,
    };
  };
})();
