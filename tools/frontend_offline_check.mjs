/* Node parity harness for the offline browser heuristic.
   Loads frontend/app.js under a tiny DOM stub, compares segment units against
   the Python implementation (written to the JSON path in argv[2] by
   tools/check_frontend_offline.py) and checks the Phase 1 contract fields. */
import fs from "node:fs";

globalThis.window = globalThis;
globalThis.location = { protocol: "file:" };
globalThis.document = {
  documentElement: {},
  addEventListener() {},
  querySelector() { return null; },
  querySelectorAll() { return []; },
};
try { void globalThis.navigator; } catch {
  Object.defineProperty(globalThis, "navigator", { value: {} });
}
globalThis.localStorage = { getItem() { return null; }, setItem() {} };
globalThis.getComputedStyle = () => ({ getPropertyValue() { return ""; } });
globalThis.matchMedia = () => ({ matches: true });

(0, eval)(fs.readFileSync("frontend/app.js", "utf8"));
const M = window.__VG_METRICS__;
if (!M || typeof M.offlineAnalyze !== "function") {
  console.error("FAIL  frontend exports missing");
  process.exit(1);
}

let failed = 0;
function check(name, ok, detail = "") {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  " + detail : ""}`);
  if (!ok) failed += 1;
}

const expected = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const numbered = fs.readFileSync("data/regression/numbered_ai_essay.txt", "utf8");
const bullets = fs.readFileSync("data/regression/prose_bullets.md", "utf8");

for (const [label, text] of [["numbered_ai_essay", numbered], ["prose_bullets", bullets]]) {
  const jsUnits = M.segmentUnits(text);
  const pyUnits = expected[label];
  const same = jsUnits.length === pyUnits.length && jsUnits.every((u, i) =>
    u.text === pyUnits[i].text && u.kind === pyUnits[i].kind
    && u.is_prose === pyUnits[i].is_prose);
  check(`segment units match Python: ${label}`, same,
    `${jsUnits.length} units / ${jsUnits.filter((u) => u.is_prose).length} prose`);
}

const numRes = await M.offlineAnalyze(numbered, "essay");
check("numbered fixture: offline score clears 0.80",
  numRes.verdict.ai_probability >= 0.80 && numRes.verdict.band === "ai",
  `offline=${numRes.verdict.ai_percent}`);
const floor = M.applyFormulaicOverride(0.30, M.formulaicSignals(numbered));
check("numbered fixture: floor lifts a low raw score to >= 0.80",
  floor.probability >= 0.80,
  `0.30 -> ${(floor.probability * 100).toFixed(2)}`);
const reasons = (numRes.verdict.formulaic || {}).reasons || [];
check("numbered fixture: all four floor reasons",
  ["chatbot_preamble", "part_headers", "numbered_list", "repeated_starters"]
    .every((r) => reasons.includes(r)),
  reasons.join(","));
check("numbered fixture: report parity fields",
  numRes.verdict.reliable === true
  && numRes.segment_summary.total === 215
  && numRes.segment_summary.prose === 3
  && numRes.segment_summary.non_prose === 212
  && numRes.segment_summary.report_percent === 100
  && numRes.segments.filter((s) => s.is_prose === false).length === 212,
  `total=${numRes.segment_summary.total} prose=${numRes.segment_summary.prose} report=${numRes.segment_summary.report_percent}`);

const bulRes = await M.offlineAnalyze(bullets, "essay");
check("prose_bullets: 10 total / 6 prose / 4 bullets",
  bulRes.segment_summary.total === 10
  && bulRes.segment_summary.prose === 6
  && bulRes.segment_summary.non_prose === 4
  && bulRes.segments.filter((s) => s.kind === "bullet").length === 4
  && bulRes.segments.filter((s) => s.kind === "bullet").every((s) => s.is_prose === false),
  `total=${bulRes.segment_summary.total} prose=${bulRes.segment_summary.prose}`);
check("prose_bullets: reliable false under 300 words",
  bulRes.verdict.reliable === false && bulRes.verdict.words < 300,
  `words=${bulRes.verdict.words}`);

const base = "The quick brown fox jumps over the lazy dog while the careful student writes a clear paragraph about the history of science and the importance of checking every source. ";
const shortEssay = (base.repeat(4) + "A final short sentence closes the sample text with enough words.").split(/\s+/);
const text121 = shortEssay.slice(0, 121).join(" ");
const res121 = await M.offlineAnalyze(text121, "essay");
check("121-word sample: scores but reliable false",
  res121.verdict.reliable === false && res121.verdict.words === 121,
  `words=${res121.verdict.words} reliable=${res121.verdict.reliable}`);
const resLong = await M.offlineAnalyze(bullets.repeat(4), "essay");
check(">=300-word sample: reliable true",
  resLong.verdict.reliable === true && resLong.verdict.words >= 300,
  `words=${resLong.verdict.words} reliable=${resLong.verdict.reliable}`);

const refusal = "Text too short for reliable analysis. Please enter at least 30 words.";
check("25-word prose refused with exact backend wording",
  M.shortTextMessage("word ".repeat(25), "auto") === refusal);
check("29-word prose refused; 30-word prose allowed",
  M.shortTextMessage("word ".repeat(29), "auto") === refusal
  && M.shortTextMessage("word ".repeat(30), "auto") === null);
check("explicit code mode passes a short snippet",
  M.shortTextMessage("def add(a, b):\n    return a + b\n", "code") === null);

const rule = M.segmentRule;
check("20% document rule: below threshold inconclusive",
  rule(1, 18).report_percent === null && rule(1, 18).band === "inconclusive"
  && rule(1, 18).flagged_percent === 5.56);
check("20% document rule: at threshold numeric",
  rule(4, 20).report_percent === 20 && rule(4, 20).band === "ai");
check("20% document rule: zero prose inconclusive",
  rule(0, 0).report_percent === null && rule(0, 0).band === "inconclusive");

console.log(`\n${failed === 0 ? "OK" : "FAILED"}  frontend offline parity: ${failed} failed`);
process.exit(failed === 0 ? 0 : 1);
