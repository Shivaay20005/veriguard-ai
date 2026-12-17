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

// ---- Phase 2: pre-scoring normalizer mirror --------------------------------
const unitClean = "The river runs through the town and the fields drink slowly every spring.";
const unitAttacked =
  "Th\u0435 ri\u200bver\u00a0runs \u202ethrough\u202c the to\u00adwn and the " +
  "fields drink sl\u043ewly every spring.";
const unit = M.normalizeForScoring(unitAttacked);
check("normalizer restores mixed attack exactly",
  unit.text === unitClean
  && unit.record.families.homoglyph === 2
  && unit.record.families.zero_width === 1
  && unit.record.families.narrow_space === 1
  && unit.record.families.bidi_control === 2
  && unit.record.families.soft_hyphen === 1
  && unit.record.removed_count === 4
  && unit.record.replaced_count === 3
  && unit.record.offsets_total === 7
  && unit.record.offsets.every((row, i, arr) => i === 0 || row.index >= arr[i - 1].index),
  `${unit.record.removed_count} removed / ${unit.record.replaced_count} replaced`);

const russian = "\u0420\u0435\u043a\u0430 \u0442\u0435\u0447\u0435\u0442 \u0447\u0435\u0440\u0435\u0437 \u0433\u043e\u0440\u043e\u0434 \u0438 \u043f\u043e\u043b\u044f.";
const devanagari = "\u0928\u092e\u0938\u094d\u0924\u0947\u200d\u0926\u0941\u0928\u093f\u092f\u093e";
const arabic = "\u0627\u0644\u0633\u0644\u0627\u0645 \u200f\u0639\u0644\u064a\u0643\u0645";
const ruNorm = M.normalizeForScoring(russian);
const devaNorm = M.normalizeForScoring(devanagari);
const arNorm = M.normalizeForScoring(arabic);
check("pure-script words, Indic joiners and RTL bidi left alone",
  ruNorm.text === russian && ruNorm.record.changed === false
  && devaNorm.text === devanagari && devaNorm.record.changed === false
  && arNorm.text === arabic && arNorm.record.rtl_present === true && arNorm.record.changed === false,
  `ru=${ruNorm.record.changed} deva=${devaNorm.record.changed} ar=${arNorm.record.rtl_present}`);

const attackedNumbered = numbered
  .replace(/\bthe\b/g, "t\u200bh\u0435")
  .replace(/e/g, "\u0435")
  .replace(/ /g, (m, i) => (i % 23 === 0 ? "\u00a0" : m))
  .replace(/\band\b/g, "a\u00adnd")
  .replace(/\bof\b/g, "\u202eof\u202c");
const cleanNorm = M.normalizeForScoring(numbered);
const attackedNorm = M.normalizeForScoring(attackedNumbered);
check("numbered fixture: mixed attack normalizes back to clean text",
  attackedNorm.text === cleanNorm.text && attackedNorm.record.changed === true,
  `homoglyph=${attackedNorm.record.families.homoglyph} zero_width=${attackedNorm.record.families.zero_width}`);
const cleanOffline = await M.offlineAnalyze(numbered, "essay");
const attackedOffline = await M.offlineAnalyze(attackedNumbered, "essay");
check("numbered fixture: attacked text scores identically offline",
  attackedOffline.verdict.ai_probability === cleanOffline.verdict.ai_probability
  && attackedOffline.verdict.ai_percent === cleanOffline.verdict.ai_percent
  && attackedOffline.verdict.report_percent === cleanOffline.verdict.report_percent
  && attackedOffline.verdict.band === cleanOffline.verdict.band
  && attackedOffline.normalization.changed === true
  && cleanOffline.normalization.changed === false,
  `clean=${cleanOffline.verdict.ai_percent} attacked=${attackedOffline.verdict.ai_percent}`);
check("attacked text: provenance still inspects original bytes",
  attackedOffline.provenance.classes.zero_width > 0
  && attackedOffline.provenance.total > 0
  && attackedOffline.telemetry.chars === attackedNumbered.length
  && attackedOffline.telemetry.normalized_chars === numbered.length,
  `prov=${attackedOffline.provenance.total} chars=${attackedOffline.telemetry.chars}/${attackedOffline.telemetry.normalized_chars}`);

console.log(`\n${failed === 0 ? "OK" : "FAILED"}  frontend offline parity: ${failed} failed`);
process.exit(failed === 0 ? 0 : 1);
