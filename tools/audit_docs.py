"""Audit the docs: every number quoted in README or the plain-language guide must
still match the artifact it came from, and the API must serve those same numbers.

Read-only. Prints PASS/FAIL per assertion and exits non-zero on any failure.

    python -m tools.audit_docs
    python -m tools.audit_docs --api http://127.0.0.1:8000

The README change log (§15) is excluded from the stale-token scan on purpose: a
change log is supposed to keep the numbers that were true when the entry was
written. The live sections are the ones that must never drift.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
GUIDE = (ROOT / "docs" / "how-ai-text-detection-works.txt").read_text(encoding="utf-8")
HISTORY = README[README.index("## 15."):]

fx = json.loads((ROOT / "models" / "forensic_measurements.json").read_text(encoding="utf-8"))
code = json.loads((ROOT / "models" / "code_tell_measurements.json").read_text(encoding="utf-8"))
comp = json.loads((ROOT / "models" / "compression_measurements.json").read_text(encoding="utf-8"))
formulaic = json.loads((ROOT / "models" / "formulaic_measurements.json").read_text(encoding="utf-8"))
humanizer = json.loads((ROOT / "models" / "humanizer_measurements.json").read_text(encoding="utf-8"))
adversarial = json.loads((ROOT / "models" / "adversarial_measurements.json").read_text(encoding="utf-8"))
agreement = json.loads((ROOT / "models" / "agreement_measurements.json").read_text(encoding="utf-8"))

fx_rows = {row["signal"]: row for row in fx["signals"]}
code_rows = {row["signal"]: row for row in code["signals"]}

failures: list[str] = []
checks = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global checks
    checks += 1
    print(("PASS  " if condition else "FAIL  ") + label + ("" if condition else f"  {detail}"))
    if not condition:
        failures.append(label)


def get(url: str, timeout: int = 8) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    # --- Guide: quoted forensic readings ----------------------------------------
    comma = fx_rows["punctuation.comma_per_100"]
    punct = fx_rows["punctuation.punct_per_100_words"]
    entropy = fx_rows["punctuation.punct_ngram_entropy"]
    nbsp = fx_rows["punctuation.nbsp"]
    zero = fx_rows["punctuation.zero_width"]
    smart = fx_rows["punctuation.smart_quotes"]
    mean = fx_rows["drift.mean_cosine"]
    stdev = fx_rows["drift.stdev_cosine"]
    flat = fx_rows["drift.flatness"]
    jump = fx_rows["drift.jump_rate"]

    for name, r in (("comma", comma), ("punct", punct), ("drift spread", stdev),
                    ("flatness", flat), ("smart quotes", smart)):
        check(f"guide quotes {name} AUC {r['auc']:.3f}", f"{r['auc']:.3f}" in GUIDE)
        if name in ("comma", "punct"):
            check(f"guide quotes {name} controlled AUC {r['auc_within_length_quartiles']:.3f}",
                  f"{r['auc_within_length_quartiles']:.3f}" in GUIDE)

    check("guide comma means 5.72 / 3.66",
          f"{comma['ai_mean']:.2f}" in GUIDE and f"{comma['human_mean']:.2f}" in GUIDE)
    check("guide punct means 13.74 / 11.71",
          f"{punct['ai_mean']:.2f}" in GUIDE and f"{punct['human_mean']:.2f}" in GUIDE)
    check("guide entropy means 3.70 / 4.00",
          f"{entropy['ai_mean']:.2f}" in GUIDE and f"{entropy['human_mean']:.2f}" in GUIDE)
    check("guide nbsp means 0.79 / 0.07",
          f"{nbsp['human_mean']:.2f}" in GUIDE and f"{nbsp['ai_mean']:.2f}" in GUIDE)
    check("guide zero-width means 0.00 / 0.02",
          f"{zero['human_mean']:.2f}" in GUIDE and f"{zero['ai_mean']:.2f}" in GUIDE)
    check("guide smart-quote means 0.13 / 0.13",
          f"{smart['human_mean']:.2f}" in GUIDE and f"{smart['ai_mean']:.2f}" in GUIDE)
    check("guide drift means 0.143 / 0.123",
          f"{mean['human_mean']:.3f}" in GUIDE and f"{mean['ai_mean']:.3f}" in GUIDE)
    check("guide spread 0.0915 / 0.0790",
          f"{stdev['human_mean']:.4f}" in GUIDE and f"{stdev['ai_mean']:.4f}" in GUIDE)
    check("guide flatness 0.917 / 0.928",
          f"{flat['human_mean']:.3f}" in GUIDE and f"{flat['ai_mean']:.3f}" in GUIDE)
    check("guide jump 0.747 / 0.827",
          f"{jump['human_mean']:.3f}" in GUIDE and f"{jump['ai_mean']:.3f}" in GUIDE)

    stack = fx["stacked"]
    for key in ("ensemble_auc", "ensemble_plus_forensics_auc", "cv_auc"):
        check(f"guide forensics {key} {stack[key]:.4f}", f"{stack[key]:.4f}" in GUIDE)

    # --- Guide: code readings ----------------------------------------------------
    func = code_rows["guards.function_count"]
    imports = code_rows["imports.import_count"]
    comments = code_rows["scaffolding.commented_code_lines"]
    debug = code_rows["scaffolding.debug_comment_count"]
    sorted_ratio = code_rows["imports.import_sorted_ratio"]
    raise_vt = code_rows["guards.raise_value_or_type"]

    check("guide code function AUC 0.549", f"{func['auc']:.3f}" in GUIDE)
    check("guide code function controlled 0.545",
          f"{func['auc_within_length_quartiles']:.3f}" in GUIDE)
    check("guide code function means 0.16 / 0.06",
          f"{func['ai_mean']:.2f}" in GUIDE and f"{func['human_mean']:.2f}" in GUIDE)
    check("guide code imports 0.637 / 0.410",
          f"{imports['human_mean']:.3f}" in GUIDE and f"{imports['ai_mean']:.3f}" in GUIDE)
    check("guide code imports AUC 0.463", f"{imports['auc']:.3f}" in GUIDE)
    check("guide code commented-out 0.364 / 0.141",
          f"{comments['human_mean']:.3f}" in GUIDE and f"{comments['ai_mean']:.3f}" in GUIDE,
          f"{comments['human_mean']} / {comments['ai_mean']}")
    check("guide code debug comments 0.195 / 0.045",
          f"{debug['human_mean']:.3f}" in GUIDE and f"{debug['ai_mean']:.3f}" in GUIDE,
          f"{debug['human_mean']} / {debug['ai_mean']}")
    check("guide code debug AUC 0.468", f"{debug['auc']:.3f}" in GUIDE)
    check("guide sorted ratio 0.766 / 0.759",
          f"{sorted_ratio['ai_mean']:.3f}" in GUIDE and
          f"{sorted_ratio['human_mean']:.3f}" in GUIDE)
    check("guide sorted blocks AUC 0.507", f"{sorted_ratio['auc']:.3f}" in GUIDE)
    check("guide raise-vt 0.003 / 0.000",
          f"{raise_vt['human_mean']:.3f}" in GUIDE and f"{raise_vt['ai_mean']:.3f}" in GUIDE)
    cstack = code["stacked"]
    for key in ("ensemble_auc", "ensemble_plus_code_tells_auc", "cv_auc"):
        check(f"guide code {key} {cstack[key]:.4f}", f"{cstack[key]:.4f}" in GUIDE)

    # --- README §10 tables -------------------------------------------------------
    for label, rows in (("forensics", fx["signals"][:6]), ("code", code["signals"][:6])):
        for r in rows:
            check(f"README {label} row {r['signal']}",
                  r["signal"] in README and f"{r['auc']:.3f}" in README and
                  f"{r['auc_within_length_quartiles']:.3f}" in README)

    check("README forensics stack out-of-fold", f"{stack['cv_auc']:.4f}" in README)
    check("README code stack out-of-fold", f"{cstack['cv_auc']:.4f}" in README)
    check("README compression stack out-of-fold", f"{comp['stacked']['cv_auc']:.4f}" in README)
    check("README quotes zero-width AUC 0.505 / 0.507",
          f"{zero['auc']:.3f}" in README and f"{zero['auc_within_length_quartiles']:.3f}" in README,
          f"{zero['auc']} / {zero['auc_within_length_quartiles']}")
    check("README quotes NBSP AUC 0.393 / 0.419",
          f"{nbsp['auc']:.3f}" in README and f"{nbsp['auc_within_length_quartiles']:.3f}" in README,
          f"{nbsp['auc']} / {nbsp['auc_within_length_quartiles']}")
    check("guide quotes zero-width AUC 0.505 / 0.507",
          f"{zero['auc']:.3f}" in GUIDE and f"{zero['auc_within_length_quartiles']:.3f}" in GUIDE)
    check("guide quotes NBSP AUC 0.393 / 0.419",
          f"{nbsp['auc']:.3f}" in GUIDE and f"{nbsp['auc_within_length_quartiles']:.3f}" in GUIDE)
    check("README names the provenance module",
          "Invisible-character provenance" in README and "src/provenance.py" in README)
    check("guide documents the provenance scan",
          "(f) Invisible characters" in GUIDE and "U+200B" in GUIDE and "suspicious" in GUIDE)

    # --- Humanizer benchmark (Phase 4a) -----------------------------------------
    hgroups = {g["group"]: g for g in humanizer["groups"]}
    check("README names humanizer dataset", humanizer["dataset"] in README)
    for key in ("human", "ai_raw", "humanized"):
        rate = hgroups[key]["pct_flagged_at_80"]
        check(f"README humanizer {key} flagged rate {rate:.2f}%",
              f"{rate:.2f}%" in README, f"{rate}")
    check("README humanizer per-tool table",
          all(h["humanizer"] in README for h in humanizer["humanizers"]))
    check("README states humanizer baseline limitation",
          "Phase 4a baseline" in README and "no such head is trained" in README)

    # --- Adversarial input hygiene (Phase 2) ------------------------------------
    check("README names adversarial tool", "tools.measure_adversarial" in README)
    check("README adversarial clean AUC", f"{adversarial['clean']['auc']:.4f}" in README)
    adv_targets = [row for row in adversarial["attacks"] if row["normalizer_targets_it"]]
    adv_style = [row for row in adversarial["attacks"] if not row["normalizer_targets_it"]]
    for row in adv_targets:
        check(f"README adversarial {row['attack']} before/after AUC",
              f"{row['before_auc']:.4f}" in README and f"{row['after_auc']:.4f}" in README,
              f"{row['before_auc']} -> {row['after_auc']}")
        check(f"README adversarial {row['attack']} restored 100%",
              row["normalization"]["restored_exact_pct"] == 100.0
              and "restored exactly" in README)
    check("README style attacks reported unchanged",
          all(row["attack"] in README for row in adv_style)
          and "makes no claim to fix" in README)
    check("guide documents Phase 2 normalizer and attack table",
          "src/normalize.py" in GUIDE
          and "tools/measure_adversarial.py" in GUIDE
          and "models/adversarial_measurements.json" in GUIDE
          and all(f"{row['attack']} {row['before_auc']:.4f} -> {row['after_auc']:.4f}" in GUIDE
                  for row in adv_targets)
          and all(f"{row['attack']} {row['before_auc']:.4f}" in GUIDE for row in adv_style)
          and f"{adversarial['clean']['auc']:.4f}" in GUIDE
          and "no immunity claim" in GUIDE)

    # --- Cross-model agreement, margin label and Coach (Phase 5) ----------------
    agr_e = agreement["modes"]["essay"]
    agr_c = agreement["modes"]["code"]
    agr_coach = agreement["coach"]
    check("README names Phase 5 Coach, jury, margin and agreement",
          "src/coach.py" in README and "tools/measure_agreement.py" in README
          and "/anchor-diff" in README and "anchor_diff" in README
          and "confidence_kind" in README
          and "not a calibrated probability" in README
          and "Pattern index, not a probability of authorship." in README
          and "Evidence jury" in README)
    check("README Phase 5 agreement split rates",
          f"{agr_e['split']['rate'] * 100:.1f} %" in README
          and f"{agr_c['split']['rate'] * 100:.1f} %" in README,
          f"{agr_e['split']['rate']:.4f} / {agr_c['split']['rate']:.4f}")
    check("README Phase 5 agreement accuracy unanimous vs split",
          f"{agr_e['agreement_vs_truth']['unanimous']['accuracy'] * 100:.2f} %" in README
          and f"{agr_e['agreement_vs_truth']['split']['accuracy'] * 100:.2f} %" in README)
    check("README Phase 5 high-band override counts",
          f"{agr_e['high_band_override']['would_be_overridden']} of "
          f"{agr_e['high_band_override']['weighted_high_band']}" in README
          and f"{agr_c['high_band_override']['would_be_overridden']} of "
              f"{agr_c['high_band_override']['weighted_high_band']}" in README)
    check("README Phase 5 Coach audit numbers",
          f"{agr_coach['sentences_with_named_tell']}/{agr_coach['flagged_shown']}" in README
          and f"{agr_coach['share_named_tell'] * 100:.2f} %" in README
          and f"{agr_coach['flagged_total']} prose sentences" in README
          and f"{agr_coach['mechanical_edits']} mechanical edit" in README)
    check("guide documents Phase 5 Coach, jury, margin and agreement",
          "src/coach.py" in GUIDE
          and "tools.measure_agreement" in GUIDE
          and "models/agreement_measurements.json" in GUIDE
          and "frontend/calibration.json" in GUIDE
          and "/anchor-diff" in GUIDE
          and "confidence_kind" in GUIDE
          and "not a calibrated probability" in GUIDE
          and "Pattern index, not a probability of authorship." in GUIDE
          and f"{agr_e['split']['rate'] * 100:.1f}%" in GUIDE
          and f"{agr_c['split']['rate'] * 100:.1f}%" in GUIDE
          and f"{agr_coach['sentences_with_named_tell']}/{agr_coach['flagged_shown']}" in GUIDE
          and f"{agr_coach['share_named_tell'] * 100:.2f}%" in GUIDE,
          "Phase 5 tokens/numbers missing from guide")

    # --- Publication hygiene -----------------------------------------------------
    LIVE = README.replace(HISTORY, "")
    for stale in ("132 checks", "169 checks", "105 checks", "135 checks",
                  "40 marks", "0.780", "0.9605", "0.7346", "0.8905", "0.8964",
                  "**221** offline checks", "221 offline checks", "**209** offline checks"):
        check(f"no stale token in live docs: {stale}", stale not in LIVE and stale not in GUIDE)
    check("README counts 258 offline", "**258** offline checks" in README)
    check("guide counts 258 offline", "258 offline checks" in GUIDE and "--api adds the live API checks" in GUIDE)
    check("guide has 3.7", "3.7 Advanced signals" in GUIDE)
    check("guide names every new family",
          all(word in GUIDE for word in ("Punctuation skeleton", "Transport characters",
                                         "Sentence-to-sentence drift", "Code structure",
                                         "Invisible characters", "Formulaic structure")))
    f_gate = formulaic["effect"]["gate"]
    check("guide formulaic trigger rates",
          f"{f_gate['human_documents']}/{formulaic['split']['human']:,} human"
          f" ({f_gate['human_rate']:.2f}%)" in GUIDE
          and f"{f_gate['ai_documents']}/{formulaic['split']['ai']:,} AI"
              f" ({f_gate['ai_rate']:.2f}%)" in GUIDE,
          f"{f_gate['human_rate']} / {f_gate['ai_rate']}")
    check("guide formulaic fixture lift", "32.18%" in GUIDE and "80.00%" in GUIDE)
    check("guide names the header rule",
          "multi-part skeleton" in GUIDE and "two or more" in GUIDE)
    check("README names the header rule", "two or more `Part N` headers" in README)
    check("README formulaic row",
          "Formulaic structure floor" in README and "40 of 1,629 AI" in README)
    check("README names the regression fixture",
          "data/regression/numbered_ai_essay.txt" in README)

    # --- Live API calibration must equal the artifact ----------------------------
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="", help="base URL, e.g. http://127.0.0.1:8000")
    args = parser.parse_args()

    if not args.api:
        print("\nSKIP  live API checks (pass --api http://127.0.0.1:8000)")
    else:
        base = args.api.rstrip("/")
        try:
            fx_api = get(f"{base}/forensics-calibration")
            code_api = get(f"{base}/code-tell-calibration")
            form_api = get(f"{base}/formulaic-calibration")
        except Exception as exc:  # noqa: BLE001 - the audit wants the reason, not a traceback
            check("live calibration endpoints reachable", False, repr(exc))
        else:
            check("live forensics calibration reachable", fx_api.get("available") is True)
            check("live forensics documents", fx_api["documents"] == fx["split"]["documents"])
            check("live forensics top signal",
                  fx_api["top_signals"][0]["signal"] == fx["signals"][0]["signal"])
            check("live forensics top AUC", fx_api["top_signals"][0]["auc"] == fx["signals"][0]["auc"])
            check("live forensics stacked AUC",
                  fx_api["stacked_auc"] == stack["ensemble_plus_forensics_auc"])
            check("live forensics cv AUC", fx_api["cv_auc"] == stack["cv_auc"])
            check("live forensics verdict", fx_api["verdict"] == fx["verdict"])
            check("live code calibration reachable", code_api.get("available") is True)
            check("live code documents", code_api["documents"] == code["split"]["documents"])
            check("live code top signal",
                  code_api["top_signals"][0]["signal"] == code["signals"][0]["signal"])
            check("live code top AUC", code_api["top_signals"][0]["auc"] == code["signals"][0]["auc"])
            check("live code stacked AUC",
                  code_api["stacked_auc"] == cstack["ensemble_plus_code_tells_auc"])
            check("live code cv AUC", code_api["cv_auc"] == cstack["cv_auc"])
            check("live code verdict", code_api["verdict"] == code["verdict"])
            check("live formulaic calibration reachable", form_api.get("available") is True)
            check("live formulaic documents", form_api["documents"] == formulaic["split"]["documents"])
            check("live formulaic trigger", form_api["trigger"] == f_gate)
            check("live formulaic moved", form_api["moved"] == formulaic["effect"]["moved"])
            check("live formulaic verdict", form_api["verdict"] == formulaic["verdict"])

            request = urllib.request.Request(
                f"{base}/analyze",
                data=json.dumps({
                    "text": "The river\u200bwas wide and the fields drank slowly every spring. " * 3,
                    "mode": "essay",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    prov = json.loads(response.read().decode("utf-8")).get("provenance") or {}
            except Exception as exc:  # noqa: BLE001 - report the reason
                check("live provenance scan reachable", False, repr(exc))
            else:
                check("live provenance inline count", prov.get("inline_zero_width") == 3,
                      str(prov.get("inline_zero_width")))
                check("live provenance verdict", prov.get("verdict") == "suspicious",
                      str(prov.get("verdict")))

    print()
    print(f"{checks} assertions, {len(failures)} failed")
    if failures:
        print("FAILURES: " + "; ".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
