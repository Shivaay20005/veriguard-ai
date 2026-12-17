"""VeriGuard AI — end-to-end verification.

Runs the trained bundles against the four bundled demo submissions, validates the
response contract the dashboard depends on, and (optionally) exercises the live API.

    python verify.py
    python verify.py --api http://127.0.0.1:8000

Exit code 0 = every hard check passed. Any failure prints the exact assertion and
returns 1, so this is safe to use as a pre-submission gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src.formulaic import _strip_images  # noqa: E402
from src.normalize import normalize_for_scoring  # noqa: E402
from src.parser import ParseError, extract_text_from_bytes  # noqa: E402
from src.predict import Analyzer  # noqa: E402
from src.provenance import invisible_scan  # noqa: E402

PASS = "PASS"
FAIL = "FAIL"
WARN = "WARN"
rows: list[tuple[str, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    rows.append((PASS if ok else FAIL, name, detail))


def warn(name: str, detail: str = "") -> None:
    rows.append((WARN, name, detail))


CONTRACT = {
    "submission_id": str,
    "sha256": str,
    "sha256_normalized": str,
    "normalization": dict,
    "timestamp": str,
    "engine": str,
    "mode": str,
    "routing": dict,
    "verdict": dict,
    "models": list,
    "features": list,
    "tells": list,
    "compression": dict,
    "forensics": dict,
    "code_signals": dict,
    "top_drivers": list,
    "segments": list,
    "segment_summary": dict,
    "telemetry": dict,
    "model_context": dict,
    "coach": dict,
}

REMOVED_SCOPE = ("projection", "cluster", "kmeans", "svd")


def validate_payload(label: str, res: dict) -> None:
    missing = [k for k, t in CONTRACT.items() if not isinstance(res.get(k), t)]
    check(f"{label}: response contract", not missing, f"missing/wrong: {missing}" if missing else f"{len(CONTRACT)} keys")

    extra = [k for k in REMOVED_SCOPE if k in res]
    check(f"{label}: removed scope absent", not extra, f"still present: {extra}" if extra else "no projection/cluster")

    verdict = res.get("verdict", {})
    prob = verdict.get("ai_probability")
    check(f"{label}: probability in [0,1]", isinstance(prob, (int, float)) and 0.0 <= prob <= 1.0, str(prob))
    check(f"{label}: verdict label", verdict.get("label") in {"LIKELY HUMAN", "MIXED / UNCERTAIN", "HIGH AI PROBABILITY"}, str(verdict.get("label")))
    check(f"{label}: risk band", verdict.get("risk") in {"low", "medium", "high"}, str(verdict.get("risk")))

    # The label must be derived from the number, not chosen independently of it:
    # a page that prints 63.7 % and says HIGH AI is the bug this band exists to stop.
    # Phase 5: a split five-model vote overrides the label to MIXED / UNCERTAIN
    # without touching the score.
    agreement = verdict.get("model_agreement") or {}
    disagree = bool(agreement.get("disagree"))
    if isinstance(prob, (int, float)):
        expected_label = (
            "MIXED / UNCERTAIN" if disagree
            else "LIKELY HUMAN" if prob < C.VERDICT_THRESHOLDS["human_max"]
            else "MIXED / UNCERTAIN" if prob < C.VERDICT_THRESHOLDS["ai_min"]
            else "HIGH AI PROBABILITY"
        )
        check(
            f"{label}: band matches probability",
            verdict.get("label") == expected_label,
            f"{prob:.4f} -> {verdict.get('label')}" + (" (model disagreement)" if disagree else ""),
        )
        check(
            f"{label}: disagreement override consistent",
            (verdict.get("band_override") == "model_disagreement") == disagree
            and (verdict.get("risk") == "medium" if disagree else True),
            f"override={verdict.get('band_override')} risk={verdict.get('risk')}",
        )
        margin = round(abs(float(prob) - 0.5) * 200, 2)
        check(
            f"{label}: margin labelled as margin",
            verdict.get("confidence_kind") == "margin"
            and isinstance(verdict.get("margin"), (int, float))
            and abs(float(verdict["margin"]) - margin) < 0.011
            and abs(float(verdict.get("confidence", -1)) - margin) < 0.011,
            f"kind={verdict.get('confidence_kind')} margin={verdict.get('margin')}",
        )

    # Human relief: raw and adjusted must both be present, relief may only ever
    # lower the number, never above its cap, and never inside the high band.
    model_prob = verdict.get("model_probability")
    relief = verdict.get("human_relief") or {}
    check(
        f"{label}: raw model probability",
        isinstance(model_prob, (int, float)) and 0.0 <= float(model_prob) <= 1.0,
        str(model_prob),
    )
    applied = relief.get("applied_points")
    cap = relief.get("max_points")
    check(
        f"{label}: relief within cap",
        isinstance(applied, (int, float)) and isinstance(cap, (int, float))
        and -1e-9 <= float(applied) <= float(cap) + 1e-9,
        f"{applied} / cap {cap}",
    )
    if isinstance(prob, (int, float)) and isinstance(model_prob, (int, float)):
        pre_override = verdict.get("pre_override_probability")
        check(
            f"{label}: pre-override probability present",
            isinstance(pre_override, (int, float)),
            str(pre_override),
        )
        if isinstance(pre_override, (int, float)):
            check(
                f"{label}: relief never raises score",
                float(pre_override) <= float(model_prob) + 1e-9,
                f"{model_prob:.4f} -> {pre_override:.4f}",
            )
            check(
                f"{label}: floor never lowers score",
                float(prob) >= float(pre_override) - 1e-9,
                f"{pre_override:.4f} -> {prob:.4f}",
            )
            check(
                f"{label}: override only in essay mode",
                res.get("mode") == "essay" or abs(float(prob) - float(pre_override)) < 1e-9,
                f"mode={res.get('mode')} delta={float(prob) - float(pre_override):+.4f}",
            )
        check(
            f"{label}: high band untouched",
            not (model_prob >= C.VERDICT_THRESHOLDS["ai_min"] and float(applied or 0) > 0),
            f"raw {model_prob:.4f} relief {applied}",
        )
    kinds = {t.get("kind") for t in res.get("tells", [])}
    check(f"{label}: tell kinds valid",
          kinds <= {"style", "human", "artifact", "format", "rhythm", "code"}, str(sorted(kinds)))

    # Zero-shot compression readings: present on both modes, bounded, and internally
    # consistent. They never enter the verdict, so there is no direction to assert.
    comp = res.get("compression") or {}
    check(f"{label}: compression block", "available" in comp, f"available={comp.get('available')}")
    if comp.get("available"):
        ratio = comp.get("zlib_ratio")
        entropy = comp.get("entropy_bits_per_byte")
        check(
            f"{label}: compression ratio bounded",
            isinstance(ratio, (int, float)) and 0.0 < float(ratio) <= 1.05,
            str(ratio),
        )
        check(
            f"{label}: byte entropy bounded",
            isinstance(entropy, (int, float)) and 0.0 <= float(entropy) <= 8.0,
            str(entropy),
        )
        expected_saved = round((1.0 - float(ratio)) * 100, 2) if isinstance(ratio, (int, float)) else None
        check(
            f"{label}: saved percent reconciles",
            expected_saved is not None and abs(float(comp.get("saved_percent", -1)) - expected_saved) < 0.011,
            f"{comp.get('saved_percent')} vs {expected_saved}",
        )
        check(
            f"{label}: compression never scored",
            "compression" not in {str(d.get("feature", "")).lower() for d in res.get("top_drivers", [])},
            "not in top drivers",
        )
    else:
        check(f"{label}: short-text compression reason", bool(comp.get("reason")), str(comp.get("reason")))

    models = res.get("models", [])
    check(f"{label}: five estimators", len(models) == 5, f"{len(models)} models")
    bad_models = [
        m.get("key") for m in models
        if not (0.0 <= float(m.get("ai_probability", -1)) <= 1.0)
    ]
    check(f"{label}: model probabilities valid", not bad_models, f"bad: {bad_models}" if bad_models else "")
    vote_ai = sum(1 for m in models if float(m.get("ai_probability", 0)) >= 0.5)
    spread = round(max((float(m["ai_probability"]) for m in models), default=0)
                   - min((float(m["ai_probability"]) for m in models), default=0), 4)
    check(
        f"{label}: model votes reconcile",
        agreement.get("available") is True
        and agreement.get("total") == len(models)
        and agreement.get("votes_ai") == vote_ai
        and agreement.get("votes_human") == len(models) - vote_ai
        and agreement.get("disagree") == (0 < vote_ai < len(models))
        and abs(float(agreement.get("spread", -1)) - spread) < 0.001,
        f"{vote_ai}/{len(models)} AI · disagree={agreement.get('disagree')} · spread={agreement.get('spread')}",
    )

    # Phase 5: Coach is a pattern index, score-independent, with factual anchors.
    coach = res.get("coach") or {}
    flagged = coach.get("flagged_sentences") or []
    check(
        f"{label}: coach block contract",
        coach.get("score_independent") is True
        and "Pattern index" in str(coach.get("disclaimer", ""))
        and coach.get("count") == len(flagged)
        and len(flagged) <= 12
        and all(
            isinstance(item.get("hints"), list) and 1 <= len(item["hints"]) <= 3
            and isinstance(item.get("tells"), list)
            and isinstance(item.get("suggested_edits"), list)
            and all("anchor_diff" in edit for edit in item["suggested_edits"])
            for item in flagged
        ),
        f"count={coach.get('count')} scope={coach.get('scope')}",
    )
    if flagged:
        check(
            f"{label}: coach flags prose only at 80%+",
            all(float(item.get("ai_probability", 0)) >= 0.8 for item in flagged)
            and res.get("mode") == "essay"
            and all(
                res["segments"][item["index"]].get("is_prose") is not False
                and res["segments"][item["index"]].get("type") != "line"
                for item in flagged
            ),
        )

    features = res.get("features", [])
    expected = 16 if res.get("mode") == "essay" else 4
    check(f"{label}: dense feature rows", len(features) == expected, f"{len(features)}/{expected}")

    seg = res.get("segments", [])
    check(f"{label}: segments extracted", len(seg) > 0, f"{len(seg)} segments")
    labels = {s.get("label") for s in seg}
    check(f"{label}: segment labels valid", labels <= {"ai-high", "ai-medium", "human-safe"}, str(sorted(labels)))

    summary = res.get("segment_summary", {})
    total = summary.get("total")
    check(
        f"{label}: segment summary reconciles",
        total == len(seg) and summary.get("ai_high", 0) + summary.get("ai_medium", 0) + summary.get("human_safe", 0) == total,
        str(summary),
    )

    # Phase 1 additive report-parity contract (guide §5.5): existing keys are
    # untouched; these keys are new and must follow the 20% rule.
    verdict = res.get("verdict", {})
    check(
        f"{label}: verdict report-parity keys",
        all(k in verdict for k in ("report_percent", "band", "reliable", "words"))
        and verdict.get("band") in {"ai", "inconclusive"}
        and (verdict.get("report_percent") is None) == (verdict.get("band") == "inconclusive"),
        f"band={verdict.get('band')} report={verdict.get('report_percent')} "
        f"reliable={verdict.get('reliable')} words={verdict.get('words')}",
    )
    check(
        f"{label}: segment prose keys",
        isinstance(summary.get("prose"), int)
        and isinstance(summary.get("flagged_percent"), (int, float))
        and 0 <= summary.get("prose", -1) <= total
        and 0 <= summary.get("flagged_prose", -1) <= summary.get("prose", -1),
        f"prose={summary.get('prose')}/{total} flagged={summary.get('flagged_prose')}",
    )

    # Advanced readings: character/discourse on essays, code structure on code.
    # Same rule as compression — bounds and reconciliation only, no direction.
    if res.get("mode") == "essay":
        forensics = res.get("forensics") or {}
        punct = forensics.get("punctuation") or {}
        drift = forensics.get("drift") or {}
        check(f"{label}: forensic block", bool(punct) and bool(drift), "punctuation + drift keys")
        if punct.get("available"):
            check(
                f"{label}: punctuation counts bounded",
                isinstance(punct.get("marks"), int) and punct["marks"] > 0
                and 0.0 <= float(punct.get("punct_ngram_reuse", -1)) <= 1.0
                and 0.0 <= float(punct.get("smart_quote_share", -1)) <= 1.0,
                f"marks={punct.get('marks')} reuse={punct.get('punct_ngram_reuse')}",
            )
        if drift.get("available"):
            check(
                f"{label}: drift cosine bounded",
                -1.001 <= float(drift.get("mean_cosine", 99)) <= 1.001
                and float(drift.get("stdev_cosine", -1)) >= 0
                and float(drift.get("range_cosine", -1)) >= 0,
                f"mean={drift.get('mean_cosine')} stdev={drift.get('stdev_cosine')}",
            )
        formulaic = res.get("formulaic") or {}
        block = verdict.get("formulaic") or {}
        check(
            f"{label}: formulaic block",
            {"preamble", "headers", "numbered", "starters", "shape", "script", "rhythm",
             "score", "gate", "reasons", "floor"} <= set(formulaic),
            str(sorted(formulaic)),
        )
        if formulaic:
            check(
                f"{label}: formulaic readings bounded",
                0.0 <= float(formulaic["score"]) <= 1.0
                and 0 <= int(formulaic["preamble"]["count"])
                and 0.0 <= float(formulaic["numbered"]["ratio"]) <= 1.0
                and 0.0 <= float(formulaic["starters"]["ratio"]) <= 1.0
                and bool(formulaic["script"]["mixed_script_tail"]) in {True, False},
                f"score={formulaic['score']} ratio={formulaic['numbered']['ratio']}",
            )
            check(
                f"{label}: formulaic reasons valid",
                set(formulaic["reasons"]) <= {"chatbot_preamble", "part_headers",
                                              "numbered_list", "repeated_starters"},
                str(formulaic["reasons"]),
            )
            gate_expected = (
                "chatbot_preamble" in formulaic["reasons"]
                or "part_headers" in formulaic["reasons"]
                or {"numbered_list", "repeated_starters"} <= set(formulaic["reasons"])
            )
            expected_floor = (
                0.80 if "chatbot_preamble" in formulaic["reasons"]
                else 0.75 if gate_expected else None
            )
            check(
                f"{label}: formulaic floor rule",
                (formulaic["floor"] == expected_floor)
                and (formulaic["gate"] == gate_expected),
                f"reasons={formulaic['reasons']} floor={formulaic['floor']}",
            )
            check(
                f"{label}: formulaic block reconciles",
                bool(block)
                and block.get("gate") == formulaic["gate"]
                and block.get("reasons") == formulaic["reasons"]
                and abs(float(block.get("pre_override_percent", -1))
                        - float(verdict.get("pre_override_percent", -2))) < 0.011
                and abs(float(block.get("final_percent", -1)) - float(verdict["ai_percent"])) < 0.011,
                f"gate={block.get('gate')} final={block.get('final_percent')}",
            )
            if formulaic["gate"]:
                check(
                    f"{label}: floor enforced in verdict",
                    float(prob) >= float(formulaic["floor"]) - 1e-9,
                    f"{prob:.4f} >= {formulaic['floor']}",
                )
    else:
        readings = res.get("code_signals") or {}
        check(
            f"{label}: code signal block",
            {"imports", "guards", "scaffolding"} <= set(readings),
            str(sorted(readings)),
        )
        guards = readings.get("guards") or {}
        scaffold = readings.get("scaffolding") or {}
        check(
            f"{label}: code counts bounded",
            int(guards.get("guard_count", -1)) >= 0
            and int(scaffold.get("debug_comment_count", -1)) >= 0
            and 0.0 <= float(scaffold.get("comment_ratio", -1)) <= 1.0,
            f"guards={guards.get('guard_count')} comment_ratio={scaffold.get('comment_ratio')}",
        )

    provenance = res.get("provenance") or {}
    check(
        f"{label}: provenance block",
        {"total", "classes", "codepoints", "inline_zero_width",
         "bidi_without_rtl", "verdict"} <= set(provenance),
        str(sorted(provenance)),
    )
    if provenance:
        classes = provenance.get("classes") or {}
        check(
            f"{label}: provenance inventory reconciles",
            provenance.get("verdict") in {"none", "present", "suspicious"}
            and int(provenance.get("total", -1)) >= 0
            and sum(int(v) for v in classes.values()) == int(provenance.get("total", -1))
            and (provenance.get("verdict") != "none" or provenance.get("total") == 0)
            and (provenance.get("verdict") != "suspicious"
                 or provenance.get("inline_zero_width") or provenance.get("bidi_without_rtl")),
            f"total={provenance.get('total')} classes={sum(classes.values())} "
            f"verdict={provenance.get('verdict')}",
        )

    text_report = Analyzer.report_text(res)
    check(f"{label}: text report", "VERIGUARD AI" in text_report and "DISCLAIMER" in text_report, f"{len(text_report)} chars")
    csv_report = Analyzer.report_csv(res)
    check(f"{label}: csv report", csv_report.startswith('"section","key","value"'), f"{len(csv_report)} chars")
    check(
        f"{label}: text report carries invisible characters",
        "INVISIBLE CHARACTER INVENTORY" in text_report,
        "exact-count section present",
    )
    check(
        f"{label}: csv report carries provenance",
        '"provenance"' in csv_report,
        "provenance rows present",
    )
    if (res.get("compression") or {}).get("available"):
        check(
            f"{label}: text report carries compression",
            "COMPRESSION / ENTROPY" in text_report,
            "zero-shot section present",
        )
        check(
            f"{label}: csv report carries compression",
            '"compression"' in csv_report,
            "compression rows present",
        )
    if res.get("mode") == "essay":
        check(
            f"{label}: text report carries advanced text signals",
            "ADVANCED TEXT SIGNALS" in text_report,
            "character + discourse section present",
        )
        check(
            f"{label}: text report carries formulaic structure",
            "FORMULAIC STRUCTURE" in text_report,
            "formulaic section present",
        )
        check(
            f"{label}: csv report carries formulaic rows",
            '"formulaic"' in csv_report,
            "formulaic rows present",
        )
    else:
        check(
            f"{label}: text report carries code structure",
            "CODE STRUCTURE" in text_report,
            "code section present",
        )
        check(
            f"{label}: csv report carries code signals",
            '"code_signals"' in csv_report,
            "code rows present",
        )


def run_model_checks() -> int:
    print("=" * 78)
    print("VeriGuard AI — model verification")
    print("=" * 78)

    analyzer = Analyzer()
    analyzer.load()
    print(f"models loaded : {list(analyzer.bundles.keys())}")
    print(f"load errors   : {analyzer.load_errors or 'none'}")
    check("both bundles loaded", set(analyzer.bundles) == {"essay", "code"}, str(list(analyzer.bundles)))
    if not analyzer.ready:
        print("FATAL: analyzer not ready — run `python src/train.py` first")
        return 1

    policy = analyzer.report.get("essay", {}).get("decision_policy", {})
    check(
        "decision policy 65/80",
        policy.get("human_max") == 0.65 and policy.get("ai_min") == 0.80,
        f"human<{policy.get('human_max')} uncertain<{policy.get('ai_min')}",
    )

    results = {}
    for kind in ("essay", "ai-essay", "code", "ai-code"):
        text, _ = __import__("src.predict", fromlist=["_demo_text"])._demo_text(kind)
        res = analyzer.analyze(text, mode="auto")
        results[kind] = res
        print(f"\n[{kind}] mode={res['mode']} label={res['verdict']['label']} "
              f"AI={res['verdict']['ai_percent']:.2f}% engine={res['engine']}")
        validate_payload(kind, res)

    essay_gap = results["ai-essay"]["verdict"]["ai_probability"] - results["essay"]["verdict"]["ai_probability"]
    check("essay demo ordering (AI > human)", essay_gap > 0.15, f"gap={essay_gap:+.3f}")

    code_gap = results["ai-code"]["verdict"]["ai_probability"] - results["code"]["verdict"]["ai_probability"]
    if code_gap > 0.10:
        check("code demo ordering (AI > human)", True, f"gap={code_gap:+.3f}")
    elif code_gap > -0.10:
        warn("code demo ordering (AI > human)", f"gap={code_gap:+.3f} — weak signal, honest limitation")
    else:
        check("code demo ordering (AI > human)", False, f"gap={code_gap:+.3f} — model inverts the pair")

    # ---- short-text guard: a confident number needs sentences to stand on
    try:
        analyzer.analyze("hi bro so gye kya", mode="auto")
        check("short prose refused", False, "no error raised")
    except ValueError as exc:
        check(
            "short prose refused",
            str(exc) == f"Text too short for reliable analysis. Please enter at least {C.MIN_ESSAY_WORDS} words.",
            str(exc),
        )
    short_code = analyzer.analyze("def f(x):\n    return x + 1\n", mode="code")
    check("short explicit code allowed", short_code["mode"] == "code", f"mode={short_code['mode']}")

    # ---- the wrapper case: a chat preamble must reach the 0.80 floor even when
    # the body reads like short-sentence prose. ~140 words, no numbered list.
    preamble_text = (
        "Here is a detailed essay on coastal erosion, written in simple English.\n\n"
        + "Waves remove sand from one stretch of beach and deposit it somewhere else. " * 12
    )
    pre = analyzer.analyze(preamble_text, mode="essay")
    check(
        "preamble reaches the floor",
        pre["verdict"]["formulaic"]["gate"] is True
        and "chatbot_preamble" in pre["verdict"]["formulaic"]["reasons"]
        and pre["verdict"]["ai_probability"] >= 0.80 - 1e-9
        and pre["verdict"]["risk"] == "high",
        f"{pre['verdict']['model_percent']:.2f}% -> {pre['verdict']['ai_percent']:.2f}%",
    )

    # ---- two Part headers, ordinary prose: a multi-part skeleton is the
    # pattern, a single heading is not. No preamble, so the floor is 0.75.
    headers_text = (
        "Part 1 - The river\n\n"
        "The river begins in the hills and carries silt down to the plain every summer. "
        "Farmers open small channels when the water arrives, and the fields drink slowly. "
        "Nobody owns those channels, though every family maintains the one beside its land.\n\n"
        "Part 2 - The city\n\n"
        "Downstream, the same water reaches the city through pipes laid a century ago. "
        "Engineers test the pressure each morning and patch whatever leaks. "
        "Salt water pushes in during the dry months, so the intake moves upstream. "
        "Households pay a flat rate that has not changed in six years.\n"
    )
    head = analyzer.analyze(headers_text, mode="essay")
    head_block = head["verdict"]["formulaic"]
    head_pair = (
        f"{head['verdict']['model_percent']:.2f}% -> {head['verdict']['ai_percent']:.2f}%"
        f" · {head_block['reasons']}"
    )
    check(
        "part headers reach the floor",
        head_block["gate"] is True
        and head_block["reasons"] == ["part_headers"]
        and head_block["floor"] == 0.75
        and head["verdict"]["ai_probability"] >= 0.75 - 1e-9,
        head_pair,
    )
    single = analyzer.analyze("Part 1 - The river\n\n" + headers_text.split("\n\n", 1)[1].split("\n\nPart 2", 1)[0], mode="essay")
    check(
        "one header alone does not fire",
        "part_headers" not in single["verdict"]["formulaic"]["reasons"],
        str(single["verdict"]["formulaic"]["reasons"]),
    )

    # ---- the reported failure, pinned as a fixture: a 213-line numbered essay
    # with a chat wrapper and one repeated frame must clear 0.80 while the raw
    # model number stays low and relief stays switched off.
    fixture = (
        ROOT / "data" / "regression" / "numbered_ai_essay.txt"
    ).read_text(encoding="utf-8")
    reg = analyzer.analyze(fixture, mode="essay")
    reg_block = reg["verdict"]["formulaic"]
    reg_relief = reg["verdict"].get("human_relief") or {}
    check(
        "reported failure fixture reaches the floor",
        reg_block["gate"] is True
        and {"chatbot_preamble", "numbered_list", "repeated_starters"} <= set(reg_block["reasons"])
        and reg["verdict"]["ai_probability"] >= 0.80 - 1e-9
        and reg["verdict"]["model_probability"] < 0.50,
        f"raw {reg['verdict']['model_percent']:.2f}% -> {reg['verdict']['ai_percent']:.2f}%"
        f" · {reg_block['reasons']}",
    )
    check(
        "fixture relief stays switched off",
        reg_relief.get("applied_points") == 0 and reg_relief.get("blocked_by_artifacts") is True,
        str({k: reg_relief.get(k) for k in ("applied_points", "blocked_by_artifacts")}),
    )

    # ---- invisible-character provenance: exact counts, never a probability
    clean_prov = analyzer.analyze(
        "The river runs through the town and the fields drink slowly every spring. " * 4,
        mode="essay",
    )["provenance"]
    check(
        "clean text reports no invisible characters",
        clean_prov["total"] == 0 and clean_prov["verdict"] == "none",
        f"{clean_prov['total']} · {clean_prov['verdict']}",
    )
    dirty = (
        "He said the river\u200bwas wide and the fields drank slowly. " * 6
        + "A\u202fnumber and a \u202eoverride\u202c."
    )
    dirty_prov = analyzer.analyze(dirty, mode="essay")["provenance"]
    check(
        "provenance flags inline zero-width and stray bidi",
        dirty_prov["total"] == 9
        and dirty_prov["inline_zero_width"] == 6
        and dirty_prov["bidi_without_rtl"] == 2
        and dirty_prov["verdict"] == "suspicious"
        and dirty_prov["classes"]["narrow_space"] == 1,
        f"total={dirty_prov['total']} inline={dirty_prov['inline_zero_width']} "
        f"bidi={dirty_prov['bidi_without_rtl']} verdict={dirty_prov['verdict']}",
    )
    # Provenance is a character scan, not a model call: test it directly now
    # that essay mode refuses text with no readable English words.
    devanagari = invisible_scan("\u0928\u092e\u0938\u094d\u0924\u0947\u200d\u0926\u0941\u0928\u093f\u092f\u093e " * 40)
    check(
        "Devanagari joiner is not suspicious",
        devanagari["total"] == 40
        and devanagari["inline_zero_width"] == 0
        and devanagari["verdict"] == "present",
        f"total={devanagari['total']} inline={devanagari['inline_zero_width']} "
        f"verdict={devanagari['verdict']}",
    )

    # ---- a non-Latin submission has no readable tokens, so it must be refused
    # instead of scored from an all-zero feature row (the 0.87 "HIGH AI" bug).
    try:
        analyzer.analyze("\u0928\u092e\u0938\u094d\u0924\u0947 " * 40, mode="essay")
        check("non-English essay refused", False, "no error raised")
    except ValueError as exc:
        check(
            "non-English essay refused",
            "models read English" in str(exc),
            str(exc)[:90],
        )

    # ---- mixed scripts and bare links are not scoreable English either: 35
    # English words inside 400 Hindi ones used to pass the count-only gate, and
    # forty bare URLs scored 0.83 because the featurizer read the paths.
    mixed = "The river carries silt across the plain. " * 5 + "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e " * 200
    try:
        analyzer.analyze(mixed, mode="essay")
        check("mixed-script essay refused", False, "no error raised")
    except ValueError as exc:
        check(
            "mixed-script essay refused",
            "models read English" in str(exc) and "Only" in str(exc),
            str(exc)[:90],
        )
    try:
        analyzer.analyze("https://example.com/a/b " * 40, mode="essay")
        check("bare-URL paste refused", False, "no error raised")
    except ValueError as exc:
        check("bare-URL paste refused", "at least 30 words" in str(exc), str(exc)[:90])

    # ---- corrupt containers must come back as ParseError (HTTP 400), not as
    # whatever pypdf or zlib raises (HTTP 500).
    for label, raw, filename in (
        ("corrupt PDF refused", b"this is not a pdf at all", "x.pdf"),
        ("corrupt DOCX refused", b"PK\x03\x04not a real zip", "x.docx"),
    ):
        try:
            extract_text_from_bytes(raw, filename)
            check(label, False, "no error raised")
        except ParseError as exc:
            check(label, True, str(exc)[:70])
        except Exception as exc:  # noqa: BLE001 - the point of the check
            check(label, False, f"{type(exc).__name__}: {exc}")

    # ---- Phase 1 report parity: six acceptance tests (guide §5.7)
    seg_path = C.ROOT / "models" / "segment_report.json"
    check("phase1: segment_report artifact exists", seg_path.exists(), str(seg_path.name))
    if seg_path.exists():
        seg_report = json.loads(seg_path.read_text(encoding="utf-8"))
        t1 = seg_report["tests"]["1_ai_400_words"]
        check(
            "phase1: 400-word AI essay flags >= 20%",
            t1.get("pass") is True and t1.get("band") == "ai" and (t1.get("report_percent") or 0) >= 20,
            f"band={t1.get('band')} report={t1.get('report_percent')} ({t1.get('flagged_prose')}/{t1.get('prose')})",
        )
        t2 = seg_report["tests"]["2_human_holdout_unit"]
        check(
            "phase1: human holdout unit band recorded",
            t2.get("pass") is True and t2.get("band") in {"ai", "inconclusive"},
            f"{t2.get('source')} band={t2.get('band')} report={t2.get('report_percent')} doc={t2.get('document_percent')}",
        )
        t3 = seg_report["tests"]["3_numbered_fixture"]
        check(
            "phase1: numbered fixture document path unchanged",
            t3.get("same_document_path") is True
            and abs(reg["verdict"]["pre_override_percent"] - t3["pre_override_percent"]) < 1e-9
            and abs(reg["verdict"]["ai_percent"] - t3["final_percent"]) < 1e-9,
            f"raw {reg['verdict']['pre_override_percent']:.2f}% -> {reg['verdict']['ai_percent']:.2f}%",
        )
        check(
            "phase1: segment_report all six pass",
            seg_report.get("all_pass") is True,
            ", ".join(f"{k}={v.get('pass')}" for k, v in seg_report["tests"].items()),
        )
    short120 = ("Academic writing rewards a clear claim and evidence that supports it. " * 11).strip()
    s120 = analyzer.analyze(short120, mode="essay")
    check(
        "phase1: 121-word submission scores but unreliable",
        s120["verdict"].get("reliable") is False
        and isinstance(s120["verdict"].get("words"), int)
        and s120["verdict"]["words"] < 300
        and 0.0 <= s120["verdict"]["ai_probability"] <= 1.0,
        f"words={s120['verdict']['words']} reliable={s120['verdict']['reliable']}",
    )
    try:
        analyzer.analyze(
            "This is a very short piece of writing that should be refused. " * 2 + "Extra", mode="essay"
        )
        check("phase1: 25-word submission refused", False, "no error raised")
    except ValueError as exc:
        check(
            "phase1: 25-word submission refused",
            str(exc) == f"Text too short for reliable analysis. Please enter at least {C.MIN_ESSAY_WORDS} words.",
            str(exc),
        )
    bullets_doc = (ROOT / "data" / "regression" / "prose_bullets.md").read_text(encoding="utf-8")
    bullet_result = analyzer.analyze(bullets_doc, mode="essay")
    bullet_summary = bullet_result["segment_summary"]
    bullet_count = len(re.findall(r"^\s*[-*+]\s+\S", bullets_doc, re.MULTILINE))
    check(
        "phase1: prose denominator excludes bullets",
        bullet_summary["prose"] < bullet_summary["total"]
        and bullet_summary["total"] - bullet_summary["prose"] == bullet_count
        and bullet_count == 4,
        f"total={bullet_summary['total']} prose={bullet_summary['prose']} bullets={bullet_count}",
    )

    # ---- Phase 2: pre-scoring normalizer and attack artifact
    unit_clean = "The river runs through the town and the fields drink slowly every spring."
    unit_attacked = (
        "Th\u0435 ri\u200bver\u00a0runs \u202ethrough\u202c the to\u00adwn and the "
        "fields drink sl\u043ewly every spring."
    )
    unit_out, unit_rec = normalize_for_scoring(unit_attacked)
    check(
        "phase2: normalizer restores mixed attack exactly",
        unit_out == unit_clean
        and unit_rec["families"]["homoglyph"] == 2
        and unit_rec["families"]["zero_width"] == 1
        and unit_rec["families"]["narrow_space"] == 1
        and unit_rec["families"]["bidi_control"] == 2
        and unit_rec["families"]["soft_hyphen"] == 1
        and unit_rec["removed_count"] == 4
        and unit_rec["replaced_count"] == 3
        and unit_rec["offsets_total"] == 7
        and [row["index"] for row in unit_rec["offsets"]] == sorted(row["index"] for row in unit_rec["offsets"]),
        f"{unit_rec['removed_count']} removed / {unit_rec['replaced_count']} replaced · "
        f"{unit_rec['offsets'][:2]}",
    )
    russian = "\u0420\u0435\u043a\u0430 \u0442\u0435\u0447\u0435\u0442 \u0447\u0435\u0440\u0435\u0437 \u0433\u043e\u0440\u043e\u0434 \u0438 \u043f\u043e\u043b\u044f."
    devanagari = "\u0928\u092e\u0938\u094d\u0924\u0947\u200d\u0926\u0941\u0928\u093f\u092f\u093e"
    arabic = "\u0627\u0644\u0633\u0644\u0627\u0645 \u200f\u0639\u0644\u064a\u0643\u0645"
    ru_out, ru_rec = normalize_for_scoring(russian)
    deva_out, deva_rec = normalize_for_scoring(devanagari)
    ar_out, ar_rec = normalize_for_scoring(arabic)
    check(
        "phase2: pure-script words, Indic joiners and RTL bidi are left alone",
        ru_out == russian and not ru_rec["changed"]
        and deva_out == devanagari and not deva_rec["changed"]
        and ar_out == arabic and ar_rec["rtl_present"] is True and not ar_rec["changed"],
        f"ru={ru_rec['changed']} deva={deva_rec['changed']} ar={ar_rec['rtl_present']}",
    )

    from tools.measure_adversarial import (  # noqa: PLC0415
        ATTACK_FUNCS,
        NORMALIZER_ATTACKS,
    )

    essay_demo_text, _ = __import__("src.predict", fromlist=["_demo_text"])._demo_text("essay")
    clean_res = results["essay"]
    check(
        "phase2: clean essay needs no normalization",
        clean_res["normalization"]["changed"] is False
        and clean_res["normalization"]["offsets"] == []
        and clean_res["sha256"] == hashlib.sha256(essay_demo_text.encode("utf-8")).hexdigest()
        and clean_res["sha256_normalized"] == clean_res["sha256"],
        f"changed={clean_res['normalization']['changed']} sha={clean_res['sha256'][:12]}",
    )
    attack_results = {}
    parity_rows = []
    for name in ("zero_width", "homoglyph", "whitespace", "combined"):
        atk = ATTACK_FUNCS[name](essay_demo_text, random.Random(f"verify:{name}"))
        res = analyzer.analyze(atk, mode="essay")
        attack_results[name] = (atk, res)
        parity_rows.append(
            {
                "name": name,
                "same_score": res["verdict"]["ai_percent"] == clean_res["verdict"]["ai_percent"]
                and res["verdict"]["report_percent"] == clean_res["verdict"]["report_percent"],
                "sha": res["sha256"] == hashlib.sha256(atk.encode("utf-8")).hexdigest()
                and res["sha256"] != clean_res["sha256"],
                "changed": res["normalization"]["changed"] is True,
            }
        )
    check(
        "phase2: four attacks score identically after normalization",
        all(row["same_score"] for row in parity_rows),
        ", ".join(f"{row['name']}={row['same_score']}" for row in parity_rows),
    )
    check(
        "phase2: sha256 stays the original submission's hash",
        all(row["sha"] for row in parity_rows) and all(row["changed"] for row in parity_rows),
        f"{sum(row['sha'] for row in parity_rows)}/4 original hashes · "
        f"{sum(row['changed'] for row in parity_rows)}/4 normalized",
    )
    fam_checks = {
        "zero_width": attack_results["zero_width"][1]["normalization"]["families"]["zero_width"] > 0
        and attack_results["zero_width"][1]["provenance"]["total"] > 0,
        "homoglyph": attack_results["homoglyph"][1]["normalization"]["families"]["homoglyph"] > 0,
        "whitespace": (
            attack_results["whitespace"][1]["normalization"]["families"]["narrow_space"]
            + attack_results["whitespace"][1]["normalization"]["families"]["exotic_space"]
        ) > 0,
        "combined": all(
            attack_results["combined"][1]["normalization"]["families"][key] > 0
            for key in ("zero_width", "homoglyph", "bidi_control", "soft_hyphen")
        ),
    }
    check(
        "phase2: normalization block records each attack family",
        all(fam_checks.values()),
        str(fam_checks),
    )
    zw_text, zw_res = attack_results["zero_width"]
    zw_report = Analyzer.report_text(zw_res)
    zw_csv = Analyzer.report_csv(zw_res)
    check(
        "phase2: text and csv reports record normalization",
        "Normalization : " in zw_report
        and "PRE-SCORING NORMALIZATION (submission SHA-256 unchanged)" in zw_report
        and zw_res["sha256"] in zw_report
        and '"normalization","changed","True"' in zw_csv
        and '"normalization","family.zero_width"' in zw_csv
        and '"meta","sha256_normalized"' in zw_csv,
        f"sha={zw_res['sha256'][:12]} removed={zw_res['normalization']['removed_count']}",
    )
    try:
        analyzer.analyze(" ".join([russian] * 10), mode="essay")
        check("phase2: pure Cyrillic still refused", False, "no error raised")
    except ValueError as exc:
        check(
            "phase2: pure Cyrillic still refused",
            "models read English" in str(exc),
            str(exc)[:90],
        )

    adv_path = C.ROOT / "models" / "adversarial_measurements.json"
    check("phase2: adversarial_measurements artifact exists", adv_path.exists(), adv_path.name)
    if adv_path.exists():
        adv = json.loads(adv_path.read_text(encoding="utf-8"))
        target_rows = [row for row in adv["attacks"] if row["normalizer_targets_it"]]
        style_rows = [row for row in adv["attacks"] if not row["normalizer_targets_it"]]
        check(
            "phase2: attack artifact has all eight attacks",
            len(adv["attacks"]) == 8 and len(target_rows) == 4
            and 0.5 < adv["clean"]["auc"] < 1.0
            and adv["split"]["sampled_docs"] == adv["split"]["sampled_human"] + adv["split"]["sampled_ai"]
            and adv["split"]["sampled_human"] == adv["split"]["sampled_ai"],
            f"clean AUC {adv['clean']['auc']} · {len(target_rows)} target / {len(style_rows)} style",
        )
        check(
            "phase2: normalizer attacks recover clean AUC exactly",
            all(
                row["after_auc"] == adv["clean"]["auc"]
                and row["normalization"]["restored_exact_pct"] == 100.0
                for row in target_rows
            ),
            ", ".join(
                f"{row['attack']} {row['before_auc']}->{row['after_auc']} ({row['normalization']['restored_exact_pct']}%)"
                for row in target_rows
            ),
        )
        check(
            "phase2: style attacks are reported unchanged, not claimed fixed",
            all(
                row["after_auc"] == row["before_auc"]
                and row["auc_recovered_points"] == 0.0
                for row in style_rows
            )
            and set(adv["verdict"]["style_attacks_unchanged"]) == {
                row["attack"] for row in style_rows
            },
            ", ".join(f"{row['attack']} {row['before_auc']}" for row in style_rows),
        )

    # ---- Phase 5: student-facing Coach, factual anchors, margin label and
    # model-agreement override. The core gate is score independence: the Coach
    # is attached after the score is final and can never feed back into it.
    from src import predict as predict_mod  # noqa: PLC0415
    from src.coach import COACH_DISCLAIMER, COACH_NOTE, anchor_diff, coach_report  # noqa: PLC0415
    from src.predict import _band  # noqa: PLC0415

    HIGH_BAND_THRESHOLD = C.VERDICT_THRESHOLDS["ai_min"]
    ai_essay_text, _ = predict_mod._demo_text("ai-essay")
    res_with_coach = analyzer.analyze(ai_essay_text, mode="essay")
    original_coach_fn = predict_mod.coach_report
    try:
        predict_mod.coach_report = lambda result: {}
        res_without_coach = analyzer.analyze(ai_essay_text, mode="essay")
    finally:
        predict_mod.coach_report = original_coach_fn
    check(
        "phase5: coach cannot change the detector score",
        res_with_coach["verdict"]["ai_probability"] == res_without_coach["verdict"]["ai_probability"]
        and res_with_coach["verdict"]["ai_percent"] == res_without_coach["verdict"]["ai_percent"]
        and res_with_coach["verdict"]["label"] == res_without_coach["verdict"]["label"]
        and res_with_coach["coach"]["count"] > 0
        and res_without_coach.get("coach") == {},
        f"with={res_with_coach['verdict']['ai_percent']}% without={res_without_coach['verdict']['ai_percent']}% "
        f"coach_count={res_with_coach['coach']['count']}",
    )
    before_prob = res_with_coach["verdict"]["ai_probability"]
    for item in res_with_coach["coach"]["flagged_sentences"]:
        for edit in item["suggested_edits"]:
            anchor_diff(item["text"], edit["revised"])
    recomputed = coach_report(res_with_coach)
    check(
        "phase5: coach suggestions never mutate ai_probability",
        res_with_coach["verdict"]["ai_probability"] == before_prob
        and recomputed["score_independent"] is True
        and recomputed["count"] == res_with_coach["coach"]["count"]
        and "Pattern index" in COACH_NOTE
        and "Pattern index" in COACH_DISCLAIMER
        and "probability of authorship" in COACH_DISCLAIMER,
        f"{before_prob:.4f} unchanged · {recomputed['count']} flagged sentence(s)",
    )
    essay_coach = res_with_coach["coach"]
    sample_flagged = essay_coach["flagged_sentences"][0]
    check(
        "phase5: coach names tells, gives 1-3 hints and anchor-checked edits",
        essay_coach["scope"] == "essay"
        and 80 <= essay_coach["flag_at"] * 100 <= 80.0001
        and all(float(item["ai_probability"]) >= 0.8 for item in essay_coach["flagged_sentences"])
        and all(1 <= len(item["hints"]) <= 3 for item in essay_coach["flagged_sentences"])
        and all(
            isinstance(edit["anchor_diff"].get("warnings"), list) and "ok" in edit["anchor_diff"]
            for item in essay_coach["flagged_sentences"]
            for edit in item["suggested_edits"]
        ),
        f"{essay_coach['count']} flagged · first tells={[t['key'] for t in sample_flagged['tells']]} "
        f"edits={[e['label'] for e in sample_flagged['suggested_edits']]}",
    )
    anchor_cases = {
        "unchanged anchors pass": anchor_diff(
            "The study found 45% of students improved between 2020 and 2024 [12].",
            "The study found 45% of students improved between 2020 and 2024 [12].",
        ),
        "changed number warns": anchor_diff(
            "The study found 45% of students improved between 2020 and 2024 [12].",
            "The study found 54% of students improved between 2020 and 2024 [12].",
        ),
        "dropped citation warns": anchor_diff(
            "The study found 45% of students improved [12].",
            "The study found 45% of students improved.",
        ),
        "changed negation warns": anchor_diff(
            "Students did not improve without feedback.",
            "Students improved without feedback.",
        ),
        "broken formatting warns": anchor_diff(
            "Use **bold** and (parens) here.",
            "Use **bold and parens here.",
        ),
        "changed URL warns": anchor_diff(
            "See https://example.com/a and one.",
            "See https://example.com/b and one.",
        ),
    }
    check(
        "phase5: anchor diff flags numbers, citations, negation, formatting and URLs",
        anchor_cases["unchanged anchors pass"]["ok"] is True
        and anchor_cases["unchanged anchors pass"]["warnings"] == []
        and not anchor_cases["changed number warns"]["ok"]
        and any("number" in w for w in anchor_cases["changed number warns"]["warnings"])
        and not anchor_cases["dropped citation warns"]["ok"]
        and any("citation" in w for w in anchor_cases["dropped citation warns"]["warnings"])
        and not anchor_cases["changed negation warns"]["ok"]
        and any("negation" in w for w in anchor_cases["changed negation warns"]["warnings"])
        and not anchor_cases["broken formatting warns"]["ok"]
        and any("unbalanced" in w for w in anchor_cases["broken formatting warns"]["warnings"])
        and not anchor_cases["changed URL warns"]["ok"]
        and any("URL" in w for w in anchor_cases["changed URL warns"]["warnings"]),
        "6 anchor cases · "
        + str([len(c["warnings"]) for c in anchor_cases.values()]),
    )
    code_coach = results["ai-code"]["coach"]
    check(
        "phase5: code mode never rewrites lines",
        code_coach["scope"] == "code"
        and code_coach["count"] == 0
        and code_coach["flagged_sentences"] == []
        and "essay prose" in code_coach["summary"],
        code_coach["summary"],
    )
    band_cases = {
        "hi_agree": _band(0.90, disagree=False),
        "hi_split": _band(0.90, disagree=True),
        "lo_split": _band(0.10, disagree=True),
        "mid": _band(0.70, disagree=False),
    }
    check(
        "phase5: model disagreement forces MIXED / UNCERTAIN without moving the score",
        band_cases["hi_agree"]["label"] == "HIGH AI PROBABILITY"
        and band_cases["hi_split"]["label"] == "MIXED / UNCERTAIN"
        and band_cases["hi_split"]["risk"] == "medium"
        and band_cases["hi_split"]["override"] == "model_disagreement"
        and band_cases["lo_split"]["label"] == "MIXED / UNCERTAIN"
        and band_cases["mid"]["label"] == "MIXED / UNCERTAIN"
        and band_cases["mid"]["override"] is None,
        ", ".join(f"{k}={v['label']}" for k, v in band_cases.items()),
    )
    code_verdict = results["ai-code"]["verdict"]
    check(
        "phase5: split sample vote shows override and keeps raw probability",
        code_verdict["model_agreement"]["disagree"] is True
        and 0 < code_verdict["model_agreement"]["votes_ai"] < 5
        and code_verdict["label"] == "MIXED / UNCERTAIN"
        and code_verdict["band_override"] == "model_disagreement"
        and abs(code_verdict["ai_probability"] - 0.6155) < 0.01,
        f"votes {code_verdict['model_agreement']['votes_ai']}/{code_verdict['model_agreement']['total']} "
        f"· p={code_verdict['ai_probability']:.4f}",
    )
    essay_verdict = results["ai-essay"]["verdict"]
    essay_report = Analyzer.report_text(results["ai-essay"])
    essay_csv = Analyzer.report_csv(results["ai-essay"])
    check(
        "phase5: text and csv reports label margin, agreement and coach",
        essay_verdict["confidence_kind"] == "margin"
        and abs(essay_verdict["margin"] - round(abs(essay_verdict["ai_probability"] - 0.5) * 200, 2)) < 0.011
        and "Margin         :" in essay_report
        and "not a calibrated probability" in essay_report
        and "Agreement      :" in essay_report
        and "COACH HINTS (pattern index, not a probability of authorship)" in essay_report
        and "suggestions never re-score the text" in essay_report
        and '"verdict","confidence_kind","margin"' in essay_csv
        and '"verdict","agreement.disagree"' in essay_csv
        and '"coach","score_independent"' in essay_csv
        and '"coach_sentence"' in essay_csv,
        f"margin={essay_verdict['margin']} rows={'coach_sentence' in essay_csv}",
    )
    cal_path = ROOT / "frontend" / "calibration.json"
    check("phase5: frontend calibration snapshot exists", cal_path.exists(), cal_path.name)
    if cal_path.exists():
        snap = json.loads(cal_path.read_text(encoding="utf-8"))
        tell_art = json.loads((ROOT / "models" / "tell_measurements.json").read_text(encoding="utf-8"))
        eval_art = json.loads((ROOT / "models" / "evaluation_report.json").read_text(encoding="utf-8"))
        tell_map = {row["signal"]: row["auc"] for row in tell_art["univariate_auc"]}
        best_aucs = {
            mode: next(m["roc_auc"] for m in eval_art[mode]["models"] if m["key"] == eval_art[mode]["best_model"])
            for mode in ("essay", "code")
        }
        check(
            "phase5: calibration snapshot matches measured artifacts",
            all(set(row) == {"auc", "orientation"} for row in snap["tells"].values())
            and set(snap["tells"]) == set(tell_map)
            and all(abs(snap["tells"][sig]["auc"] - tell_map[sig]) < 1e-9 for sig in snap["tells"])
            and all(abs(snap["models"][mode]["roc_auc"] - best_aucs[mode]) < 1e-9 for mode in ("essay", "code"))
            and snap["forensics"]["signals"]
            and snap["code_tells"]["signals"]
            and snap["compression"]["best"]["auc"] is not None
            and snap["formulaic"]["human_rate"] is not None,
            f"{len(snap['tells'])} tells · {len(snap['forensics']['signals'])} forensic signals · "
            f"essay AUC {snap['models']['essay']['roc_auc']:.4f}",
        )

    agreement_path = C.ROOT / "models" / "agreement_measurements.json"
    check("phase5: agreement artifact exists", agreement_path.exists(), agreement_path.name)
    if agreement_path.exists():
        agr = json.loads(agreement_path.read_text(encoding="utf-8"))
        e_mode = agr["modes"]["essay"]
        c_mode = agr["modes"]["code"]
        e_votes = sum(e_mode["vote_distribution"][f"{k}_ai"] for k in (1, 2, 3, 4))
        c_votes = sum(c_mode["vote_distribution"][f"{k}_ai"] for k in (1, 2, 3, 4))
        check(
            "phase5: agreement artifact uses group-disjoint held-out sample",
            agr["split"]["essay"]["sampled"] == 600
            and agr["split"]["code"]["sampled"] == 400
            and e_mode["documents"] == 600 and c_mode["documents"] == 400
            and e_mode["human_documents"] == 300 and e_mode["ai_documents"] == 300
            and c_mode["human_documents"] == 200 and c_mode["ai_documents"] == 200
            and agr["split"]["essay"]["test_documents"] == 2734
            and agr["split"]["code"]["test_documents"] == 1445,
            f"essay {e_mode['documents']} / code {c_mode['documents']}",
        )
        check(
            "phase5: agreement split rates and accuracy recorded",
            e_mode["split"]["hits"] == e_votes and c_mode["split"]["hits"] == c_votes
            and e_mode["vote_distribution"]["0_ai"] + e_votes + e_mode["vote_distribution"]["5_ai"] == 600
            and c_mode["vote_distribution"]["0_ai"] + c_votes + c_mode["vote_distribution"]["5_ai"] == 400
            and all(
                block["ci95"][0] <= block.get("rate", block.get("auc")) <= block["ci95"][1]
                for mode in (e_mode, c_mode)
                for block in (mode["split"], mode["auc"], mode["accuracy_at_50"])
            )
            and all(
                mode["agreement_vs_truth"]["unanimous"]["documents"]
                + mode["agreement_vs_truth"]["split"]["documents"] == mode["documents"]
                for mode in (e_mode, c_mode)
            )
            and e_mode["agreement_vs_truth"]["unanimous"]["accuracy"]
            > e_mode["agreement_vs_truth"]["split"]["accuracy"],
            f"essay split {e_mode['split']['rate']:.3f} · code split {c_mode['split']['rate']:.3f}",
        )
        check(
            "phase5: agreement high-band override counts reconcile",
            all(
                mode["high_band_override"]["would_be_overridden"]
                <= mode["high_band_override"]["weighted_high_band"]
                and mode["high_band_override"]["human_high_band_overridden"]
                <= mode["high_band_override"]["human_high_band"]
                and mode["high_band_override"]["ai_high_band_overridden"]
                <= mode["high_band_override"]["ai_high_band"]
                and mode["high_band_override"]["probability_unchanged"] is True
                for mode in (e_mode, c_mode)
            )
            and e_mode["high_band_override"]["threshold"] == HIGH_BAND_THRESHOLD
            and c_mode["high_band_override"]["threshold"] == HIGH_BAND_THRESHOLD,
            f"essay {e_mode['high_band_override']['would_be_overridden']}/"
            f"{e_mode['high_band_override']['weighted_high_band']} · code "
            f"{c_mode['high_band_override']['would_be_overridden']}/"
            f"{c_mode['high_band_override']['weighted_high_band']}",
        )
        coach_agr = agr["coach"]
        check(
            "phase5: coach held-out audit confirms score independence",
            coach_agr["documents"] == 80
            and coach_agr["score_independent_documents"] == 80
            and coach_agr["probability_unchanged_documents"] == 80
            and 1 <= coach_agr["hints_min"] <= coach_agr["hints_max"] <= 3
            and coach_agr["mechanical_edits"] == coach_agr["mechanical_edits_anchor_ok"]
            + coach_agr["mechanical_edits_anchor_warned"]
            and coach_agr["sentences_with_named_tell"] + coach_agr["sentences_generic_hints"]
            == coach_agr["flagged_shown"],
            f"{coach_agr['flagged_shown']} sentences · {coach_agr['mechanical_edits']} edits · "
            f"{coach_agr['probability_unchanged_documents']}/80 unchanged",
        )

    # ---- the markdown-image stripper must stay linear. An unmatched "!["
    # used to rescan to end-of-line from every occurrence: minutes on 200k.
    t0 = time.perf_counter()
    _strip_images("![ a" * 50_000)
    elapsed = time.perf_counter() - t0
    check(
        "adversarial markdown stays linear",
        elapsed < 1.0,
        f"{elapsed * 1000:.1f} ms on 200k chars",
    )

    return 0


def api_get(base: str, path: str):
    with urllib.request.urlopen(f"{base}{path}", timeout=10) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def api_post(base: str, path: str, payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base}{path}", data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def run_api_checks(base: str) -> None:
    print("\n" + "=" * 78)
    print(f"Live API checks — {base}")
    print("=" * 78)
    try:
        status, health = api_get(base, "/health")
        check("GET /health", status == 200 and health.get("ready") is True, f"ready={health.get('ready')}")

        status, metrics = api_get(base, "/metrics")
        check("GET /metrics", status == 200 and "essay" in metrics and "code" in metrics, "both modalities")
        policy = metrics.get("essay", {}).get("decision_policy", {})
        check(
            "GET /metrics: decision policy",
            policy.get("human_max") == 0.65 and policy.get("ai_min") == 0.80,
            f"human<{policy.get('human_max')} ai>={policy.get('ai_min')}",
        )

        status, stats = api_get(base, "/dataset-stats")
        check("GET /dataset-stats", status == 200 and stats.get("essay", {}).get("balanced_rows", 0) > 0, "provenance present")

        status, forensic_cal = api_get(base, "/forensics-calibration")
        check(
            "GET /forensics-calibration",
            status == 200 and forensic_cal.get("available") is True
            and (forensic_cal.get("documents") or 0) > 0,
            f"{forensic_cal.get('documents')} documents · {forensic_cal.get('verdict')}",
        )
        status, code_cal = api_get(base, "/code-tell-calibration")
        check(
            "GET /code-tell-calibration",
            status == 200 and code_cal.get("available") is True
            and (code_cal.get("documents") or 0) > 0,
            f"{code_cal.get('documents')} submissions · {code_cal.get('verdict')}",
        )
        status, formulaic_cal = api_get(base, "/formulaic-calibration")
        trigger = formulaic_cal.get("trigger") or {}
        check(
            "GET /formulaic-calibration",
            status == 200 and formulaic_cal.get("available") is True
            and (formulaic_cal.get("documents") or 0) > 0
            and trigger.get("human_rate") is not None
            and trigger.get("within_ceiling") is True,
            f"{formulaic_cal.get('documents')} essays · human trigger "
            f"{trigger.get('human_rate')}% · ceiling {trigger.get('ceiling')}%",
        )

        try:
            status, _ = api_get(base, "/scatter/essay")
            check("GET /scatter/essay removed", False, f"still returns {status}")
        except urllib.error.HTTPError as exc:
            check("GET /scatter/essay removed", exc.code == 404, f"HTTP {exc.code}")

        status, diff = api_post(base, "/anchor-diff", {
            "original": "The study found 45% of students improved [12].",
            "revised": "The study found 54% of students improved.",
        })
        check(
            "POST /anchor-diff catches changed number and dropped citation",
            status == 200 and diff.get("ok") is False
            and any("number" in w for w in diff.get("warnings", []))
            and any("citation" in w for w in diff.get("warnings", [])),
            f"ok={diff.get('ok')} warnings={len(diff.get('warnings', []))}",
        )

        status, res = api_post(base, "/analyze", {"text": "This is a verification probe. " * 12, "mode": "essay"})
        validate_payload("api /analyze", res)
        check("POST /analyze", status == 200 and res.get("engine") == "python-ensemble", res.get("engine", ""))
        check(
            "POST /analyze serves provenance",
            (res.get("provenance") or {}).get("verdict") == "none"
            and (res.get("provenance") or {}).get("total") == 0,
            str({k: (res.get("provenance") or {}).get(k) for k in ("total", "verdict")}),
        )
        try:
            api_post(base, "/analyze", {"text": "hi bro so gye kya", "mode": "auto"})
            check("POST /analyze short text refused", False, "accepted a 5-word paste")
        except urllib.error.HTTPError as exc:
            payload = json.loads(exc.read().decode("utf-8") or "{}")
            detail = payload.get("detail")
            check(
                "POST /analyze short text refused",
                exc.code == 400
                and detail == "Text too short for reliable analysis. Please enter at least 30 words.",
                f"HTTP {exc.code} · {detail}",
            )
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        warn("live API reachable", f"skipped: {exc}")
    except Exception as exc:  # noqa: BLE001 - report, do not crash the gate
        check("live API checks", False, f"{type(exc).__name__}: {exc}")


def print_table() -> int:
    width = max(len(n) for _, n, _ in rows) + 2
    failures = 0
    print("\n" + "=" * 78)
    for status, name, detail in rows:
        if status == FAIL:
            failures += 1
        print(f"{status:4s}  {name:<{width}}  {detail}")
    print("=" * 78)
    print(f"{len(rows)} checks · {len(rows) - failures} passed · {failures} failed")
    return 1 if failures else 0


def run_readme_checks() -> None:
    """Keep the prose honest: the numbers in README must exist in the artifacts."""
    print("\n" + "=" * 78)
    print("README drift checks")
    print("=" * 78)
    readme_path = C.ROOT / "README.md"
    tells_path = C.ROOT / "models" / "tell_measurements.json"
    if not readme_path.exists() or not tells_path.exists():
        warn("README drift", "README.md or tell_measurements.json missing")
        return
    text = readme_path.read_text(encoding="utf-8")
    tells = json.loads(tells_path.read_text(encoding="utf-8"))
    operating = tells["relief"]["operating"]
    stacked = tells["stacked"]
    signals = tells["univariate_auc"]

    check(
        "readme: shipped relief rate",
        f"{operating['fpr']:.2f}%" in text,
        f"{operating['fpr']:.2f}% present",
    )
    check(
        "readme: shipped relief counts",
        f"{operating['rescued_humans']}" in text and f"{operating['demoted_ai']}" in text,
        f"rescued {operating['rescued_humans']} / demoted {operating['demoted_ai']}",
    )
    check(
        "readme: stacked AUC pair",
        f"{stacked['ensemble_auc']:.4f}" in text and f"{stacked['ensemble_plus_tells_auc']:.4f}" in text,
        f"{stacked['ensemble_auc']:.4f} -> {stacked['ensemble_plus_tells_auc']:.4f}",
    )
    comp_path = C.ROOT / "models" / "compression_measurements.json"
    if comp_path.exists():
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        ratio = next((r for r in comp["signals"] if r["signal"] == "zlib_ratio"), {})
        matched = comp.get("length_matched_400_520") or {}
        stacked_comp = comp["stacked"]["ensemble_plus_compression_auc"]
        check(
            "readme: compression AUC and length control",
            f"{ratio.get('auc', -1):.3f}" in text
            and matched.get("auc") is not None
            and f"{matched['auc']:.3f}" in text,
            f"ratio {ratio.get('auc')} / matched {matched.get('auc')}",
        )
        check(
            "readme: compression stacked pair",
            f"{stacked_comp:.4f}" in text,
            f"ensemble+compression {stacked_comp:.4f}",
        )
    forensic_path = C.ROOT / "models" / "forensic_measurements.json"
    if forensic_path.exists():
        forensic = json.loads(forensic_path.read_text(encoding="utf-8"))
        top = max(
            (row for row in forensic.get("signals", []) if row.get("auc") is not None),
            key=lambda row: row.get("separation", 0.0),
        )
        check(
            "readme: forensic AUC and length control",
            f"{top['auc']:.3f}" in text
            and f"{top['auc_within_length_quartiles']:.3f}" in text,
            f"{top['signal']} {top['auc']:.3f} / {top['auc_within_length_quartiles']:.3f}",
        )
    code_path = C.ROOT / "models" / "code_tell_measurements.json"
    if code_path.exists():
        code = json.loads(code_path.read_text(encoding="utf-8"))
        top = max(
            (row for row in code.get("signals", []) if row.get("auc") is not None),
            key=lambda row: row.get("separation", 0.0),
        )
        check(
            "readme: code tell verdict and out-of-fold AUC",
            f"{top['auc']:.3f}" in text
            and f"{code['stacked']['cv_auc']:.4f}" in text,
            f"{top['signal']} {top['auc']:.3f} · cv {code['stacked']['cv_auc']:.4f}",
        )
    formulaic_path = C.ROOT / "models" / "formulaic_measurements.json"
    if formulaic_path.exists():
        form = json.loads(formulaic_path.read_text(encoding="utf-8"))
        gate = form["effect"]["gate"]
        moved = form["effect"]["moved"]
        check(
            "readme: formulaic trigger rates",
            f"{gate['human_documents']} of {form['split']['human']:,} human essays"
            f" ({gate['human_rate']:.2f}%)" in text
            and f"{gate['ai_documents']} of {form['split']['ai']:,} AI essays"
                f" ({gate['ai_rate']:.2f}%)" in text,
            f"human {gate['human_rate']:.2f}% ({gate['human_documents']}) · "
            f"ai {gate['ai_rate']:.2f}% ({gate['ai_documents']})",
        )
        check(
            "readme: formulaic moved counts",
            f"{moved['human_documents']} human, {moved['ai_documents']} AI" in text,
            f"moved {moved['human_documents']} / {moved['ai_documents']}",
        )
    agreement_path = C.ROOT / "models" / "agreement_measurements.json"
    if agreement_path.exists():
        agr = json.loads(agreement_path.read_text(encoding="utf-8"))
        e_mode = agr["modes"]["essay"]
        c_mode = agr["modes"]["code"]
        check(
            "readme: agreement split rates",
            f"{e_mode['split']['rate'] * 100:.1f} %" in text
            and f"{c_mode['split']['rate'] * 100:.1f} %" in text,
            f"essay {e_mode['split']['rate'] * 100:.1f} % · code {c_mode['split']['rate'] * 100:.1f} %",
        )
        check(
            "readme: agreement accuracy agree vs split",
            f"{e_mode['agreement_vs_truth']['unanimous']['accuracy'] * 100:.2f} %" in text
            and f"{e_mode['agreement_vs_truth']['split']['accuracy'] * 100:.2f} %" in text,
            f"{e_mode['agreement_vs_truth']['unanimous']['accuracy'] * 100:.2f} % vs "
            f"{e_mode['agreement_vs_truth']['split']['accuracy'] * 100:.2f} %",
        )
        check(
            "readme: agreement high-band override counts",
            f"{e_mode['high_band_override']['would_be_overridden']} of "
            f"{e_mode['high_band_override']['weighted_high_band']}" in text
            and f"{c_mode['high_band_override']['would_be_overridden']} of "
                f"{c_mode['high_band_override']['weighted_high_band']}" in text,
            f"essay {e_mode['high_band_override']['would_be_overridden']} · "
            f"code {c_mode['high_band_override']['would_be_overridden']}",
        )
        coach_agr = agr["coach"]
        check(
            "readme: coach held-out audit numbers",
            f"{coach_agr['sentences_with_named_tell']}/{coach_agr['flagged_shown']}" in text
            and f"{coach_agr['share_named_tell'] * 100:.2f} %" in text
            and f"{coach_agr['flagged_total']} prose sentences" in text
            and f"{coach_agr['mechanical_edits']} mechanical edit" in text,
            f"{coach_agr['sentences_with_named_tell']}/{coach_agr['flagged_shown']} named tells · "
            f"{coach_agr['mechanical_edits']} edits",
        )
        check(
            "readme: margin is labelled margin",
            "confidence_kind" in text
            and "not a calibrated probability" in text
            and "Pattern index, not a probability of authorship." in text,
            "margin + disclaimer named",
        )

    documented = sum(1 for item in signals if f"`{item['signal']}`" in text)
    check(
        "readme: every measured signal documented",
        documented == len(signals),
        f"{documented}/{len(signals)} signals named",
    )
    check(
        "readme: change log present",
        "## 16. Change log" in text,
        "append-only section",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify VeriGuard AI end to end")
    ap.add_argument("--api", help="also exercise a running server, e.g. http://127.0.0.1:8000")
    args = ap.parse_args()

    run_model_checks()
    run_readme_checks()
    if args.api:
        run_api_checks(args.api.rstrip("/"))
    raise SystemExit(print_table())


if __name__ == "__main__":
    main()
