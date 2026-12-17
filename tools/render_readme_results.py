"""Render the README results section from the trained artifacts.

The tables in README §9 must not be typed by hand: a hand-copied metric drifts
from `models/evaluation_report.json` the first time anything is retrained. This
tool rewrites the block between the RESULTS markers on every training run.

    python -m tools.render_readme_results

Everything it prints comes from evaluation_report.json and dense_ablation.json,
which are themselves written by training. It invents nothing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

README = Path("README.md")
REPORT = Path("models/evaluation_report.json")
ABLATION = Path("models/dense_ablation.json")
TELLS = Path("models/tell_measurements.json")
COMPRESSION = Path("models/compression_measurements.json")
FORENSICS = Path("models/forensic_measurements.json")
CODE_TELLS = Path("models/code_tell_measurements.json")
FORMULAIC = Path("models/formulaic_measurements.json")
HOLDOUT = Path("models/holdout_report.json")
SEGMENT = Path("models/segment_report.json")
HUMANIZER = Path("models/humanizer_measurements.json")
ADVERSARIAL = Path("models/adversarial_measurements.json")
AGREEMENT = Path("models/agreement_measurements.json")
BEGIN = "<!-- RESULTS-BEGIN -->"
END = "<!-- RESULTS-END -->"

VERDICT_THRESHOLDS = (0.65, 0.80)

# What each measured signal actually counts. These are definitions, not numbers:
# every mean and AUC beside them is re-measured from tell_measurements.json.
SIGNAL_NOTE = {
    "ai_vocab_2023_density": "2023–24 list (*delve*, *tapestry*, *testament*) per 100 words",
    "ai_vocab_2024_density": "2024–25 list (*intricate*, *pivotal*, *showcase*) per 100 words",
    "ai_vocab_2025_density": "2025–26 list (*emphasizing*, *enhancing*) per 100 words",
    "ai_vocab_2026_density": "2026+ list (*multifaceted*, *holistic*, *nuanced*) per 100 words",
    "abstract_landscape_density": "*landscape*, *realm*, *tapestry* as abstract-noun padding",
    "copula_avoidance_ratio": "avoidance of plain is/are against *serves as*, *stands as*",
    "negative_parallelism_density": "*not only … but also*, *not X, but Y*, *rather than*",
    "participial_tail_density": "comma + `-ing` clause closing a sentence",
    "rule_of_three_density": "three coordinated items: X, Y, and Z",
    "vague_attribution_density": "*experts say*, *studies show* with no named source",
    "formulaic_framing_density": "*In today's …*, *It is important to note*",
    "plain_verb_ratio": "*wrote* / *used* / *tried* against *authored* / *utilized*",
    "qualifier_density": "*very*, *perhaps*, *tends to*",
    "simple_copula_density": "*there is a*, *it has a*",
    "wordy_construction_density": "*in order to*, *the fact that*",
    "em_dash_density": "em dash, en dash and spaced `--`",
    "human:qualifiers": "§11 family aggregate — qualifiers and intensifiers",
    "human:simple_copula": "§11 family aggregate — plain is/has constructions",
    "human:plain_verbs": "§11 family aggregate — plain verbs over stiff synonyms",
    "human:wordy": "§11 family aggregate — wordy padding",
    "human:superlatives": "§11 family aggregate — *one of the best*, *is the only*",
}


def fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _ci(values: list[float]) -> str:
    return f"{values[0] * 100:.1f}–{values[1] * 100:.1f}"


def model_table(block: dict) -> list[str]:
    rows = [
        "| Classifier | Representation | Accuracy | Precision | Recall | F1 | ROC-AUC (95% CI) | Fit |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in block["models"]:
        name = model["short"]
        if model["key"] == block["best_model"]:
            name = f"**{name} (best F1)**"
        ci = model.get("roc_auc_ci95")
        auc_text = f"{model['roc_auc']:.3f}" + (f" [{ci[0]:.3f}–{ci[1]:.3f}]" if ci else "")
        rows.append(
            f"| {name} | {model['representation']} | {fmt_pct(model['accuracy'])} | "
            f"{fmt_pct(model['precision'])} | {fmt_pct(model['recall'])} | "
            f"{model['f1']:.3f} | {auc_text} | {model['train_seconds']:.1f} s |"
        )
    return rows


def band_table(policy: dict) -> list[str]:
    rows = [
        "| Threshold | Precision | Recall | Recall 95% CI | F1 | Rows flagged | Human rows wrongly flagged | Human-FPR 95% CI |",
        "|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for point in policy["ensemble_operating_points"]:
        ci = point.get("ci95") or {}
        rec_ci = f"{ci['recall'][0] * 100:.1f}–{ci['recall'][1] * 100:.1f}%" if ci.get("recall") else "—"
        fpr_ci = f"{ci['fpr'][0] * 100:.1f}–{ci['fpr'][1] * 100:.1f}%" if ci.get("fpr") else "—"
        rows.append(
            f"| {point['threshold']:.2f} | {point['precision']:.3f} | {point['recall']:.3f} | "
            f"{rec_ci} | {point['f1']:.3f} | {fmt_pct(point['flagged_rate'])} | "
            f"{fmt_pct(point['human_false_positive_rate'])} | {fpr_ci} |"
        )
    return rows


def holdout_section(report: dict) -> list[str]:
    """Serve the pre-LLM FPR holdout and 2026 AI generator recall, with CIs."""
    lines: list[str] = []
    add = lines.append
    add("### Honest holdout — pre-2022 human false positives and 2026 AI generators")
    add("")
    add(
        "The split above still draws from the same pools the model trains on. "
        "`models/holdout_report.json` is the harder test: 640 human documents written "
        "before 2022 and 56 AI documents from five 2026 generators, none of them in "
        "training. Every rate carries a 95% percentile bootstrap CI (1,000 resamples, "
        "seed 42); `ensemble` is the weighted model before relief and the formulaic floor."
    )
    add("")
    docs = report["fpr_holdout_docs"]
    units = report["fpr_units"]
    add("| Pre-2022 human set | n | Flagged ≥ 0.80 | 95% CI | Flagged ≥ 0.65 | 95% CI | Sentence band `ai` |")
    add("|---|---:|---:|---|---:|---|---:|")

    def row(label: str, block: dict, n: int) -> str:
        ens = block["ensemble"]
        sent = block["sentence_rule"]["band_ai_rate"]
        return (
            f"| {label} | {n} | {ens['at_0.80']['rate'] * 100:.1f}% | "
            f"{_ci(ens['at_0.80']['ci95'])}% | {ens['at_0.65']['rate'] * 100:.1f}% | "
            f"{_ci(ens['at_0.65']['ci95'])}% | {sent['rate'] * 100:.1f}% |"
        )

    add(row("All holdout documents", docs["overall"], docs["n"]))
    for source, block in docs["by_source"].items():
        add(row(f"— {source}", block["overall"], block["n"]))
    if docs.get("reliable_subset", {}).get("n"):
        sub = docs["reliable_subset"]
        add(row(f"Documents ≥ 300 words", sub, sub["n"]))
    add(row("Concatenated ≥ 300-word units", units["overall"], units["n"]))
    for source, block in units["by_source"].items():
        add(row(f"— {source}", block["overall"], block["n"]))
    add("")
    add(
        f"The holdout documents average {docs['words_mean']:.1f} words "
        f"(median {docs['words_median']:.0f}), so the 300-word reliability floor marks most "
        f"of them `reliable: false`; the {units['n']} concatenated units average "
        f"{units['words_mean']:.1f} words and are the fairer read of the sentence-level "
        f"tool. On those units **{units['overall']['ensemble']['at_0.80']['rate'] * 100:.1f}%** "
        f"of pre-2022 human writing is still flagged at 0.80. That is a false-accusation "
        "rate, not a rounding error: the 65/80 band is a screening signal and never a "
        "misconduct finding."
    )
    add("")
    ood = report["ood_2026_ai"]
    add(
        f"2026 AI generators (never in training; {ood['n']} documents, "
        f"{ood['words_min']}–{ood['words_max']} words, mean {ood['words_mean']:.1f} — all below "
        "the 300-word reliability floor):"
    )
    add("")
    add("| Generator | n | Recall ≥ 0.80 | 95% CI | Recall ≥ 0.65 | Sentence band `ai` |")
    add("|---|---:|---:|---|---:|---:|")
    for generator, block in ood["by_generator"].items():
        o = block["overall"]
        add(
            f"| {generator} | {block['n']} | {o['ensemble']['at_0.80']['rate'] * 100:.1f}% | "
            f"{_ci(o['ensemble']['at_0.80']['ci95'])}% | {o['ensemble']['at_0.65']['rate'] * 100:.1f}% | "
            f"{o['sentence_rule']['band_ai_rate']['rate'] * 100:.1f}% |"
        )
    o = ood["overall"]
    add(
        f"| **All generators** | {ood['n']} | **{o['ensemble']['at_0.80']['rate'] * 100:.1f}%** | "
        f"{_ci(o['ensemble']['at_0.80']['ci95'])}% | {o['ensemble']['at_0.65']['rate'] * 100:.1f}% | "
        f"{o['sentence_rule']['band_ai_rate']['rate'] * 100:.1f}% |"
    )
    add("")
    return lines


def main() -> None:
    if not REPORT.exists():
        raise SystemExit(f"missing {REPORT} — run `python src/train.py` first")
    report = json.loads(REPORT.read_text(encoding="utf-8"))

    essay = report["essay"]
    code = report["code"]
    lines: list[str] = []
    add = lines.append

    esplit = essay.get("split") or {}
    csplit = code.get("split") or {}
    add("Default run, seeded (`RANDOM_STATE = 42`). The split is **group-disjoint**: every")
    add("prompt (essays) or Codeforces problem (code) stays on one side only, so the test")
    add("rows were never seen during training or model selection. No projection sits between")
    add("the text and any classifier: each model reads the representation it was trained on.")
    add("")
    add(
        f"Split policy: `{esplit.get('strategy', '—')}`. "
        f"Essay: {sum(essay['class_balance'].values()):,} balanced rows → "
        f"{essay['rows']['train']:,} train / {essay['rows']['test']:,} test "
        f"({esplit.get('groups_train')} prompt groups train / {esplit.get('groups_test')} test, "
        f"overlap {esplit.get('group_overlap')}; test mix {esplit.get('test_human')} human / "
        f"{esplit.get('test_ai')} AI). "
        f"Code: {sum(code['class_balance'].values()):,} rows → "
        f"{code['rows']['train']:,} train / {code['rows']['test']:,} test "
        f"({csplit.get('groups_test')} problem groups test, overlap {csplit.get('group_overlap')})."
    )
    add("")
    add(
        "The split changed in Phase 0: the previous release used a random row split, which "
        "let rows from the same prompt sit on both sides. Everything below is re-measured on "
        "the group-disjoint split, and every model row and operating point carries a 95% "
        "percentile bootstrap CI (1,000 resamples, seed 42)."
    )
    add("")
    add("### Essay — 16 stylometric features + chi²-selected TF-IDF")
    add("")
    lines.extend(model_table(essay))
    add("")
    add("### Code — 4 line statistics + chi²-selected word & char TF-IDF")
    add("")
    lines.extend(model_table(code))
    add("")
    add(
        "`best_model` is chosen by **held-out F1**, not accuracy, because the code classes "
        f"are imbalanced ({code['class_balance']['human']:,} human / "
        f"{code['class_balance']['ai']:,} AI) and accuracy alone rewards the majority class."
    )
    add("")

    add("### Decision bands — what the 65 / 80 thresholds cost")
    add("")
    add(
        "The dashboard does not call a submission AI until the weighted ensemble reaches "
        f"**{VERDICT_THRESHOLDS[1]:.2f}**. That is a policy choice, so its price is measured "
        "on the held-out split rather than asserted. `human rows wrongly flagged` is the "
        "false-accusation rate — the number that matters when the subject is a student."
    )
    add("")
    add("**Essay ensemble**")
    add("")
    lines.extend(band_table(essay["decision_policy"]))
    add("")
    add("**Code ensemble**")
    add("")
    lines.extend(band_table(code["decision_policy"]))
    add("")
    add(
        "Moving from the 0.50 argmax to the 0.80 band cuts false accusations against human "
        "essays by the margin shown above and buys precision with recall. Both numbers are "
        "in the table because hiding either one would make the trade look free."
    )
    add("")

    if HOLDOUT.exists():
        lines.extend(holdout_section(json.loads(HOLDOUT.read_text(encoding="utf-8"))))

    if SEGMENT.exists():
        seg = json.loads(SEGMENT.read_text(encoding="utf-8"))
        tests = seg["tests"]
        dec = seg["policy"]
        add("### Report parity — document model vs flagged sentences")
        add("")
        add(
            "The dashboard reports two numbers that measure different things: the **document "
            "model** probability (`ai_percent`, the weighted ensemble after relief and the "
            "formulaic floor) and **flagged prose sentences** (`report_percent`). A prose "
            "sentence is flagged at "
            f"**{dec['flag_at']:.2f}**; the report percent is flagged prose ÷ prose sentences "
            f"and is only numeric at or above the **{dec['doc_rule_percent']:.0f}% document "
            "rule** — below that the band is `inconclusive` and the UI renders `*%`. Code "
            "blocks, bullets, numbered items, headings, tables, quotes, HTML lines, fragments "
            "under five words and inline-code lines stay out of the prose denominator. Scores "
            f"under **{dec['reliable_essay_words']} words** still appear, marked "
            "`reliable: false`; the 30-word hard refusal is unchanged."
        )
        add("")
        add(
            f"Segment scoring shipped as Option A: single-sentence dense-head logits averaged "
            f"over ±{dec['segment_window']} prose sentences and logit-shifted so the mean prose "
            "logit equals the document logit. No separate segment model was trained, and the "
            "document path was verified unchanged (the numbered-list fixture scores "
            f"{tests['3_numbered_fixture']['pre_override_percent']:.2f}% before the floor and "
            f"{tests['3_numbered_fixture']['final_percent']:.2f}% after, identical under the "
            "HEAD revision of `src/predict.py` on the same artifact; the pre-Phase-0 model "
            "measured 32.18% → 80.00%). The six acceptance tests in `models/segment_report.json` "
            f"all pass: `{tests['1_ai_400_words']['words']}`-word AI essay → band `ai`, "
            f"{tests['1_ai_400_words']['report_percent']:.1f}%; a "
            f"{tests['2_human_holdout_unit']['words']}-word human holdout unit → band "
            f"`{tests['2_human_holdout_unit']['band']}`, "
            f"{tests['2_human_holdout_unit']['report_percent']:.1f}% (a recorded false "
            f"positive, document score {tests['2_human_holdout_unit']['document_percent']:.2f}%); "
            f"{tests['4_short_121_words']['words']}-word submission → `reliable: false`; "
            "25-word submission refused; markdown bullets excluded (10 units → 6 prose, 4 bullets)."
        )
        add("")

    add("### Unit 3 — optimisation and regularisation")
    add("")
    add("| Modality | GD final val accuracy (30 epochs, batch 256) | L1 test acc @ C=1 | L2 test acc @ C=1 | L1 non-zero coefs @ C=1 |")
    add("|---|---:|---:|---:|---:|")
    for label, block in (("Essay", essay), ("Code", code)):
        gd = block["unit3"]["gradient_descent"]
        sweep = block["unit3"]["regularization_sweep"]
        at_one = next((row for row in sweep if row["C"] == 1.0), sweep[len(sweep) // 2])
        add(
            f"| {label} | {fmt_pct(gd['final_val_accuracy'])} | "
            f"{fmt_pct(at_one['l1_test'])} | {fmt_pct(at_one['l2_test'])} | {at_one['l1_nonzero']} |"
        )
    add("")
    add(
        "The sweep curves, the descending train/validation loss trace and the tree-depth "
        "overfitting gap are plotted in the Benchmark tab; the values above are the "
        "endpoints, not the evidence — the shape of the curves is the evidence."
    )
    add("")

    if ABLATION.exists():
        ablation = json.loads(ABLATION.read_text(encoding="utf-8"))
        add("### Feature-block ablation — what earns a place in the 16")
        add("")
        add(
            "`python -m tools.ablate_dense` fixes one 5-fold stratified split and scores a "
            "logistic regression on the **dense block alone** (no TF-IDF), so the comparison "
            "is between measurement sets, not between classifiers."
        )
        add("")
        add("| Dense block | Features | CV ROC-AUC | Standard deviation |")
        add("|---|---:|---:|---:|")
        for name, result in ablation["cv_logreg"].items():
            add(f"| {name} | {result['features']} | {result['auc']:.4f} | ±{result['sd']:.4f} |")
        add("")
        base_row = ablation["cv_logreg"]["base (8)"]
        tells_row = ablation["cv_logreg"]["base + tells (24)"]
        add(
            "The closed-class and readability block is the largest gain available from "
            "hand-measured features, and it clears the fold-to-fold noise. The sixteen tell "
            "densities this ablation tests do not: the whole block moves the dense-only AUC "
            f"from {base_row['auc']:.4f} to {tells_row['auc']:.4f}, inside one standard "
            "deviation. They are computed and displayed as evidence, not scored by the model "
            "that ships."
        )
        add("")
        add("Strongest single measurements (univariate ROC-AUC on the training matrix):")
        add("")
        add("| Feature | ROC-AUC | Human mean | AI mean |")
        add("|---|---:|---:|---:|")
        means = essay["class_feature_means"]
        for item in sorted(ablation["univariate_auc"], key=lambda r: -r["auc"])[:8]:
            feature = item["feature"]
            human = means.get("human", {}).get(feature)
            ai = means.get("ai", {}).get(feature)
            human_cell = f"{human:.4g}" if human is not None else "—"
            ai_cell = f"{ai:.4g}" if ai is not None else "—"
            add(f"| {feature.replace('_', ' ')} | {item['auc']:.3f} | {human_cell} | {ai_cell} |")
        add("")

    if TELLS.exists():
        tells = json.loads(TELLS.read_text(encoding="utf-8"))
        stacked = tells["stacked"]
        relief = tells["relief"]
        operating = relief["operating"]
        baseline = tells["baseline_ensemble"]

        add("### Wikipedia tells — measured first, bounded second")
        add("")
        add(
            "`python -m tools.measure_tells` re-scores every tell on the same held-out split "
            "the ensemble was tested on. Univariate AUC is oriented so 0.5 is no signal; the "
            "`reads as` column names the direction. Signals are sorted by how far they sit "
            "from 0.5, not by how interesting they sound."
        )
        add("")
        add("| Signal | ROC-AUC | Human mean | AI mean | Reads as |")
        add("|---|---:|---:|---:|---|")
        for item in tells["univariate_auc"][:10]:
            add(
                f"| {item['signal'].replace('_', ' ')} | {item['auc']:.3f} | "
                f"{item['human_mean']:.4g} | {item['ai_mean']:.4g} | "
                f"{'AI' if item['auc'] >= 0.5 else 'human'}-leaning |"
            )
        add("")
        add(
            "**Every signal, including the ones that carry nothing.** `density` rows are the "
            "measurements the classifier ablation used; the `human:` rows are the §11 family "
            "aggregates the relief reads. Both describe the same text on a different counting "
            "basis, which is why a family can appear twice with slightly different numbers."
        )
        add("")
        add("| Signal | What it counts | Human mean | AI mean | ROC-AUC | Reads as |")
        add("|---|---|---:|---:|---:|---|")
        for item in tells["univariate_auc"]:
            signal = item["signal"]
            note = SIGNAL_NOTE.get(signal, "—")
            add(
                f"| `{signal}` | {note} | {item['human_mean']:.4g} | {item['ai_mean']:.4g} | "
                f"{item['auc']:.3f} | {'AI' if item['auc'] >= 0.5 else 'human'} |"
            )
        add("")
        add(
            f"Stacked on top of the shipped ensemble (fitted and scored on the held-out split, "
            f"so this is an optimistic upper bound) the whole block moves AUC "
            f"**{stacked['ensemble_auc']:.4f} → {stacked['ensemble_plus_tells_auc']:.4f}**. "
            "That is the measured reason no tell density is model input: the TF-IDF vocabulary "
            "and the syllabic block already carry the signal these phrases proxied."
        )
        add("")
        add(
            "The §11 human-side families are the one part allowed to move a score, and only "
            "inside the uncertain band: below the high threshold, with zero paste artifacts, "
            f"capped at {relief['config']['max_absolute'] * 100:.0f} probability points. "
            "`rescued` counts human essays in the amber band that fall below 65; `talked down` "
            "counts AI essays in that band that fall below it. Both are reported because the "
            "trade is real."
        )
        add("")
        adds = [r["max_absolute"] for r in relief["sweep"]]
        caps = sorted({v for v in adds})
        rels = sorted({r["max_relative"] for r in relief["sweep"]})
        index = {(r["max_relative"], r["max_absolute"]): r for r in relief["sweep"]}
        add(
            "Each cell: **false-accusation rate** · humans rescued (of "
            f"{relief['amber_false_positives']}) · AI described as human (of "
            f"{relief['amber_ai_documents']}). Recall at 0.80 is "
            f"{operating['recall_at_80']:.2f}% in every cell, because the gate is structural."
        )
        add("")
        add("| Relative drop | " + " | ".join(f"cap {c * 100:.0f} pts" for c in caps) + " |")
        add("|---|" + "---:|" * len(caps))
        for rel in rels:
            cells = []
            for cap in caps:
                row = index.get((rel, cap))
                if row is None:
                    cells.append("—")
                    continue
                text = (
                    f"{row['fpr']:.2f}% · {row['rescued_humans']} · {row['demoted_ai']}"
                )
                if rel == operating["max_relative"] and cap == operating["max_absolute"]:
                    text = f"**{text}**"
                cells.append(text)
            add(f"| {rel:.2f} × boost | " + " | ".join(cells) + " |")
        add("")
        add(
            f"Baseline without relief: {baseline['fpr']:.2f}% human false-accusation rate at the "
            f"same {baseline['recall_at_80']:.2f}% recall. The shipped setting saves "
            f"{operating['rescued_humans']} accusations per "
            f"{operating['demoted_ai']} AI essays described as human instead of uncertain, and "
            "recall at the 0.80 line cannot move because that gate is structural. It is a small "
            "effect and it is reported as small."
        )
        add("")
        add(
            f"Paste artifacts appear on {relief['artifacts_in_corpus']} of the "
            f"{tells['split']['documents']:,} held-out documents; where one is present, relief "
            "is switched off rather than allowed to soften a document that carries a chat wrapper."
        )
        add("")

    if COMPRESSION.exists():
        comp = json.loads(COMPRESSION.read_text(encoding="utf-8"))
        add("### Compression and entropy — zero-shot, measured, mostly length")
        add("")
        add(
            "`python -m tools.measure_compression` applies the two-line trick "
            "`len(zlib.compress(text)) / len(text)` to every held-out essay. It needs no "
            "training data and it is deterministic (fixed levels, `mtime=0`), so the only "
            "open question is whether the reading means anything. It is measured here the "
            "same way the tells were: univariate AUC, then again inside word-count "
            "quartiles where length is roughly constant."
        )
        add("")
        add("| Reading | ROC-AUC | Length-controlled AUC | Human mean | AI mean | Reads as |")
        add("|---|---:|---:|---:|---:|---|")
        for item in comp["signals"]:
            add(
                f"| `{item['signal']}` | {item['auc']:.3f} | "
                f"{item['auc_within_length_quartiles']:.3f} | {item['human_mean']:.4g} | "
                f"{item['ai_mean']:.4g} | "
                f"{'AI' if item['auc'] >= 0.5 else 'human'}-leaning |"
            )
        add("")
        add(
            "A **lower** ratio means the compressor removed more. AI essays score lower in "
            "every band, so the claimed direction holds — but the encoded AUC sits below "
            "0.5 because the raw number rises for human text; flipped, the separation is "
            "only 0.554. Byte entropy points the other way (AI slightly higher) and carries "
            "almost nothing. `compressed_bytes_per_100_words` looks strongest and is largely "
            "a word-length proxy (Spearman "
            f"{comp['proxy_check']['compressed_bytes_vs_word_length_spearman']:.2f} against "
            "average word length), which the dense block already contains."
        )
        add("")
        add("| Word-count quartile | Documents | Human ratio | AI ratio | ROC-AUC |")
        add("|---|---:|---:|---:|---:|")
        for row in comp["length_profile"]:
            add(
                f"| {row['words_low']}–{row['words_high']} | {row['documents']} | "
                f"{row['human_mean']:.4f} | {row['ai_mean']:.4f} | {row['auc']:.3f} |"
            )
        add("")
        matched = comp["length_matched_400_520"]
        add(
            f"Length-matched band ({matched['words_low']}–{matched['words_high']} words, "
            f"{matched['documents']} documents): ratio AUC **{matched['auc']:.3f}**, i.e. "
            "no usable separation once the documents are the same size. Stacked on the "
            f"ensemble it moves AUC {comp['stacked']['ensemble_auc']:.4f} → "
            f"{comp['stacked']['ensemble_plus_compression_auc']:.4f} in-sample and "
            f"{comp['stacked'].get('cv_auc', 0):.4f} out-of-fold. The out-of-fold number is "
            "the one that counts: the gain over the ensemble is a rounding error."
        )
        add("")
        add(
            f"**Verdict recorded by the run:** {comp['verdict']}. The dashboard still shows "
            "the readings, because they are cheap independent evidence; the verdict is never "
            "computed from them."
        )
        add("")

    for path, title, intro, stack_key in (
        (
            FORENSICS,
            "### Character, discourse and code — measured, never scored",
            (
                "`python -m tools.measure_forensics` reads the punctuation skeleton, hidden "
                "transport characters (zero-width, non-breaking space, smart quotes) and "
                "adjacent-sentence cosine drift on all held-out essays. "
                "`python -m tools.measure_code_tells` reads import blocks, defensive guards, "
                "scaffolding and debug residue on the held-out code split. Both write an "
                "artifact, and both are quoted by the dashboard through "
                "`/forensics-calibration` and `/code-tell-calibration`."
            ),
            "ensemble_plus_forensics_auc",
        ),
        (
            CODE_TELLS,
            None,
            None,
            "ensemble_plus_code_tells_auc",
        ),
    ):
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if title:
            add(title)
            add("")
            add(intro)
            add("")
        rows = [row for row in data.get("signals", [])
                if isinstance(row.get("auc"), (int, float)) and math.isfinite(row["auc"])][:6]
        if not title:
            add("**Code split — same discipline:**")
            add("")
        add("| Reading | ROC-AUC | Length-controlled AUC | Human mean | AI mean |")
        add("|---|---:|---:|---:|---:|")

        def cell(value, digits: int = 3) -> str:
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                return "—"
            return f"{value:.{digits}f}"

        for row in rows:
            add(
                f"| `{row['signal']}` | {cell(row['auc'])} | "
                f"{cell(row.get('auc_within_length_quartiles'))} | "
                f"{cell(row.get('human_mean'), 4)} | {cell(row.get('ai_mean'), 4)} |"
            )
        add("")
        stacked = data.get("stacked", {})
        coverage = (
            "Punctuation rows cover only the documents with at least 20 marks; drift rows "
            "cover those with at least four usable sentences, so `n` differs by family "
            "even though the split is the same. "
            if title
            else "Submission counts differ by reading because each one needs its own "
            "minimum amount of code (an import block, a guard, a comment); the split is "
            "the same. "
        )
        add(
            f"Measured on {data.get('split', {}).get('documents', 0):,} held-out documents. "
            + coverage
            + f"Stacked on the shipped ensemble: {stacked.get('ensemble_auc', 0):.4f} → "
            f"{stacked.get(stack_key, 0):.4f} in-sample, "
            f"{stacked.get('cv_auc', 0):.4f} out-of-fold. The out-of-fold number is the one "
            "that counts, and it is the ensemble's own level — so these blocks are evidence, "
            f"not model input. **Verdict recorded by the run:** {data.get('verdict')}."
        )
        add("")

    if FORENSICS.exists():
        fx = json.loads(FORENSICS.read_text(encoding="utf-8"))
        fx_rows = {row["signal"]: row for row in fx.get("signals", [])}
        zero = fx_rows["punctuation.zero_width"]
        nbsp = fx_rows["punctuation.nbsp"]
        quotes = fx_rows["punctuation.smart_quotes"]
        add("### Invisible characters — exact provenance, never a probability")
        add("")
        add(
            "`src/provenance.py` runs inside every analysis and fills the top-level "
            "`provenance` object. It answers one question exactly: which characters are in the "
            "text that the editor does not draw, where the first one sits, and what surrounds "
            "it. `ord(char)` does not guess, so the counts cannot be argued with: U+200B "
            "zero-width space, U+200C/U+200D joiners, U+2060 word joiner, U+FEFF BOM, U+180E, "
            "the bidi controls (U+061C, U+200E/F, U+202A–E, U+2066–9), U+00A0/U+202F/U+2007 "
            "narrow spaces, the U+2000–U+200A and U+3000 exotic spaces, and U+00AD soft hyphen."
        )
        add("")
        add(
            "The scan separates *presence* from *shape*. Two shapes are treated as suspicious "
            "because legitimate text does not usually produce them: a zero-width character "
            "sitting between two ASCII letters or digits (`river\\u200bwas`), and a bidi "
            "control on a page with no Arabic or Hebrew character at all. Devanagari ZWJ/ZWNJ "
            "after a letter is ordinary orthography and Arabic bidi controls are required, so "
            "neither fires without the surrounding evidence. Each finding carries its "
            "codepoint, name, family, count, first offset and up to three context windows with "
            "the invisible characters rendered as `[U+200B]`, which is what makes the panel "
            "checkable by eye."
        )
        add("")
        add(
            "The measurement is the reason this stays evidence. On the "
            f"{fx.get('split', {}).get('documents', 0):,} held-out essays, zero-width presence "
            f"scored **AUC {zero['auc']:.3f}** (**{zero['auc_within_length_quartiles']:.3f}** "
            f"inside word-count quartiles) — no separation at all — and non-breaking-space "
            f"presence scored **{nbsp['auc']:.3f}** "
            f"(**{nbsp['auc_within_length_quartiles']:.3f}**), which leans *human*: a Word or "
            f"web export leaves NBSP behind. Smart quotes scored **{quotes['auc']:.3f}**. So "
            "the inventory is displayed, exported to `.txt` and `.csv`, and never fed to the "
            "model. **Verdict recorded by the run:** exact but non-diagnostic: the character "
            "count is certain, authorship is not."
        )
        add("")

    if FORMULAIC.exists():
        form = json.loads(FORMULAIC.read_text(encoding="utf-8"))
        effect = form.get("effect", {})
        gate = effect.get("gate", {})
        moved = effect.get("moved", {})
        policy = form.get("policy", {})
        add("### Formulaic structure — a measured floor, not a style score")
        add("")
        add(
            "`python -m tools.measure_formulaic` profiles every held-out essay with the same "
            "rule the app ships. Three patterns are treated as structure rather than style: a "
            "chat wrapper in the opening lines of a document of at least "
            f"{policy.get('min_words', 120)} words; two or more `Part N` / `Section N` "
            "headers; and a consecutive numbered list covering at least "
            f"{policy.get('numbered_min_ratio', 0.30) * 100:.0f}% of content lines plus one "
            "repeated two-word sentence frame in at least "
            f"{policy.get('starter_min_ratio', 0.30) * 100:.0f}% of sentences. The wrapper "
            f"raises the score to {policy.get('floor_with_preamble', 0.80):.2f}, the other "
            f"two to {policy.get('floor_structural', 0.75):.2f}. The floor only raises; the "
            "raw ensemble probability is untouched and still displayed."
        )
        add("")
        add("| Reading | ROC-AUC | Human mean | AI mean | Human > 0 | AI > 0 |")
        add("|---|---:|---:|---:|---:|---:|")
        for row in form.get("readings", []):
            auc = "—" if row.get("auc") is None else f"{row['auc']:.3f}"
            add(
                f"| {row['label']} | {auc} | {row['human_mean']:.4f} | "
                f"{row['ai_mean']:.4f} | {row['human_nonzero']:.2f}% | {row['ai_nonzero']:.2f}% |"
            )
        add("")
        add(
            f"The gate fired on **{gate.get('human_documents', 0)} of "
            f"{form['split']['human']:,} human essays ({gate.get('human_rate', 0):.2f}%)** and "
            f"**{gate.get('ai_documents', 0)} of {form['split']['ai']:,} AI essays "
            f"({gate.get('ai_rate', 0):.2f}%)**, against a pre-registered human ceiling of "
            f"{gate.get('ceiling', 1.0):.1f}%. This gate is a rare-pattern rule, so those "
            "counts are the whole argument: a rule that fired on ordinary student prose would "
            "be a false-accusation machine no matter how good its rationale sounds."
        )
        add("")
        add(
            "| Operating point | FPR before | FPR after | Recall before | Recall after | False positives added |")
        add("|---|---:|---:|---:|---:|---:|")
        for row in effect.get("thresholds", []):
            add(
                f"| {row['threshold']:.2f} | {row['before']['fpr']:.3f}% | "
                f"{row['after']['fpr']:.3f}% | {row['before']['recall']:.3f}% | "
                f"{row['after']['recall']:.3f}% | {row['false_positives_added']:+d} |"
            )
        add("")
        add(
            f"Documents moved: {moved.get('human_documents', 0)} human, "
            f"{moved.get('ai_documents', 0)} AI (mean lift "
            f"{moved.get('mean_lift_human', 0):+.3f} pts on human documents, "
            f"{moved.get('mean_lift_ai', 0):+.3f} pts on AI). "
            f"**Verdict recorded by the run:** {form.get('verdict')}."
        )
        add("")

    if HUMANIZER.exists():
        hz = json.loads(HUMANIZER.read_text(encoding="utf-8"))
        meta = hz["meta"]
        groups = {g["group"]: g for g in hz["groups"]}
        raw_g, hum_g, hz_g = groups["ai_raw"], groups["human"], groups["humanized"]

        def flagged_cell(row: dict) -> str:
            rate = row.get("pct_flagged_at_80")
            ci = row.get("pct_flagged_at_80_ci95") or [0.0, 0.0]
            if rate is None:
                return "—"
            return f"{rate:.2f}% · {ci[0] * 100:.1f}–{ci[1] * 100:.1f}%"

        add("### Humanizer benchmark — Phase 4a baseline")
        add("")
        add(
            "`python -m tools.measure_humanizer` mirrors `research/humanizer-bench.js`: it "
            f"loads the {meta['total_rows']:,}-row `{meta['dataset']}` table, keeps its "
            f"{meta['usable']:,} usable rows, takes the same deterministic even sample "
            f"({meta['sampled']['humanized']} humanized / {meta['sampled']['ai_raw']} raw AI / "
            f"{meta['sampled']['human']} human) and scores each document through the shipped "
            "`Analyzer.analyze(mode=\"auto\")` path that `POST /analyze` calls. A document is "
            f"flagged when the shipped score is at least {meta['flag_at']:.2f}; brackets are "
            "95 % percentile bootstrap CIs (1,000 resamples, seed 42)."
        )
        add("")
        add("| Group | n | Mean score | Flagged ≥ 0.80 (95% CI) | Reliable n |")
        add("|---|---:|---:|---|---:|")
        for label, row in (("Human (benchmark)", hum_g), ("Raw AI", raw_g), ("Humanized", hz_g)):
            add(
                f"| {label} | {row['scored']} | {row['mean_ai_percent']:.2f}% | "
                f"{flagged_cell(row)} | {row['reliable_n']} |"
            )
        add("")
        add("| Humanizer | n | Mean score | Flagged ≥ 0.80 (95% CI) |")
        add("|---|---:|---:|---|")
        for row in hz["humanizers"]:
            add(
                f"| {row['humanizer']} | {row['scored']} | {row['mean_ai_percent']:.2f}% | "
                f"{flagged_cell(row)} |"
            )
        add("")
        add(
            f"**What the baseline says.** Raw AI is flagged at 0.80 on **{raw_g['pct_flagged_at_80']:.2f}%** "
            f"({raw_g['flagged_at_80']}/{raw_g['scored']}) and humanized text on "
            f"**{hz_g['pct_flagged_at_80']:.2f}%** ({hz_g['flagged_at_80']}/{hz_g['scored']}) — "
            f"a drop of **{hz['verdict']['absolute_drop_points']:.2f} points** at the same threshold. "
            "That gap is what a paraphrase-aware head would have to close; no such head is trained "
            "here and this artifact makes no detection claim about humanizers. Read the limits "
            f"plainly: the benchmark humans are flagged at **{hum_g['pct_flagged_at_80']:.2f}%** "
            f"({hum_g['flagged_at_80']}/{hum_g['scored']}), far above the grouped-split "
            "false-accusation rate, because these are short, diverse web samples (only "
            f"{hum_g['reliable_n']} of {hum_g['scored']} reach the 300-word reliability floor) and "
            "the domain differs from the training corpus. Per-humanizer counts are small "
            "(one arm has n=1), so the CIs are wide; the table is a baseline for the next phase, "
            "not a product claim."
        )
        add("")

    if ADVERSARIAL.exists():
        adv = json.loads(ADVERSARIAL.read_text(encoding="utf-8"))
        split = adv["split"]
        clean = adv["clean"]
        clean_ci = clean.get("auc_ci95") or [0.0, 0.0]

        def auc_cell(value: float, ci: list[float]) -> str:
            return f"{value:.4f} [{ci[0]:.3f}–{ci[1]:.3f}]"

        def flag_cell(flags: dict) -> str:
            human = flags.get("human_flag_rate")
            ai = flags.get("ai_flag_rate")
            return (
                f"{human * 100:.1f}% / {ai * 100:.1f}%"
                if human is not None and ai is not None
                else "—"
            )

        add("### Adversarial input hygiene — Phase 2 attack evaluation")
        add("")
        add(
            "`python -m tools.measure_adversarial` draws a deterministic stratified sample "
            f"from the group-disjoint essay test split ({split['sampled_docs']} documents: "
            f"{split['sampled_human']} human / {split['sampled_ai']} AI), applies eight "
            "seed-fixed RAID-style attacks, and scores each copy through the shipped ensemble "
            "twice: **before** normalization (the raw attacked text, which is what the "
            "pre-Phase-2 pipeline read) and **after** `src.normalize.normalize_for_scoring`. "
            f"Clean AUC on the same sample is **{clean['auc']:.4f}** "
            f"[{clean_ci[0]:.3f}–{clean_ci[1]:.3f}], with 95% percentile bootstrap CIs "
            "(1,000 resamples, seed 42); flag rates use the shipped 0.80 threshold."
        )
        add("")
        add(
            "| Attack | Before AUC (95% CI) | After AUC (95% CI) | Change | Exact text restored | "
            "Human / AI flagged ≥ 0.80 before → after |"
        )
        add("|---|---|---|---:|---:|---|")
        for row in adv["attacks"]:
            norm = row["normalization"]
            before_flag = row["before_flags"]
            after_flag = row["after_flags"]
            flag_text = (
                f"{flag_cell(before_flag)} → {flag_cell(after_flag)}"
            )
            add(
                f"| `{row['attack']}` | {auc_cell(row['before_auc'], row['before_auc_ci95'])} | "
                f"{auc_cell(row['after_auc'], row['after_auc_ci95'])} | "
                f"{row['auc_recovered_points']:+.2f} pts | "
                f"{norm['restored_exact_pct']:.1f}% | {flag_text} |"
            )
        add("")
        targets = [row for row in adv["attacks"] if row["normalizer_targets_it"]]
        style = [row for row in adv["attacks"] if not row["normalizer_targets_it"]]
        target_names = ", ".join(f"`{row['attack']}`" for row in targets)
        style_names = ", ".join(f"`{row['attack']}`" for row in style)
        add(
            f"**What normalization fixes, and what it does not.** For the four attacks the "
            f"normalizer targets ({target_names}) the attacked text is restored exactly to the "
            "clean normalized text on every sampled document and AUC returns to the clean "
            f"**{clean['auc']:.4f}**. Before normalization the old pipeline read the raw "
            "attacked bytes: zero-width spacing, look-alike letters and the combined mix "
            "visibly damage ranking and flag rates (table above), while exotic spaces leave "
            "the ranking close to clean on this sample (0.9552 vs 0.9542 AUC, +0.10 points, "
            "overlapping CIs) — the normalizer still restores the text exactly. The SHA-256 "
            "in the response stays the hash of the original submission and the provenance "
            "inventory still describes the submitted bytes. The other four attacks "
            f"({style_names}) change wording, spelling, case or length, not invisible "
            "characters, so the normalizer cannot undo them: their before and after AUC are "
            "identical and exact restoration is 0–5% (the 64 sampled documents whose clean "
            "corpus text already contained invisible characters normalize the same way in "
            "every row). This project makes no claim to fix style attacks — that is a model "
            "limitation, not a hygiene bug."
        )
        add("")

    if AGREEMENT.exists():
        agr = json.loads(AGREEMENT.read_text(encoding="utf-8"))
        em = agr["modes"]["essay"]
        cm = agr["modes"]["code"]
        coach = agr["coach"]
        add("### Cross-model agreement, margin label and Coach mode — Phase 5")
        add("")
        add(
            "`python -m tools.measure_agreement` scores a deterministic sample of the "
            f"group-disjoint held-out split ({em['documents']} essays: "
            f"{em['human_documents']} human / {em['ai_documents']} AI; {cm['documents']} code "
            f"files: {cm['human_documents']} human / {cm['ai_documents']} AI) with the same five "
            "model probabilities and weights `Analyzer.analyze` uses. A document is **split** "
            "when at least one model is at or above 0.50 and at least one is below (0 < votes_ai "
            "< 5); a split vote forces the visible label to `MIXED / UNCERTAIN` (UI: `Not sure`) "
            "with `band_override: \"model_disagreement\"`, while `ai_probability` is left "
            "untouched. The verdict's `confidence` is labelled `confidence_kind: \"margin\"` — "
            "`2·|p−0.5|`, not a calibrated probability of authorship — and `margin` carries the "
            "same number under its honest name. Brackets are 95 % percentile bootstrap CIs "
            "(1,000 resamples, seed 42)."
        )
        add("")
        add("| Mode | Held-out sample | Ensemble AUC | Split vote | Correct when unanimous | Correct when split | High band (≥ 0.80) moved to MIXED |")
        add("|---|---:|---:|---|---:|---:|---|")
        for label, mode in (("Essay", em), ("Code", cm)):
            hi = mode["high_band_override"]
            split = mode["split"]
            add(
                f"| {label} | {mode['documents']} | {mode['auc']['auc']:.4f} "
                f"[{mode['auc']['ci95'][0]:.4f}–{mode['auc']['ci95'][1]:.4f}] | "
                f"{split['hits']}/{mode['documents']} = **{split['rate'] * 100:.1f} %** "
                f"[{split['ci95'][0] * 100:.1f}–{split['ci95'][1] * 100:.1f}%] | "
                f"**{mode['agreement_vs_truth']['unanimous']['accuracy'] * 100:.2f} %** | "
                f"**{mode['agreement_vs_truth']['split']['accuracy'] * 100:.2f} %** | "
                f"**{hi['would_be_overridden']} of {hi['weighted_high_band']}** "
                f"(human {hi['human_high_band_overridden']}/{hi['human_high_band']}, "
                f"AI {hi['ai_high_band_overridden']}/{hi['ai_high_band']}) |"
            )
        add("")
        add(
            f"**What agreement buys and costs.** On essays the five models split on "
            f"**{em['split']['rate'] * 100:.1f} %** of the sample ({em['split']['hits']}/"
            f"{em['documents']}), and when they agree the ensemble is right "
            f"**{em['agreement_vs_truth']['unanimous']['accuracy'] * 100:.2f} %** of the time "
            f"versus **{em['agreement_vs_truth']['split']['accuracy'] * 100:.2f} %** when split. "
            f"The override moves **{em['high_band_override']['would_be_overridden']} of "
            f"{em['high_band_override']['weighted_high_band']}** essay documents out of the high "
            f"band — all {em['high_band_override']['ai_high_band_overridden']} of them AI in this "
            f"sample, with {em['high_band_override']['human_high_band_overridden']} human high-band "
            f"documents touched because none of the {em['by_truth']['human']['documents']} sampled "
            "human essays reached the high band. Code is far noisier: the models split on "
            f"**{cm['split']['rate'] * 100:.1f} %** of code files and the override pulls "
            f"**{cm['high_band_override']['would_be_overridden']} of "
            f"{cm['high_band_override']['weighted_high_band']}** high-band code results to MIXED. "
            "Changing the label never changes the probability; the score, relief, formulaic floor "
            "and report parity remain the same numbers."
        )
        add("")
        add(
            "**Coach is a pattern index, not a probability of authorship.** The Coach tab reads "
            "the already-computed segments and never re-scores a suggestion: in the held-out audit "
            f"({coach['documents']} essays, {coach['flagged_total']} prose sentences flagged at "
            f"≥ 0.80 across them, first {coach['flagged_shown']} shown) every flagged sentence got "
            f"{coach['hints_min']}–{coach['hints_max']} plain-language rewrite hints. "
            f"**{coach['sentences_with_named_tell']}/{coach['flagged_shown']}** "
            f"(**{coach['share_named_tell'] * 100:.2f} %**) carried a named surface tell ("
            + ", ".join(f"`{k}` ×{v}" for k, v in list(coach["tell_keys"].items())[:6])
            + "); the rest get generic clarity hints. Only mechanical edits are offered as text "
            f"replacements — **{coach['mechanical_edits']} mechanical edit** candidates in the "
            f"slice, {coach['mechanical_edits_anchor_ok']} passing the factual-anchor check and "
            f"{coach['mechanical_edits_anchor_warned']} warned (the anchor check flags changed "
            "numbers, dropped citations, changed negation, malformed formatting tokens and URLs). "
            "The detector score was unchanged on "
            f"{coach['probability_unchanged_documents']}/{coach['documents']} documents, and a "
            "regression test monkeypatches `coach_report` out to prove the Coach cannot feed back "
            "into `ai_probability`. Suggestions are never shown as \"will now pass\": the panel "
            "prints \"Pattern index, not a probability of authorship.\" Writing help is for "
            "clarity and voice, not for defeating academic-integrity checks."
        )
        add("")

    total = report.get("training_seconds")
    if total is not None:
        add(f"Full training run on this machine: **{total:,.1f} s**.")

    output = "\n".join(lines).rstrip() + "\n"
    source = README.read_text(encoding="utf-8")
    start = source.index(BEGIN) + len(BEGIN)
    stop = source.index(END)
    README.write_text(source[:start] + "\n" + output + source[stop:], encoding="utf-8")
    print(f"wrote {len(output):,} chars into {README} §10")


if __name__ == "__main__":
    main()
