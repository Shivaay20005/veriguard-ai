"""Honest out-of-distribution evaluation: pre-LLM FPR holdout + 2026 AI generators.

Nothing in this script trains or tunes. It scores three frozen sets with the
shipped `Analyzer` and writes `models/holdout_report.json`:

  * `fpr_holdout.csv` — 640 human documents written before 2022, never in
    training (public-domain literature, CC-BY PMC, pre-2022 Wikipedia).
  * `fpr_units.csv` — 310 concatenated >=300-word human units built from the
    same holdout pool, so the 300-word reliability floor is satisfied.
  * `ood_2026_ai.csv` — 56 AI documents from generators that post-date the
    training corpus (claude-opus-5, gpt-4.1, gpt-oss-120b, claude-haiku-4-5,
    qwen-3.8-27b). Never in training.

For every set the report carries point estimates and 95% percentile bootstrap
CIs (1,000 resamples, seed 42) for:

  * `ensemble`   — verdict.model_probability, the weighted ensemble before
                   human relief and the formulaic floor;
  * `shipped`    — verdict.ai_probability, after relief and formulaic floor;
  * `sentence_rule` — verdict.band == "ai", i.e. >= 20% of prose sentences
                   flagged at 0.80 (Phase 1 report parity).

Read the numbers as measured, not as claims: the OOD AI set is 56 rows and the
holdout documents average ~206 words, so the CIs are wide and `reliable` is
false for most of them by the tool's own 300-word floor.

    python -m tools.measure_holdout
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.predict import Analyzer

THRESHOLDS = (C.VERDICT_THRESHOLDS["human_max"], C.VERDICT_THRESHOLDS["ai_min"])
N_BOOT = C.BOOTSTRAP_RESAMPLES
SEED = C.RANDOM_STATE


def _ci(flags: list[int] | np.ndarray, *, n_boot: int = N_BOOT, seed: int = SEED) -> list[float]:
    """95% percentile bootstrap CI for a rate (mean of 0/1 flags)."""
    arr = np.asarray(flags, dtype=float)
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    stats = [float(arr[rng.integers(0, len(arr), size=len(arr))].mean()) for _ in range(n_boot)]
    return [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


def _rate(flags: list[int] | np.ndarray) -> dict:
    arr = np.asarray(flags, dtype=float)
    return {
        "rate": round(float(arr.mean()), 4) if len(arr) else 0.0,
        "hits": int(arr.sum()),
        "n": int(len(arr)),
        "ci95": _ci(arr),
    }


def _score_rows(analyzer: Analyzer, texts: list[str], label: str) -> pd.DataFrame:
    rows = []
    for i, text in enumerate(texts, 1):
        result = analyzer.analyze(text, mode="essay")
        verdict = result["verdict"]
        summary = result["segment_summary"]
        rows.append(
            {
                "ensemble": float(verdict["model_probability"]),
                "shipped": float(verdict["ai_probability"]),
                "band": verdict.get("band"),
                "report_percent": verdict.get("report_percent"),
                "flagged_percent": summary.get("flagged_percent"),
                "prose": summary.get("prose"),
                "total": summary.get("total"),
                "reliable": bool(verdict.get("reliable")),
                "words": int(verdict.get("words", 0)),
            }
        )
        if i % 100 == 0:
            print(f"  {label}: scored {i}/{len(texts)}")
    return pd.DataFrame(rows)


def _column_summary(scores: pd.DataFrame, labels: pd.Series | None = None) -> dict:
    """Threshold rates for the ensemble, the shipped score and the sentence rule."""
    out: dict = {}
    out["mean_shipped_probability"] = round(float(scores["shipped"].mean()), 4)
    out["median_shipped_probability"] = round(float(scores["shipped"].median()), 4)
    out["mean_ensemble_probability"] = round(float(scores["ensemble"].mean()), 4)
    out["median_ensemble_probability"] = round(float(scores["ensemble"].median()), 4)
    out["reliable_rate"] = _rate(scores["reliable"].astype(int))
    for name, col in (("ensemble", "ensemble"), ("shipped", "shipped")):
        block = {}
        for t in THRESHOLDS:
            flags = (scores[col].to_numpy() >= t).astype(int)
            block[f"at_{t:.2f}"] = _rate(flags)
        out[name] = block
    band_ai = (scores["band"] == "ai").astype(int)
    out["sentence_rule"] = {
        "band_ai_rate": _rate(band_ai),
        "mean_flagged_percent": round(float(scores["flagged_percent"].mean()), 2),
        "mean_report_percent": round(float(scores["report_percent"].dropna().mean()), 2)
        if scores["report_percent"].notna().any()
        else None,
        "numeric_report_rows": int(scores["report_percent"].notna().sum()),
    }
    return out


def _subset_summary(scores: pd.DataFrame, mask: pd.Series) -> dict:
    sub = scores[mask].reset_index(drop=True)
    if len(sub) == 0:
        return {"n": 0}
    block = {"n": int(len(sub))}
    block.update(_column_summary(sub))
    return block


def main() -> None:
    t0 = time.time()
    analyzer = Analyzer().load()
    if not analyzer.ready:
        raise SystemExit(f"models not loaded: {analyzer.load_errors}")

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "bootstrap_resamples": N_BOOT,
        "thresholds": {"human_max": THRESHOLDS[0], "ai_min": THRESHOLDS[1]},
        "sentence_rule": {
            "flag_at": C.SEGMENT_FLAG_AT,
            "doc_rule_percent": round(C.SEGMENT_DOC_RULE * 100, 2),
            "reliable_essay_words": C.RELIABLE_ESSAY_WORDS,
        },
        "score_definitions": {
            "ensemble": "verdict.model_probability - weighted ensemble before human relief / formulaic floor",
            "shipped": "verdict.ai_probability - after human relief and formulaic floor",
            "sentence_rule": "verdict.band == 'ai' (>= 20% of prose sentences at >= 0.80)",
        },
    }
    if C.EVAL_REPORT.exists():
        evaluation = json.loads(C.EVAL_REPORT.read_text(encoding="utf-8"))
        report["trained_on"] = {
            "generated_at": evaluation.get("generated_at"),
            "essay_split": evaluation.get("essay", {}).get("split"),
            "code_split": evaluation.get("code", {}).get("split"),
            "rows": {k: evaluation.get(k, {}).get("rows") for k in ("essay", "code")},
        }

    # ---- pre-LLM human FPR holdout, documents
    docs = pd.read_csv(C.FPR_HOLDOUT_CSV)
    print(f"FPR holdout docs: {len(docs)}")
    doc_scores = _score_rows(analyzer, docs["text"].astype(str).tolist(), "docs")
    doc_block = {
        "n": int(len(docs)),
        "by_source_counts": {str(k): int(v) for k, v in docs["source"].value_counts().sort_index().items()},
        "words_mean": round(float(docs["text"].str.split().str.len().mean()), 1),
        "words_median": round(float(docs["text"].str.split().str.len().median()), 1),
        "words_min": int(docs["text"].str.split().str.len().min()),
        "words_max": int(docs["text"].str.split().str.len().max()),
        "overall": _column_summary(doc_scores, docs["label"]),
        "by_source": {},
        "reliable_subset": _subset_summary(doc_scores, doc_scores["reliable"]),
    }
    for source in sorted(docs["source"].unique()):
        mask = (docs["source"] == source).to_numpy()
        doc_block["by_source"][str(source)] = {
            "n": int(mask.sum()),
            "overall": _column_summary(doc_scores[mask].reset_index(drop=True)),
        }
    report["fpr_holdout_docs"] = doc_block

    # ---- pre-LLM human FPR holdout, >=300-word units
    units = pd.read_csv(C.FPR_UNITS_CSV)
    print(f"FPR holdout units: {len(units)}")
    unit_scores = _score_rows(analyzer, units["text"].astype(str).tolist(), "units")
    unit_block = {
        "n": int(len(units)),
        "by_source_counts": {str(k): int(v) for k, v in units["source"].value_counts().sort_index().items()},
        "words_mean": round(float(units["text"].str.split().str.len().mean()), 1),
        "words_median": round(float(units["text"].str.split().str.len().median()), 1),
        "overall": _column_summary(unit_scores, units["label"]),
        "by_source": {},
    }
    for source in sorted(units["source"].unique()):
        mask = (units["source"] == source).to_numpy()
        unit_block["by_source"][str(source)] = {
            "n": int(mask.sum()),
            "overall": _column_summary(unit_scores[mask].reset_index(drop=True)),
        }
    report["fpr_units"] = unit_block

    # ---- OOD 2026 AI generators
    ood = pd.read_csv(C.OOD_2026_CSV)
    print(f"OOD 2026 AI: {len(ood)}")
    ood_scores = _score_rows(analyzer, ood["text"].astype(str).tolist(), "ood")
    ood_block = {
        "n": int(len(ood)),
        "by_generator_counts": {str(k): int(v) for k, v in ood["source"].value_counts().sort_index().items()},
        "words_mean": round(float(ood["text"].str.split().str.len().mean()), 1),
        "words_median": round(float(ood["text"].str.split().str.len().median()), 1),
        "words_min": int(ood["text"].str.split().str.len().min()),
        "words_max": int(ood["text"].str.split().str.len().max()),
        "overall": _column_summary(ood_scores, ood["label"]),
        "by_generator": {},
    }
    for generator in sorted(ood["source"].unique()):
        mask = (ood["source"] == generator).to_numpy()
        ood_block["by_generator"][str(generator)] = {
            "n": int(mask.sum()),
            "overall": _column_summary(ood_scores[mask].reset_index(drop=True)),
        }
    report["ood_2026_ai"] = ood_block

    report["elapsed_seconds"] = round(time.time() - t0, 1)
    C.HOLDOUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {C.HOLDOUT_REPORT} ({C.HOLDOUT_REPORT.stat().st_size / 1024:.0f} KB) in {report['elapsed_seconds']}s")

    # ---- console summary
    def line(name: str, block: dict, threshold: str = "0.80") -> None:
        ens = block["ensemble"][f"at_{threshold}"]
        ship = block["shipped"][f"at_{threshold}"]
        sent = block["sentence_rule"]["band_ai_rate"]
        print(
            f"{name:<28} n={block['ensemble'][f'at_{threshold}']['n']:>4}  "
            f"ensemble@{threshold}={ens['rate'] * 100:5.1f}% {ens['ci95']}  "
            f"shipped={ship['rate'] * 100:5.1f}%  sentence-band={sent['rate'] * 100:5.1f}%"
        )

    line("fpr docs (all)", doc_block["overall"])
    line("fpr docs (>=300 words)", doc_block["reliable_subset"])
    line("fpr units (>=300 words)", unit_block["overall"])
    line("ood 2026 AI recall", ood_block["overall"])


if __name__ == "__main__":
    main()
