"""Measure punctuation, transport characters and semantic drift on held-out essays.

Same discipline as `tools/measure_tells.py`: univariate AUC first, then the same
reading inside word-count quartiles, then an optimistic stacked test against the
shipped ensemble. If a family cannot clear those bars it stays evidence.

    python -m tools.measure_forensics
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src import config as C
from src.forensics import forensic_signals
from tools.measure_compression import ensemble_predictions, split_texts
from tools.measure_common import stacked_cv_auc, within_quartile_auc

OUT = Path("models/forensic_measurements.json")
SKIP = {"available", "reason", "words", "sentences", "pairs"}
PUNCT_KEYS = (
    "punct_per_100_words", "punct_entropy", "punct_ngram_entropy",
    "punct_ngram_reuse", "comma_per_100", "semicolon_per_100", "colon_per_100",
    "dash_per_100", "paren_per_100", "quote_per_100", "question_per_100",
    "exclamation_per_100", "ellipsis_per_100", "smart_quotes", "smart_quote_share",
    "smart_apostrophes", "zero_width", "zero_width_per_10k", "nbsp", "nbsp_per_10k",
    "non_ascii", "non_ascii_share", "double_spaces", "double_space_per_1000",
    "space_before_punct", "space_before_punct_per_1000", "no_space_after_punct",
    "no_space_after_punct_per_1000",
)
DRIFT_KEYS = (
    "mean_cosine", "stdev_cosine", "median_cosine", "min_cosine", "max_cosine",
    "range_cosine", "jump_rate", "smooth_rate", "flatness",
)


def flatten(signals: dict) -> dict[str, float]:
    """Numeric readings only, with a stable key namespace."""
    out: dict[str, float] = {}
    for family, block in signals.items():
        if not isinstance(block, dict) or not block.get("available", True):
            out[f"{family}.available"] = 0.0
            continue
        out[f"{family}.available"] = 1.0
        keys = PUNCT_KEYS if family == "punctuation" else DRIFT_KEYS
        for key in keys:
            value = block.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[f"{family}.{key}"] = float(value)
    return out


def main() -> None:
    t0 = time.time()
    texts, y = split_texts()
    print(f"held-out essay split: {len(texts):,} documents")

    rows = [flatten(forensic_signals(text)) for text in texts]
    print(f"measured in {time.time() - t0:.0f}s")

    keys = sorted({key for row in rows for key in row})
    words = np.array([len(str(text).split()) for text in texts], dtype=float)
    matrix = {key: np.array([row.get(key, np.nan) for row in rows], dtype=float) for key in keys}

    signals = []
    for key in keys:
        values = matrix[key]
        valid = ~np.isnan(values)
        col, yy, ww = values[valid], y[valid], words[valid]
        if col.size == 0 or col.std() == 0:
            signals.append({
                "signal": key, "auc": None, "separation": 0.0, "orientation": "none",
                "human_mean": round(float(col[yy == 0].mean()), 4) if col.size else None,
                "ai_mean": round(float(col[yy == 1].mean()), 4) if col.size else None,
                "auc_within_length_quartiles": None,
                "spearman_vs_words": None,
                "documents": int(valid.sum()),
                "note": "no variance on this split",
            })
            continue
        auc = float(roc_auc_score(yy, col))
        rho = float(spearmanr(col, ww).statistic) if col.std() > 0 else 0.0
        signals.append({
            "signal": key,
            "auc": round(auc, 4),
            "separation": round(abs(auc - 0.5) * 2, 4),
            "orientation": "ai" if auc >= 0.5 else "human",
            "human_mean": round(float(col[yy == 0].mean()), 4),
            "ai_mean": round(float(col[yy == 1].mean()), 4),
            "auc_within_length_quartiles": round(within_quartile_auc(col, yy, ww), 4),
            "spearman_vs_words": round(rho, 4),
            "documents": int(valid.sum()),
        })
    signals.sort(key=lambda r: -(r["separation"] or 0))

    # Optimistic incremental test: fit and score on the held-out split.
    ens = ensemble_predictions(texts)
    usable = [key for key in keys if matrix[key].std() > 0 and not np.isnan(matrix[key]).any()]
    stack = np.column_stack([ens] + [matrix[key] for key in usable])
    stacking = stacked_cv_auc(stack, y)
    ens_auc = float(roc_auc_score(y, ens))
    gain = stacking["cv_auc"] - ens_auc

    top = [row for row in signals if row["auc"] is not None][:6]
    if not top:
        verdict = "no measurable signal: every reading is constant on this corpus"
    elif top[0]["separation"] < 0.10:
        verdict = "no usable signal: the strongest reading is within noise of a coin flip"
    elif top[0]["separation"] < 0.30 or gain < 0.010:
        verdict = "real but small: a few readings separate weakly, and the block adds little over the ensemble"
    else:
        verdict = "usable: at least one reading separates the classes and the block adds to the ensemble"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": {"documents": int(len(texts)), "strategy": C.SPLIT_STRATEGY,
                  "group_disjoint": True, "random_state": C.RANDOM_STATE},
        "method": {
            "punctuation": "counts and Shannon entropy over the punctuation skeleton",
            "transport": "zero-width, non-breaking space, smart-quote and spacing counts",
            "drift": "cosine similarity between adjacent sentences, document-local IDF",
            "length_control": "AUC recomputed inside word-count quartiles",
            "stacking": "5-fold out-of-fold logistic blend; the in-sample number is the optimistic one",
        },
        "signals": signals,
        "stacked": {
            "ensemble_auc": round(ens_auc, 4),
            "ensemble_plus_forensics_auc": stacking["in_sample_auc"],
            "cv_auc": stacking["cv_auc"],
            "features_added": usable,
            "note": "cv_auc is out-of-fold; ensemble_plus_forensics_auc is the optimistic in-sample fit",
        },
        "verdict": verdict,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nsignal                                    AUC   length-controlled   human      ai   n")
    for row in signals:
        if row["auc"] is None:
            print(f"  {row['signal']:40s}  ---   ---                constant")
            continue
        print(f"  {row['signal']:40s} {row['auc']:.3f}   "
              f"{row['auc_within_length_quartiles']:.3f}            "
              f"{row['human_mean']:.4f}  {row['ai_mean']:.4f}  {row['documents']}")
    print(f"\nstacked: ensemble {ens_auc:.4f} -> in-sample {stacking['in_sample_auc']:.4f} "
          f"-> out-of-fold {stacking['cv_auc']:.4f}")
    print(f"verdict: {verdict}")
    print(f"wrote {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
