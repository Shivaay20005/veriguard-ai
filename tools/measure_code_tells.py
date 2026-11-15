"""Measure the code-structure readings on the held-out code split.

The claims under test:

  * alphabetical import blocks,
  * over-defensive guards on simple tasks,
  * zero commented-out/debug residue,
  * tidy scaffolding (docstrings, type hints, a __main__ guard).

Each is measured the same way as every other evidence family in this project:
univariate AUC, the same AUC inside line-count quartiles, and an optimistic
stacked test against the shipped code ensemble.

    python -m tools.measure_code_tells
"""
from __future__ import annotations

import json
import math
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src import config as C
from src.code_tells import code_signals
from src.data_loader import load_code
from tools.measure_common import stacked_cv_auc, within_quartile_auc

OUT = Path("models/code_tell_measurements.json")
PRED_CACHE = Path(tempfile.gettempdir()) / "veriguard_code_test_predictions.npz"
SKIP = {"import_names", "guard_types", "debug_examples"}


def split_texts() -> tuple[list[str], np.ndarray]:
    df = load_code()
    texts = df["text"].astype(str).tolist()
    y = df["label"].to_numpy(dtype=int)
    _, X_test, _, y_test = train_test_split(
        texts, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=y
    )
    return list(X_test), y_test


def flatten(signals: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for family, block in signals.items():
        for key, value in block.items():
            if key in SKIP:
                continue
            if isinstance(value, bool):
                out[f"{family}.{key}"] = 1.0 if value else 0.0
            elif isinstance(value, (int, float)):
                out[f"{family}.{key}"] = float(value)
    imports = signals.get("imports", {})
    out["imports.has_imports"] = 1.0 if imports.get("import_count") else 0.0
    scaffold = signals.get("scaffolding", {})
    out["scaffolding.residue_score"] = float(
        scaffold.get("debug_comment_count", 0)
        + scaffold.get("commented_code_lines", 0)
        + scaffold.get("todo_count", 0)
    )
    return out


def ensemble_predictions(texts: list[str]) -> np.ndarray:
    """Cache the held-out code ensemble scores; fitting five models is slow."""
    if PRED_CACHE.exists():
        cached = np.load(PRED_CACHE)
        if cached["ens"].shape[0] == len(texts):
            return cached["ens"]

    from src.predict import Analyzer

    analyzer = Analyzer().load()
    if not analyzer.ready:
        raise SystemExit(f"models not loaded: {analyzer.load_errors}")
    specs = {spec["key"]: spec for spec in C.MODEL_SPECS}
    weights = {m["key"]: max(0.05, m.get("f1", 0.5)) for m in analyzer.report["code"]["models"]}
    ens = np.zeros(len(texts))
    for i, text in enumerate(texts, 1):
        views = analyzer._views("code", text)
        total = weight_sum = 0.0
        for key, model in analyzer.bundles["code"]["models"].items():
            weight = weights[key]
            total += float(model.predict_proba(views[specs[key]["view"]])[0, 1]) * weight
            weight_sum += weight
        ens[i - 1] = total / weight_sum
        if i % 200 == 0:
            print(f"  ensemble {i}/{len(texts)}")
    np.savez_compressed(PRED_CACHE, ens=ens)
    return ens


def main() -> None:
    t0 = time.time()
    texts, y = split_texts()
    print(f"held-out code split: {len(texts):,} submissions")

    rows = [flatten(code_signals(text)) for text in texts]
    print(f"measured in {time.time() - t0:.0f}s")

    keys = sorted({key for row in rows for key in row})
    lines = np.array([len(str(text).splitlines()) for text in texts], dtype=float)
    matrix = {key: np.array([row.get(key, np.nan) for row in rows], dtype=float) for key in keys}

    signals = []
    for key in keys:
        values = matrix[key]
        valid = ~np.isnan(values)
        col, yy, ww = values[valid], y[valid], lines[valid]
        if col.size == 0 or col.std() == 0:
            signals.append({
                "signal": key, "auc": None, "separation": 0.0, "orientation": "none",
                "human_mean": round(float(col[yy == 0].mean()), 4) if col.size else None,
                "ai_mean": round(float(col[yy == 1].mean()), 4) if col.size else None,
                "auc_within_length_quartiles": None,
                "spearman_vs_lines": None,
                "documents": int(valid.sum()),
                "note": "no variance on this split",
            })
            continue
        auc = float(roc_auc_score(yy, col))
        rho = float(spearmanr(col, ww).statistic) if col.std() > 0 else 0.0
        controlled = within_quartile_auc(col, yy, ww)
        signals.append({
            "signal": key,
            "auc": round(auc, 4),
            "separation": round(abs(auc - 0.5) * 2, 4),
            "orientation": "ai" if auc >= 0.5 else "human",
            "human_mean": round(float(col[yy == 0].mean()), 4),
            "ai_mean": round(float(col[yy == 1].mean()), 4),
            "auc_within_length_quartiles": round(controlled, 4) if math.isfinite(controlled) else None,
            "spearman_vs_lines": round(rho, 4) if math.isfinite(rho) else None,
            "documents": int(valid.sum()),
        })
    signals.sort(key=lambda r: -(r["separation"] or 0))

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
        verdict = "no usable single signal: the strongest reading is within noise of a coin flip"
    elif top[0]["separation"] < 0.30 or gain < 0.010:
        verdict = "real but small: a few code readings separate weakly, and the block adds little over the ensemble"
    else:
        verdict = "usable: at least one reading separates the classes and the block adds to the ensemble"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": {"documents": int(len(texts)), "test_size": C.TEST_SIZE,
                  "random_state": C.RANDOM_STATE},
        "method": {
            "imports": "regex import blocks; alphabetical check per contiguous block",
            "guards": "raise/throw, isinstance, assert, None-check, negative-check and try counts",
            "scaffolding": "docstrings, type hints, __main__ guard, commented-out code and debug comments",
            "length_control": "AUC recomputed inside line-count quartiles",
            "stacking": "5-fold out-of-fold logistic blend; the in-sample number is the optimistic one",
        },
        "signals": signals,
        "stacked": {
            "ensemble_auc": round(ens_auc, 4),
            "ensemble_plus_code_tells_auc": stacking["in_sample_auc"],
            "cv_auc": stacking["cv_auc"],
            "features_added": usable,
            "note": "cv_auc is out-of-fold; ensemble_plus_code_tells_auc is the optimistic in-sample fit",
        },
        "verdict": verdict,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nsignal                                      AUC   length-controlled   human      ai   n")
    for row in signals:
        if row["auc"] is None:
            print(f"  {row['signal']:42s}  ---   ---                constant")
            continue
        controlled = row["auc_within_length_quartiles"]
        controlled_text = f"{controlled:.3f}" if controlled is not None else "---"
        print(f"  {row['signal']:42s} {row['auc']:.3f}   "
              f"{controlled_text}            "
              f"{row['human_mean']:.4f}  {row['ai_mean']:.4f}  {row['documents']}")
    print(f"\nstacked: code ensemble {ens_auc:.4f} -> in-sample "
          f"{stacking['in_sample_auc']:.4f} -> out-of-fold {stacking['cv_auc']:.4f}")
    print(f"verdict: {verdict}")
    print(f"wrote {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
