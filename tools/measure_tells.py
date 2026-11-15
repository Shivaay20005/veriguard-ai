"""Measure the Wikipedia tell block on the held-out essay split.

The point is to decide, with numbers, what the block is allowed to do:

  1. univariate AUC per signal — does it separate the classes at all?
  2. stacked AUC — does the block add anything over the shipped ensemble?
  3. relief sweep — if §11 human signals discount the score, what does that
     cost in false positives saved and AI documents talked down?

Output: models/tell_measurements.json, which README §13 renders.

    python -m tools.measure_tells
"""
from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.ai_tells import HUMAN_FAMILIES, artifact_flags, human_signals, tell_densities
from src.data_loader import load_essays

PRED_CACHE = Path(tempfile.gettempdir()) / "veriguard_essay_test_predictions.npz"
OUT = Path("models/tell_measurements.json")
HUMAN_KEYS = list(HUMAN_FAMILIES)


def split_texts() -> tuple[list[str], np.ndarray]:
    df = load_essays()
    texts = df["text"].astype(str).tolist()
    y = df["label"].to_numpy(dtype=int)
    _, X_test, _, y_test = train_test_split(
        texts, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=y
    )
    return X_test, y_test


def ensemble_predictions(texts: list[str]) -> np.ndarray:
    """The shipped ensemble, recomputed exactly as predict.py does it."""
    if PRED_CACHE.exists():
        cached = np.load(PRED_CACHE)
        if cached["ens"].shape[0] == len(texts):
            print(f"cache hit: {PRED_CACHE.name}")
            return cached["ens"]

    from src.predict import Analyzer

    analyzer = Analyzer().load()
    if not analyzer.ready:
        raise SystemExit(f"models not loaded: {analyzer.load_errors}")
    specs = {spec["key"]: spec for spec in C.MODEL_SPECS}
    weights = {m["key"]: max(0.05, m.get("f1", 0.5)) for m in analyzer.report["essay"]["models"]}
    ens = np.zeros(len(texts))
    for i, text in enumerate(texts, 1):
        views = analyzer._views("essay", text)
        total = weight_sum = 0.0
        for key, model in analyzer.bundles["essay"]["models"].items():
            weight = weights[key]
            total += float(model.predict_proba(views[specs[key]["view"]])[0, 1]) * weight
            weight_sum += weight
        ens[i - 1] = total / weight_sum
        if i % 800 == 0:
            print(f"  predicted {i}/{len(texts)}")
    np.savez(PRED_CACHE, ens=ens)
    return ens


def main() -> None:
    t0 = time.time()
    texts, y = split_texts()
    print(f"held-out essay split: {len(texts):,} documents")
    ens = ensemble_predictions(texts)

    keys = sorted(tell_densities(texts[0]))
    tells = np.zeros((len(texts), len(keys)))
    human = np.zeros((len(texts), len(HUMAN_KEYS)))
    artifacts = np.zeros(len(texts), dtype=int)
    relief_boost = np.zeros(len(texts))
    for i, text in enumerate(texts):
        d = tell_densities(text)
        tells[i] = [d[k] for k in keys]
        sig = human_signals(text)
        counts = {f["key"]: f["count"] for f in sig["families"]}
        human[i] = [counts.get(k, 0) for k in HUMAN_KEYS]
        artifacts[i] = len(artifact_flags(text))
        relief_boost[i] = sig["boost"]
    print(f"featurised in {time.time() - t0:.0f}s | artifacts present on {int((artifacts > 0).sum())} docs")

    human_mask, ai_mask = y == 0, y == 1

    # ---- 1. univariate separation -----------------------------------------
    univariate = []
    for j, key in enumerate(keys):
        col = tells[:, j]
        auc = 0.5 if col.std() == 0 else float(roc_auc_score(y, col))
        univariate.append({
            "signal": key, "auc": round(auc, 4),
            "human_mean": round(float(col[human_mask].mean()), 4),
            "ai_mean": round(float(col[ai_mask].mean()), 4),
            "orientation": "ai" if auc >= 0.5 else "human",
            "separation": round(abs(auc - 0.5) * 2, 4),
        })
    for j, key in enumerate(HUMAN_KEYS):
        col = human[:, j]
        auc = 0.5 if col.std() == 0 else float(roc_auc_score(y, col))
        univariate.append({
            "signal": f"human:{key}", "auc": round(auc, 4),
            "human_mean": round(float(col[human_mask].mean()), 4),
            "ai_mean": round(float(col[ai_mask].mean()), 4),
            "orientation": "ai" if auc >= 0.5 else "human",
            "separation": round(abs(auc - 0.5) * 2, 4),
        })
    univariate.sort(key=lambda r: -r["separation"])

    # ---- 2. incremental value (optimistic: fitted and scored on test) ------
    stack = np.column_stack([ens, tells])
    scaled = StandardScaler().fit_transform(stack)
    stack_model = LogisticRegression(max_iter=2000, random_state=C.RANDOM_STATE).fit(scaled, y)
    stacked_auc = float(roc_auc_score(y, stack_model.predict_proba(scaled)[:, 1]))

    # ---- 3. relief sweep --------------------------------------------------
    lo, hi = C.VERDICT_THRESHOLDS["human_max"], C.VERDICT_THRESHOLDS["ai_min"]
    baseline = {
        "fpr": round(float((ens[human_mask] >= lo).mean()) * 100, 2),
        "recall_at_80": round(float((ens[ai_mask] >= hi).mean()) * 100, 2),
    }
    amber_fp = human_mask & (ens >= lo) & (ens < hi)
    amber_ai = ai_mask & (ens >= lo) & (ens < hi)

    def apply_relief(max_relative: float, max_absolute: float) -> dict:
        gate = (ens < hi) & (artifacts == 0)
        adjusted = ens.copy()
        candidate = ens[gate] * (1.0 - max_relative * relief_boost[gate])
        adjusted[gate] = np.maximum(candidate, ens[gate] - max_absolute)
        return {
            "max_relative": max_relative,
            "max_absolute": max_absolute,
            "fpr": round(float((adjusted[human_mask] >= lo).mean()) * 100, 2),
            "recall_at_80": round(float((adjusted[ai_mask] >= hi).mean()) * 100, 2),
            "rescued_humans": int((amber_fp & (adjusted < lo)).sum()),
            "demoted_ai": int((amber_ai & (adjusted < lo)).sum()),
            "mean_drop_points": round(float((ens - adjusted).mean()) * 100, 3),
        }

    sweep = [
        apply_relief(rel, cap)
        for rel in (0.2, 0.3, 0.4, 0.5, 0.6)
        for cap in (0.03, 0.05, 0.08)
    ]
    operating = apply_relief(C.HUMAN_RELIEF["max_relative"], C.HUMAN_RELIEF["max_absolute"])

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing",
        "split": {"documents": int(len(texts)), "test_size": C.TEST_SIZE,
                  "random_state": C.RANDOM_STATE},
        "baseline_ensemble": baseline,
        "univariate_auc": univariate,
        "stacked": {
            "ensemble_auc": round(float(roc_auc_score(y, ens)), 4),
            "ensemble_plus_tells_auc": round(stacked_auc, 4),
            "note": "fitted and scored on the held-out split; optimistic upper bound",
        },
        "relief": {
            "config": dict(C.HUMAN_RELIEF),
            "operating": operating,
            "sweep": sweep,
            "amber_false_positives": int(amber_fp.sum()),
            "amber_ai_documents": int(amber_ai.sum()),
            "artifacts_in_corpus": int((artifacts > 0).sum()),
            "note": "gate: score below the high band, zero paste artifacts",
        },
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nunivariate, strongest first")
    for row in univariate[:8]:
        print(f"  {row['signal']:34s} AUC {row['auc']:.3f} "
              f"({row['human_mean']:.4f} human / {row['ai_mean']:.4f} ai)")
    print(f"\nstacked: ensemble {payload['stacked']['ensemble_auc']:.4f} -> "
          f"+tells {stacked_auc:.4f}")
    print(f"operating relief: FPR {baseline['fpr']:.2f}% -> {operating['fpr']:.2f}% | "
          f"recall {operating['recall_at_80']:.2f}% | "
          f"{operating['rescued_humans']} rescued / {operating['demoted_ai']} demoted")
    print(f"wrote {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
