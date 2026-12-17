"""Shared measurement helpers for the evidence tools.

Two jobs:

  * `within_quartile_auc` — recompute AUC inside length quartiles, so a reading
    that only proxies document length cannot masquerade as a class signal.
  * `stacked_cv_auc` — out-of-fold stacking. The in-sample stack used in earlier
    runs is optimistic: the logistic regression sees the held-out labels. This
    version fits the scaler and the blender inside each training fold and scores
    the fold it never saw, which is the only gain worth quoting.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def grouped_test_indices(df) -> np.ndarray:
    """Test-row indices from the same group-disjoint split training uses.

    Phase 0 replaced the random row split with StratifiedGroupKFold fold 0
    (`src.train.grouped_split`). Every measurement tool goes through this helper
    so its "held-out" numbers are measured on the rows the model never saw.
    """
    from src.train import grouped_split

    y = df["label"].to_numpy(dtype=int)
    _, test_idx, _ = grouped_split(df, y)
    return test_idx


def within_quartile_auc(values: np.ndarray, y: np.ndarray, sizes: np.ndarray) -> float:
    """AUC recomputed inside size quartiles, weighted by quartile size."""
    edges = np.quantile(sizes, [0.0, 0.25, 0.5, 0.75, 1.0])
    total = 0.0
    weight = 0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (sizes >= low) & (sizes <= high)
        if mask.sum() < 40 or len(np.unique(y[mask])) < 2:
            continue
        col = values[mask]
        if col.std() == 0:
            continue
        total += float(roc_auc_score(y[mask], col)) * int(mask.sum())
        weight += int(mask.sum())
    return total / weight if weight else float("nan")


def stacked_cv_auc(matrix: np.ndarray, y: np.ndarray, seed: int = 42) -> dict:
    """Out-of-fold AUC for a stack, plus the optimistic in-sample number.

    Both are returned so the report can show how much of the gain was leakage.
    """
    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=seed),
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for train_index, test_index in folds.split(matrix, y):
        pipeline.fit(matrix[train_index], y[train_index])
        oof[test_index] = pipeline.predict_proba(matrix[test_index])[:, 1]

    pipeline.fit(matrix, y)
    in_sample = float(roc_auc_score(y, pipeline.predict_proba(matrix)[:, 1]))
    return {
        "cv_auc": round(float(roc_auc_score(y, oof)), 4),
        "in_sample_auc": round(in_sample, 4),
    }
