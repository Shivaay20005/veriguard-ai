"""Feature-block ablation on the essay corpus.

Question: do the literature-derived blocks (readability/closed-class, AI-tell
densities) carry signal beyond the original eight stylometric features?

Method: one fixed 5-fold split, logistic regression on the *dense block only*.
This is a screen, not the final model — the full ensemble is retrained
separately, and only if a block earns its place here.

    python -m tools.ablate_dense
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE
from src.ai_tells import tell_densities
from src.essay_features import dense_features

# Cache lives outside the deliverable: it is a build artefact, not data.
CACHE = Path(tempfile.gettempdir()) / "veriguard_essay_dense.npz"

BASE = [
    "sentence_count", "avg_sentence_length", "burstiness_std", "type_token_ratio",
    "hapax_legomena_ratio", "avg_word_length", "punctuation_density", "ai_buzzword_score",
]
LINGUISTIC = [
    "avg_syllables_per_word", "polysyllable_ratio", "flesch_reading_ease",
    "function_word_ratio", "pronoun_ratio", "auxiliary_ratio",
    "coord_conjunction_ratio", "preposition_ratio",
]
TELLS = [
    # AI-side measurements (11)
    "ai_vocab_2023_density", "ai_vocab_2024_density", "ai_vocab_2025_density",
    "ai_vocab_2026_density", "abstract_landscape_density", "copula_avoidance_ratio",
    "negative_parallelism_density", "participial_tail_density", "rule_of_three_density",
    "vague_attribution_density", "formulaic_framing_density",
    # Human-side measurements from the same page (4) plus typography (1)
    "plain_verb_ratio", "qualifier_density", "simple_copula_density",
    "wordy_construction_density", "em_dash_density",
]
ORDER = BASE + LINGUISTIC + TELLS


def build_matrix(df: pd.DataFrame) -> np.ndarray:
    if CACHE.exists():
        cached = np.load(CACHE, allow_pickle=True)
        if list(cached["names"]) == ORDER and cached["X"].shape[0] == len(df):
            print(f"cache hit: {CACHE.name} {cached['X'].shape}")
            return cached["X"]
    t0 = time.time()
    rows = []
    for i, text in enumerate(df["text"].tolist(), 1):
        f = {**dense_features(text), **tell_densities(text)}
        rows.append([f[name] for name in ORDER])
        if i % 2000 == 0:
            print(f"  featurised {i}/{len(df)}  ({time.time() - t0:.0f}s)")
    X = np.asarray(rows, dtype=np.float64)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, X=X, names=np.array(ORDER))
    print(f"featurised {X.shape} in {time.time() - t0:.0f}s")
    return X


def cv_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    # Prompt-grouped folds (Phase 0): same rule as the main split, so rows from
    # one prompt never sit on both sides of a fold.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    aucs = []
    for train_idx, test_idx in splitter.split(X, y, groups):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE),
        )
        model.fit(X[train_idx], y[train_idx])
        prob = model.predict_proba(X[test_idx])[:, 1]
        aucs.append(roc_auc_score(y[test_idx], prob))
    return float(np.mean(aucs)), float(np.std(aucs))


def main() -> None:
    df = pd.read_csv("data/processed/essays.csv")
    y = df["label"].to_numpy()
    X = build_matrix(df)
    y = df["label"].to_numpy()
    groups = df["group"].astype(str).to_numpy() if "group" in df.columns else y.astype(str)
    col = {name: i for i, name in enumerate(ORDER)}

    def block(names: list[str]) -> np.ndarray:
        return X[:, [col[n] for n in names]]

    results = {}
    for label, names in (
        ("base (8)", BASE),
        ("base + linguistic (16)", BASE + LINGUISTIC),
        ("base + tells (24)", BASE + TELLS),
        ("base + all (32)", ORDER),
        ("linguistic only (8)", LINGUISTIC),
        ("tells only (16)", TELLS),
    ):
        auc, sd = cv_auc(block(names), y, groups)
        results[label] = {"auc": round(auc, 5), "sd": round(sd, 5), "features": len(names)}
        print(f"{label:26s} AUC {auc:.4f} ± {sd:.4f}")

    # Per-feature univariate AUC: which measurements separate at all.
    singles = []
    for name in ORDER:
        v = X[:, col[name]]
        if np.std(v) == 0:
            auc = 0.5
        else:
            auc = roc_auc_score(y, v)
            auc = max(auc, 1 - auc) if auc < 0.5 else auc
        singles.append({"feature": name, "auc": round(float(auc), 4)})
    singles.sort(key=lambda r: -r["auc"])

    out = {"cv_logreg": results, "univariate_auc": singles}
    Path("models").mkdir(exist_ok=True)
    Path("models/dense_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\ntop univariate features")
    for row in singles[:12]:
        print(f"  {row['feature']:32s} {row['auc']:.4f}")


if __name__ == "__main__":
    main()
