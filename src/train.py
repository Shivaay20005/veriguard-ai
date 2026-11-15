"""Four-unit training pipeline for VeriGuard AI.

Unit 1  binary classification (0 = human, 1 = AI)
Unit 2  StandardScaler + chi2 SelectKBest over sparse TF-IDF
Unit 3  gradient-descent loss curves, L1 vs L2 sweep, tree depth overfitting curve
Unit 4  five estimators trained and evaluated on a stratified hold-out split

No dimensionality reduction is applied anywhere: every classifier reads the
representation it can actually use (sparse hybrid, raw TF-IDF, or the scaled
stylometric block), which keeps the mapping from input to decision inspectable.

Artifacts land in models/:
    {essay,code}_featurizer.pkl   scaler + TF-IDF + chi2 selector
    {essay,code}_models.pkl       dict of fitted classifiers
    {essay,code}_meta.pkl         feature contract + class means
    evaluation_report.json        everything the dashboard renders
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

if __package__ in (None, ""):  # allow `python src/train.py` in addition to `python -m src.train`
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from src import config as C
from src.code_features import CodeFeaturizer
from src.data_loader import build_processed, load_code, load_essays
from src.essay_features import EssayFeaturizer

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

GD_EPOCHS = 30
BATCH_SIZE = 256


def log(msg: str) -> None:
    print(f"[train] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------- estimators
def make_estimator(key: str):
    """Fresh, unfitted estimator for a registry key.

    Hyper-parameters are the Unit-3 story: L2 on the linear model, a depth cap on
    the tree, smoothing on the Bayes heads, and cosine distance for KNN so it
    compares directions in the TF-IDF space rather than raw magnitudes.
    """
    return {
        "logreg": LogisticRegression(
            C=0.5,
            solver="lbfgs",
            max_iter=2000,
            class_weight="balanced",
            random_state=C.RANDOM_STATE,
        ),
        "tree": DecisionTreeClassifier(
            max_depth=14,
            min_samples_leaf=6,
            class_weight="balanced",
            random_state=C.RANDOM_STATE,
        ),
        "nb": MultinomialNB(alpha=0.35),
        "gnb": GaussianNB(var_smoothing=1e-9),
        "knn": KNeighborsClassifier(
            n_neighbors=9,
            weights="distance",
            metric="cosine",
            algorithm="brute",
            n_jobs=-1,
        ),
    }[key]


# ---------------------------------------------------------------------- matrices
def views_from(dense: np.ndarray, tfidf: sparse.csr_matrix) -> dict[str, object]:
    """Every representation a classifier might ask for from one featurisation.

    float32 throughout: the stacked hybrid of a 12,800-row split is the largest
    object training holds, and the metrics are identical to four decimals.
    """
    dense = np.asarray(dense, dtype=np.float32)
    tfidf = tfidf.astype(np.float32)
    hybrid = sparse.hstack([sparse.csr_matrix(dense), tfidf], format="csr")
    return {"dense": dense, "tfidf": tfidf, "hybrid": hybrid}


def build_views(featurizer, texts: list[str]) -> dict[str, object]:
    return views_from(featurizer.transform_dense(texts), featurizer.transform_tfidf(texts))


# --------------------------------------------------------------------- evaluation
def threshold_points(proba: np.ndarray, y: np.ndarray, thresholds=(0.50, 0.65, 0.80)) -> list[dict]:
    """Precision/recall at explicit operating points.

    The dashboard's 65 / 80 decision bands are a policy choice, so the cost of
    that choice is measured here rather than asserted: at 0.65 the classifier
    flags fewer rows and its precision rises, at the price of recall.
    """
    out = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        human = y == 0
        # The band's real cost is measured on the human rows specifically: a tool
        # that accuses honest writers is worse than one that misses a machine.
        out.append(
            {
                "threshold": t,
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "flagged_rate": float(pred.mean()),
                "human_false_positive_rate": float(pred[human].mean()) if human.any() else 0.0,
            }
        )
    return out


def score_model(model, X, y) -> dict:
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)) if len(set(y)) > 1 else 0.5,
        "confusion_matrix": cm.astype(int).tolist(),
        "log_loss": float(log_loss(y, np.clip(proba, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "operating_points": threshold_points(proba, y),
    }


# ----------------------------------------------------------------- unit 3 helpers
def gradient_descent_curve(X_train, y_train, X_val, y_val, epochs: int = GD_EPOCHS) -> dict:
    """Batch SGD on logistic loss, one loss reading per epoch (Unit 3)."""
    clf = SGDClassifier(
        loss="log_loss",
        learning_rate="constant",
        eta0=0.05,
        random_state=C.RANDOM_STATE,
    )
    classes = np.array([0, 1])
    rng = np.random.default_rng(C.RANDOM_STATE)
    train_curve: list[float] = []
    val_curve: list[float] = []
    for _ in range(epochs):
        order = rng.permutation(X_train.shape[0])
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start : start + BATCH_SIZE]
            clf.partial_fit(X_train[idx], y_train[idx], classes=classes)
        train_curve.append(
            float(log_loss(y_train, clf.predict_proba(X_train)[:, 1], labels=[0, 1]))
        )
        val_curve.append(
            float(log_loss(y_val, clf.predict_proba(X_val)[:, 1], labels=[0, 1]))
        )
    return {
        "epochs": epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": 0.05,
        "train_loss": [round(v, 5) for v in train_curve],
        "val_loss": [round(v, 5) for v in val_curve],
        "final_val_accuracy": float(accuracy_score(y_val, clf.predict(X_val))),
    }


def regularization_sweep(X_train, y_train, X_val, y_val) -> list[dict]:
    """L1 vs L2 at the same C grid — the Unit-3 regularisation evidence.

    L1 is fitted with liblinear (sparse-friendly, exact), L2 with lbfgs. The
    non-zero coefficient counts show L1 performing feature selection as C grows.
    """
    out = []
    for c_value in (0.01, 0.1, 1.0, 10.0, 100.0):
        l1 = LogisticRegression(
            C=c_value, penalty="l1", solver="liblinear", max_iter=1000, random_state=C.RANDOM_STATE
        ).fit(X_train, y_train)
        l2 = LogisticRegression(
            C=c_value, penalty="l2", solver="lbfgs", max_iter=800, random_state=C.RANDOM_STATE
        ).fit(X_train, y_train)
        l1_train = float(accuracy_score(y_train, l1.predict(X_train)))
        l1_test = float(accuracy_score(y_val, l1.predict(X_val)))
        l2_train = float(accuracy_score(y_train, l2.predict(X_train)))
        l2_test = float(accuracy_score(y_val, l2.predict(X_val)))
        out.append(
            {
                "C": c_value,
                "l1_train": l1_train,
                "l1_test": l1_test,
                "l2_train": l2_train,
                "l2_test": l2_test,
                "l1_nonzero": int(np.count_nonzero(l1.coef_)),
                "l2_nonzero": int(np.count_nonzero(l2.coef_)),
                # aliases kept so older chart code still renders the L2 curve
                "train_accuracy": l2_train,
                "test_accuracy": l2_test,
            }
        )
    return out


def overfitting_curve(X_train, y_train, X_val, y_val) -> list[dict]:
    out = []
    for depth in (2, 4, 6, 8, 12, 20, None):
        clf = DecisionTreeClassifier(max_depth=depth, random_state=C.RANDOM_STATE)
        clf.fit(X_train, y_train)
        out.append(
            {
                "max_depth": depth if depth is not None else "unbounded",
                "train_accuracy": float(accuracy_score(y_train, clf.predict(X_train))),
                "test_accuracy": float(accuracy_score(y_val, clf.predict(X_val))),
            }
        )
    return out


# ------------------------------------------------------------------- train one run
def train_modality(
    modality: str,
    df,
    *,
    quick: bool = False,
) -> dict:
    is_essay = modality == "essay"
    if quick:
        parts = [
            group.sample(n=min(len(group), 2000), random_state=C.RANDOM_STATE)
            for _, group in df.groupby("label")
        ]
        df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=C.RANDOM_STATE).reset_index(drop=True)
    texts = df["text"].astype(str).tolist()
    y = df["label"].to_numpy(dtype=int)

    X_train_texts, X_test_texts, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=C.TEST_SIZE,
        random_state=C.RANDOM_STATE,
        stratify=y,
    )
    log(f"{modality}: {len(X_train_texts):,} train / {len(X_test_texts):,} test")

    featurizer = EssayFeaturizer() if is_essay else CodeFeaturizer()
    t0 = time.time()
    featurizer.fit(X_train_texts, y_train)
    log(f"{modality}: featurizer fitted in {time.time() - t0:.1f}s")

    # One featurisation per split; every representation is derived from these.
    # The train split's dense block was already computed inside fit(), so reusing
    # it avoids measuring all 12,800 texts twice.
    t0 = time.time()
    train_views = views_from(featurizer.train_dense, featurizer.transform_tfidf(X_train_texts))
    featurizer.train_dense = None  # do not ship the training matrix inside the bundle
    test_views = build_views(featurizer, X_test_texts)
    log(f"{modality}: vectorised in {time.time() - t0:.1f}s")

    dense_names = C.ESSAY_DENSE_FEATURES if is_essay else C.CODE_DENSE_FEATURES

    # ---- Unit 4: train + evaluate every registered classifier
    models: dict[str, object] = {}
    results: list[dict] = []
    for spec in C.MODEL_SPECS:
        key = spec["key"]
        view = spec["view"]
        Xtr, Xte = train_views[view], test_views[view]

        model = make_estimator(key)
        t0 = time.time()
        model.fit(Xtr, y_train)
        train_seconds = time.time() - t0

        t0 = time.time()
        metrics = score_model(model, Xte, y_test)
        predict_seconds = time.time() - t0

        models[key] = model
        results.append(
            {
                "key": key,
                "name": spec["name"],
                "short": spec["short"],
                "unit": spec["unit"],
                "view": view,
                "representation": {
                    "dense": "scaled stylometry",
                    "tfidf": "chi2-selected TF-IDF",
                    "hybrid": "TF-IDF + scaled stylometry",
                }[view],
                "train_seconds": round(train_seconds, 2),
                "predict_seconds": round(predict_seconds, 3),
                **metrics,
            }
        )
        log(
            f"  {spec['short']:<7} acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
            f"auc={metrics['roc_auc']:.4f} ({train_seconds:.1f}s)"
        )

    best = max(results, key=lambda r: (r["f1"], r["roc_auc"]))["key"]

    # ---- ensemble operating points at the dashboard's decision bands
    weight_by_key = {r["key"]: max(0.05, r["f1"]) for r in results}
    weighted = np.zeros(len(y_test))
    weight_total = 0.0
    for spec in C.MODEL_SPECS:
        model = models.get(spec["key"])
        if model is None:
            continue
        proba = model.predict_proba(test_views[spec["view"]])[:, 1]
        w = weight_by_key[spec["key"]]
        weighted += proba * w
        weight_total += w
    ensemble_proba = weighted / max(weight_total, 1e-9)
    decision_policy = {
        "human_max": C.VERDICT_THRESHOLDS["human_max"],
        "ai_min": C.VERDICT_THRESHOLDS["ai_min"],
        "rationale": "precision-favouring bands: a false accusation costs more than a missed flag",
        "ensemble_operating_points": threshold_points(ensemble_proba, y_test),
    }
    log(
        "  bands: "
        + " · ".join(
            f"t={p['threshold']:.2f} P={p['precision']:.3f} R={p['recall']:.3f} "
            f"flag={p['flagged_rate']:.3f} human-FPR={p['human_false_positive_rate']:.3f}"
            for p in decision_policy["ensemble_operating_points"]
        )
    )

    # ---- Unit 3: optimisation evidence, on the same sparse hybrid the models see
    log(f"{modality}: running gradient-descent + regularisation experiments")
    hybrid_train = train_views["hybrid"]
    hybrid_test = test_views["hybrid"]
    gd = gradient_descent_curve(hybrid_train, y_train, hybrid_test, y_test)
    sweep = regularization_sweep(hybrid_train, y_train, hybrid_test, y_test)
    overfit = overfitting_curve(hybrid_train, y_train, hybrid_test, y_test)

    # ---- persist artifacts
    meta = {
        "modality": modality,
        "dense_features": dense_names,
        "class_means": featurizer.class_feature_means,
        "selected_terms": [
            {"term": name, "chi2": round(score, 3)}
            for name, score in sorted(
                zip(featurizer.selected_names, featurizer.selected_scores),
                key=lambda t: -t[1],
            )[:C.TOPK_FEATURES]
        ],
        "training_rows": int(len(X_train_texts)),
        "test_rows": int(len(X_test_texts)),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    prefix = "essay" if is_essay else "code"
    joblib.dump(featurizer, C.artifact(f"{prefix}_featurizer.pkl"), compress=3)
    joblib.dump(models, C.artifact(f"{prefix}_models.pkl"), compress=3)
    joblib.dump(meta, C.artifact(f"{prefix}_meta.pkl"), compress=3)

    return {
        "modality": modality,
        "rows": {"train": int(len(X_train_texts)), "test": int(len(X_test_texts))},
        "class_balance": {
            "human": int((y_train == 0).sum() + (y_test == 0).sum()),
            "ai": int((y_train == 1).sum() + (y_test == 1).sum()),
        },
        "dense_features": dense_names,
        "selected_terms": meta["selected_terms"],
        "tfidf_features": int(len(featurizer.selected_names)),
        "models": results,
        "best_model": best,
        "decision_policy": decision_policy,
        "unit3": {
            "gradient_descent": gd,
            "regularization_sweep": sweep,
            "overfitting_curve": overfit,
        },
        "class_feature_means": featurizer.class_feature_means,
        "trained_at": meta["trained_at"],
    }


# -------------------------------------------------------------------------- driver
def run(
    per_class_cap: int = C.DEFAULT_PER_CLASS_CAP,
    quick: bool = False,
    force_data: bool = False,
    modalities: tuple[str, ...] = ("essay", "code"),
) -> dict:
    started = time.time()
    provenance = build_processed(per_class_cap=per_class_cap, force=force_data)

    report: dict = {
        "app": C.APP_NAME,
        "version": C.APP_VERSION,
        "dataset_provenance": provenance,
        "syllabus": {
            "unit1": "Supervised binary classification: 0 = human, 1 = AI",
            "unit2": "StandardScaler + chi2 SelectKBest over sparse TF-IDF (no projection)",
            "unit3": "Gradient-descent loss curves, L1 vs L2 sweep, tree depth overfitting curve",
            "unit4": "LogisticRegression, DecisionTree, MultinomialNB, GaussianNB, KNN",
        },
    }

    if quick:
        log("quick mode: 2,000 rows per class, all experiments at reduced scale")

    # Load one modality at a time. Holding both frames resident while a featurizer
    # runs is the difference between fitting and a MemoryError on an 8 GB machine.
    if "essay" in modalities:
        essays = load_essays()
        report["essay"] = train_modality("essay", essays, quick=quick)
        del essays
        gc.collect()
    if "code" in modalities:
        code = load_code()
        report["code"] = train_modality("code", code, quick=quick)
        del code
        gc.collect()
    report["training_seconds"] = round(time.time() - started, 1)
    # Stamped at write time, so it means "this report describes a run that ended now"
    # rather than "a run began at this time".
    report["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    C.EVAL_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"report written to {C.EVAL_REPORT} ({C.EVAL_REPORT.stat().st_size / 1024:.0f} KB)")
    log(f"total training time {report['training_seconds']}s")

    for modality in ("essay", "code"):
        block = report.get(modality)
        if not block:
            continue
        best = next(m for m in block["models"] if m["key"] == block["best_model"])
        log(
            f"{modality}: best={best['key']} acc={best['accuracy']:.4f} "
            f"f1={best['f1']:.4f}"
        )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Train all VeriGuard models")
    ap.add_argument("--per-class-cap", type=int, default=C.DEFAULT_PER_CLASS_CAP)
    ap.add_argument("--quick", action="store_true", help="2k rows per class, for a fast smoke run")
    ap.add_argument("--full-data", action="store_true", help="use every available row per class")
    ap.add_argument("--force-data", action="store_true", help="rebuild processed datasets first")
    ap.add_argument("--modality", default="both", choices=["both", "essay", "code"])
    args = ap.parse_args()

    per_class_cap = args.per_class_cap
    if args.full_data:
        per_class_cap = 10**9
    modalities = ("essay", "code") if args.modality == "both" else (args.modality,)

    run(
        per_class_cap=per_class_cap,
        quick=args.quick,
        force_data=args.force_data,
        modalities=modalities,
    )


if __name__ == "__main__":
    main()
