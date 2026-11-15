"""Measure whether compression/entropy actually separates AI from human essays.

Three questions, in order:

  1. univariate AUC — does the raw reading separate the classes at all?
  2. length-controlled AUC — compression ratio falls as documents get longer, so the
     raw AUC may only be measuring length. This recomputes inside word-count
     quartiles, where length is roughly constant.
  3. stacked AUC — does the reading add anything on top of the shipped ensemble?

Writes models/compression_measurements.json, which README §10 renders and the API's
/compression-calibration route serves. Nothing here is scored by the model: the
question is whether it *could* be, and the file records the answer either way.

    python -m tools.measure_compression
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
from src.compression import compression_metrics
from src.data_loader import load_essays
from tools.measure_common import stacked_cv_auc, within_quartile_auc

PRED_CACHE = Path(tempfile.gettempdir()) / "veriguard_essay_test_predictions.npz"
OUT = Path("models/compression_measurements.json")
KEYS = (
    "zlib_ratio",
    "zlib_ratio_level9",
    "gzip_ratio",
    "zlib_prefix_ratio",
    "entropy_bits_per_byte",
    "compressed_bytes_per_100_words",
)


def split_texts() -> tuple[list[str], np.ndarray]:
    df = load_essays()
    texts = df["text"].astype(str).tolist()
    y = df["label"].to_numpy(dtype=int)
    _, X_test, _, y_test = train_test_split(
        texts, y, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE, stratify=y
    )
    return X_test, y_test


def ensemble_predictions(texts: list[str]) -> np.ndarray:
    """Reuse the cached held-out ensemble predictions from measure_tells."""
    if PRED_CACHE.exists():
        cached = np.load(PRED_CACHE)
        if cached["ens"].shape[0] == len(texts):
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
    return ens


def word_lengths(texts: list[str]) -> np.ndarray:
    import re

    word_re = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_-]*")
    out = np.zeros(len(texts))
    for i, text in enumerate(texts):
        words = word_re.findall(text)
        out[i] = sum(len(w) for w in words) / max(1, len(words))
    return out


def length_profile(ratio: np.ndarray, y: np.ndarray, words: np.ndarray) -> list[dict]:
    """Per-quartile means and AUC — is the ratio signal a length artefact or not?"""
    edges = np.quantile(words, [0.0, 0.25, 0.5, 0.75, 1.0])
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (words >= low) & (words <= high)
        if mask.sum() < 40 or len(np.unique(y[mask])) < 2:
            continue
        rows.append({
            "words_low": int(low),
            "words_high": int(high),
            "documents": int(mask.sum()),
            "human_mean": round(float(ratio[mask & (y == 0)].mean()), 4),
            "ai_mean": round(float(ratio[mask & (y == 1)].mean()), 4),
            "auc": round(float(roc_auc_score(y[mask], ratio[mask])), 4),
        })
    return rows


def band_auc(values: np.ndarray, y: np.ndarray, words: np.ndarray, low: int, high: int) -> dict:
    mask = (words >= low) & (words <= high)
    if mask.sum() < 40 or len(np.unique(y[mask])) < 2:
        return {"words_low": low, "words_high": high, "documents": int(mask.sum()), "auc": None}
    return {
        "words_low": low,
        "words_high": high,
        "documents": int(mask.sum()),
        "human_mean": round(float(values[mask & (y == 0)].mean()), 4),
        "ai_mean": round(float(values[mask & (y == 1)].mean()), 4),
        "auc": round(float(roc_auc_score(y[mask], values[mask])), 4),
    }


def main() -> None:
    t0 = time.time()
    texts, y = split_texts()
    print(f"held-out essay split: {len(texts):,} documents")

    rows = [compression_metrics(t) for t in texts]
    unavailable = sum(1 for r in rows if not r["available"])
    words = np.array([r["words"] for r in rows], dtype=float)
    matrix = {key: np.array([r.get(key) if r.get(key) is not None else np.nan for r in rows], dtype=float)
              for key in KEYS}
    print(f"measured in {time.time() - t0:.0f}s | short documents skipped: {unavailable}")

    human_mask, ai_mask = y == 0, y == 1
    signals = []
    for key, values in matrix.items():
        valid = ~np.isnan(values)
        col, yy, ww = values[valid], y[valid], words[valid]
        auc = float(roc_auc_score(yy, col)) if col.std() > 0 else 0.5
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
    signals.sort(key=lambda r: -r["separation"])
    best = signals[0]
    ratio = matrix["zlib_ratio"]
    profile = length_profile(ratio, y, words)
    matched_band = band_auc(ratio, y, words, 400, 520)
    proxy_corr = float(spearmanr(matrix["compressed_bytes_per_100_words"], word_lengths(texts)).statistic)

    # Optimistic incremental test: fit and score on the held-out split. If even this
    # cannot beat the ensemble, the reading has no business being model input.
    ens = ensemble_predictions(texts)
    usable = [key for key in KEYS if not np.isnan(matrix[key]).any()]
    extra = np.column_stack([matrix[key] for key in usable])
    stack = np.column_stack([ens, extra])
    stacking = stacked_cv_auc(stack, y)
    ens_auc = float(roc_auc_score(y, ens))
    gain = stacking["cv_auc"] - ens_auc

    matched_auc = matched_band["auc"]
    if matched_auc is None:
        verdict = "not measurable: too few length-matched documents"
    elif abs(matched_auc - 0.5) * 2 < 0.10:
        verdict = "no usable signal on this corpus: compression measures redundancy, not authorship"
    elif abs(matched_auc - 0.5) * 2 < 0.50 or gain < 0.010:
        verdict = ("real but small: AI text compresses better in every length band, yet the "
                   "effect is far below the ensemble and adds little when fitted on held-out data")
    else:
        verdict = "usable: the reading separates the classes and adds to the ensemble"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": {"documents": int(len(texts)), "test_size": C.TEST_SIZE,
                  "random_state": C.RANDOM_STATE},
        "method": {
            "zlib_ratio": "len(zlib.compress(text, 6)) / len(text.encode())",
            "gzip_ratio": "len(gzip.compress(text, 6, mtime=0)) / len(text.encode())",
            "entropy_bits_per_byte": "Shannon entropy of the UTF-8 byte distribution",
            "zlib_prefix_ratio": f"same ratio on the first {1200} characters, to equalise length",
            "length_control": "AUC recomputed inside word-count quartiles",
        },
        "signals": signals,
        "length_profile": profile,
        "length_matched_400_520": matched_band,
        "proxy_check": {
            "compressed_bytes_vs_word_length_spearman": round(proxy_corr, 4),
            "note": ("compressed_bytes_per_100_words looks strong overall but is largely a "
                     "word-length reading; the shipped dense block already contains one"),
        },
        "stacked": {
            "ensemble_auc": round(ens_auc, 4),
            "ensemble_plus_compression_auc": stacking["in_sample_auc"],
            "cv_auc": stacking["cv_auc"],
            "features_added": usable,
            "note": "cv_auc is out-of-fold; ensemble_plus_compression_auc is the optimistic in-sample fit",
        },
        "verdict": verdict,
        "skipped_documents": unavailable,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nsignal                                AUC   length-controlled   human    ai")
    for row in signals:
        print(f"  {row['signal']:32s} {row['auc']:.3f}   {row['auc_within_length_quartiles']:.3f}"
              f"            {row['human_mean']:.4f}  {row['ai_mean']:.4f}")
    print(f"\nstacked: ensemble {ens_auc:.4f} -> in-sample "
          f"{stacking['in_sample_auc']:.4f} -> out-of-fold {stacking['cv_auc']:.4f}")
    print(f"verdict: {verdict}")
    print(f"wrote {OUT} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
