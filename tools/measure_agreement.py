"""Phase 5 — cross-model agreement and Coach coverage on the held-out split.

Measures, on a deterministic sample of the group-disjoint held-out split:

  * how often the five trained models split their vote (some >= 0.50, some
    below) for essays and code,
  * how often ensemble accuracy differs when the models agree vs split,
  * how many high-band (>= 0.80) documents a disagreement override would move
    to MIXED / UNCERTAIN without changing the probability, and
  * on a small held-out essay slice, what the student-facing Coach surfaces:
    flagged sentences, how many carry a named surface tell vs generic hints,
    and whether every mechanical edit candidate passes the factual-anchor check.

Nothing is tuned and the detector score is never modified here: the vote is the
same `predict_proba` output `Analyzer.analyze` reads, and the Coach audit only
reads already-computed segments. Writes `models/agreement_measurements.json`.

    python -m tools.measure_agreement
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src import config as C
from src.coach import coach_report
from src.data_loader import load_code, load_essays
from tools.measure_common import grouped_test_indices

OUT = Path("models/agreement_measurements.json")
SEED = C.RANDOM_STATE
N_BOOT = C.BOOTSTRAP_RESAMPLES
VOTE_AT = 0.5
HIGH_BAND = C.VERDICT_THRESHOLDS["ai_min"]
ESSAY_SAMPLE = 600
CODE_SAMPLE = 400
COACH_SLICE = 80


def _rate_ci(flags: np.ndarray, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(flags)
    values = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        values.append(float(flags[idx].mean()))
    return {
        "rate": round(float(flags.mean()), 4) if n else None,
        "ci95": [round(float(np.percentile(values, 2.5)), 4),
                 round(float(np.percentile(values, 97.5)), 4)] if n else None,
        "documents": int(n),
        "hits": int(flags.sum()),
    }


def _auc_ci(y: np.ndarray, scores: np.ndarray, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        values.append(float(roc_auc_score(y[idx], scores[idx])))
    return {
        "auc": round(float(roc_auc_score(y, scores)), 4),
        "ci95": [round(float(np.percentile(values, 2.5)), 4),
                 round(float(np.percentile(values, 97.5)), 4)],
    }


def _sample_split(df, per_class: int, seed: int) -> tuple[list[str], np.ndarray]:
    test_idx = grouped_test_indices(df)
    texts = df["text"].astype(str).iloc[test_idx].tolist()
    labels = df["label"].to_numpy(dtype=int)[test_idx]
    rng = np.random.default_rng(seed)
    human = np.where(labels == 0)[0]
    ai = np.where(labels == 1)[0]
    pick_h = rng.choice(human, size=min(per_class, len(human)), replace=False)
    pick_a = rng.choice(ai, size=min(per_class, len(ai)), replace=False)
    chosen = sorted(pick_h.tolist()) + sorted(pick_a.tolist())
    return [texts[i] for i in chosen], labels[chosen]


class Scorer:
    """Per-model probabilities through the shipped featurizers and weights."""

    def __init__(self, analyzer, mode: str) -> None:
        self.analyzer = analyzer
        self.mode = mode
        self.specs = {spec["key"]: spec for spec in C.MODEL_SPECS}
        metrics = {m["key"]: m for m in analyzer.report[mode]["models"]}
        self.weights = {
            key: max(0.05, float(metrics.get(key, {}).get("f1") or 0.5))
            for key in analyzer.bundles[mode]["models"]
        }

    def probs(self, text: str) -> list[float]:
        views = self.analyzer._views(self.mode, text)
        out = []
        for key, model in self.analyzer.bundles[self.mode]["models"].items():
            prob = float(model.predict_proba(views[self.specs[key]["view"]])[0, 1])
            out.append(prob)
        return out

    def ensemble(self, probs: list[float]) -> float:
        keys = list(self.analyzer.bundles[self.mode]["models"].keys())
        total = sum(p * self.weights[k] for p, k in zip(probs, keys))
        return total / sum(self.weights[k] for k in keys)


def _summarise_mode(scorer: Scorer, texts: list[str], y: np.ndarray) -> dict:
    n = len(texts)
    votes_ai = np.zeros(n, dtype=int)
    spread = np.zeros(n)
    probs = np.zeros(n)
    per_model = np.zeros((n, 5))
    for i, text in enumerate(texts):
        p = scorer.probs(text)
        per_model[i] = p
        ensemble = scorer.ensemble(p)
        probs[i] = ensemble
        votes_ai[i] = sum(1 for value in p if value >= VOTE_AT)
        spread[i] = max(p) - min(p)
    split = (votes_ai > 0) & (votes_ai < 5)
    unanimous = ~split
    predicted_ai = probs >= 0.5
    correct = predicted_ai == (y == 1)
    high = probs >= HIGH_BAND
    overridden = split & high

    def truth_block(mask: np.ndarray) -> dict:
        return {
            "documents": int(mask.sum()),
            "split": _rate_ci(split[mask]),
            "unanimous_ai": _rate_ci((votes_ai[mask] == 5)),
            "unanimous_human": _rate_ci((votes_ai[mask] == 0)),
            "ensemble_high_band": _rate_ci(high[mask]),
            "high_band_split_override": _rate_ci(overridden[mask]),
        }

    return {
        "documents": n,
        "human_documents": int((y == 0).sum()),
        "ai_documents": int((y == 1).sum()),
        "auc": _auc_ci(y, probs),
        "accuracy_at_50": _rate_ci(correct),
        "vote_distribution": {
            f"{k}_ai": int((votes_ai == k).sum()) for k in range(6)
        },
        "split": _rate_ci(split),
        "mean_spread_split": round(float(spread[split].mean()), 4) if split.any() else None,
        "mean_spread_unanimous": round(float(spread[unanimous].mean()), 4) if unanimous.any() else None,
        "mean_votes_ai_split": round(float(votes_ai[split].mean()), 3) if split.any() else None,
        "agreement_vs_truth": {
            "unanimous": {
                "documents": int(unanimous.sum()),
                "correct": int(correct[unanimous].sum()),
                "accuracy": round(float(correct[unanimous].mean()), 4) if unanimous.any() else None,
            },
            "split": {
                "documents": int(split.sum()),
                "correct": int(correct[split].sum()),
                "accuracy": round(float(correct[split].mean()), 4) if split.any() else None,
            },
        },
        "high_band_override": {
            "threshold": HIGH_BAND,
            "weighted_high_band": int(high.sum()),
            "would_be_overridden": int(overridden.sum()),
            "human_high_band": int(high[y == 0].sum()),
            "human_high_band_overridden": int(overridden[y == 0].sum()),
            "ai_high_band": int(high[y == 1].sum()),
            "ai_high_band_overridden": int(overridden[y == 1].sum()),
            "probability_unchanged": True,
        },
        "by_truth": {"human": truth_block(y == 0), "ai": truth_block(y == 1)},
        "model_agreement_row": {
            "mean_votes_ai": round(float(votes_ai.mean()), 3),
            "models": list(scorer.analyzer.bundles[scorer.mode]["models"].keys()),
        },
    }


def _coach_audit(analyzer, texts: list[str], labels: np.ndarray) -> dict:
    """Run the shipped Analyzer on a small held-out slice and inspect Coach."""
    shown = 0
    flagged_total = 0
    sentences_with_tells = 0
    generic_only = 0
    hints_counts: list[int] = []
    edits = 0
    edits_clean = 0
    edits_warned = 0
    tell_keys: dict[str, int] = {}
    score_independent = 0
    probability_unchanged = 0
    eligible = 0
    for text, _label in zip(texts, labels):
        try:
            result = analyzer.analyze(text, mode="essay")
        except ValueError:
            continue
        eligible += 1
        coach = result.get("coach") or {}
        before = result["verdict"]["ai_probability"]
        _again = coach_report(result)
        if coach.get("score_independent") is True:
            score_independent += 1
        if result["verdict"]["ai_probability"] == before:
            probability_unchanged += 1
        flagged_total += int(coach.get("flagged_total", 0))
        for item in coach.get("flagged_sentences") or []:
            shown += 1
            hints_counts.append(len(item.get("hints") or []))
            tells = item.get("tells") or []
            if tells:
                sentences_with_tells += 1
                for tell in tells:
                    tell_keys[tell["key"]] = tell_keys.get(tell["key"], 0) + 1
            else:
                generic_only += 1
            for edit in item.get("suggested_edits") or []:
                edits += 1
                if (edit.get("anchor_diff") or {}).get("ok"):
                    edits_clean += 1
                else:
                    edits_warned += 1
    return {
        "documents": eligible,
        "flagged_total": flagged_total,
        "flagged_shown": shown,
        "sentences_with_named_tell": sentences_with_tells,
        "sentences_generic_hints": generic_only,
        "share_named_tell": round(sentences_with_tells / shown, 4) if shown else None,
        "hints_min": min(hints_counts) if hints_counts else None,
        "hints_max": max(hints_counts) if hints_counts else None,
        "mechanical_edits": edits,
        "mechanical_edits_anchor_ok": edits_clean,
        "mechanical_edits_anchor_warned": edits_warned,
        "tell_keys": dict(sorted(tell_keys.items(), key=lambda kv: -kv[1])),
        "score_independent_documents": score_independent,
        "probability_unchanged_documents": probability_unchanged,
        "note": "Coach reads already-computed segments only; no suggestion is re-scored.",
    }


def main() -> int:
    started = time.time()
    from src.predict import Analyzer

    analyzer = Analyzer().load()
    if not analyzer.ready:
        raise SystemExit(f"models not loaded: {analyzer.load_errors}")

    essay_df = load_essays()
    essay_test_n = len(grouped_test_indices(essay_df))
    essay_texts, essay_y = _sample_split(essay_df, ESSAY_SAMPLE // 2, SEED)
    print(f"essay test={essay_test_n:,} sampled={len(essay_texts)} "
          f"({int((essay_y == 0).sum())} human / {int((essay_y == 1).sum())} ai)", file=sys.stderr)

    code_df = load_code()
    code_test_n = len(grouped_test_indices(code_df))
    code_texts, code_y = _sample_split(code_df, CODE_SAMPLE // 2, SEED)
    print(f"code test={code_test_n:,} sampled={len(code_texts)} "
          f"({int((code_y == 0).sum())} human / {int((code_y == 1).sum())} ai)", file=sys.stderr)

    t0 = time.time()
    essay_stats = _summarise_mode(Scorer(analyzer, "essay"), essay_texts, essay_y)
    print(f"essays scored in {time.time() - t0:.1f}s", file=sys.stderr)
    t0 = time.time()
    code_stats = _summarise_mode(Scorer(analyzer, "code"), code_texts, code_y)
    print(f"code scored in {time.time() - t0:.1f}s", file=sys.stderr)

    # Coach audit slice: first COACH_SLICE/2 human + first COACH_SLICE/2 AI
    # from the deterministic essay sample.
    h_idx = np.where(essay_y == 0)[0][: COACH_SLICE // 2]
    a_idx = np.where(essay_y == 1)[0][: COACH_SLICE // 2]
    slice_idx = np.concatenate([h_idx, a_idx])
    t0 = time.time()
    coach_stats = _coach_audit(
        analyzer,
        [essay_texts[i] for i in slice_idx],
        essay_y[slice_idx],
    )
    print(f"coach slice ({len(slice_idx)} essays) audited in {time.time() - t0:.1f}s", file=sys.stderr)

    payload = {
        "phase": "5",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": "tools.measure_agreement",
        "split": {
            "strategy": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), fold 0 held out",
            "seed": SEED,
            "essay": {"test_documents": essay_test_n, "sampled": len(essay_texts),
                      "sampled_human": int((essay_y == 0).sum()),
                      "sampled_ai": int((essay_y == 1).sum())},
            "code": {"test_documents": code_test_n, "sampled": len(code_texts),
                     "sampled_human": int((code_y == 0).sum()),
                     "sampled_ai": int((code_y == 1).sum())},
        },
        "definitions": {
            "vote_at": VOTE_AT,
            "disagree": "at least one model >= 0.50 and at least one model < 0.50",
            "high_band": HIGH_BAND,
            "score_note": "weighted five-model ensemble, the same weights Analyzer.analyze uses; "
                          "relief and formulaic floor are not applied in this agreement measurement",
            "probability_unchanged": "the override changes only the label/risk band, never ai_probability",
        },
        "modes": {"essay": essay_stats, "code": code_stats},
        "coach": coach_stats,
        "verdict": {
            "override_rule": "0 < votes_ai < 5 -> MIXED / UNCERTAIN, risk medium, score unchanged",
            "essay_split_rate": essay_stats["split"]["rate"],
            "code_split_rate": code_stats["split"]["rate"],
            "essay_high_band_overridden": essay_stats["high_band_override"]["would_be_overridden"],
            "code_high_band_overridden": code_stats["high_band_override"]["would_be_overridden"],
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload["verdict"], indent=2))
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes) in {payload['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
