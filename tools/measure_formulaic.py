"""Measure the formulaic-structure gate on the held-out essay split.

Two questions, in order:

  1. Does the gate fire on human writing? Every trigger on a held-out human
     essay is a potential false accusation, so the rate is the headline number.
  2. What does the floor do to the operating points the project already ships?
     FPR and recall at 0.65 / 0.80, before and after the override, plus how
     many documents the gate actually moved.

Writes models/formulaic_measurements.json. README §10 renders it and
/formulaic-calibration serves it, so the UI cannot quote a number this run did
not produce.

    python -m tools.measure_formulaic
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src import config as C
from src.ai_tells import artifact_flags, human_signals
from src.formulaic import POLICY, apply_override, formulaic_signals
from tools.measure_compression import ensemble_predictions, split_texts

OUT = Path("models/formulaic_measurements.json")
READINGS = (
    ("score", "gate score"),
    ("preamble.count", "preamble hits"),
    ("headers.count", "Part/Section headers"),
    ("numbered.ratio", "enumerator line share"),
    ("numbered.run_ratio", "consecutive-run share"),
    ("starters.ratio", "repeated-starter share"),
    ("shape.short_sentence_ratio", "short-sentence share"),
    ("shape.one_line_ratio", "one-line paragraph share"),
)


def _dig(payload: dict, path: str) -> float:
    value: object = payload
    for key in path.split("."):
        if not isinstance(value, dict):
            return float("nan")
        value = value.get(key)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else float("nan")


def _rate(mask: np.ndarray) -> float:
    return round(float(mask.mean()) * 100, 4) if mask.size else 0.0


def _confusion(scores: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    flag = scores >= threshold
    human = y == 0
    ai = y == 1
    fp = int((flag & human).sum())
    tp = int((flag & ai).sum())
    tn = int((~flag & human).sum())
    fn = int((~flag & ai).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "flagged": int(flag.sum()),
        "false_positives": fp,
        "true_positives": tp,
        "false_negatives": fn,
        "true_negatives": tn,
        "fpr": round(fp / max(1, fp + tn) * 100, 4),
        "recall": round(tp / max(1, tp + fn) * 100, 4),
        "precision": round(precision * 100, 4),
    }


def main() -> None:
    started = time.time()
    texts, y = split_texts()
    print(f"held-out essay split: {len(texts):,} documents")

    profiles = [formulaic_signals(text) for text in texts]
    print(f"profiled in {time.time() - started:.0f}s")

    gated = np.array([p["gate"] for p in profiles], dtype=bool)
    floors = np.array([p["floor"] or 0.0 for p in profiles], dtype=float)
    reasons = Counter()
    reason_by_class = {0: Counter(), 1: Counter()}
    for profile, label in zip(profiles, y):
        for reason in profile["reasons"]:
            reasons[reason] += 1
            reason_by_class[int(label)][reason] += 1

    rows = []
    for key, label in READINGS:
        values = np.array([_dig(p, key) for p in profiles], dtype=float)
        valid = ~np.isnan(values)
        col, yy = values[valid], y[valid]
        human = col[yy == 0]
        ai = col[yy == 1]
        auc = float(roc_auc_score(yy, col)) if col.size and len(np.unique(col)) > 1 else None
        rows.append({
            "signal": key,
            "label": label,
            "auc": round(auc, 4) if auc is not None else None,
            "human_mean": round(float(human.mean()), 4) if human.size else None,
            "ai_mean": round(float(ai.mean()), 4) if ai.size else None,
            "human_nonzero": round(float((human > 0).mean()) * 100, 4) if human.size else None,
            "ai_nonzero": round(float((ai > 0).mean()) * 100, 4) if ai.size else None,
            "documents": int(valid.sum()),
        })
    rows.sort(key=lambda row: -(abs(row["auc"] - 0.5) if row["auc"] is not None else 0.0))

    # ---- replicate the shipped pipeline: ensemble -> relief -> formulaic floor
    ens = ensemble_predictions(texts)
    ensembles = np.asarray([float(v) for v in ens], dtype=float)
    before = np.zeros(len(texts))
    after = np.zeros(len(texts))
    raised = np.zeros(len(texts), dtype=bool)
    for i, (text, profile) in enumerate(zip(texts, profiles)):
        probability = float(ensembles[i])
        if not artifact_flags(text) and probability < 0.80:
            signals = human_signals(text)
            probability = max(
                probability * (1.0 - signals["relative_drop"]),
                probability - 0.05,
            )
        before[i] = probability
        final, block = apply_override(probability, profile)
        after[i] = final
        raised[i] = block["applied_points"] > 0

    thresholds = []
    for threshold in (0.65, 0.80):
        pre = _confusion(before, y, threshold)
        post = _confusion(after, y, threshold)
        thresholds.append({
            "threshold": threshold,
            "before": pre,
            "after": post,
            "delta_fpr": round(post["fpr"] - pre["fpr"], 4),
            "delta_recall": round(post["recall"] - pre["recall"], 4),
            "false_positives_added": post["false_positives"] - pre["false_positives"],
            "true_positives_added": post["true_positives"] - pre["true_positives"],
        })

    human_gate = gated & (y == 0)
    ai_gate = gated & (y == 1)
    effect = {
        "gate": {
            "human_documents": int(human_gate.sum()),
            "ai_documents": int(ai_gate.sum()),
            "human_rate": _rate(human_gate[y == 0]),
            "ai_rate": _rate(ai_gate[y == 1]),
            "ceiling": POLICY["human_trigger_ceiling"] * 100,
            "within_ceiling": bool(_rate(human_gate[y == 0]) <= POLICY["human_trigger_ceiling"] * 100),
        },
        "moved": {
            "human_documents": int((raised & (y == 0)).sum()),
            "ai_documents": int((raised & (y == 1)).sum()),
            "mean_lift_human": round(float((after - before)[y == 0].mean() * 100), 4),
            "mean_lift_ai": round(float((after - before)[y == 1].mean() * 100), 4),
        },
        "max_floor": float(floors.max()) if floors.size else 0.0,
        "thresholds": thresholds,
    }

    worst = max((row for row in thresholds), key=lambda row: row["delta_fpr"])
    gate = effect["gate"]
    if not gate["within_ceiling"]:
        verdict = (
            f"fail: the gate fires on {gate['human_rate']:.2f}% of held-out human essays, "
            f"above the {gate['ceiling']:.1f}% ceiling"
        )
    elif gate["ai_documents"] == 0 and gate["human_documents"] == 0:
        verdict = (
            "inert on this corpus: no held-out essay carries the pattern, so the gate's "
            "cost is zero here and its benefit is demonstrated on the constructed fixture only"
        )
    elif worst["delta_fpr"] > 1.0:
        verdict = (
            f"costly: worst-case FPR rise {worst['delta_fpr']:+.2f} pts at "
            f"{worst['threshold']:.2f}, above the 1.0 pt budget"
        )
    else:
        verdict = (
            f"bounded: gate fires on {gate['human_rate']:.2f}% of human and "
            f"{gate['ai_rate']:.2f}% of AI essays; worst-case FPR rise "
            f"{worst['delta_fpr']:+.2f} pts, AI recall change "
            f"{max(row['delta_recall'] for row in thresholds):+.2f} pts"
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": {
            "documents": int(len(texts)),
            "human": int((y == 0).sum()),
            "ai": int((y == 1).sum()),
            "strategy": C.SPLIT_STRATEGY,
            "group_disjoint": True,
        },
        "policy": {
            "min_words": POLICY["min_words"],
            "min_sentences": POLICY["min_sentences"],
            "numbered_min_lines": POLICY["numbered_min_lines"],
            "numbered_min_ratio": POLICY["numbered_min_ratio"],
            "numbered_min_run": POLICY["numbered_min_run"],
            "starter_min_ratio": POLICY["starter_min_ratio"],
            "headers_min_count": POLICY["headers_min_count"],
            "floor_with_preamble": POLICY["floor_with_preamble"],
            "floor_structural": POLICY["floor_structural"],
            "human_trigger_ceiling": POLICY["human_trigger_ceiling"] * 100,
            "rule": (
                "preamble in the opening window of a >=120-word document -> floor 0.80; "
                "two or more Part/Section headers -> floor 0.75; a consecutive numbered "
                "list AND repeated sentence starters -> floor 0.75. "
                "The floor only raises a score; model_percent is untouched."
            ),
        },
        "readings": rows,
        "reasons": {
            "total": dict(sorted(reasons.items())),
            "human": dict(sorted(reason_by_class[0].items())),
            "ai": dict(sorted(reason_by_class[1].items())),
        },
        "effect": effect,
        "verdict": verdict,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nreading                                  AUC    human   ai   human>0   ai>0")
    for row in rows:
        auc = "---" if row["auc"] is None else f"{row['auc']:.3f}"
        print(f"  {row['label']:38s} {auc}  {row['human_mean']:.4f}  {row['ai_mean']:.4f}"
              f"   {row['human_nonzero']:6.2f}%  {row['ai_nonzero']:6.2f}%")
    print("\ngate: human %d/%d (%.4f%%)  ai %d/%d (%.4f%%)  ceiling %.2f%%  within=%s"
          % (human_gate.sum(), (y == 0).sum(), gate["human_rate"],
             ai_gate.sum(), (y == 1).sum(), gate["ai_rate"], gate["ceiling"], gate["within_ceiling"]))
    print("moved: human %d  ai %d  mean lift human %+0.3f pts  ai %+0.3f pts"
          % (effect["moved"]["human_documents"], effect["moved"]["ai_documents"],
             effect["moved"]["mean_lift_human"], effect["moved"]["mean_lift_ai"]))
    for row in thresholds:
        print("threshold %.2f  FPR %6.3f -> %6.3f (%+0.3f)  recall %6.3f -> %6.3f (%+0.3f)  FP added %d"
              % (row["threshold"], row["before"]["fpr"], row["after"]["fpr"], row["delta_fpr"],
                 row["before"]["recall"], row["after"]["recall"], row["delta_recall"],
                 row["false_positives_added"]))
    print(f"\nverdict: {verdict}")
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
