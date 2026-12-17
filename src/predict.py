"""Inference engine.

Loads the trained bundles once, then answers: how AI-like is this submission,
which model said what, and which sentences (or lines) gave it away.

No projection: each classifier reads the representation it was trained on, and the
per-feature attribution comes straight from the logistic head over the scaled
stylometric block.

CLI:
    python src/predict.py --demo essay
    python src/predict.py --file path/to/essay.txt
    python src/predict.py --text "..." --mode code --json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

if __package__ in (None, ""):  # allow `python src/predict.py`
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from src import config as C
from src.ai_tells import artifact_flags, human_signals, surface_tells
from src.code_features import dense_features as code_dense
from src.code_features import line_units
from src.code_tells import code_signals, code_surface_tells
from src.compression import compression_metrics
from src.essay_features import (
    WORD_RE,
    buzzword_hits,
    dense_features as essay_dense,
    split_sentences,
)
from src.forensics import forensic_signals, forensic_tells
from src.coach import coach_report
from src.normalize import normalize_for_scoring
from src.provenance import invisible_scan
from src.formulaic import (
    apply_override,
    formulaic_signals,
    strip_line_markers,
    strip_urls_and_images,
)
from src.parser import extract_text_from_path
from src.router import resolve_mode
from src.segment_model import segment_units, smooth_window_probs, summarise

REASON_TEXT = {
    "ai_buzzword_score": "LLM buzzword density",
    "burstiness_std": "uniform sentence rhythm (low burstiness)",
    "type_token_ratio": "low lexical diversity",
    "hapax_legomena_ratio": "few one-off word choices",
    "avg_sentence_length": "long, evenly sized sentences",
    "sentence_count": "unusual sentence count",
    "avg_word_length": "polysyllabic vocabulary",
    "punctuation_density": "regular punctuation spacing",
    "avg_syllables_per_word": "heavier syllables per word",
    "polysyllable_ratio": "dense polysyllabic vocabulary",
    "flesch_reading_ease": "lower readability score",
    "function_word_ratio": "thin grammatical scaffolding",
    "pronoun_ratio": "sparse pronoun reference",
    "auxiliary_ratio": "few auxiliaries carrying tense",
    "coord_conjunction_ratio": "conjunction-driven clause linking",
    "preposition_ratio": "prepositional phrasing",
    "comment_to_code_ratio": "comment-heavy structure",
    "avg_line_length": "long horizontal lines",
    "blank_line_ratio": "uniform blank-line spacing",
    "indentation_consistency": "rigid indent alignment",
}


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30, 30))))


def _logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1 - 1e-4))
    return float(np.log(p / (1 - p)))


def _band(prob: float, disagree: bool = False) -> dict:
    """Decision bands, not probability buckets.

    The model's raw P(AI) is shown unchanged next to this label. The band is a
    precision-favouring operating point chosen because a false accusation costs
    more than a missed flag: below 0.65 the case is not called, 0.65-0.80 is
    explicitly uncertain, and only 0.80+ is called high AI probability.

    Phase 5: when the five model votes disagree (some at or above 0.50, some
    below) the label is forced to MIXED / UNCERTAIN without changing the score.
    A split jury is not a confident call, whatever the weighted average says.
    """
    if disagree:
        return {"label": "MIXED / UNCERTAIN", "risk": "medium", "color": "amber",
                "override": "model_disagreement"}
    if prob < C.VERDICT_THRESHOLDS["human_max"]:
        return {"label": "LIKELY HUMAN", "risk": "low", "color": "emerald", "override": None}
    if prob < C.VERDICT_THRESHOLDS["ai_min"]:
        return {"label": "MIXED / UNCERTAIN", "risk": "medium", "color": "amber", "override": None}
    return {"label": "HIGH AI PROBABILITY", "risk": "high", "color": "crimson", "override": None}


class Analyzer:
    """Holds the fitted artifacts for both modalities."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir else C.MODELS_DIR
        self.bundles: dict[str, dict] = {}
        self.report: dict = {}
        self.load_errors: list[str] = []

    # ------------------------------------------------------------------- loading
    def load(self) -> "Analyzer":
        if not C.EVAL_REPORT.exists():
            self.load_errors.append("evaluation_report.json missing — run `python src/train.py`")
            return self
        try:
            self.report = json.loads(C.EVAL_REPORT.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.load_errors.append(
                f"evaluation_report.json unreadable: {type(exc).__name__}: {exc}"
            )
            return self
        if not isinstance(self.report, dict):
            # A list or string parses as JSON but has no `.get`, so every request
            # would die at the first metrics lookup while /health said "ready".
            self.load_errors.append(
                "evaluation_report.json must contain a JSON object, not "
                f"{type(self.report).__name__} — rerun `python src/train.py`"
            )
            self.report = {}
            return self
        for prefix in ("essay", "code"):
            try:
                self.bundles[prefix] = {
                    "featurizer": joblib.load(self.models_dir / f"{prefix}_featurizer.pkl"),
                    "models": joblib.load(self.models_dir / f"{prefix}_models.pkl"),
                    "meta": joblib.load(self.models_dir / f"{prefix}_meta.pkl"),
                }
            except Exception as exc:  # noqa: BLE001 - record, never crash startup
                # A bundle written by another sklearn version raises KeyError or
                # ValueError from joblib, not FileNotFoundError. Recording it keeps
                # /health answering "degraded" with the real reason instead of
                # letting the startup hook kill the process.
                self.load_errors.append(f"{prefix} bundle: {type(exc).__name__}: {exc}")
        return self

    @property
    def ready(self) -> bool:
        return len(self.bundles) == 2

    # ---------------------------------------------------------------- internals
    def _views(self, prefix: str, text: str) -> dict[str, object]:
        bundle = self.bundles[prefix]
        feat = bundle["featurizer"]
        return {
            "dense": feat.transform_dense([text]),
            "tfidf": feat.transform_tfidf([text]),
            "hybrid": feat.transform_hybrid([text]),
        }

    @staticmethod
    def _model_metrics(report_block: dict) -> dict[str, dict]:
        return {m["key"]: m for m in report_block.get("models", [])}

    def _dense_attribution(self, prefix: str, dense_row: np.ndarray, names: list[str]) -> list[dict]:
        """Linear attribution from the logistic head over the stylometric block."""
        bundle = self.bundles[prefix]
        model = bundle["models"].get("logreg")
        meta = bundle["meta"]
        human_means = meta["class_means"].get("human", {})
        ai_means = meta["class_means"].get("ai", {})

        coef = np.zeros(len(names))
        if model is not None and hasattr(model, "coef_"):
            coef = np.asarray(model.coef_[0][: len(names)], dtype=float)

        scaled = dense_row[0]
        contributions = coef * scaled
        denom = np.abs(contributions).sum() or 1.0

        out = []
        for i, name in enumerate(names):
            value = float(dense_row[0, i])
            contribution = float(contributions[i])
            out.append(
                {
                    "key": name,
                    "label": C.FEATURE_LABELS.get(name, name),
                    "value": round(value, 4),
                    "human_mean": round(float(human_means.get(name, 0.0)), 4),
                    "ai_mean": round(float(ai_means.get(name, 0.0)), 4),
                    "contribution": round(contribution, 4),
                    "share": round(abs(contribution) / denom, 4),
                    "direction": "ai" if contribution >= 0 else "human",
                    "reason": REASON_TEXT.get(name, name),
                }
            )
        out.sort(key=lambda r: -r["share"])
        return out

    # -------------------------------------------------------------- segment scan
    def _segment_scores(self, prefix: str, text: str, document_prob: float | None = None) -> list[dict]:
        bundle = self.bundles[prefix]
        feat = bundle["featurizer"]
        model = bundle["models"].get("logreg")
        names = bundle["meta"]["dense_features"]
        dense_dim = len(names)
        coef = np.zeros(dense_dim)
        intercept = 0.0
        if model is not None and hasattr(model, "coef_"):
            coef = np.asarray(model.coef_[0][:dense_dim], dtype=float)
            intercept = float(model.intercept_[0])

        segments: list[dict] = []

        if prefix == "essay":
            # Phase 1 (guide §5.4): only prose sentences enter the scoring
            # pool, the smoothing window and the flagged denominator. Bullets,
            # headings, table rows, quotes, fenced code and HTML lines become
            # neutral display units held at the document probability.
            units = segment_units(text)[:400]
            for i, unit in enumerate(units):
                sentence = unit["text"]
                hits = buzzword_hits(sentence)
                if not unit["is_prose"]:
                    segments.append(
                        {
                            "index": i,
                            "type": "sentence",
                            "kind": unit["kind"],
                            "text": sentence,
                            "ai_probability": round(document_prob if document_prob is not None else 0.5, 4),
                            "label": self._segment_label(document_prob if document_prob is not None else 0.5),
                            "reason": f"non-prose ({unit['kind']}) — excluded from the prose denominator",
                            "drivers": [],
                            "buzzwords": [h["term"] for h in hits[:3]],
                            "is_prose": False,
                            "neutral": True,
                        }
                    )
                    continue
                # Display keeps the original sentence (the highlighter matches
                # offsets in the source); the features read the same sentence
                # with its enumerator/bullet removed, so "12." is not a word.
                feats = essay_dense(strip_line_markers(sentence))
                row = np.array([[feats[n] for n in names]], dtype=float)
                z = feat.scaler.transform(row)[0]
                logit = float(z @ coef) + intercept
                prob = _sigmoid(logit)
                if hits:
                    boost = min(0.22, 0.06 * sum(h["count"] for h in hits))
                    prob = min(0.99, prob + boost)
                drivers = self._segment_drivers(z, coef, names, hits)
                segments.append(
                    {
                        "index": i,
                        "type": "sentence",
                        "kind": "sentence",
                        "text": sentence,
                        "ai_probability": round(prob, 4),
                        "label": self._segment_label(prob),
                        "reason": self._segment_reason(drivers, hits, feats),
                        "drivers": drivers,
                        "buzzwords": [h["term"] for h in hits[:3]],
                        "is_prose": True,
                    }
                )
        else:
            units = line_units(text)[:120]
            window = 4
            for pos, unit in enumerate(units):
                start = max(0, pos - window)
                end = min(len(units), pos + window + 1)
                context = "\n".join(u["text"] for u in units[start:end])
                feats = code_dense(context)
                row = np.array([[feats[n] for n in names]], dtype=float)
                z = feat.scaler.transform(row)[0]
                logit = float(z @ coef) + intercept
                prob = _sigmoid(logit)

                line = unit["text"]
                inline: list[str] = []
                if any(tok in line for tok in ('"""', "'''")):
                    prob = min(0.99, prob + 0.18)
                    inline.append("docstring block")
                if line.strip().startswith(("#", "//")):
                    prob = max(0.01, prob - 0.06)

                drivers = self._segment_drivers(z, coef, names, [])
                segments.append(
                    {
                        "index": unit["index"],
                        "type": "line",
                        "kind": "line",
                        "text": line,
                        "ai_probability": round(prob, 4),
                        "label": self._segment_label(prob),
                        "reason": self._segment_reason(drivers, [], feats) + (
                            f" · {', '.join(inline)}" if inline else ""
                        ),
                        "drivers": drivers,
                        "buzzwords": inline,
                        "is_prose": True,
                    }
                )
        if segments:
            # Windowed sentence probabilities (guide §5.1 Option A): average
            # the prose probabilities over `SEGMENT_WINDOW` prose sentences
            # either side, then shift every prose logit by one constant so the
            # mean prose logit equals the document logit. The ranking of
            # sentences inside the window is preserved, and the heatmap can
            # never contradict the verdict it sits under. Non-prose units are
            # held at the document probability.
            if prefix == "essay" and document_prob is not None:
                eligible = [s for s in segments if s.get("is_prose")]
                if eligible:
                    flags = [True] * len(eligible)
                    raw = [s["ai_probability"] for s in eligible]
                    smoothed = smooth_window_probs(raw, flags, C.SEGMENT_WINDOW)
                    for s, p in zip(eligible, smoothed):
                        s["ai_probability"] = float(p)
                    mean_logit = float(np.mean([_logit(s["ai_probability"]) for s in eligible]))
                    shift = _logit(document_prob) - mean_logit
                    for s in eligible:
                        shifted = _sigmoid(_logit(s["ai_probability"]) + shift)
                        s["ai_probability"] = round(shifted, 4)
                        s["label"] = self._segment_label(shifted)
            elif document_prob is not None:
                eligible = [s for s in segments if not s.get("neutral")]
                if eligible:
                    mean_logit = float(np.mean([_logit(s["ai_probability"]) for s in eligible]))
                    shift = _logit(document_prob) - mean_logit
                    for s in eligible:
                        shifted = _sigmoid(_logit(s["ai_probability"]) + shift)
                        s["ai_probability"] = round(shifted, 4)
                        s["label"] = self._segment_label(shifted)
            for s in segments:
                if s.pop("neutral", False):
                    s["ai_probability"] = round(document_prob if document_prob is not None else 0.5, 4)
                    s["label"] = self._segment_label(document_prob if document_prob is not None else 0.5)
        return segments

    @staticmethod
    def _segment_drivers(z, coef, names, buzz) -> list[str]:
        contrib = z * coef
        order = np.argsort(-np.abs(contrib))[:3]
        out = []
        for i in order:
            if abs(contrib[i]) < 0.08:
                continue
            out.append(REASON_TEXT.get(names[i], names[i]))
        if buzz and "LLM buzzword density" not in out:
            out.insert(0, "LLM buzzword density")
        return out[:3]

    @staticmethod
    def _segment_reason(drivers: list[str], buzz: list[dict], feats: dict) -> str:
        if drivers:
            text = " + ".join(drivers[:2])
            if buzz:
                words = ", ".join(f"'{h['term']}'" for h in buzz[:2])
                text += f" ({words})"
            return text[:160]
        return "statistically unremarkable"

    @staticmethod
    def _segment_label(prob: float) -> str:
        # Guide §5.6: three states keyed on the same thresholds as the report.
        if prob >= C.SEGMENT_FLAG_AT:
            return "ai-high"
        if prob >= C.VERDICT_THRESHOLDS["human_max"]:
            return "ai-medium"
        return "human-safe"

    # ------------------------------------------------------------------- analyse
    def analyze(self, text: str, mode: str = "auto", filename: str | None = None) -> dict:
        started = time.perf_counter()
        raw_text = text or ""
        # Phase 2 pre-scoring normalizer: strip/record invisible characters,
        # stray bidi controls, look-alike letters in Latin words and exotic
        # spaces. Everything that scores or gates reads `text` (normalized);
        # sha256, provenance, forensics, tells and compression keep describing
        # the original submission.
        text, normalization = normalize_for_scoring(raw_text)
        routing = resolve_mode(text, mode, filename)
        prefix = routing["mode"]

        # 30-word floor. Below it a single clause drives every feature, and the
        # router itself is guessing: an explicit code mode is allowed through so
        # a real short snippet still works, but an ambiguous paste is not. This
        # runs before the character check so "hi bro so gye kya" gets the useful
        # message, not "minimum 20 characters".
        #
        # The count is ASCII words because that is what the featurizer reads
        # (essay_features.WORD_RE). A 300-word Hindi or emoji submission clears
        # `str.split()` but contributes zero tokens, and the all-zero row used
        # to come back as a confident "HIGH AI" verdict about nothing.
        if mode != "code":
            # URLs and markdown images are not prose: the featurizer would read
            # the host and path as English tokens, so forty bare links cleared
            # the floor and scored 0.83. Count only what a reader calls words.
            prose = strip_urls_and_images(text)
            ascii_words = len(WORD_RE.findall(prose))
            total_words = sum(1 for token in prose.split() if any(ch.isalpha() for ch in token))
            english_share = ascii_words / total_words if total_words else 0.0
            if (
                routing["code_score"] < C.SHORT_TEXT_CODE_BYPASS
                and (ascii_words < C.MIN_ESSAY_WORDS or english_share < 0.5)
            ):
                if ascii_words < C.MIN_ESSAY_WORDS and total_words >= C.MIN_ESSAY_WORDS:
                    raise ValueError(
                        f"VeriGuard's models read English. This submission has {total_words} "
                        f"words but fewer than {C.MIN_ESSAY_WORDS} English words, so it was "
                        "not scored. Submit an English essay, or use code mode for source files."
                    )
                if ascii_words >= C.MIN_ESSAY_WORDS:
                    raise ValueError(
                        f"VeriGuard's models read English. Only {ascii_words} of {total_words} "
                        "words in this submission are English, so it was not scored. Submit an "
                        "English essay, or use code mode for source files."
                    )
                raise ValueError(
                    f"Text too short for reliable analysis. "
                    f"Please enter at least {C.MIN_ESSAY_WORDS} words."
                )

        if len(text.strip()) < 20:
            raise ValueError("Submission is too short to analyse (minimum 20 characters)")

        if prefix not in self.bundles:
            raise RuntimeError(
                f"Model bundle '{prefix}' not loaded. Run `python src/train.py` first."
            )

        bundle = self.bundles[prefix]
        feat = bundle["featurizer"]
        models = bundle["models"]
        names = bundle["meta"]["dense_features"]
        report_block = self.report.get(prefix, {})
        metrics_by_key = self._model_metrics(report_block)

        views = self._views(prefix, text)
        dense_row = views["dense"]

        # ---- per-model predictions
        model_rows = []
        failed_models: list[str] = []
        weighted_sum = 0.0
        weight_total = 0.0
        for spec in C.MODEL_SPECS:
            key = spec["key"]
            model = models.get(key)
            if model is None:
                continue
            try:
                prob = float(model.predict_proba(views[spec["view"]])[0, 1])
            except Exception as exc:  # noqa: BLE001 - a broken model must not kill the request
                failed_models.append(f"{key}: {type(exc).__name__}")
                continue
            metric = metrics_by_key.get(key, {})
            f1 = metric.get("f1")
            weight = max(0.05, float(f1) if isinstance(f1, (int, float)) else 0.5)
            weighted_sum += prob * weight
            weight_total += weight
            model_rows.append(
                {
                    "key": key,
                    "name": spec["name"],
                    "short": spec["short"],
                    "unit": spec["unit"],
                    "ai_probability": round(prob, 4),
                    "accuracy": metric.get("accuracy"),
                    "precision": metric.get("precision"),
                    "recall": metric.get("recall"),
                    "f1": metric.get("f1"),
                    "roc_auc": metric.get("roc_auc"),
                }
            )

        if not model_rows:
            raise RuntimeError("No model produced a prediction")

        # Phase 5 jury agreement: a split five-model vote is reported as
        # MIXED / UNCERTAIN regardless of the weighted average; the score
        # itself is never changed by agreement. 0.50 is each model's own
        # argmax boundary, not an extra tuned threshold.
        model_probs = [float(m["ai_probability"]) for m in model_rows]
        votes_ai = sum(1 for p in model_probs if p >= 0.5)
        model_agreement = {
            "available": True,
            "votes_ai": votes_ai,
            "votes_human": len(model_probs) - votes_ai,
            "total": len(model_probs),
            "disagree": 0 < votes_ai < len(model_probs),
            "spread": round(max(model_probs) - min(model_probs), 4),
        }

        ensemble = weighted_sum / weight_total

        # ---- human-side relief (§11), bounded and gated
        # Only below the high band, only with zero paste artifacts, and only up
        # to `max_absolute` probability points. A document the ensemble already
        # calls high is never touched: the relief is a tie-breaker for uncertain
        # cases, not a machine that talks a confident verdict down.
        model_probability = float(ensemble)
        relief = human_signals(text) if prefix == "essay" else {
            "total": 0, "per_100_words": 0.0, "boost": 0.0,
            "relative_drop": 0.0, "families": [],
        }
        artifacts = artifact_flags(text) if prefix == "essay" else []
        adjusted = model_probability
        if (
            prefix == "essay"
            and not artifacts
            and model_probability < C.VERDICT_THRESHOLDS["ai_min"]
        ):
            floor = model_probability - C.HUMAN_RELIEF["max_absolute"]
            adjusted = max(model_probability * (1.0 - relief["relative_drop"]), floor)
        relief_applied = model_probability - adjusted

        # ---- formulaic structure floor (measured, rule-based)
        # Runs after relief, so a short non-Latin tail or a human-side phrase can
        # never pull a document back under a floor it structurally earned. The raw
        # ensemble probability and the pre-override probability both stay visible.
        formulaic = formulaic_signals(text) if prefix == "essay" else {}
        pre_override = adjusted
        if prefix == "essay":
            adjusted, formulaic_override = apply_override(adjusted, formulaic)
        else:
            formulaic_override = None
        verdict = _band(adjusted, disagree=bool(model_agreement["disagree"]))

        # ---- evidence beyond the model input (never scored)
        if prefix == "essay":
            # Display evidence describes the submitted bytes: an attack that
            # the normalizer removed is still visible in provenance/forensics.
            forensics = forensic_signals(raw_text)
            code_readings = {}
            tell_rows = surface_tells(raw_text) + forensic_tells(raw_text, forensics)
        else:
            forensics = {}
            code_readings = code_signals(text)
            tell_rows = code_surface_tells(text, signals=code_readings)

        # ---- stylometry + attribution (attribution runs in scaled space, display in raw units)
        dense_values = dict(zip(names, feat.scaler.inverse_transform(dense_row)[0]))
        feature_rows = self._dense_attribution(prefix, dense_row, names)
        for row in feature_rows:
            row["value"] = round(float(dense_values[row["key"]]), 4)
            if row["key"] == "sentence_count":
                row["value"] = float(int(round(row["value"])))

        # ---- segments
        segments = self._segment_scores(prefix, text, adjusted)
        flagged_high = sum(1 for s in segments if s["label"] == "ai-high")
        flagged_medium = sum(1 for s in segments if s["label"] == "ai-medium")
        prose_summary = summarise(segments, flag_at=C.SEGMENT_FLAG_AT, rule=C.SEGMENT_DOC_RULE)
        if prefix == "essay":
            word_count = len(WORD_RE.findall(strip_urls_and_images(text)))
            reliable = word_count >= C.RELIABLE_ESSAY_WORDS
        else:
            word_count = len(text.split())
            reliable = len(line_units(text)) >= C.RELIABLE_CODE_LINES

        top_drivers = [
            {
                "feature": row["label"],
                "reason": row["reason"],
                "share": row["share"],
                "direction": row["direction"],
                "value": row["value"],
                "human_mean": row["human_mean"],
                "ai_mean": row["ai_mean"],
            }
            for row in feature_rows[:4]
        ]

        sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        result = {
            "submission_id": uuid.uuid4().hex[:12],
            "sha256": sha,
            "sha256_normalized": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "normalization": normalization,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "engine": "python-ensemble",
            "mode": prefix,
            "routing": routing,
            "verdict": {
                "label": verdict["label"],
                "risk": verdict["risk"],
                "color": verdict["color"],
                "ai_probability": round(float(adjusted), 4),
                "ai_percent": round(float(adjusted) * 100, 2),
                "model_probability": round(model_probability, 4),
                "model_percent": round(model_probability * 100, 2),
                "pre_override_probability": round(float(pre_override), 4),
                "pre_override_percent": round(float(pre_override) * 100, 2),
                "human_relief": {
                    "applied_points": round(relief_applied * 100, 2),
                    "relative_drop": relief.get("relative_drop", 0.0),
                    "hits": relief.get("total", 0),
                    "per_100_words": relief.get("per_100_words", 0.0),
                    "families": [f["key"] for f in relief.get("families", [])],
                    "max_points": C.HUMAN_RELIEF["max_absolute"] * 100,
                    "blocked_by_artifacts": bool(artifacts),
                },
                "formulaic": formulaic_override,
                "confidence": round(abs(float(adjusted) - 0.5) * 200, 2),
                # Phase 5: the number above is a margin, not a calibrated
                # probability. Kept under `confidence` for compatibility and
                # labelled honestly everywhere it is printed.
                "confidence_kind": "margin",
                "margin": round(abs(float(adjusted) - 0.5) * 200, 2),
                "model_agreement": model_agreement,
                "band_override": verdict["override"],
                # Phase 1 report parity (guide §5.2–§5.5). `ai_percent` stays the
                # document model; `report_percent` is flagged prose sentences /
                # prose sentences and is only numeric at or above the 20% rule.
                "report_percent": prose_summary["report_percent"],
                "flagged_percent": prose_summary["flagged_percent"],
                "band": prose_summary["band"],
                "reliable": bool(reliable),
                "words": int(word_count),
                "prose_sentences": prose_summary["prose"],
                "total_sentences": len(segments),
            },
            "models": sorted(model_rows, key=lambda m: -m["ai_probability"]),
            "features": feature_rows,
            "tells": tell_rows,
            "forensics": forensics,
            "code_signals": code_readings,
            "formulaic": formulaic,
            "provenance": invisible_scan(raw_text),
            "compression": compression_metrics(raw_text),
            "top_drivers": top_drivers,
            "segments": segments,
            "segment_summary": {
                "total": len(segments),
                "ai_high": flagged_high,
                "ai_medium": flagged_medium,
                "human_safe": len(segments) - flagged_high - flagged_medium,
                "flagged_ratio": round((flagged_high + flagged_medium * 0.5) / max(1, len(segments)), 4),
                "prose": prose_summary["prose"],
                "non_prose": prose_summary["non_prose"],
                "flagged_prose": prose_summary["flagged_prose"],
                "flagged_percent": prose_summary["flagged_percent"],
                "report_percent": prose_summary["report_percent"],
                "band": prose_summary["band"],
                "flag_at": prose_summary["flag_at"],
                "doc_rule_percent": prose_summary["doc_rule_percent"],
            },
            "telemetry": {
                "elapsed_ms": elapsed_ms,
                "chars": len(raw_text),
                "words": len(raw_text.split()),
                "lines": raw_text.count("\n") + 1,
                "normalized_chars": len(text),
                "sentences": len(split_sentences(text)) if prefix == "essay" else text.count("\n") + 1,
                "models_evaluated": len(model_rows),
                "models_failed": failed_models,
                "feature_dim": int(views["hybrid"].shape[1]),
                "selected_terms": bundle["meta"].get("selected_terms", [])[:6],
            },
            "model_context": {
                "training_rows": bundle["meta"].get("training_rows"),
                "trained_at": bundle["meta"].get("trained_at"),
                "best_model": report_block.get("best_model"),
                "dataset_rows": report_block.get("rows"),
            },
        }
        # Phase 5 student-facing Coach hints. Pure read of segments + surface
        # tells; score-independent and attached after the score is final, so a
        # suggestion can never feed back into ai_probability.
        result["coach"] = coach_report(result)
        return result

    # -------------------------------------------------------------------- reports
    @staticmethod
    def report_text(result: dict) -> str:
        verdict = result["verdict"]
        relief = verdict.get("human_relief", {})
        relief_line = ""
        if relief.get("applied_points", 0) > 0:
            relief_line = (
                f"Human relief   : -{relief['applied_points']:.2f} pts from "
                f"{relief['hits']} human-side signal(s), capped at "
                f"{relief['max_points']:.0f} pts"
            )
        formulaic = verdict.get("formulaic") or {}
        formulaic_line = ""
        if formulaic.get("gate"):
            formulaic_line = (
                f"Formulaic floor: {formulaic['pre_override_percent']:.2f}% -> "
                f"{formulaic['final_percent']:.2f}% · floor {formulaic['floor']:.2f} · "
                f"{', '.join(formulaic.get('reasons') or [])} "
                f"(structural score {formulaic.get('score', 0):.2f})"
            )
        file_block = result.get("file") or {}
        notes = file_block.get("notes") or {}
        file_lines: list[str] = []
        if file_block:
            file_lines.append(
                f"File          : {file_block.get('filename')} · "
                f"{file_block.get('chars')} chars · {file_block.get('words')} words"
            )
            if notes.get("pages_failed"):
                file_lines.append(
                    f"PDF pages     : {notes.get('pages_total')} total · "
                    f"{len(notes['pages_failed'])} failed extraction"
                )
        agreement = verdict.get("model_agreement") or {}
        agreement_lines: list[str] = []
        if agreement.get("available"):
            agreement_lines.append(
                f"Agreement      : {agreement['votes_ai']}/{agreement['total']} models call AI (>=50%), "
                f"{agreement['votes_human']} human"
                + (" -> MODELS DISAGREE: shown as MIXED / UNCERTAIN" if agreement.get("disagree") else " -> models agree")
            )
        coach = result.get("coach") or {}
        coach_lines: list[str] = []
        if coach:
            coach_lines = [
                "",
                "COACH HINTS (pattern index, not a probability of authorship)",
                "-" * 78,
                f"Note          : {coach.get('note')}",
                f"Flagged prose : {coach.get('count', 0)} sentence(s) at 80%+ · suggestions never re-score the text",
            ]
            for item in (coach.get("flagged_sentences") or [])[:12]:
                coach_lines.append(f"  [{item.get('ai_probability', 0) * 100:.1f}%] {item.get('text')}")
                for tell in item.get("tells") or []:
                    examples = ", ".join(tell.get("examples") or [])
                    coach_lines.append(
                        f"      tell: {tell.get('label')} x{tell.get('count', 0)}"
                        + (f" ({examples})" if examples else "")
                    )
                for hint in item.get("hints") or []:
                    coach_lines.append(f"      hint: {hint}")
                for edit in item.get("suggested_edits") or []:
                    diff = edit.get("anchor_diff") or {}
                    coach_lines.append(f"      edit ({edit.get('label')}): {edit.get('revised')}")
                    if not diff.get("ok"):
                        for warning in diff.get("warnings") or []:
                            coach_lines.append(f"        warning: {warning}")
        norm = result.get("normalization") or {}
        norm_families = norm.get("families") or {}
        if norm.get("changed"):
            present = ", ".join(
                f"{key} {int(norm_families.get(key, 0))}"
                for key in (
                    "zero_width", "bidi_control", "soft_hyphen",
                    "homoglyph", "narrow_space", "exotic_space",
                )
                if norm_families.get(key)
            )
            norm_line = (
                f"Normalization : {norm.get('removed_count', 0)} removed · "
                f"{norm.get('replaced_count', 0)} replaced ({present}) · scoring used the normalized text"
            )
        else:
            norm_line = "Normalization : no changes (scoring text = submission)"
        lines = [
            "=" * 78,
            "VERIGUARD AI — ACADEMIC INTEGRITY FORENSIC REPORT",
            "=" * 78,
            f"Submission ID : {result['submission_id']}",
            f"Timestamp     : {result['timestamp']}",
            f"SHA-256       : {result['sha256']}",
            norm_line,
            f"Mode          : {result['mode'].upper()} (auto-route confidence {result['routing']['confidence']:.2f})",
            *file_lines,
            "",
            "VERDICT",
            "-" * 78,
            f"Classification : {verdict['label']}",
            f"AI Probability : {verdict['ai_percent']:.2f}%",
            f"Model raw P(AI): {verdict.get('model_percent', verdict['ai_percent']):.2f}%",
            f"Flagged prose  : {result['segment_summary'].get('flagged_prose', 0)}/{result['segment_summary'].get('prose', result['segment_summary']['total'])} prose segments "
            f"({result['segment_summary'].get('flagged_percent', 0.0):.1f}%) · 20% rule >= {C.SEGMENT_DOC_RULE * 100:.0f}%"
            + (f" · report {verdict['report_percent']:.1f}%" if verdict.get("report_percent") is not None else " · report *% (below the 20% rule)"),
            *([relief_line] if relief_line else []),
            *([formulaic_line] if formulaic_line else []),
            (
                f"Reliability    : reliable ({verdict.get('words', result['telemetry']['words'])} words)"
                if verdict.get("reliable", True)
                else f"Reliability    : UNDER {C.RELIABLE_ESSAY_WORDS} WORDS — the sentence aggregate is not a document verdict"
                if result.get("mode") == "essay"
                else f"Reliability    : short code sample — under {C.RELIABLE_CODE_LINES} lines"
            ),
            f"Risk Band      : {verdict['risk'].upper()}",
            f"Margin         : {verdict['confidence']:.1f}% (2*|p-0.5|, not a calibrated probability)",
            f"Decision bands : <{C.VERDICT_THRESHOLDS['human_max']:.2f} likely human · "
            f"{C.VERDICT_THRESHOLDS['human_max']:.2f}-{C.VERDICT_THRESHOLDS['ai_min']:.2f} mixed / uncertain · "
            f">={C.VERDICT_THRESHOLDS['ai_min']:.2f} high AI probability",
            "",
            "MODEL CONSENSUS",
            "-" * 78,
            *agreement_lines,
            f"{'Model':<26}{'AI prob':>9}{'Accuracy':>10}{'F1':>8}{'ROC-AUC':>9}",
        ]
        for m in result["models"]:
            lines.append(
                f"{m['short']:<26}{m['ai_probability'] * 100:>8.2f}%"
                f"{(m['accuracy'] or 0) * 100:>9.2f}%{(m['f1'] or 0):>8.3f}{(m['roc_auc'] or 0):>9.3f}"
            )
        lines += [
            "",
            "TOP FEATURE DRIVERS",
            "-" * 78,
        ]
        for d in result["top_drivers"]:
            lines.append(
                f"  {d['feature']:<32} value={d['value']:<10.3f} "
                f"human={d['human_mean']:<8.3f} ai={d['ai_mean']:<8.3f} ({d['direction'].upper()} signal)"
            )
        tells = result.get("tells") or []
        if tells:
            lines += [
                "",
                "SURFACE TELLS (counted evidence, never a verdict)",
                "-" * 78,
            ]
            for t in tells:
                lines.append(f"  [{t['kind']:<8}] {t['label']:<34} x{t['count']}")
                if t.get("examples"):
                    lines.append(f"             {', '.join(t['examples'][:3])}")
        comp = result.get("compression") or {}
        forensic = result.get("forensics") or {}
        punct = forensic.get("punctuation") or {}
        drift = forensic.get("drift") or {}
        if punct.get("available") or drift.get("available"):
            lines += [
                "",
                "ADVANCED TEXT SIGNALS (character + discourse, not scored)",
                "-" * 78,
            ]
            if punct.get("available"):
                lines.append(
                    f"  punctuation {punct['marks']} marks · {punct['punct_per_100_words']}/100 words"
                    f" · 3-mark entropy {punct['punct_ngram_entropy']:.2f}"
                    f" · reuse {punct['punct_ngram_reuse']:.2f}"
                )
                lines.append(
                    f"  transport   zero-width {punct['zero_width']} · nbsp {punct['nbsp']}"
                    f" · smart quotes {punct['smart_quotes']} vs straight {punct['straight_quotes']}"
                    f" · double spaces {punct['double_spaces']}"
                )
            if drift.get("available"):
                lines.append(
                    f"  drift       adjacent cosine mean {drift['mean_cosine']:.3f}"
                    f" · spread {drift['stdev_cosine']:.3f} · range {drift['range_cosine']:.3f}"
                    f" · jump rate {drift['jump_rate']:.2f}"
                )
            lines.append("  Readings only: the calibration in README §10 shows they add nothing to the score.")
        formulaic_readings = result.get("formulaic") or {}
        if formulaic_readings.get("words"):
            preamble = formulaic_readings["preamble"]
            headers = formulaic_readings["headers"]
            numbered = formulaic_readings["numbered"]
            starters = formulaic_readings["starters"]
            shape = formulaic_readings["shape"]
            rhythm = formulaic_readings["rhythm"]
            script = formulaic_readings["script"]
            top = (starters.get("top") or [{}])[0]
            lines += [
                "",
                "FORMULAIC STRUCTURE (measured floor, not a style score)",
                "-" * 78,
                f"  preamble    {preamble['count']} hit(s)"
                + (f" · {', '.join(preamble['examples'])}" if preamble.get("examples") else ""),
                f"  headers     {headers['count']}"
                + (f" · {', '.join(headers['labels'])}" if headers.get("labels") else ""),
                f"  numbered    {numbered['lines']}/{numbered['content_lines']} lines"
                f" ({numbered['ratio'] * 100:.1f}%) · consecutive run {numbered['run_length']}",
                f"  starters    {starters['repeated']}/{starters['sentences']} sentences"
                f" ({starters['ratio'] * 100:.1f}%)"
                + (f" · top \"{top['key']}\" x{top['count']}" if top.get("key") else ""),
                f"  shape       {shape['short_sentence_ratio'] * 100:.1f}% short sentences"
                f" · {shape['one_line_ratio'] * 100:.1f}% one-line paragraphs",
                f"  rhythm      std {rhythm['raw']['std']} raw -> {rhythm['normalised']['std']} "
                f"with line markers removed (delta {rhythm['delta']['std']:+.3f})",
                f"  script      mixed-script tail {'yes' if script['mixed_script_tail'] else 'no'}"
                f" · {script['non_latin_chars']} non-Latin char(s) · {script['emoji']} emoji"
                " (displayed, not scored)",
            ]
            if formulaic_readings.get("gate"):
                lines.append(
                    f"  gate        {', '.join(formulaic_readings['reasons'])}"
                    f" · floor {formulaic_readings['floor']:.2f}"
                    f" · structural score {formulaic_readings['score']:.2f}"
                )
            else:
                lines.append("  gate        not fired: no chat wrapper and no numbered-list + repeated-starter pair.")
        code_readings = result.get("code_signals") or {}
        if code_readings:
            imports = code_readings.get("imports") or {}
            guards = code_readings.get("guards") or {}
            scaffold = code_readings.get("scaffolding") or {}
            lines += [
                "",
                "CODE STRUCTURE (not scored)",
                "-" * 78,
                f"  imports     {imports.get('import_count', 0)} in {imports.get('import_blocks', 0)} block(s)"
                f" · sorted ratio {imports.get('import_sorted_ratio') if imports.get('import_sorted_ratio') is not None else '—'}"
                f" · after first code {imports.get('imports_after_code', 0)}",
                f"  guards      {guards.get('guard_count', 0)} total"
                f" · {guards.get('guard_per_100_lines', 0)}/100 lines"
                f" · {guards.get('raise_count', 0)} raise/throw"
                f" · {guards.get('isinstance_count', 0)} isinstance",
                f"  scaffolding {scaffold.get('docstring_count', 0)} docstring(s)"
                f" · {scaffold.get('type_hint_count', 0)} type hint(s)"
                f" · main guard {scaffold.get('main_guard', 0)}"
                f" · debug comments {scaffold.get('debug_comment_count', 0)}"
                f" · commented-out {scaffold.get('commented_code_lines', 0)}",
                "  Readings only: the held-out code split shows no single reading above noise (README §10).",
            ]
        provenance = result.get("provenance") or {}
        if norm.get("changed"):
            lines += [
                "",
                "PRE-SCORING NORMALIZATION (submission SHA-256 unchanged)",
                "-" * 78,
                f"  removed     {norm.get('removed_count', 0)} char(s)"
                f" · zero-width {norm_families.get('zero_width', 0)}"
                f" · bidi {norm_families.get('bidi_control', 0)}"
                f" · soft hyphen {norm_families.get('soft_hyphen', 0)}",
                f"  replaced    {norm.get('replaced_count', 0)} char(s)"
                f" · homoglyph {norm_families.get('homoglyph', 0)}"
                f" · narrow space {norm_families.get('narrow_space', 0)}"
                f" · exotic space {norm_families.get('exotic_space', 0)}",
                f"  offsets     {norm.get('offsets_total', 0)} change(s) recorded"
                + (" (first 200 in JSON offsets)" if norm.get("offsets_truncated") else "")
                + f" · length {norm.get('original_length', 0)} -> {norm.get('normalized_length', 0)}",
                "  " + str(norm.get("note", "")),
            ]
        if provenance.get("available"):
            classes = provenance["classes"]
            lines += [
                "",
                "INVISIBLE CHARACTER INVENTORY (exact count, never scored)",
                "-" * 78,
                f"  total       {provenance['total']} character(s) · verdict"
                f" {provenance['verdict'].upper()}"
                f" · inline zero-width {provenance['inline_zero_width']}"
                f" · bidi without RTL {provenance['bidi_without_rtl']}",
                f"  classes     zero-width {classes['zero_width']}"
                f" · bidi {classes['bidi_control']}"
                f" · narrow space {classes['narrow_space']}"
                f" · exotic space {classes['exotic_space']}"
                f" · soft hyphen {classes['soft_hyphen']}",
            ]
            for row in provenance["codepoints"][:8]:
                lines.append(
                    f"  {row['code']}  {row['name']:<36} x{row['count']}"
                    f"  at char {row['first_index']}"
                )
            for context in provenance["contexts"][:2]:
                lines.append(f"  context     {context}")
            lines.append("  " + provenance["note"])
        if comp.get("available"):
            lines += [
                "",
                "COMPRESSION / ENTROPY (zero-shot reading, not scored)",
                "-" * 78,
                f"  zlib ratio {comp['zlib_ratio']:.4f} · {comp['saved_percent']:.1f}% of bytes redundant"
                f" · entropy {comp['entropy_bits_per_byte']:.4f} bits/byte",
                f"  gzip {comp['gzip_ratio']:.4f} · zlib-9 {comp['zlib_ratio_level9']:.4f}"
                f" · first {comp['zlib_prefix_chars']} chars {comp['zlib_prefix_ratio']}"
                f" · {comp['compressed_bytes_per_100_words']} compressed bytes/100 words",
                "  Reading only: the calibration in README §10 shows how little it separates.",
            ]
        lines += [
            "",
            "SENTENCE / LINE ATTRIBUTION",
            "-" * 78,
            f"{result['segment_summary']['ai_high']} high-risk, "
            f"{result['segment_summary']['ai_medium']} medium-risk, "
            f"{result['segment_summary']['human_safe']} clean of {result['segment_summary']['total']} segments",
        ]
        for seg in result["segments"][:20]:
            if seg["label"] == "human-safe":
                continue
            preview = seg["text"][:96].replace("\n", " ")
            lines.append(f"  [{seg['ai_probability'] * 100:5.1f}%] {preview}")
            if seg["reason"]:
                lines.append(f"           -> {seg['reason']}")
        lines += [
            "",
            "STATISTICAL FOOTER",
            "-" * 78,
            f"Characters {result['telemetry']['chars']:,} | Words {result['telemetry']['words']:,} | "
            f"Segments {result['telemetry']['sentences']} | Feature dim {result['telemetry']['feature_dim']}",
            f"Training data {result['model_context']['training_rows']:,} rows per modality, "
            f"trained {result['model_context']['trained_at']}",
            *coach_lines,
            "",
            "DISCLAIMER: this is a probabilistic signal, not proof of misconduct.",
            "It must be combined with a human review before any academic action.",
            "=" * 78,
        ]
        return "\n".join(lines)

    @staticmethod
    def report_csv(result: dict) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["section", "key", "value"])
        writer.writerow(["meta", "submission_id", result["submission_id"]])
        writer.writerow(["meta", "timestamp", result["timestamp"]])
        writer.writerow(["meta", "sha256", result["sha256"]])
        writer.writerow(["meta", "sha256_normalized", result.get("sha256_normalized", "")])
        writer.writerow(["meta", "mode", result["mode"]])
        norm = result.get("normalization") or {}
        normalizer_families = norm.get("families") or {}
        writer.writerow(["normalization", "changed", bool(norm.get("changed"))])
        writer.writerow(["normalization", "removed_count", norm.get("removed_count", 0)])
        writer.writerow(["normalization", "replaced_count", norm.get("replaced_count", 0)])
        for family in ("zero_width", "bidi_control", "soft_hyphen",
                       "homoglyph", "narrow_space", "exotic_space"):
            writer.writerow(["normalization", f"family.{family}", normalizer_families.get(family, 0)])
        writer.writerow(["verdict", "label", result["verdict"]["label"]])
        writer.writerow(["verdict", "ai_probability", f"{result['verdict']['ai_probability']:.4f}"])
        writer.writerow(["verdict", "model_probability",
                         f"{result['verdict'].get('model_probability', result['verdict']['ai_probability']):.4f}"])
        relief = result["verdict"].get("human_relief") or {}
        writer.writerow(["verdict", "human_relief_points", f"{relief.get('applied_points', 0):.2f}"])
        writer.writerow(["verdict", "human_relief_hits", relief.get("hits", 0)])
        writer.writerow(["verdict", "pre_override_probability",
                         f"{result['verdict'].get('pre_override_probability', result['verdict']['ai_probability']):.4f}"])
        formulaic = result["verdict"].get("formulaic") or {}
        writer.writerow(["verdict", "formulaic_gate", bool(formulaic.get("gate"))])
        writer.writerow(["verdict", "formulaic_reasons", ",".join(formulaic.get("reasons") or [])])
        writer.writerow(["verdict", "formulaic_floor", formulaic.get("floor")])
        writer.writerow(["verdict", "report_percent",
                         "" if result["verdict"].get("report_percent") is None else f"{result['verdict']['report_percent']:.2f}"])
        writer.writerow(["verdict", "band", result["verdict"].get("band", "")])
        writer.writerow(["verdict", "reliable", bool(result["verdict"].get("reliable", True))])
        writer.writerow(["verdict", "words", result["verdict"].get("words", result["telemetry"]["words"])])
        writer.writerow(["verdict", "risk", result["verdict"]["risk"]])
        writer.writerow(["verdict", "confidence_kind", result["verdict"].get("confidence_kind", "margin")])
        writer.writerow(["verdict", "margin", result["verdict"].get("confidence")])
        agreement = result["verdict"].get("model_agreement") or {}
        writer.writerow(["verdict", "agreement.available", bool(agreement.get("available"))])
        writer.writerow(["verdict", "agreement.votes_ai", agreement.get("votes_ai", 0)])
        writer.writerow(["verdict", "agreement.votes_human", agreement.get("votes_human", 0)])
        writer.writerow(["verdict", "agreement.disagree", bool(agreement.get("disagree"))])
        writer.writerow(["verdict", "band_override", result["verdict"].get("band_override") or ""])
        for m in result["models"]:
            writer.writerow(["model", m["short"], f"{m['ai_probability']:.4f}"])
            writer.writerow(["model_metrics", m["short"], f"acc={m['accuracy']} f1={m['f1']} auc={m['roc_auc']}"])
        for d in result["top_drivers"]:
            writer.writerow(["driver", d["feature"], f"value={d['value']} share={d['share']}"])
        writer.writerow(["segments", "ai_high", result["segment_summary"]["ai_high"]])
        writer.writerow(["segments", "ai_medium", result["segment_summary"]["ai_medium"]])
        writer.writerow(["segments", "human_safe", result["segment_summary"]["human_safe"]])
        writer.writerow(["segments", "prose", result["segment_summary"].get("prose", "")])
        writer.writerow(["segments", "non_prose", result["segment_summary"].get("non_prose", "")])
        writer.writerow(["segments", "flagged_prose", result["segment_summary"].get("flagged_prose", "")])
        writer.writerow(["segments", "flagged_percent", result["segment_summary"].get("flagged_percent", "")])
        for seg in result["segments"]:
            writer.writerow(["segment", seg["index"],
                             f"{seg['ai_probability']:.4f} | {seg['label']} | "
                             f"{'prose' if seg.get('is_prose', True) else 'non-prose'} | {seg['reason']}"])
        for t in result.get("tells") or []:
            writer.writerow(["tell", f"{t['kind']}:{t['label']}",
                             f"count={t['count']} | {', '.join(t.get('examples', [])[:3])}"])
        forensic = result.get("forensics") or {}
        punct = forensic.get("punctuation") or {}
        drift = forensic.get("drift") or {}
        if punct.get("available"):
            for key in ("marks", "punct_per_100_words", "punct_entropy",
                        "punct_ngram_entropy", "punct_ngram_reuse", "comma_per_100",
                        "dash_per_100", "smart_quotes", "straight_quotes",
                        "zero_width", "nbsp", "double_spaces"):
                writer.writerow(["forensics", f"punct.{key}", punct.get(key)])
        if drift.get("available"):
            for key in ("mean_cosine", "stdev_cosine", "range_cosine",
                        "jump_rate", "smooth_rate", "flatness"):
                writer.writerow(["forensics", f"drift.{key}", drift.get(key)])
        code_readings = result.get("code_signals") or {}
        if code_readings:
            imports = code_readings.get("imports") or {}
            guards = code_readings.get("guards") or {}
            scaffold = code_readings.get("scaffolding") or {}
            for family, block in (("imports", imports), ("guards", guards),
                                  ("scaffolding", scaffold)):
                for key, value in block.items():
                    if isinstance(value, (int, float, bool)) and not isinstance(value, str):
                        writer.writerow(["code_signals", f"{family}.{key}", value])
        formulaic_readings = result.get("formulaic") or {}
        if formulaic_readings:
            writer.writerow(["formulaic", "score", formulaic_readings.get("score")])
            writer.writerow(["formulaic", "preamble.count", formulaic_readings["preamble"]["count"]])
            writer.writerow(["formulaic", "headers.count", formulaic_readings["headers"]["count"]])
            writer.writerow(["formulaic", "numbered.ratio", formulaic_readings["numbered"]["ratio"]])
            writer.writerow(["formulaic", "numbered.run_ratio", formulaic_readings["numbered"]["run_ratio"]])
            writer.writerow(["formulaic", "starters.ratio", formulaic_readings["starters"]["ratio"]])
            writer.writerow(["formulaic", "shape.short_sentence_ratio",
                             formulaic_readings["shape"]["short_sentence_ratio"]])
            writer.writerow(["formulaic", "rhythm.std_raw", formulaic_readings["rhythm"]["raw"]["std"]])
            writer.writerow(["formulaic", "rhythm.std_normalised",
                             formulaic_readings["rhythm"]["normalised"]["std"]])
            writer.writerow(["formulaic", "script.mixed_tail",
                             formulaic_readings["script"]["mixed_script_tail"]])
        provenance = result.get("provenance") or {}
        if provenance.get("available"):
            writer.writerow(["provenance", "total", provenance["total"]])
            writer.writerow(["provenance", "verdict", provenance["verdict"]])
            writer.writerow(["provenance", "inline_zero_width", provenance["inline_zero_width"]])
            writer.writerow(["provenance", "bidi_without_rtl", provenance["bidi_without_rtl"]])
            for family, count in provenance["classes"].items():
                writer.writerow(["provenance", f"class.{family}", count])
            writer.writerow(["provenance", "codepoints",
                             ",".join(row["code"] for row in provenance["codepoints"])])
        comp = result.get("compression") or {}
        if comp.get("available"):
            for key in ("zlib_ratio", "gzip_ratio", "zlib_ratio_level9",
                        "zlib_prefix_ratio", "entropy_bits_per_byte",
                        "compressed_bytes_per_100_words", "saved_percent"):
                writer.writerow(["compression", key, comp.get(key)])
        coach = result.get("coach") or {}
        if coach:
            writer.writerow(["coach", "note", coach.get("note", "")])
            writer.writerow(["coach", "disclaimer", coach.get("disclaimer", "")])
            writer.writerow(["coach", "score_independent", bool(coach.get("score_independent"))])
            writer.writerow(["coach", "count", coach.get("count", 0)])
            for item in coach.get("flagged_sentences") or []:
                writer.writerow(["coach_sentence", item.get("index"),
                                 f"{item.get('ai_probability')} | {item.get('text')}"])
                for tell in item.get("tells") or []:
                    writer.writerow(["coach_tell", tell.get("key"),
                                     f"count={tell.get('count')} | {', '.join(tell.get('examples') or [])}"])
                for hint in item.get("hints") or []:
                    writer.writerow(["coach_hint", item.get("index"), hint])
                for edit in item.get("suggested_edits") or []:
                    diff = edit.get("anchor_diff") or {}
                    writer.writerow(["coach_edit", edit.get("label"),
                                     f"revised={edit.get('revised')} | anchors_ok={bool(diff.get('ok'))} | "
                                     + "; ".join(diff.get("warnings") or [])])
        return buf.getvalue()


# ---------------------------------------------------------------------- CLI helper
def _demo_text(kind: str) -> tuple[str, str]:
    demo_dir = C.ROOT / "data" / "samples"
    name = {
        "essay": "sample_essay.txt",
        "code": "sample_code.py",
        "ai-essay": "sample_essay_ai.txt",
        "ai-code": "sample_code_ai.py",
    }[kind]
    path = demo_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Demo sample missing: {path}")
    mode = "code" if "code" in kind else "essay"
    return path.read_text(encoding="utf-8"), mode


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyse a submission with the trained models")
    ap.add_argument("--text", help="raw submission text")
    ap.add_argument("--file", help="path to a .txt/.pdf/.docx/.py/.java/.cpp file")
    ap.add_argument("--demo", choices=["essay", "code", "ai-essay", "ai-code"])
    ap.add_argument("--mode", default="auto", choices=["auto", "essay", "code"])
    ap.add_argument("--json", action="store_true", help="print the full JSON payload")
    ap.add_argument("--report", help="write a .txt forensic report to this path")
    args = ap.parse_args()

    analyzer = Analyzer().load()
    if not analyzer.ready:
        print("Models not loaded:", "; ".join(analyzer.load_errors), file=sys.stderr)
        sys.exit(1)

    filename = None
    if args.file:
        parsed = extract_text_from_path(args.file)
        text = parsed["text"]
        filename = parsed["filename"]
    elif args.text:
        text = args.text
    elif args.demo:
        text, _ = _demo_text(args.demo)
    else:
        ap.error("provide --text, --file or --demo")

    result = analyzer.analyze(text, mode=args.mode, filename=filename)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(Analyzer.report_text(result))

    if args.report:
        Path(args.report).write_text(Analyzer.report_text(result), encoding="utf-8")
        print(f"report written to {args.report}", file=sys.stderr)


if __name__ == "__main__":
    main()
