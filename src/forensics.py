"""Character-level and sentence-level readings that are not prose style.

Three families live here, all deterministic and corpus-free:

  1. punctuation skeleton — the marks a writer leaves behind once the words are
     ignored. Paraphrase tools rewrite words first and punctuation last, so the
     skeleton is a cheap place to look for residue.
  2. hidden transport characters — zero-width spaces, non-breaking spaces and
     smart quotes. These are copy-paste evidence, not authorship evidence: a
     Google Docs export leaves them too. They are reported, never scored.
  3. sentence-to-sentence semantic drift — cosine similarity between adjacent
     sentences, computed with the document's own IDF. Uniform bridges read as
     machine-smoothed; human prose usually jumps more.

Every function returns measurements. The question of whether they separate the
classes is answered in `tools/measure_forensics.py` and written to
`models/forensic_measurements.json`; nothing here decides a verdict.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from src.essay_features import split_sentences

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
PUNCT_CHARS = ",.;:!?()[]{}\"'\u2018\u2019\u201c\u201d\u2014\u2013\u2026/\\|-"
ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff\u180e"
NBSP = "\xa0\u202f\u2007"
SMART_QUOTES = "\u2018\u2019\u201c\u201d"
SMART_APOSTROPHE = "\u2019"

MIN_PUNCT_CHARS = 20
MIN_DRIFT_SENTENCES = 4
MIN_DRIFT_TOKENS = 3


def _entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if not total:
        return 0.0
    acc = 0.0
    for count in counts.values():
        p = count / total
        acc -= p * math.log2(p)
    return acc


def punctuation_metrics(text: str) -> dict:
    """Counts, densities and entropy of the marks, ignoring the words.

    Densities are per 100 words so a long essay and a short one can be compared.
    `punct_ngram_entropy` is computed over three-mark sequences: low entropy means
    the text repeats the same punctuation shapes, which is what a template does.
    """
    text = text or ""
    words = len(TOKEN_RE.findall(text))
    marks = [ch for ch in text if ch in PUNCT_CHARS]
    n_marks = len(marks)
    if n_marks < MIN_PUNCT_CHARS:
        return {
            "available": False,
            "reason": f"fewer than {MIN_PUNCT_CHARS} punctuation marks",
            "marks": n_marks,
            "words": words,
        }
    if words == 0:
        return {
            "available": False,
            "reason": "no word tokens to normalise against",
            "marks": n_marks,
            "words": 0,
        }

    per_100 = 100.0 / words
    counts = Counter(marks)
    sequence = "".join(marks)
    trigrams = Counter(sequence[i : i + 3] for i in range(max(0, len(sequence) - 2)))
    unique_tri = len(trigrams)
    repeat_rate = 1.0 - unique_tri / max(1, sum(trigrams.values()))

    straight_quotes = text.count('"') + text.count("'")
    smart_quotes = sum(text.count(ch) for ch in SMART_QUOTES)
    zero_width = sum(text.count(ch) for ch in ZERO_WIDTH)
    nbsp = sum(text.count(ch) for ch in NBSP)
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    double_spaces = len(re.findall(r"[^\S\n]{2,}", text))
    space_before_punct = len(re.findall(r"\s+[,.;:!?]", text))
    no_space_after = len(re.findall(r"[,;:][^\s\d]", text))

    return {
        "available": True,
        "words": words,
        "marks": n_marks,
        "punct_per_100_words": round(n_marks * per_100, 3),
        "punct_entropy": round(_entropy(counts), 4),
        "punct_ngram_entropy": round(_entropy(trigrams), 4),
        "punct_ngram_reuse": round(repeat_rate, 4),
        "comma_per_100": round(counts[","] * per_100, 3),
        "semicolon_per_100": round(counts[";"] * per_100, 3),
        "colon_per_100": round(counts[":"] * per_100, 3),
        "dash_per_100": round((counts["\u2014"] + counts["\u2013"] + counts["-"]) * per_100, 3),
        "paren_per_100": round((counts["("] + counts[")"]) * per_100, 3),
        "quote_per_100": round((counts['"'] + counts["'"]) * per_100, 3),
        "question_per_100": round(counts["?"] * per_100, 3),
        "exclamation_per_100": round(counts["!"] * per_100, 3),
        "ellipsis_per_100": round(counts["\u2026"] * per_100, 3),
        "straight_quotes": straight_quotes,
        "smart_quotes": smart_quotes,
        "smart_quote_share": round(smart_quotes / max(1, smart_quotes + straight_quotes), 4),
        "smart_apostrophes": text.count(SMART_APOSTROPHE),
        "zero_width": zero_width,
        "zero_width_per_10k": round(zero_width / max(1, len(text)) * 10000, 4),
        "nbsp": nbsp,
        "nbsp_per_10k": round(nbsp / max(1, len(text)) * 10000, 4),
        "non_ascii": non_ascii,
        "non_ascii_share": round(non_ascii / max(1, len(text)), 4),
        "double_spaces": double_spaces,
        "double_space_per_1000": round(double_spaces / max(1, len(text)) * 1000, 4),
        "space_before_punct": space_before_punct,
        "space_before_punct_per_1000": round(space_before_punct / max(1, len(text)) * 1000, 4),
        "no_space_after_punct": no_space_after,
        "no_space_after_punct_per_1000": round(no_space_after / max(1, len(text)) * 1000, 4),
    }


def _sentence_vectors(sentences: list[str]) -> list[dict[str, float]]:
    tokenised = []
    for sentence in sentences:
        tokens = [t.lower() for t in TOKEN_RE.findall(sentence)]
        if len(tokens) >= MIN_DRIFT_TOKENS:
            tokenised.append(tokens)
    if len(tokenised) < MIN_DRIFT_SENTENCES:
        return []

    document_frequency: Counter = Counter()
    for tokens in tokenised:
        document_frequency.update(set(tokens))
    n = len(tokenised)
    idf = {token: math.log((1 + n) / (1 + df)) + 1.0 for token, df in document_frequency.items()}

    vectors = []
    for tokens in tokenised:
        term_frequency = Counter(tokens)
        length = len(tokens)
        vector = {token: (count / length) * idf[token] for token, count in term_frequency.items()}
        norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
        vectors.append({token: value / norm for token, value in vector.items()})
    return vectors


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(token, 0.0) for token, value in a.items())


def semantic_drift(text: str) -> dict:
    """Adjacent-sentence similarity, measured inside one document.

    IDF comes from the document's own sentences, so the reading needs no corpus
    and cannot leak training statistics. `stdev` is the interesting number: a
    text that bridges every sentence with the same transition has a low spread.
    """
    sentences = split_sentences(text or "")
    vectors = _sentence_vectors(sentences)
    if not vectors:
        return {
            "available": False,
            "reason": f"fewer than {MIN_DRIFT_SENTENCES} usable sentences",
            "sentences": len(sentences),
        }
    cosines = [_cosine(vectors[i], vectors[i + 1]) for i in range(len(vectors) - 1)]
    cosines_sorted = sorted(cosines)
    n = len(cosines)
    mean = sum(cosines) / n
    variance = sum((value - mean) ** 2 for value in cosines) / n
    stdev = math.sqrt(variance)
    median = (
        cosines_sorted[n // 2]
        if n % 2
        else (cosines_sorted[n // 2 - 1] + cosines_sorted[n // 2]) / 2
    )
    return {
        "available": True,
        "sentences": len(sentences),
        "pairs": n,
        "mean_cosine": round(mean, 4),
        "stdev_cosine": round(stdev, 4),
        "median_cosine": round(median, 4),
        "min_cosine": round(min(cosines), 4),
        "max_cosine": round(max(cosines), 4),
        "range_cosine": round(max(cosines) - min(cosines), 4),
        "jump_rate": round(sum(1 for value in cosines if value < 0.20) / n, 4),
        "smooth_rate": round(sum(1 for value in cosines if value > 0.50) / n, 4),
        "flatness": round(1.0 / (1.0 + stdev), 4),
    }


def forensic_signals(text: str) -> dict:
    """Both families in one payload, so the API and the UI agree."""
    return {
        "punctuation": punctuation_metrics(text),
        "drift": semantic_drift(text),
    }


def _fmt(value: float) -> str:
    return f"{value:.3f}".rstrip("0").rstrip(".")


def forensic_tells(text: str, signals: dict | None = None) -> list[dict]:
    """Rows for the evidence panel. Only readings that exist are returned.

    `kind` is `format` for transport characters and `rhythm` for punctuation and
    drift. Neither is allowed to move a score; see `human_signals()` for the only
    signals that can.
    """
    signals = signals or forensic_signals(text)
    punct = signals["punctuation"]
    drift = signals["drift"]
    rows: list[dict] = []

    if punct.get("available"):
        if punct["zero_width"]:
            rows.append({
                "key": "zero_width", "kind": "format",
                "label": "Zero-width characters",
                "anchor": "Markup irregularities",
                "note": (
                    f"{punct['zero_width']} invisible character(s) "
                    f"({punct['zero_width_per_10k']}/10k chars). Copy-paste residue, "
                    "not authorship: document exports leave them too."
                ),
                "count": punct["zero_width"], "density": None,
                "examples": ["U+200B/U+200C/U+2060/U+FEFF"],
            })
        if punct["nbsp"]:
            rows.append({
                "key": "nbsp", "kind": "format",
                "label": "Non-breaking spaces",
                "anchor": "Markup irregularities",
                "note": (
                    f"{punct['nbsp']} non-breaking space(s). A web or chat copy often "
                    "carries these; a keyboard rarely types them."
                ),
                "count": punct["nbsp"], "density": None,
                "examples": [f"{punct['nbsp_per_10k']}/10k chars"],
            })
        if punct["smart_quotes"]:
            rows.append({
                "key": "smart_quotes", "kind": "format",
                "label": "Smart quotes",
                "anchor": "Markup irregularities",
                "note": (
                    f"{punct['smart_quotes']} curly quote(s) against "
                    f"{punct['straight_quotes']} straight. Some editors auto-curl; "
                    "a chat paste usually keeps them."
                ),
                "count": punct["smart_quotes"], "density": None,
                "examples": [f"share {punct['smart_quote_share']:.2f}"],
            })
        rows.append({
            "key": "punctuation_skeleton", "kind": "rhythm",
            "label": "Punctuation skeleton",
            "anchor": "Character-level rhythm",
            "note": (
                f"{punct['marks']} marks, {punct['punct_per_100_words']}/100 words, "
                f"3-mark entropy {punct['punct_ngram_entropy']:.2f}, reuse "
                f"{punct['punct_ngram_reuse']:.2f}. Paraphrase changes words before "
                "it changes this shape."
            ),
            "count": punct["marks"], "density": punct["punct_per_100_words"],
            "examples": [
                f"comma {punct['comma_per_100']}/100",
                f"dash {punct['dash_per_100']}/100",
                f"paren {punct['paren_per_100']}/100",
            ],
        })

    if drift.get("available"):
        rows.append({
            "key": "semantic_drift", "kind": "rhythm",
            "label": "Sentence-to-sentence drift",
            "anchor": "Discourse structure",
            "note": (
                f"Adjacent-sentence cosine mean {drift['mean_cosine']:.2f}, "
                f"spread {drift['stdev_cosine']:.2f}, range {drift['range_cosine']:.2f}. "
                "A low spread means every sentence is bridged the same way."
            ),
            "count": drift["pairs"], "density": None,
            "examples": [
                f"jump rate {drift['jump_rate']:.2f}",
                f"smooth rate {drift['smooth_rate']:.2f}",
            ],
        })
    return rows


def calibration_note() -> dict:
    """Measured verdict for these readings, read from the calibration artifact.

    Same contract as `src.compression.calibration_note`: the API and the UI quote
    the run, never a hand-typed number.
    """
    from pathlib import Path
    import json

    path = Path(__file__).resolve().parent.parent / "models" / "forensic_measurements.json"
    if not path.exists():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    signals = [row for row in data.get("signals", []) if row.get("auc") is not None]
    signals.sort(key=lambda row: -(row.get("separation") or 0.0))
    return {
        "available": True,
        "generated_at": data.get("generated_at"),
        "documents": data.get("split", {}).get("documents"),
        "top_signals": signals[:4],
        "ensemble_auc": data.get("stacked", {}).get("ensemble_auc"),
        "stacked_auc": data.get("stacked", {}).get("ensemble_plus_forensics_auc"),
        "cv_auc": data.get("stacked", {}).get("cv_auc"),
        "verdict": data.get("verdict"),
    }


def inventory() -> dict:
    """What this module measures, for the docs and the API's own description."""
    return {
        "punctuation": [
            "punct_per_100_words", "punct_entropy", "punct_ngram_entropy",
            "punct_ngram_reuse", "comma_per_100", "semicolon_per_100",
            "colon_per_100", "dash_per_100", "paren_per_100", "quote_per_100",
            "question_per_100", "exclamation_per_100", "ellipsis_per_100",
        ],
        "transport": [
            "smart_quotes", "smart_quote_share", "smart_apostrophes", "zero_width",
            "zero_width_per_10k", "nbsp", "nbsp_per_10k", "non_ascii",
            "non_ascii_share", "double_spaces", "space_before_punct",
            "no_space_after_punct",
        ],
        "drift": [
            "mean_cosine", "stdev_cosine", "median_cosine", "min_cosine",
            "max_cosine", "range_cosine", "jump_rate", "smooth_rate", "flatness",
        ],
    }
