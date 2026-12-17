"""Stylometric measurements the humanizer tries to move.

Burstiness definitions follow harshaneel/humanize (MIT) Lever 2 and the
humanizer-ru metrics: sentence-length variance is the signal, not "make every
sentence short". Thresholds are descriptive. None of them is a verdict.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_OPENERS_RE = re.compile(r"[a-z']+")
_HYPHEN_PAIR_RE = re.compile(r"\b[a-z]+-[a-z]+\b", re.IGNORECASE)


def words(text: str) -> List[str]:
    return _WORD_RE.findall(text or "")


def word_count(text: str) -> int:
    return len(words(text))


def split_sentences(text: str) -> List[str]:
    sentences: List[str] = []
    for block in (text or "").splitlines():
        block = block.strip()
        if not block:
            continue
        for part in _SENT_SPLIT_RE.split(block):
            part = part.strip()
            if part:
                sentences.append(part)
    return sentences


def sentence_lengths(text: str) -> List[int]:
    lengths: List[int] = []
    for sentence in split_sentences(text):
        count = word_count(sentence)
        if count:
            lengths.append(count)
    return lengths


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _stdev(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return variance ** 0.5


def burstiness(text: str) -> Dict[str, Any]:
    lengths = sentence_lengths(text)
    if not lengths:
        return {
            "sentences": 0,
            "mean": 0.0,
            "stdev": 0.0,
            "cv": 0.0,
            "shortest": 0,
            "longest": 0,
            "range": 0,
            "short_sentences": 0,
            "long_sentences": 0,
            "mid_band_share": 0.0,
        }
    mean = _mean(lengths)
    sd = _stdev(lengths)
    n = len(lengths)
    return {
        "sentences": n,
        "mean": round(mean, 2),
        "stdev": round(sd, 2),
        "cv": round(sd / mean, 3) if mean else 0.0,
        "shortest": min(lengths),
        "longest": max(lengths),
        "range": max(lengths) - min(lengths),
        "short_sentences": sum(1 for x in lengths if x <= 5),
        "long_sentences": sum(1 for x in lengths if x >= 25),
        "mid_band_share": round(sum(1 for x in lengths if 10 <= x <= 20) / n, 3),
    }


def type_token_ratio(text: str) -> float:
    tokens = [w.lower() for w in words(text)]
    if not tokens:
        return 0.0
    return round(len(set(tokens)) / len(tokens), 3)


def punctuation_profile(text: str) -> Dict[str, int]:
    text = text or ""
    return {
        "em_dash": text.count("\u2014"),
        "en_dash": text.count("\u2013"),
        "semicolon": text.count(";"),
        "curly_quotes": sum(text.count(ch) for ch in "\u2018\u2019\u201c\u201d"),
        "hyphen_pairs": len(_HYPHEN_PAIR_RE.findall(text)),
    }


def repeated_openers(text: str, n: int = 2) -> Dict[str, int]:
    counts: Counter = Counter()
    for sentence in split_sentences(text):
        tokens = _OPENERS_RE.findall(sentence.lower())
        if len(tokens) >= n:
            counts[" ".join(tokens[:n])] += 1
    return {key: value for key, value in counts.most_common(10) if value > 1}


def metrics(text: str) -> Dict[str, Any]:
    """One dict with word count, burstiness, lexical diversity, punctuation, openers."""
    return {
        "words": word_count(text),
        "burstiness": burstiness(text),
        "type_token_ratio": type_token_ratio(text),
        "punctuation": punctuation_profile(text),
        "repeated_openers": repeated_openers(text),
    }
