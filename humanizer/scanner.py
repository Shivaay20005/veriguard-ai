"""Deterministic tell scanner over the merged lexicon.

The scanner is a pattern index: it reports what fired, where, and why. It is
not a detector and the ``score`` is a heuristic density number (0-100), useful
for comparing a draft with its revision, not for accusing a writer.

Findings that overlap are collapsed to the first, longest match so one phrase
is not counted twice (for example a banned phrase that is also a regex tell).
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List

from .lexicon import banned_terms, compile_patterns

_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def _term_regex(term: str) -> "re.Pattern[str]":
    # Whole-token match so "delve" does not fire inside "delved" unless listed.
    body = r"\s+".join(re.escape(part) for part in term.split())
    return re.compile(r"(?<![A-Za-z0-9])" + body + r"(?![A-Za-z0-9])", re.IGNORECASE)


def _find_banned(text: str) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    for group, term, severity in banned_terms():
        for match in _term_regex(term).finditer(text):
            phrase = " " in term.strip()
            findings.append(
                {
                    "category": "banned_word",
                    "id": group,
                    "term": term,
                    "match": match.group(0),
                    "start": match.start(),
                    "end": match.end(),
                    "severity": severity,
                    "hint": (
                        "Stock phrase. Cut it or replace the whole phrase."
                        if phrase
                        else "Stock AI vocabulary. Prefer the plain word."
                    ),
                }
            )
    return findings


def _find_patterns(text: str) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    for pattern in compile_patterns():
        for match in pattern["rx"].finditer(text):
            if match.start() == match.end():
                continue
            findings.append(
                {
                    "category": pattern["category"],
                    "id": pattern["id"],
                    "term": pattern["id"],
                    "match": match.group(0),
                    "start": match.start(),
                    "end": match.end(),
                    "severity": pattern["severity"],
                    "hint": pattern["hint"],
                }
            )
    return findings


def _dedupe(findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    findings.sort(key=lambda f: (f["start"], -(f["end"] - f["start"]), -f["severity"]))
    kept: List[Dict[str, Any]] = []
    last_end = -1
    for finding in findings:
        if finding["start"] < last_end:
            continue
        kept.append(finding)
        last_end = finding["end"]
    return kept


def scan(text: str, max_findings: int = 300) -> Dict[str, Any]:
    """Scan ``text`` for banned vocabulary and structural tells.

    Returns a dict with the word count, per-category counts, weighted density,
    a 0-100 heuristic ``score`` and up to ``max_findings`` located findings.

    ``score``: ``min(100, weighted_hits_per_100_words * 4)``. A severity-1 tell
    counts 1, a severity-2 tell counts 2. It is a comparison aid only.
    """
    text = text or ""
    words = len(_WORD_RE.findall(text))
    findings = _dedupe(_find_banned(text) + _find_patterns(text))
    counts = Counter(f["category"] for f in findings)
    weighted = sum(f["severity"] for f in findings)
    density = (weighted / words * 100.0) if words else 0.0
    score = round(min(100.0, density * 4.0), 1)
    return {
        "words": words,
        "total": len(findings),
        "weighted": weighted,
        "per_100_words": round(density, 2),
        "score": score,
        "counts": dict(sorted(counts.items())),
        "findings": findings[: max(0, int(max_findings))],
    }


def summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """Strip the finding list, leaving the comparable numbers."""
    return {k: v for k, v in result.items() if k != "findings"}
