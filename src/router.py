"""Content router: decide whether a submission is prose (essay) or source code.

Combines three cheap experts — extension hint, syntax-pattern evidence, and
typographic statistics — into a calibrated score in [0, 1] where >0.5 means code.
Nothing is parsed into a syntax tree and no model is loaded here, so the router
works before training and on any language.
"""
from __future__ import annotations

import re
from pathlib import Path

from src.config import CODE_EXTENSIONS

# Token-level keywords are deliberately unambiguous: plain English words that are
# also reserved in some language ("for", "from", "in", "is", "new", "this", "try",
# "case", "int", "string") are left to the syntax regexes below, which require real
# code shape. Counting them here made short prose route to the code model.
CODE_KEYWORDS = {
    "def", "import", "return", "function", "const", "let", "var",
    "public", "private", "static", "void", "struct", "template", "namespace",
    "using", "include", "package", "interface", "async", "await", "lambda",
    "elif", "switch", "catch", "except", "finally", "printf",
    "#include", "console.log", "System.out", "std::", "->", "=>", "++", "--",
}

CODE_PATTERNS = [
    (re.compile(r"\bdef\s+\w+\s*\("), 3.0),
    (re.compile(r"\bclass\s+\w+\s*[\(:]"), 2.5),
    (re.compile(r"^\s*(import|from)\s+\w+", re.MULTILINE), 2.0),
    (re.compile(r"#include\s*<"), 3.5),
    (re.compile(r"\bpublic\s+(static\s+)?(void|int|class)\b"), 3.0),
    (re.compile(r"\b(function|const|let|var)\s+\w+\s*[=\(]"), 2.0),
    (re.compile(r"\b(if|for|while)\s*\([^)]*\)\s*\{"), 2.5),
    (re.compile(r"console\.log\s*\("), 2.0),
    (re.compile(r"System\.out\.print"), 2.5),
    (re.compile(r"\bstdio\.h\b"), 3.0),
    (re.compile(r"\w+\s*=\s*\[[^\]]*\]"), 0.8),
    (re.compile(r";\s*$", re.MULTILINE), 0.35),
    (re.compile(r"\{[^{}]{0,200}\}", re.DOTALL), 0.4),
    (re.compile(r"^\s{2,}\S", re.MULTILINE), 0.4),
]

PROSE_PATTERNS = [
    (re.compile(r"[.!?]\s+[A-Z]"), 0.6),
    (re.compile(r"\b(the|and|of|to|is|that|it|in|for|was|with)\b", re.IGNORECASE), 0.08),
    (re.compile(r"\b(I|we|they|you|he|she)\b"), 0.15),
]


def route(text: str, filename: str | None = None) -> dict:
    """Return {mode, code_score, confidence, signals[]} for a submission."""
    text = text or ""
    sample = text[:20_000]
    lines = sample.splitlines() or [""]
    signals: list[dict] = []
    score = 0.0

    ext = Path(filename).suffix.lower() if filename else ""
    if ext in CODE_EXTENSIONS:
        signals.append({"name": "file_extension", "detail": f"{ext} is a source file", "weight": 4.0})
        score += 4.0
    elif ext in {".txt", ".md", ".pdf", ".docx"}:
        signals.append({"name": "file_extension", "detail": f"{ext} is a document", "weight": -0.8})
        score -= 0.8

    pattern_hits = 0.0
    matched: list[str] = []
    for pattern, weight in CODE_PATTERNS:
        hits = len(pattern.findall(sample))
        if hits:
            pattern_hits += weight * min(hits, 5) ** 0.5 / 2.0
            matched.append(pattern.pattern[:28])
    if pattern_hits:
        score += pattern_hits
        signals.append(
            {
                "name": "syntax_patterns",
                "detail": f"{len(matched)} code constructs matched",
                "weight": round(pattern_hits, 2),
            }
        )

    tokens = sample.split()
    keyword_hits = sum(1 for t in tokens if t.strip("(){}[];:,") in CODE_KEYWORDS)
    if len(tokens) >= 20:
        keyword_density = keyword_hits / len(tokens)
        if keyword_density > 0.04:
            add = min(keyword_density * 40.0, 5.0)
            score += add
            signals.append(
                {
                    "name": "keyword_density",
                    "detail": f"{keyword_density:.1%} of tokens are programming keywords",
                    "weight": round(add, 2),
                }
            )

    prose_hits = 0.0
    for pattern, weight in PROSE_PATTERNS:
        prose_hits += weight * min(len(pattern.findall(sample)), 40) / 4.0
    if prose_hits:
        score -= prose_hits
        signals.append(
            {
                "name": "prose_statistics",
                "detail": f"natural-language sentence structure detected",
                "weight": round(-prose_hits, 2),
            }
        )

    # Dense prose with zero code punctuation is decisive evidence on its own;
    # without this, a short clean paragraph sits too close to the 0.5 boundary.
    sentence_ends = len(re.findall(r"[.!?](\s|$)", sample))
    if sentence_ends >= 3 and not re.search(r"[;{}]|^\s{2,}\S", sample, re.MULTILINE):
        score -= 1.2
        signals.append(
            {
                "name": "prose_dominance",
                "detail": f"{sentence_ends} sentence endings, no code punctuation",
                "weight": -1.2,
            }
        )

    brace_lines = sum(1 for ln in lines if ln.strip().endswith(("{", "}", ");", ";", "{")))
    if lines:
        ratio = brace_lines / len(lines)
        if ratio > 0.25:
            add = min(ratio * 6.0, 4.0)
            score += add
            signals.append(
                {
                    "name": "line_shape",
                    "detail": f"{ratio:.0%} of lines end in code punctuation",
                    "weight": round(add, 2),
                }
            )

    empty_line_ratio = sum(1 for ln in lines if not ln.strip()) / max(1, len(lines))
    if 0.05 < empty_line_ratio < 0.45 and len(lines) > 8:
        score += 0.4

    probability = 1.0 / (1.0 + pow(2.718281828, -score / 2.4))
    mode = "code" if probability >= 0.5 else "essay"
    confidence = abs(probability - 0.5) * 2.0

    return {
        "mode": mode,
        "code_score": round(probability, 4),
        "essay_score": round(1.0 - probability, 4),
        "confidence": round(confidence, 4),
        "signals": sorted(signals, key=lambda s: -abs(s["weight"]))[:6],
    }


def resolve_mode(text: str, requested: str = "auto", filename: str | None = None) -> dict:
    """Honour an explicit mode, otherwise route on content."""
    if requested in {"essay", "code"}:
        base = route(text, filename)
        base.update({"mode": requested, "confidence": 1.0, "forced": True})
        return base
    return route(text, filename)
