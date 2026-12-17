"""Deterministic, conservative edits for AI-sounding prose.

The passes never invent facts. They normalise punctuation (curly quotes, em
dashes, semicolons), delete or swap stock phrases and words, and optionally
add contractions. The pipeline runs a fact-anchor guard after every rewrite;
this module only reports what it changed.

Options (all keyword-free, passed as a dict)::

    {
      "hard_rules": True,        # quotes, em-dash cap, semicolons
      "phrase_swaps": True,      # "in order to" -> "to", deletions
      "word_swaps": True,        # "utilize" -> "use"
      "contractions": True,      # "it is" -> "it's"
      "swap_level": "all",       # "all" uses every swap; "banned" only flagged words
      "keep_terms": (),          # terms never to touch (names, jargon)
      "em_dash_per_words": 300,  # harshaneel hard rule: <=1 per 300 words
    }
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .lexicon import banned_terms, load_lexicon, load_swaps

DEFAULT_OPTIONS: Dict[str, Any] = {
    "hard_rules": True,
    "phrase_swaps": True,
    "word_swaps": True,
    "contractions": True,
    "swap_level": "all",
    "keep_terms": (),
    "em_dash_per_words": 300,
}

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENTENCE_START_RE = re.compile(r"(^|[.!?]\s+)([a-z])", re.MULTILINE)
_INNER_SPACE_RE = re.compile(r"(?<=\S)[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([.,;:!?])")
_QUOTE_TABLE = {ord("\u2018"): "'", ord("\u2019"): "'", ord("\u201c"): '"', ord("\u201d"): '"'}


def _match_case(source: str, replacement: str) -> str:
    """Copy the casing of ``source`` onto ``replacement`` (first char or all caps)."""
    if not replacement:
        return replacement
    if len(source) > 1 and source.isupper():
        return replacement.upper()
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def _phrase_regex(phrase: str) -> "re.Pattern[str]":
    parts = [re.escape(part) for part in phrase.split()]
    body = r"[ \t]+".join(parts)
    return re.compile(r"(?<![A-Za-z0-9])" + body + r"(?![A-Za-z0-9])", re.IGNORECASE)


def straighten_quotes(text: str) -> str:
    return text.translate(_QUOTE_TABLE)


def apply_em_dash_rule(text: str, per_words: int = 300) -> Tuple[str, int]:
    """Keep at most one em dash per ``per_words`` words (zero under that many)."""
    words = len(_WORD_RE.findall(text or ""))
    allowed = words // int(per_words) if per_words else 0
    pattern = re.compile(r" ?\u2014 ?")
    pieces: List[str] = []
    pos = 0
    seen = 0
    removed = 0
    for match in pattern.finditer(text or ""):
        pieces.append(text[pos:match.start()])
        if seen < allowed:
            pieces.append(match.group(0))
        else:
            pieces.append(", ")
            removed += 1
        seen += 1
        pos = match.end()
    pieces.append((text or "")[pos:])
    return "".join(pieces), removed


def apply_semicolon_rule(text: str) -> Tuple[str, int]:
    """Turn ``a; b`` into ``a. B``."""

    def replace(match: "re.Match[str]") -> str:
        nxt = match.group(1) or ""
        return ". " + nxt.upper()

    return re.subn(r";\s*([a-z])?", replace, text or "")


def _apply_mapping(
    text: str,
    mapping: Dict[str, str],
    keep_terms: Sequence[str] = (),
) -> Tuple[str, int]:
    keep = {str(term).lower() for term in keep_terms}
    count = 0
    for phrase in sorted(mapping, key=len, reverse=True):
        if phrase.lower() in keep:
            continue
        replacement = mapping[phrase]
        rx = _phrase_regex(phrase)

        def replace(match: "re.Match[str]", replacement: str = replacement) -> str:
            return _match_case(match.group(0), replacement)

        text, hits = rx.subn(replace, text)
        count += hits
    return text, count


def apply_swaps(
    text: str,
    swaps: Optional[Dict[str, Any]] = None,
    keep_terms: Sequence[str] = (),
    swap_level: str = "all",
) -> Tuple[str, int]:
    """Apply phrase swaps then word swaps. Returns ``(text, edits)``."""
    data = swaps or load_swaps()
    edits = 0
    text, n = _apply_mapping(text, data.get("phrase_swaps", {}), keep_terms)
    edits += n
    words = data.get("word_swaps", {})
    if swap_level == "banned":
        banned = {term.lower() for _, term, _ in banned_terms()}
        words = {k: v for k, v in words.items() if k.lower() in banned}
    text, n = _apply_mapping(text, words, keep_terms)
    edits += n
    return text, edits


def apply_contractions(
    text: str, lexicon: Optional[Dict[str, Any]] = None, keep_terms: Sequence[str] = ()
) -> Tuple[str, int]:
    lex = lexicon or load_lexicon()
    return _apply_mapping(text, lex.get("contractions", {}), keep_terms)


def _capitalize_sentences(text: str) -> str:
    return _SENTENCE_START_RE.sub(lambda m: m.group(1) + m.group(2).upper(), text)


def _tidy(text: str) -> str:
    text = _INNER_SPACE_RE.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return text.strip()


def humanize_locally(
    text: str,
    options: Optional[Dict[str, Any]] = None,
    lexicon: Optional[Dict[str, Any]] = None,
    swaps: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the deterministic pass chain and return ``{text, changed, changes, options}``.

    ``changes`` is a list of ``{"pass", ...counts}`` records; it is an edit
    summary, not proof that anything "passes".
    """
    opts: Dict[str, Any] = dict(DEFAULT_OPTIONS)
    if options:
        opts.update(options)
    lex = lexicon or load_lexicon()
    sw = swaps or load_swaps()
    original = text or ""
    out = original
    changes: List[Dict[str, Any]] = []
    keep = tuple(opts.get("keep_terms") or ())

    if opts.get("hard_rules", True):
        before = out
        if any(ch in out for ch in "\u2018\u2019\u201c\u201d"):
            out = straighten_quotes(out)
            changes.append({"pass": "quotes", "edits": sum(before.count(c) for c in "\u2018\u2019\u201c\u201d")})
        out, em_removed = apply_em_dash_rule(out, int(opts.get("em_dash_per_words", 300)))
        if em_removed:
            changes.append({"pass": "em_dash", "removed": em_removed})
        out, semis = apply_semicolon_rule(out)
        if semis:
            changes.append({"pass": "semicolon", "edits": semis})

    if opts.get("phrase_swaps", True):
        out, n = _apply_mapping(out, sw.get("phrase_swaps", {}), keep)
        if n:
            changes.append({"pass": "phrase_swaps", "edits": n})

    if opts.get("word_swaps", True):
        words = sw.get("word_swaps", {})
        if str(opts.get("swap_level", "all")) == "banned":
            banned = {term.lower() for _, term, _ in banned_terms()}
            words = {k: v for k, v in words.items() if k.lower() in banned}
        out, n = _apply_mapping(out, words, keep)
        if n:
            changes.append({"pass": "word_swaps", "edits": n})

    if opts.get("contractions", True):
        out, n = apply_contractions(out, lex, keep)
        if n:
            changes.append({"pass": "contractions", "edits": n})

    out = _tidy(out)
    out = _capitalize_sentences(out)
    if original.endswith("\n") and not out.endswith("\n"):
        out += "\n"
    return {
        "text": out,
        "changed": out != original,
        "changes": changes,
        "options": opts,
    }
