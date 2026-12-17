"""Report-parity layer: prose units, windowed sentence scores and the 20% rule.

Implements Phase 1 of `docs/turnitin-parity-guide.md` §5 as **Option A**: the
single-sentence logistic scores that already exist are averaged over a +-3
prose-sentence window and then logit-shifted so the mean prose logit equals the
document logit (see `src/predict.py::_segment_scores`). No classifier is
retrained here. The smoothed score is a local average of the same dense-head
logits, not a separately trained window model — the docs and
`models/segment_report.json` record which option shipped.

Three things live here:

  * `segment_units(text)` — line-aware splitting that keeps markdown bullets,
    headings, tables, quotes, fences and HTML lines out of the prose pool, then
    splits the remaining paragraphs into sentences with `split_sentences`.
  * `is_prose(sentence)` — the per-sentence filter from guide §5.4: fewer than
    five ASCII words, inline code or two object-literal braces disqualifies a
    sentence from the denominator.
  * `document_rule(flagged, prose)` — the 20% rule: a numeric report percent
    only when at least 20% of prose sentences are flagged at `SEGMENT_FLAG_AT`
    (0.80); below that the band is `inconclusive` and the percent renders `*%`.
"""
from __future__ import annotations

import re

from src import config as C
from src.essay_features import WORD_RE, split_sentences

FENCE_RE = re.compile(r"^\s*```")
BULLET_RE = re.compile(r"^\s{0,8}(?:[-*+\u2022\u00b7])\s+(?=\S)")
NUMBERED_RE = re.compile(r"^\s{0,8}\d{1,3}[.)\]:]\s+(?=\S)")
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+")
TABLE_RE = re.compile(r"^\s*\|")
QUOTE_RE = re.compile(r"^\s*>")
HTML_RE = re.compile(r"^\s*<[a-zA-Z][^>]*>")
# The same shape the guide's §5.4 regex describes, applied to a whole sentence.
SKIP_SENTENCE = re.compile(
    r"^\s{0,8}(?:[-*+\u2022\u00b7]\s+|\d{1,3}[.)\]:]\s+|#{1,6}\s+|\||>|```|<[a-zA-Z][^>]*>)"
)


def is_prose(sentence: str) -> bool:
    """True only when the sentence belongs in the prose denominator (guide §5.4)."""
    sentence = sentence or ""
    if not sentence.strip():
        return False
    if SKIP_SENTENCE.match(sentence):
        return False
    if len(WORD_RE.findall(sentence)) < 5:
        return False
    if sentence.count("`") >= 2 or sentence.count("{") >= 2:
        return False
    return True


def _block_kind(stripped: str) -> str | None:
    if FENCE_RE.match(stripped):
        return "fence"
    if BULLET_RE.match(stripped):
        return "bullet"
    if NUMBERED_RE.match(stripped):
        return "list_item"
    if HEADING_RE.match(stripped):
        return "heading"
    if TABLE_RE.match(stripped):
        return "table"
    if QUOTE_RE.match(stripped):
        return "quote"
    if HTML_RE.match(stripped):
        return "html"
    return None


def segment_units(text: str) -> list[dict]:
    """Split raw text into display units with a prose/non-prose flag.

    Block lines (bullets, numbered items, headings, table rows, quotes, code
    fences and HTML) each become one non-prose unit of their own, so a markdown
    document with N bullets has `total - prose == N` (when each bullet is one
    line). Everything else is buffered per paragraph and split into sentences;
    each sentence is then judged by `is_prose`.
    """
    units: list[dict] = []
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        if not buffer:
            return
        paragraph = " ".join(buffer)
        buffer.clear()
        for sentence in split_sentences(paragraph):
            units.append(
                {
                    "text": sentence,
                    "kind": "sentence",
                    "is_prose": is_prose(sentence),
                }
            )

    for raw_line in (text or "").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            flush()
            continue
        if FENCE_RE.match(stripped):
            flush()
            in_fence = not in_fence
            units.append({"text": stripped, "kind": "fence", "is_prose": False})
            continue
        if in_fence:
            units.append({"text": stripped, "kind": "code", "is_prose": False})
            continue
        kind = _block_kind(stripped)
        if kind is not None:
            flush()
            units.append({"text": stripped, "kind": kind, "is_prose": False})
            continue
        buffer.append(stripped)
    flush()
    return units


def smooth_window_probs(
    probs: list[float],
    prose_flags: list[bool],
    half_window: int = C.SEGMENT_WINDOW,
) -> list[float]:
    """Sentence prob = mean of the prose sentence probabilities in its window.

    Only prose units participate; non-prose units are passed through untouched
    (the caller replaces them with the document probability). Window is
    `half_window` prose sentences either side, inclusive of the sentence itself.
    """
    if len(probs) != len(prose_flags):
        raise ValueError("probs and prose_flags must have the same length")
    smoothed = [float(p) for p in probs]
    prose_idx = [i for i, ok in enumerate(prose_flags) if ok]
    if not prose_idx:
        return smoothed
    for pos, i in enumerate(prose_idx):
        lo = max(0, pos - half_window)
        hi = min(len(prose_idx), pos + half_window + 1)
        window = [float(probs[j]) for j in prose_idx[lo:hi]]
        smoothed[i] = sum(window) / len(window)
    return smoothed


def document_rule(flagged: int, prose: int, flag_at: float | None = None,
                  rule: float | None = None) -> dict:
    """Apply the 20% document rule to the flagged / prose counts."""
    flag_at = C.SEGMENT_FLAG_AT if flag_at is None else flag_at
    rule = C.SEGMENT_DOC_RULE if rule is None else rule
    if prose <= 0:
        return {
            "flagged_prose": 0,
            "prose": 0,
            "flagged_percent": None,
            "report_percent": None,
            "band": "inconclusive",
            "flag_at": flag_at,
            "doc_rule_percent": round(rule * 100, 2),
        }
    pct = round(100.0 * flagged / prose, 2)
    numeric = pct >= rule * 100 - 1e-9
    return {
        "flagged_prose": int(flagged),
        "prose": int(prose),
        "flagged_percent": pct,
        "report_percent": pct if numeric else None,
        "band": "ai" if numeric else "inconclusive",
        "flag_at": flag_at,
        "doc_rule_percent": round(rule * 100, 2),
    }


def summarise(segments: list[dict], flag_at: float | None = None,
              rule: float | None = None) -> dict:
    """Segment-level report counts for already-scored segments."""
    flag_at = C.SEGMENT_FLAG_AT if flag_at is None else flag_at
    prose_segments = [s for s in segments if s.get("is_prose")]
    flagged = [s for s in prose_segments if float(s.get("ai_probability", 0.0)) >= flag_at - 1e-9]
    out = document_rule(len(flagged), len(prose_segments), flag_at=flag_at, rule=rule)
    out["total"] = len(segments)
    out["non_prose"] = len(segments) - len(prose_segments)
    return out
