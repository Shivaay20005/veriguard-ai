"""Student-facing Coach hints and factual-anchor checks (Phase 5).

The coach never changes the detector score. It reads the already-computed
`segments` from an analysis result, finds prose sentences flagged at 80% or
above, names the surface tells inside each sentence (using the same
`surface_tells` counters as the evidence panel), and returns 2-3 plain-language
rewrite hints. A small set of purely mechanical edits is offered as a candidate
and checked by `anchor_diff` for changed numbers, dropped citations, changed
negation and malformed formatting tokens.

Everything here is deterministic and score-independent:

    result["coach"] = coach_report(result)

`coach_report` does not import the featurizer or any model, never reads the
document probability, and only uses sentence text + segment flags that were
already present in `result`. The wording is deliberately a "pattern index, not
a probability of authorship" — the tool does not claim a rewrite will "pass".
"""
from __future__ import annotations

import re
from collections import Counter

from src.ai_tells import surface_tells

COACH_NOTE = (
    "Pattern index, not a probability of authorship. Rewrite hints are reading "
    "suggestions only; they never feed back into the detector score, and this "
    "tool does not claim a revised draft will pass any check."
)
COACH_DISCLAIMER = "Pattern index, not a probability of authorship."
FLAG_AT = 0.80
MAX_SENTENCES = 12

# Plain-language hints keyed by the surface-tell key. Every flagged sentence
# gets 2-3 concrete suggestions; human-side families are never treated as
# problems and are left out of the coach view.
HINTS: dict[str, list[str]] = {
    "ai_vocab_2023": [
        "Swap the showy word for the plain word you would say aloud (for example, 'show' instead of 'underscore').",
        "Keep it only if it is the exact word you mean; otherwise cut it.",
    ],
    "ai_vocab_2024": [
        "Use the everyday verb or noun instead of the buzzword (for example, 'use' instead of 'leverage').",
        "If the sentence still means the same without the word, delete it.",
    ],
    "ai_vocab_2025": [
        "Say plainly what is happening instead of using 'enhance', 'highlight' or 'showcase'.",
        "Name the specific effect or reader takeaway.",
    ],
    "ai_vocab_2026": [
        "Ask whether the word carries information here; if not, replace it with a simpler verb.",
        "Read the sentence aloud and use the word you would actually speak.",
    ],
    "copula_avoidance": [
        "Replace 'serves as', 'acts as' or 'represents' with plain 'is' or 'are' where that is what you mean.",
        "Put the subject and what it is in the same short clause.",
    ],
    "vague_attribution": [
        "Name the specific study, author or source, or state the point as your own view.",
        "If you cannot name the source, drop the 'experts say' style claim.",
    ],
    "formulaic_framing": [
        "Delete the opener ('It is important to note that…', 'When it comes to…') and start with the claim.",
        "Use plain 'in' or 'about' instead of 'in the realm of' or 'in today's…'.",
    ],
    "negative_parallelism": [
        "Say the positive claim directly instead of 'not only X but also Y'.",
        "If the contrast matters, name both sides with concrete details.",
    ],
    "participial_tail": [
        "Turn the closing '-ing' clause into its own sentence with a subject and verb.",
        "If the tail only adds praise ('highlighting the importance'), cut it.",
    ],
    "rule_of_three": [
        "Cut the list to the one or two items you can actually support.",
        "If all three matter, give each one its own sentence with evidence.",
        "Check whether the third item is there only for rhythm.",
    ],
    "chatbot_preamble": [
        "Remove the chat wrapper; start the essay with its own first sentence.",
        "Keep only text that belongs to the submitted draft.",
    ],
    "hedging_disclaimer": [
        "Delete the source-availability disclaimer from the essay body.",
        "If a limitation matters, state it as a normal sentence about your evidence.",
    ],
    "source_tracking": [
        "Remove the tracking parameter from the link and cite the source normally.",
        "Check that the link points to the source itself, not a chat share link.",
    ],
    "template_slot": [
        "Replace the fill-in-the-blank placeholder with your actual topic or detail.",
        "Read for any other placeholders you still need to fill in.",
    ],
    "markup": [
        "Keep essays as plain paragraphs: remove chat-style markdown marks and stray chat typography.",
        "Check that quotes and dashes are the ones you intended.",
    ],
    "zero_width": [
        "Remove the invisible zero-width characters; a clean paste should have none inside words.",
        "Paste through a plain-text editor once and re-check the fingerprint.",
    ],
    "nbsp": [
        "Replace non-breaking spaces with ordinary spaces so the sentence wraps naturally.",
        "Check that double spaces were not introduced while cleaning the paste.",
    ],
    "smart_quotes": [
        "Use straight quotes and dashes if that is your style; otherwise keep them consistent.",
        "Remember smart quotes alone are common in Word and web exports, not proof of anything.",
    ],
}
GENERIC_HINTS = [
    "Read the sentence aloud and say the same idea as if you were explaining it to a classmate.",
    "Replace an abstract noun with a concrete example, name or number you can support.",
    "Split the sentence at each new idea so each one has a clear subject and verb.",
]
DEFAULT_HINTS = GENERIC_HINTS

# Purely mechanical edits. Each candidate is always passed through anchor_diff
# before it can appear as a suggestion.
SAFE_EDITS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "remove filler opener",
        re.compile(r"^\s*(?:It is important to note that|It's important to note that|"
                   r"It is worth noting that|It's worth noting that|Notably,)\s+", re.IGNORECASE),
        "",
    ),
    ("replace 'in the realm of' with 'in'", re.compile(r"\bin the realm of\b", re.IGNORECASE), "in"),
    ("replace 'when it comes to' with 'about'", re.compile(r"\bwhen it comes to\b", re.IGNORECASE), "about"),
    ("replace \"In today's world,\" with \"Today,\"", re.compile(r"^\s*In today's world,\s*", re.IGNORECASE), "Today, "),
    ("replace 'In conclusion,' with 'In short,'", re.compile(r"^\s*In conclusion,\s*", re.IGNORECASE), "In short, "),
    ("replace 'serves as' with 'is'", re.compile(r"\bserves as\b", re.IGNORECASE), "is"),
    ("replace 'acts as' with 'is'", re.compile(r"\bacts as\b", re.IGNORECASE), "is"),
    ("replace 'stands as' with 'is'", re.compile(r"\bstands as\b", re.IGNORECASE), "is"),
]

# ---------------------------------------------------------------------------
# Factual anchors
# ---------------------------------------------------------------------------
_NUMBER_RE = re.compile(r"(?<![A-Za-z])(?:\$?\d[\d,]*(?:\.\d+)?%?)(?![A-Za-z])")
_CITATION_RES = (
    re.compile(r"\[[0-9]+\]"),
    re.compile(r"\([A-Z][A-Za-z.'-]+(?:\s+(?:et al\.?|and\s+[A-Z][A-Za-z.'-]+))?,\s*\d{4}[a-z]?\)"),
    re.compile(r"\bdoi:\S+", re.IGNORECASE),
)
_URL_RE = re.compile(r"https?://[^\s)]+")
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|none|neither|nor|without|hardly|barely|rarely|scarcely)\b|\b\w+n't\b",
    re.IGNORECASE,
)
_NUM_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "twenty", "thirty", "forty", "fifty", "hundred", "thousand",
    "million", "billion", "first", "second", "third", "half", "double", "twice",
}
_NUM_WORD_RE = re.compile(r"\b(?:" + "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + r")\b", re.IGNORECASE)


def _numbers(text: str) -> list[str]:
    found = [match.group(0).lower() for match in _NUMBER_RE.finditer(text)]
    found += [match.group(0).lower() for match in _NUM_WORD_RE.finditer(text)]
    return found


def _citations(text: str) -> list[str]:
    found: list[str] = []
    for pattern in _CITATION_RES:
        found += [match.group(0) for match in pattern.finditer(text)]
    return found


def _negations(text: str) -> list[str]:
    return [match.group(0).lower() for match in _NEGATION_RE.finditer(text)]


def _balanced(text: str) -> dict[str, bool]:
    """Check bracket / markdown / math delimiters are even and matched."""
    def pairs(open_token: str, close_token: str) -> bool:
        depth = 0
        for char in text:
            if char == open_token:
                depth += 1
            elif char == close_token:
                depth -= 1
                if depth < 0:
                    return False
        return depth == 0

    return {
        "square_brackets": pairs("[", "]"),
        "parentheses": pairs("(", ")"),
        "curly_braces": pairs("{", "}"),
        "markdown_bold": text.count("**") % 2 == 0,
        "backticks": text.count("`") % 2 == 0,
        "dollar_math": text.count("$") % 2 == 0,
    }


def _formatting_warnings(original: str, revised: str) -> list[str]:
    warnings: list[str] = []
    original_links = Counter(_URL_RE.findall(original))
    revised_links = Counter(_URL_RE.findall(revised))
    if original_links != revised_links:
        dropped = list((original_links - revised_links).elements())
        added = list((revised_links - original_links).elements())
        if dropped:
            warnings.append("formatting: URL(s) removed or changed: " + ", ".join(dropped[:3]))
        if added:
            warnings.append("formatting: URL(s) added: " + ", ".join(added[:3]))
    original_balance = _balanced(original)
    revised_balance = _balanced(revised)
    broken = [name for name, ok in revised_balance.items() if not ok and original_balance.get(name, True)]
    if broken:
        warnings.append("formatting: unbalanced delimiter(s) in rewrite: " + ", ".join(broken))
    return warnings


def anchor_diff(original: str, revised: str) -> dict:
    """Compare two versions for changed facts/anchors; never edits or scores."""
    original = original or ""
    revised = revised or ""
    warnings: list[str] = []

    original_numbers = _numbers(original)
    revised_numbers = _numbers(revised)
    if Counter(original_numbers) != Counter(revised_numbers):
        removed = list((Counter(original_numbers) - Counter(revised_numbers)).elements())
        added = list((Counter(revised_numbers) - Counter(original_numbers)).elements())
        if removed:
            warnings.append("number(s) removed or changed: " + ", ".join(removed[:5]))
        if added:
            warnings.append("number(s) added or changed: " + ", ".join(added[:5]))

    original_citations = _citations(original)
    revised_citations = _citations(revised)
    if Counter(original_citations) != Counter(revised_citations):
        dropped = list((Counter(original_citations) - Counter(revised_citations)).elements())
        added = list((Counter(revised_citations) - Counter(original_citations)).elements())
        if dropped:
            warnings.append("citation(s) dropped or changed: " + ", ".join(dropped[:5]))
        if added:
            warnings.append("citation(s) added: " + ", ".join(added[:5]))
    # A name-year citation written in prose can lose its year without matching
    # the strict pattern above; the number check already catches that year.

    original_negations = _negations(original)
    revised_negations = _negations(revised)
    if Counter(original_negations) != Counter(revised_negations):
        warnings.append(
            "negation changed: original had "
            + (", ".join(original_negations[:4]) if original_negations else "none")
            + "; rewrite has "
            + (", ".join(revised_negations[:4]) if revised_negations else "none")
        )

    warnings.extend(_formatting_warnings(original, revised))

    return {
        "ok": not warnings,
        "warnings": warnings,
        "anchors": {
            "numbers": {"original": original_numbers, "revised": revised_numbers},
            "citations": {"original": original_citations, "revised": revised_citations},
            "negation": {
                "original": original_negations,
                "revised": revised_negations,
            },
            "formatting": {"original_ok": all(_balanced(original).values()), "revised_ok": all(_balanced(revised).values())},
        },
    }


# ---------------------------------------------------------------------------
# Coach report
# ---------------------------------------------------------------------------
def _hints_for(tell: dict) -> list[str]:
    key = str(tell.get("key") or "")
    hints = HINTS.get(key, [])
    if not hints:
        kind = tell.get("kind")
        if kind == "format":
            hints = HINTS["markup"]
        else:
            hints = GENERIC_HINTS
    return list(dict.fromkeys(hints))[:3]


def _safe_edits(sentence: str) -> list[dict]:
    edits: list[dict] = []
    for label, pattern, replacement in SAFE_EDITS:
        candidate = pattern.sub(replacement, sentence, count=1)
        candidate = re.sub(r"\s{2,}", " ", candidate).strip()
        if candidate and candidate[0].islower() and sentence.lstrip()[:1].isupper():
            candidate = candidate[0].upper() + candidate[1:]
        if candidate == sentence or not candidate:
            continue
        diff = anchor_diff(sentence, candidate)
        edits.append(
            {
                "label": label,
                "original": sentence,
                "revised": candidate,
                "anchor_diff": diff,
            }
        )
        if len(edits) >= 2:
            break
    return edits


def coach_report(result: dict) -> dict:
    """Build the score-independent Coach block from an analysis result.

    Only reads `segments`, `mode` and the already-counted sentence text. It
    never receives or changes a probability; the caller attaches the returned
    dict under `result["coach"]`.
    """
    result = result or {}
    mode = result.get("mode", "essay")
    segments = result.get("segments") or []
    flagged: list[dict] = []
    eligible: list[dict] = []
    if mode == "essay":
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            if segment.get("is_prose") is False:
                continue
            if segment.get("type") == "line":
                continue
            try:
                prob = float(segment.get("ai_probability", 0.0))
            except (TypeError, ValueError):
                continue
            if prob + 1e-9 < FLAG_AT:
                continue
            sentence = str(segment.get("text") or "").strip()
            if not sentence:
                continue
            eligible.append(segment)
    flagged_total = len(eligible)
    if mode == "essay":
        for segment in eligible[:MAX_SENTENCES]:
            prob = float(segment.get("ai_probability", 0.0))
            sentence = str(segment.get("text") or "").strip()
            tells: list[dict] = []
            for tell in surface_tells(sentence, limit=2):
                if tell.get("kind") == "human":
                    continue
                if tell.get("kind") not in {"style", "artifact", "format"}:
                    continue
                hints = _hints_for(tell)
                tells.append(
                    {
                        "key": tell.get("key"),
                        "kind": tell.get("kind"),
                        "label": tell.get("label"),
                        "count": int(tell.get("count", 0)),
                        "examples": list(tell.get("examples") or [])[:2],
                        "hints": hints,
                    }
                )
            hints: list[str] = []
            for tell in tells:
                hints.extend(tell["hints"])
            if not hints:
                hints = list(GENERIC_HINTS)
            hints = list(dict.fromkeys(hints))[:3]
            flagged.append(
                {
                    "index": segment.get("index"),
                    "text": sentence,
                    "ai_probability": round(prob, 4),
                    "tells": tells,
                    "hints": hints,
                    "suggested_edits": _safe_edits(sentence),
                }
            )

    if mode != "essay":
        summary = "Coach hints are written for essay prose; code lines are not rewritten."
    elif flagged_total > len(flagged):
        summary = (
            f"Showing {len(flagged)} of {flagged_total} flagged prose sentence(s) at "
            f"{int(FLAG_AT * 100)}%+ — hints are patterns to review, not a score of the draft."
        )
    else:
        summary = (
            f"{len(flagged)} flagged prose sentence(s) at {int(FLAG_AT * 100)}%+ — "
            "hints are patterns to review, not a score of the draft."
        )
    return {
        "note": COACH_NOTE,
        "disclaimer": COACH_DISCLAIMER,
        "scope": "essay" if mode == "essay" else "code",
        "flag_at": FLAG_AT,
        "score_independent": True,
        "count": len(flagged),
        "flagged_total": flagged_total,
        "flagged_sentences": flagged,
        "summary": summary,
    }
