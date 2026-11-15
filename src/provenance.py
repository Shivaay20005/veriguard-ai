"""Invisible-character provenance: exact counts, never a probability.

The 2026 dewatermark/watermark-remover tools all start from the same observation:
chat UIs and web pages leave characters a reader cannot see. A zero-width space
inside a word, a bidi override on an otherwise left-to-right page, a narrow
no-break space between two ordinary words - those characters survive a copy-paste
even when the prose is rewritten.

This module answers one question exactly: which invisible characters are in this
text, where, and how many. `ord(char)` does not guess.

It deliberately does not answer the next question. Presence is not authorship:

* zero-width presence scored **AUC 0.505** on the held-out essay split, i.e. no
  separation at all;
* non-breaking-space presence scored **0.393**, which leans *human*: a Word or
  web export leaves them too.

Both numbers come from `models/forensic_measurements.json`. So the scan is
reported as evidence, next to the score, and never fed to the model. The one
reading that is genuinely suspicious is structural rather than statistical: a
zero-width character sitting *inside* an ASCII word, or a bidi control on a page
with no right-to-left script. Those are counted separately as `suspicious`.

Legitimate uses are carved out on purpose: ZWJ/ZWNJ after a Devanagari letter is
normal orthography, and bidi controls are required in Arabic/Hebrew text, so
neither is flagged without the surrounding evidence.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Character inventory
# ---------------------------------------------------------------------------
ZERO_WIDTH = {
    "\u200b": "ZERO WIDTH SPACE",
    "\u200c": "ZERO WIDTH NON-JOINER",
    "\u200d": "ZERO WIDTH JOINER",
    "\u2060": "WORD JOINER",
    "\ufeff": "ZERO WIDTH NO-BREAK SPACE (BOM)",
    "\u180e": "MONGOLIAN VOWEL SEPARATOR",
}
BIDI_CONTROL = {
    "\u061c": "ARABIC LETTER MARK",
    "\u200e": "LEFT-TO-RIGHT MARK",
    "\u200f": "RIGHT-TO-LEFT MARK",
    "\u202a": "LEFT-TO-RIGHT EMBEDDING",
    "\u202b": "RIGHT-TO-LEFT EMBEDDING",
    "\u202c": "POP DIRECTIONAL FORMATTING",
    "\u202d": "LEFT-TO-RIGHT OVERRIDE",
    "\u202e": "RIGHT-TO-LEFT OVERRIDE",
    "\u2066": "LEFT-TO-RIGHT ISOLATE",
    "\u2067": "RIGHT-TO-LEFT ISOLATE",
    "\u2068": "FIRST STRONG ISOLATE",
    "\u2069": "POP DIRECTIONAL ISOLATE",
}
NARROW_SPACE = {
    "\u00a0": "NO-BREAK SPACE",
    "\u202f": "NARROW NO-BREAK SPACE",
    "\u2007": "FIGURE SPACE",
}
EXOTIC_SPACE = {
    "\u2000": "EN QUAD",
    "\u2001": "EM QUAD",
    "\u2002": "EN SPACE",
    "\u2003": "EM SPACE",
    "\u2004": "THREE-PER-EM SPACE",
    "\u2005": "FOUR-PER-EM SPACE",
    "\u2006": "SIX-PER-EM SPACE",
    "\u2008": "PUNCTUATION SPACE",
    "\u2009": "THIN SPACE",
    "\u200a": "HAIR SPACE",
    "\u205f": "MEDIUM MATHEMATICAL SPACE",
    "\u3000": "IDEOGRAPHIC SPACE",
}
SOFT_HYPHEN = {"\u00ad": "SOFT HYPHEN"}

CLASSES: dict[str, dict[str, str]] = {
    "zero_width": ZERO_WIDTH,
    "bidi_control": BIDI_CONTROL,
    "narrow_space": NARROW_SPACE,
    "exotic_space": EXOTIC_SPACE,
    "soft_hyphen": SOFT_HYPHEN,
}
LOOKUP: dict[str, tuple[str, str]] = {
    char: (name, family)
    for family, table in CLASSES.items()
    for char, name in table.items()
}

# Right-to-left scripts: if any of these appear, bidi controls are expected.
RTL_RANGES = (
    (0x0590, 0x05FF), (0x0600, 0x06FF), (0x0700, 0x074F), (0x0750, 0x077F),
    (0x0780, 0x07BF), (0x07C0, 0x07FF), (0x0800, 0x083F), (0x0840, 0x085F),
    (0x0860, 0x086F), (0x0870, 0x089F), (0x08A0, 0x08FF), (0xFB1D, 0xFDFF),
    (0xFE70, 0xFEFF), (0x10800, 0x10FFF), (0x1E800, 0x1EFFF),
)

CONTEXT_RADIUS = 18
CONTEXT_LIMIT = 3
NOTE = (
    "Exact count of characters that are invisible in the editor. Presence is not "
    "authorship: on the held-out split zero-width presence scored AUC 0.505 and "
    "non-breaking-space presence 0.393 (human-leaning). Never scored."
)


def _is_ascii_alnum(char: str) -> bool:
    return char.isascii() and char.isalnum()


def _is_rtl(char: str) -> bool:
    code = ord(char)
    if code < 0x0590:
        return False
    return any(low <= code <= high for low, high in RTL_RANGES)


def _replace_invisibles(fragment: str) -> str:
    out = []
    for char in fragment:
        info = LOOKUP.get(char)
        if info:
            out.append(f"[U+{ord(char):04X}]")
        elif char == "\n":
            out.append(" ")
        else:
            out.append(char)
    return "".join(out)


def _empty_scan(available: bool) -> dict:
    """The zero result, shared by the ASCII fast path and the full loop."""
    return {
        "available": available,
        "total": 0,
        "classes": {family: 0 for family in CLASSES},
        "codepoints": [],
        "inline_zero_width": 0,
        "bidi_controls": 0,
        "bidi_without_rtl": 0,
        "has_rtl": False,
        "contexts": [],
        "verdict": "none",
        "note": NOTE,
    }


def invisible_scan(text: str) -> dict:
    """Count every invisible character, with context, in one pass."""
    text = text or ""
    # Every character this module tracks is non-ASCII, so an ASCII document has
    # none of them and no RTL script. This keeps a full-length essay cheap.
    if text.isascii():
        return _empty_scan(bool(text))
    total = 0
    class_counts = {family: 0 for family in CLASSES}
    per_char: dict[str, int] = {}
    first_index: dict[str, int] = {}
    contexts: list[str] = []
    inline_zero_width = 0
    bidi_count = 0
    has_rtl = False

    for index, char in enumerate(text):
        info = LOOKUP.get(char)
        if info:
            name, family = info
            total += 1
            class_counts[family] += 1
            per_char[char] = per_char.get(char, 0) + 1
            first_index.setdefault(char, index)
            if family == "bidi_control":
                bidi_count += 1
            if family == "zero_width":
                before = text[index - 1] if index else ""
                after = text[index + 1] if index + 1 < len(text) else ""
                if _is_ascii_alnum(before) and _is_ascii_alnum(after):
                    inline_zero_width += 1
            if len(contexts) < CONTEXT_LIMIT:
                start = max(0, index - CONTEXT_RADIUS)
                stop = min(len(text), index + CONTEXT_RADIUS + 1)
                contexts.append(_replace_invisibles(text[start:stop]))
        if not has_rtl and char.isalpha() and _is_rtl(char):
            has_rtl = True

    codepoints = [
        {
            "code": f"U+{ord(char):04X}",
            "name": LOOKUP[char][0],
            "family": LOOKUP[char][1],
            "count": count,
            "first_index": first_index[char],
        }
        for char, count in sorted(per_char.items(), key=lambda item: (-item[1], ord(item[0])))
    ]
    bidi_without_rtl = 0 if has_rtl else bidi_count

    if total == 0:
        verdict = "none"
    elif inline_zero_width or bidi_without_rtl:
        verdict = "suspicious"
    else:
        verdict = "present"

    return {
        "available": bool(text),
        "total": total,
        "classes": class_counts,
        "codepoints": codepoints,
        "inline_zero_width": inline_zero_width,
        "bidi_controls": bidi_count,
        "bidi_without_rtl": bidi_without_rtl,
        "has_rtl": has_rtl,
        "contexts": contexts,
        "verdict": verdict,
        "note": NOTE,
    }
