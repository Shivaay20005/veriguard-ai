"""Pre-scoring normalizer (Phase 2).

The models read English prose. Attackers (and some innocent copy-paste paths)
can insert characters that a reader ignores but a tokenizer does not:
zero-width spaces inside words, right-to-left overrides on an English page,
Cyrillic/Greek look-alike letters inside Latin words, or exotic Unicode
spaces between words.

`normalize_for_scoring` returns the text the feature pipeline should read plus
a record of exactly what changed:

    normalized, report = normalize_for_scoring(raw_text)

The report has `removed_count`, `replaced_count`, `families`, `offsets` (first
200 changes, original character indices), `offsets_total`, `offsets_truncated`,
`rtl_present` and a `note`. Nothing here is a score or a probability:

* the SHA-256 of the original submission is still what identifies the upload;
* `provenance.invisible_scan(raw_text)` still reports the exact invisible
  inventory of the original;
* pure-script words (e.g. real Russian) are left alone so the English gate
  still refuses them — homoglyphs are mapped only inside tokens that contain an
  ASCII Latin letter;
* legitimate joiners next to Indic letters (and ZWJ inside emoji sequences) are
  kept, and bidi controls are kept when the document contains an RTL letter.
"""
from __future__ import annotations

from src.provenance import (
    BIDI_CONTROL,
    EXOTIC_SPACE,
    NARROW_SPACE,
    SOFT_HYPHEN,
    ZERO_WIDTH,
    _is_rtl,
)

# ---------------------------------------------------------------------------
# Look-alike maps. Every value is one ASCII Latin letter.
# ---------------------------------------------------------------------------
_CYRILLIC = {
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i",
    "\u0458": "j", "\u0455": "s", "\u0501": "d", "\u04bb": "h",
    "\u051b": "q", "\u051d": "w", "\u04cf": "l",
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
    "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0423": "Y", "\u0425": "X",
    "\u0406": "I", "\u0408": "J", "\u0405": "S", "\u0500": "D",
    "\u04ba": "H", "\u051a": "Q", "\u051c": "W", "\u04c0": "I",
}
_GREEK = {
    "\u03b1": "a", "\u03b2": "b", "\u03b5": "e", "\u03b9": "i",
    "\u03ba": "k", "\u03bd": "v", "\u03bf": "o", "\u03c1": "p",
    "\u03c4": "t", "\u03c5": "u", "\u03c7": "x", "\u03f2": "c",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z",
    "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
    "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
    "\u03a5": "Y", "\u03a7": "X", "\u03f9": "C",
}
# Latin small-capital / script look-alikes that appear in homoglyph attacks
# but live in the Latin script block.
_LATIN_LOOKALIKE = {
    "\u0261": "g",  # LATIN SMALL LETTER SCRIPT G
    "\u0251": "a",  # LATIN SMALL LETTER ALPHA
    "\u026a": "i",  # LATIN LETTER SMALL CAPITAL I
    "\u0280": "R",  # LATIN LETTER SMALL CAPITAL R
    "\u0274": "N",  # LATIN LETTER SMALL CAPITAL N
    "\u0299": "B",  # LATIN LETTER SMALL CAPITAL B
    "\u1d04": "C",  # LATIN LETTER SMALL CAPITAL C
    "\u1d07": "E",  # LATIN LETTER SMALL CAPITAL E
    "\u1d0f": "O",  # LATIN LETTER SMALL CAPITAL O
    "\u1d18": "P",  # LATIN LETTER SMALL CAPITAL P
    "\u1d1b": "T",  # LATIN LETTER SMALL CAPITAL T
}
HOMOGLYPHS: dict[str, str] = {**_CYRILLIC, **_GREEK, **_LATIN_LOOKALIKE}
HOMOGLYPH_SCRIPT: dict[str, str] = {
    **{char: "cyrillic" for char in _CYRILLIC},
    **{char: "greek" for char in _GREEK},
    **{char: "latin_lookalike" for char in _LATIN_LOOKALIKE},
}

FAMILIES = (
    "zero_width",
    "bidi_control",
    "soft_hyphen",
    "homoglyph",
    "narrow_space",
    "exotic_space",
)

OFFSET_LIMIT = 200

NOTE = (
    "Scoring and segment flags read the normalized text; sha256, provenance and the "
    "invisible-character inventory describe the original submission. Normalization is "
    "deterministic and is not evidence of authorship."
)


def _is_ascii_latin(char: str) -> bool:
    return char.isascii() and char.isalpha()


def _is_emoji(char: str) -> bool:
    return ord(char) >= 0x1F000


def _keep_joiner(text: str, index: int) -> bool:
    """Keep ZWJ/ZWNJ next to non-Latin letters or inside emoji sequences."""
    before = text[index - 1] if index else ""
    after = text[index + 1] if index + 1 < len(text) else ""
    for neighbor in (before, after):
        if neighbor and neighbor.isalpha() and not neighbor.isascii():
            return True
    return bool(before and after and _is_emoji(before) and _is_emoji(after))


def _normalize_once(text: str, rtl_present: bool) -> tuple[list[tuple[str, int, str | None]], dict]:
    """Pass over the raw text; return filtered `(char, original_index, family)`."""
    filtered: list[tuple[str, int, str | None]] = []
    families = {family: 0 for family in FAMILIES}
    offsets: list[dict] = []
    offsets_total = 0
    removed_count = 0
    replaced_count = 0

    for index, char in enumerate(text):
        family = None
        replacement: str | None = None
        if char in ZERO_WIDTH:
            keep = char in ("\u200c", "\u200d") and _keep_joiner(text, index)
            if not keep:
                family, replacement = "zero_width", ""
        elif char in BIDI_CONTROL:
            if not rtl_present:
                family, replacement = "bidi_control", ""
        elif char in SOFT_HYPHEN:
            family, replacement = "soft_hyphen", ""
        elif char in NARROW_SPACE:
            family, replacement = "narrow_space", " "
        elif char in EXOTIC_SPACE:
            family, replacement = "exotic_space", " "

        if family is None:
            filtered.append((char, index, None))
            continue

        families[family] += 1
        offsets_total += 1
        if replacement == "":
            removed_count += 1
        else:
            replaced_count += 1
        if len(offsets) < OFFSET_LIMIT:
            offsets.append(
                {
                    "index": index,
                    "family": family,
                    "original": f"U+{ord(char):04X}",
                    "replacement": replacement,
                }
            )
        if replacement:
            filtered.append((replacement, index, family))

    stats = {
        "families": families,
        "offsets": offsets,
        "offsets_total": offsets_total,
        "removed_count": removed_count,
        "replaced_count": replaced_count,
    }
    return filtered, stats


def normalize_for_scoring(text: str) -> tuple[str, dict]:
    """Return `(normalized_text, record)`; see module docstring."""
    raw = text or ""
    rtl_present = any(char.isalpha() and _is_rtl(char) for char in raw)
    filtered, stats = _normalize_once(raw, rtl_present)
    cleaned = "".join(char for char, _, _ in filtered)

    # Token boundaries over the filtered characters. Homoglyphs are mapped only
    # inside tokens that already contain at least one ASCII Latin letter and at
    # least two letters; a one-letter token is always left alone.
    spans: list[tuple[int, int]] = []
    start = -1
    for index, char in enumerate(cleaned):
        if char.isspace():
            if start >= 0:
                spans.append((start, index))
                start = -1
        elif start < 0:
            start = index
    if start >= 0:
        spans.append((start, len(cleaned)))

    chars = [char for char, _, _ in filtered]
    offsets = stats["offsets"]
    families = stats["families"]
    for begin, end in spans:
        token = cleaned[begin:end]
        # A pure Cyrillic/Greek word has no ASCII letter and is left alone, so
        # the English gate still refuses real non-English submissions. Once a
        # token contains even one ASCII Latin letter, every look-alike in it is
        # mapped back.
        if not any(_is_ascii_latin(ch) for ch in token):
            continue
        for pos in range(begin, end):
            char = chars[pos]
            if char not in HOMOGLYPHS:
                continue
            original_char, original_index, _ = filtered[pos]
            replacement = HOMOGLYPHS[char]
            chars[pos] = replacement
            # filtered is updated so a later pass cannot re-read the old char.
            filtered[pos] = (replacement, original_index, "homoglyph")
            families["homoglyph"] += 1
            stats["replaced_count"] += 1
            stats["offsets_total"] += 1
            if len(offsets) < OFFSET_LIMIT:
                offsets.append(
                    {
                        "index": original_index,
                        "family": "homoglyph",
                        "original": f"U+{ord(original_char):04X}",
                        "replacement": replacement,
                        "script": HOMOGLYPH_SCRIPT.get(original_char, "lookalike"),
                    }
                )

    normalized = "".join(chars)
    offsets.sort(key=lambda row: row["index"])
    record = {
        "changed": stats["offsets_total"] > 0,
        "removed_count": stats["removed_count"],
        "replaced_count": stats["replaced_count"],
        "families": families,
        "offsets": offsets,
        "offsets_total": stats["offsets_total"],
        "offsets_truncated": stats["offsets_total"] > len(offsets),
        "rtl_present": rtl_present,
        "original_length": len(raw),
        "normalized_length": len(normalized),
        "note": NOTE,
    }
    return normalized, record


def summarize_normalization(record: dict) -> dict:
    """Compact view for reports and artifacts (no offsets)."""
    return {
        "changed": bool(record.get("changed")),
        "removed_count": int(record.get("removed_count", 0)),
        "replaced_count": int(record.get("replaced_count", 0)),
        "families": dict(record.get("families") or {}),
        "rtl_present": bool(record.get("rtl_present", False)),
    }
