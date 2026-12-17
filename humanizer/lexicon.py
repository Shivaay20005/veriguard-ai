"""Load the merged lexicon and swaps tables.

Data files
----------
``data/lexicon.json``  banned vocabulary groups, regex patterns, contractions
``data/swaps.json``    plain-word and phrase swaps (STE-based, from ste80)

Both are plain JSON so the frontend or another tool can read them without
importing this package.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
LEXICON_PATH = DATA_DIR / "lexicon.json"
SWAPS_PATH = DATA_DIR / "swaps.json"


def _read_json(path: Any) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


@lru_cache(maxsize=4)
def load_lexicon(path: Optional[Any] = None) -> Dict[str, Any]:
    """Return the lexicon dict (banned groups, patterns, contractions)."""
    lex = _read_json(path or LEXICON_PATH)
    lex.setdefault("meta", {})
    lex.setdefault("banned", {})
    lex.setdefault("patterns", [])
    lex.setdefault("contractions", {})
    return lex


@lru_cache(maxsize=4)
def load_swaps(path: Optional[Any] = None) -> Dict[str, Any]:
    """Return the swaps dict (``word_swaps``, ``phrase_swaps``, ``meta``)."""
    data = _read_json(path or SWAPS_PATH)
    data.setdefault("meta", {})
    data.setdefault("word_swaps", {})
    data.setdefault("phrase_swaps", {})
    return data


@lru_cache(maxsize=4)
def compile_patterns(path: Optional[Any] = None) -> Tuple[Dict[str, Any], ...]:
    """Compile ``lexicon.json`` patterns once; returns a tuple of dicts with an ``rx`` key."""
    lex = load_lexicon(path)
    compiled: List[Dict[str, Any]] = []
    for item in lex["patterns"]:
        compiled.append(
            {
                "id": item["id"],
                "category": item.get("category", "pattern"),
                "severity": int(item.get("severity", 1)),
                "hint": item.get("hint", ""),
                "rx": re.compile(item["regex"], re.IGNORECASE | re.MULTILINE),
            }
        )
    return tuple(compiled)


def banned_terms() -> Tuple[Tuple[str, str, int], ...]:
    """Flatten banned-term groups to ``(group, term, severity)`` rows."""
    lex = load_lexicon()
    rows: List[Tuple[str, str, int]] = []
    for group, spec in lex["banned"].items():
        if not isinstance(spec, dict):
            continue
        severity = int(spec.get("severity", 1))
        for term in spec.get("terms", []):
            if term:
                rows.append((group, str(term), severity))
    return tuple(rows)


def stats() -> Dict[str, Any]:
    """Small inventory used by ``python -m humanizer.cli info``."""
    lex = load_lexicon()
    swaps = load_swaps()
    banned = banned_terms()
    patterns = compile_patterns()
    return {
        "version": __import__("humanizer").__version__,
        "banned_groups": len(lex["banned"]),
        "banned_terms": len(banned),
        "patterns": len(patterns),
        "contractions": len(lex["contractions"]),
        "word_swaps": len(swaps["word_swaps"]),
        "phrase_swaps": len(swaps["phrase_swaps"]),
        "meta": lex.get("meta", {}),
    }
