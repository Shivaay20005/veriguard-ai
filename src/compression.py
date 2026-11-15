"""Zero-shot compression and entropy measurements.

The idea this module implements: text that repeats its own phrasing compresses
better than text that does not, so `len(zlib.compress(text)) / len(text)` has been
proposed as a training-free AI-text signal. It is cheap (a few milliseconds), needs
no corpus, and survives paraphrasing better than a word list does.

What this module does NOT do is decide anything. It returns measurements; whether
they separate the classes on real data is a question for `tools/measure_compression.py`,
and on this corpus the answer is "barely" (README §10). A compressor measures
redundancy, and redundancy is not authorship: a non-native human essay with a small
vocabulary compresses well too.

Every value is deterministic: `gzip` is given `mtime=0`, zlib levels are fixed, and
no randomness is involved, so the same text always produces the same numbers.
"""
from __future__ import annotations

import gzip
import math
import re
import zlib
from collections import Counter

PREFIX_CHARS = 1200
MIN_CHARS = 64
WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_-]*")


def _entropy_bits_per_byte(data: bytes) -> float:
    """Shannon entropy of the byte distribution, in bits per byte (0-8)."""
    if not data:
        return 0.0
    counts = Counter(data)
    total = len(data)
    acc = 0.0
    for count in counts.values():
        p = count / total
        acc -= p * math.log2(p)
    return acc


def _ratio(data: bytes, level: int) -> float:
    return len(zlib.compress(data, level)) / len(data)


def compression_metrics(text: str) -> dict:
    """Compression, entropy and redundancy readings for one document.

    The ratio is bounded in (0, 1] for normal prose: 1.0 means the compressor found
    nothing to remove, 0.3 means two thirds of the bytes were redundant. Very short
    inputs are not measured — zlib's header dominates below a few dozen bytes.
    """
    raw = text.encode("utf-8", errors="replace")
    words = WORD_RE.findall(text)
    n_bytes = len(raw)
    if n_bytes < MIN_CHARS:
        return {
            "available": False,
            "reason": f"text shorter than {MIN_CHARS} bytes",
            "bytes": n_bytes,
            "chars": len(text),
            "words": len(words),
        }

    packed = zlib.compress(raw, 6)
    packed9 = zlib.compress(raw, 9)
    gz = gzip.compress(raw, compresslevel=6, mtime=0)

    prefix = text[:PREFIX_CHARS].encode("utf-8", errors="replace")
    prefix_ratio = _ratio(prefix, 6) if len(prefix) >= MIN_CHARS else None

    ratio = len(packed) / n_bytes
    entropy = _entropy_bits_per_byte(raw)

    return {
        "available": True,
        "bytes": n_bytes,
        "chars": len(text),
        "words": len(words),
        "zlib_ratio": round(ratio, 4),
        "zlib_ratio_level9": round(len(packed9) / n_bytes, 4),
        "gzip_ratio": round(len(gz) / n_bytes, 4),
        "zlib_prefix_chars": min(PREFIX_CHARS, len(text)),
        "zlib_prefix_ratio": round(prefix_ratio, 4) if prefix_ratio is not None else None,
        "entropy_bits_per_byte": round(entropy, 4),
        "compressed_bytes_per_100_words": (
            round(len(packed) / len(words) * 100, 2) if words else None
        ),
        "saved_percent": round((1.0 - ratio) * 100, 2),
    }


def calibration_note() -> dict:
    """The measured verdict, read from the calibration artifact when it exists.

    Kept next to the measurement code so the API, the UI and the README cannot
    disagree about what the compressor is allowed to claim.
    """
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "models" / "compression_measurements.json"
    if not path.exists():
        return {"available": False}
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    signals = data.get("signals", [])
    best = max(signals, key=lambda r: r.get("separation", 0.0), default=None)
    ratio = next((r for r in signals if r["signal"] == "zlib_ratio"), None)
    return {
        "available": True,
        "generated_at": data.get("generated_at"),
        "documents": data.get("split", {}).get("documents"),
        "best_signal": ratio or best,
        "length_matched": data.get("length_matched_400_520"),
        "ensemble_auc": data.get("stacked", {}).get("ensemble_auc"),
        "stacked_auc": data.get("stacked", {}).get("ensemble_plus_compression_auc"),
        "verdict": data.get("verdict"),
    }
