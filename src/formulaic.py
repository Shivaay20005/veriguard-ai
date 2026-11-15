"""Formulaic LLM structure: chat wrappers, numbered lists, repeated openers.

The failure this module exists to stop: a long chat reply pasted straight into
the editor. It is 200+ numbered one-line paragraphs, every line opening with
"It teaches..." / "It encourages...", the first line still saying "Here is a
detailed essay ... written in simple English". The stylometric ensemble reads
those short, evenly sized sentences and thin vocabulary as *human* learner
writing and returns ~32%, so the wrapper has to be handled structurally rather
than by another style feature.

What is measured here is structure, not authorship:

  * `preamble` — a reply wrapper in the opening lines ("here is a detailed
    essay", "written in simple English", "as requested"). This is the same
    copy-paste trail `src.ai_tells.artifact_flags` counts; the difference is
    that this module is allowed to move the score, because a wrapper is
    provenance rather than style: an essay does not open by introducing itself.
  * `headers` — "Part 1", "Section 2" line headers.
  * `numbered` — enumerator lines and whether the numbers form a long
    ascending run. A bibliography is numbered but not consecutive; a generated
    list is 1..N with no gaps.
  * `starters` — sentences whose first two words repeat. "It teaches", "It
    encourages", "It promotes" are one frame with a swapped verb, which is how
    a list generator fills 200 paragraphs.
  * `shape` — share of very short sentences and one-line paragraphs. Weak on
    its own; only used alongside `numbered`.
  * `script` — a short non-Latin/emoji tail inside a long Latin document.
    Displayed, never scored: in the measured failure the tail contributed
    nothing to the score (relief was already blocked and relief never counts
    emoji), and penalising a bilingual writer for a Devanagari closing line
    would be a false accusation.

The gate is rule-based and deliberately narrow, because a weighted sum is hard
to audit:

    preamble at the start of a >=120-word document        -> floor 0.80
    two or more "Part N" / "Section N" headers           -> floor 0.75
    numbered list (10+ lines, 30%+ of lines, 1..N run)
      AND repeated sentence starters (30%+ of sentences)  -> floor 0.75

The first two rules fire on the reported failure. The floor can only raise a
score, never lower it, and it never touches `model_percent`; the raw ensemble
number stays on screen next to the override. Measured trigger rates on the
held-out essay split, and the confusion-matrix cost of the floor, are written
to `models/formulaic_measurements.json` by `tools/measure_formulaic.py`. If the
gate fires on human essays more often than the recorded ceiling, the policy is
wrong and the tool says so.

The module also owns `strip_line_markers`, used by the evidence layer before
sentence-length maths: enumerators, bullets, URLs and image captions are not
prose and must not be counted as words. The trained model's own feature
contract is frozen at train time, so the document score still reads the raw
text; the normalised view is for the per-sentence evidence and the rhythm
comparison, both of which are displayed, not scored.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.essay_features import split_sentences

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")

# ---------------------------------------------------------------------------
# Line markers
# ---------------------------------------------------------------------------
# 1-3 digits only: a four-digit year followed by a full stop ("2024. The
# economy...") is a date, not an enumerator, and must survive.
ENUM_DOT = re.compile(r"^\s{0,8}(\d{1,3})\s*[.)\]:]\s+(?=\S)")
ENUM_DASH = re.compile(r"^\s{0,8}(\d{1,3})\s*[\u2013\u2014-]\s+(?=\S)")
BULLET = re.compile(r"^\s{0,8}(?:[-*\u2022\u00b7])\s+(?=\S)")
HEADER_HASH = re.compile(r"^\s{0,3}#{1,6}\s+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
FENCE_RE = re.compile(r"^\s*```")

# ---------------------------------------------------------------------------
# Preamble, headers, openers
# ---------------------------------------------------------------------------
# The preamble must be in the opening window: a wrapper that travelled with the
# paste sits at the top, while the same words quoted later in a real essay do
# not identify the document as a chat reply.
PREAMBLE_WINDOW_CHARS = 600
PREAMBLE_WINDOW_LINES = 6

PREAMBLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("detailed_essay", re.compile(
        r"\bhere(?:'s|\s+is)\s+(?:a|an|the)\s+"
        r"(?:detailed|comprehensive|short|simple|brief|long|structured|"
        r"well[- ]structured|complete)\s+"
        r"(?:essay|explanation|answer|response|overview|note|summary|guide)\b",
        re.IGNORECASE)),
    ("simple_english", re.compile(
        r"\b(?:written|explained|presented|described)\s+in\s+"
        r"(?:simple|plain|easy|basic)\s+(?:english|language|words)\b",
        re.IGNORECASE)),
    ("as_requested", re.compile(
        r"^\s*(?:as\s+(?:requested|you\s+asked)|per\s+your\s+request)\b",
        re.IGNORECASE | re.MULTILINE)),
    ("sure_here", re.compile(
        r"^\s*(?:sure|certainly|of\s+course)\s*[,!:]\s*(?:here|below|this)\b",
        re.IGNORECASE | re.MULTILINE)),
]
HEADER_RE = re.compile(
    r"^\s{0,6}(?:part|section|chapter|step)\s+(\d{1,2})\b\s*[-\u2013\u2014:.)]?",
    re.IGNORECASE | re.MULTILINE,
)

PRONOUN_STARTERS = {"it", "this", "that", "they", "he", "she", "we", "you"}
STARTER_REPEAT_MIN = 3
SHORT_SENTENCE_WORDS = 8
SHORT_LINE_WORDS = 12

# ---------------------------------------------------------------------------
# Script mix
# ---------------------------------------------------------------------------
NON_LATIN_RE = re.compile(
    "[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0900-\u097F\u0980-\u0DFF"
    "\u0E00-\u0E7F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]"
)
EMOJI_RE = re.compile(
    "[" "\U0001F300-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F1E6-\U0001F1FF" "]"
)
TAIL_WINDOW = 0.15
MIXED_SCRIPT_MIN_LATIN_WORDS = 200
MIXED_SCRIPT_MAX_SHARE = 0.25

# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
POLICY = {
    "min_words": 120,
    "min_sentences": 8,
    "numbered_min_lines": 10,
    "numbered_min_ratio": 0.30,
    "numbered_min_run": 0.60,
    "starter_min_ratio": 0.30,
    # Two "Part N" headers, not one: a single heading is ordinary essay
    # furniture, a multi-part skeleton is the pattern ChatGPT produces.
    "headers_min_count": 2,
    "floor_with_preamble": 0.80,
    "floor_structural": 0.75,
    # The gate is allowed to fire on at most this share of held-out human
    # essays before the policy is considered failed. Enforced by measurement,
    # not by this constant: `tools/measure_formulaic.py` records the real rate.
    "human_trigger_ceiling": 0.01,
}

OUT = Path(__file__).resolve().parent.parent / "models" / "formulaic_measurements.json"


def _lines(text: str) -> list[str]:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _strip_images(line: str) -> str:
    """Remove `![alt](url)` in one forward pass.

    A regex here is a liability: an unmatched `![` made the engine rescan to
    end-of-line from every occurrence, so a 200k paste of "![ a" burned minutes
    inside one request. This scan consumes each delimiter region exactly once.
    """
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        start = line.find("![", i)
        if start < 0:
            out.append(line[i:])
            break
        out.append(line[i:start])
        close = line.find("]", start + 2)
        if close < 0:
            # No closing bracket anywhere after this point: nothing can match.
            out.append(line[start:])
            break
        if close + 1 >= n or line[close + 1] != "(":
            out.append(line[start:close + 1])
            i = close + 1
            continue
        end = line.find(")", close + 2)
        if end < 0:
            out.append(line[start:])
            break
        out.append(" ")
        i = end + 1
    return "".join(out)


def _strip_one(line: str) -> str:
    line = _strip_images(line)
    line = URL_RE.sub(" ", line)
    line = HEADER_HASH.sub("", line)
    for pattern in (ENUM_DOT, ENUM_DASH, BULLET):
        match = pattern.match(line)
        if match:
            line = line[match.end():]
            break
    return line.strip()


def strip_line_markers(text: str) -> str:
    """Remove enumerators, bullets, headings, URLs and image captions per line.

    A numbered paragraph and the same paragraph without its number are the same
    prose; counting "1." as a word inflates every length statistic in the
    document by one and makes a list look like a corpus of long sentences.
    """
    return "\n".join(_strip_one(line) for line in _lines(text))


def strip_urls_and_images(text: str) -> str:
    """Remove links and markdown images before counting prose.

    A bare-URL paste is not an essay: the featurizer harvests the host and path
    as English tokens, so forty links cleared the word floor and scored 0.83.
    """
    return "\n".join(URL_RE.sub(" ", _strip_images(line)) for line in _lines(text))


def _opening(text: str) -> str:
    lines = [line for line in _lines(text) if line.strip()][:PREAMBLE_WINDOW_LINES]
    return "\n".join(lines)[:PREAMBLE_WINDOW_CHARS]


def _ramp(value: float, low: float, high: float) -> float:
    if high <= low:
        return 1.0 if value >= high else 0.0
    return max(0.0, min(1.0, (value - low) / (high - low)))


def preamble_profile(text: str) -> dict:
    opening = _opening(text)
    kinds: list[str] = []
    examples: list[str] = []
    count = 0
    for key, pattern in PREAMBLE_PATTERNS:
        hits = pattern.findall(opening)
        if not hits:
            continue
        count += len(hits)
        if key not in kinds:
            kinds.append(key)
        for hit in hits:
            phrase = re.sub(r"\s+", " ", hit.strip().lower())
            if phrase and phrase not in examples:
                examples.append(phrase)
    return {"count": count, "kinds": kinds, "examples": examples[:4]}


def header_profile(text: str) -> dict:
    labels = [f"part {number}" for number in HEADER_RE.findall(text or "")]
    return {"count": len(labels), "labels": labels[:6]}


def numbered_profile(text: str) -> dict:
    lines = _lines(text)
    numbered: list[int] = []
    content_lines = 0
    for line in lines:
        if not line.strip() or FENCE_RE.match(line):
            continue
        stem = _strip_one(line)
        if len(WORD_RE.findall(stem)) >= 3:
            content_lines += 1
        match = ENUM_DOT.match(line) or ENUM_DASH.match(line)
        if match:
            numbered.append(int(match.group(1)))

    longest = current = 0
    previous = None
    for value in numbered:
        if previous is not None and value == previous + 1:
            current += 1
        else:
            current = 1
        longest = max(longest, current)
        previous = value

    ratio = len(numbered) / content_lines if content_lines else 0.0
    run_ratio = longest / len(numbered) if numbered else 0.0
    return {
        "lines": len(numbered),
        "content_lines": content_lines,
        "ratio": round(ratio, 4),
        "run_length": longest,
        "run_ratio": round(run_ratio, 4),
    }


def starter_profile(text: str) -> dict:
    sentences = [s for s in split_sentences(strip_line_markers(text)) if len(WORD_RE.findall(s)) >= 4]
    counts: dict[str, int] = {}
    frame_counts: dict[str, int] = {}
    for sentence in sentences:
        words = [w.lower() for w in WORD_RE.findall(sentence)]
        if len(words) < 2:
            continue
        key = f"{words[0]} {words[1]}"
        counts[key] = counts.get(key, 0) + 1
        if words[0] in PRONOUN_STARTERS:
            frame_counts[key] = frame_counts.get(key, 0) + 1

    total = len(sentences)
    repeated = sum(count for count in counts.values() if count >= STARTER_REPEAT_MIN)
    frames = sum(count for count in frame_counts.values() if count >= STARTER_REPEAT_MIN)
    top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:5]
    return {
        "sentences": total,
        "repeated": repeated,
        "ratio": round(repeated / total, 4) if total else 0.0,
        "frame_ratio": round(frames / total, 4) if total else 0.0,
        "top": [{"key": key, "count": count} for key, count in top],
    }


def shape_profile(text: str) -> dict:
    sentences = [s for s in split_sentences(strip_line_markers(text)) if WORD_RE.findall(s)]
    lengths = [len(WORD_RE.findall(s)) for s in sentences] or [0]
    lines = [_strip_one(line) for line in _lines(text)]
    content = [line for line in lines if line and not FENCE_RE.match(line) and WORD_RE.findall(line)]
    line_lengths = [len(WORD_RE.findall(line)) for line in content] or [0]
    return {
        "sentences": len(sentences),
        "mean_sentence_length": round(sum(lengths) / len(lengths), 3),
        "short_sentence_ratio": round(sum(1 for n in lengths if n < SHORT_SENTENCE_WORDS) / len(lengths), 4),
        "one_line_ratio": round(sum(1 for n in line_lengths if n <= SHORT_LINE_WORDS) / max(1, len(content)), 4),
    }


def script_profile(text: str) -> dict:
    text = text or ""
    non_latin = len(NON_LATIN_RE.findall(text))
    emoji = len(EMOJI_RE.findall(text))
    latin_words = len(WORD_RE.findall(text))
    visible = len(re.sub(r"\s", "", text)) or 1
    tail_start = int(len(text) * (1.0 - TAIL_WINDOW))
    tail = text[tail_start:]
    tail_non_latin = len(NON_LATIN_RE.findall(tail)) + len(EMOJI_RE.findall(tail))
    tail_share = tail_non_latin / (non_latin + emoji) if (non_latin + emoji) else 0.0
    share = (non_latin + emoji) / visible
    mixed_tail = (
        latin_words >= MIXED_SCRIPT_MIN_LATIN_WORDS
        and (non_latin + emoji) >= 6
        and share < MIXED_SCRIPT_MAX_SHARE
        and tail_share >= 0.80
    )
    return {
        "non_latin_chars": non_latin,
        "emoji": emoji,
        "share": round(share, 4),
        "tail_share": round(tail_share, 4),
        "mixed_script_tail": bool(mixed_tail),
    }


def _lengths(sentences: list[str]) -> list[int]:
    return [len(WORD_RE.findall(sentence)) for sentence in sentences]


def rhythm_profile(text: str) -> dict:
    """Sentence rhythm before and after line markers are removed.

    Both views are reported. If the difference is zero, the enumerator theory
    for that document is wrong and the panel says so instead of implying a fix
    that did nothing.
    """
    raw = _lengths(split_sentences(text))
    normalised = _lengths(split_sentences(strip_line_markers(text)))

    def summarise(values: list[int]) -> dict:
        if not values:
            return {"sentences": 0, "mean": 0.0, "std": 0.0}
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return {
            "sentences": len(values),
            "mean": round(mean, 3),
            "std": round(variance ** 0.5, 3),
        }

    before = summarise(raw)
    after = summarise(normalised)
    return {
        "raw": before,
        "normalised": after,
        "delta": {
            "sentences": after["sentences"] - before["sentences"],
            "mean": round(after["mean"] - before["mean"], 3),
            "std": round(after["std"] - before["std"], 3),
        },
    }


def formulaic_signals(text: str) -> dict:
    """Full structural profile plus the gate, floor and component scores."""
    text = text or ""
    words = len(WORD_RE.findall(text))
    preamble = preamble_profile(text)
    headers = header_profile(text)
    numbered = numbered_profile(text)
    starters = starter_profile(text)
    shape = shape_profile(text)
    script = script_profile(text)
    rhythm = rhythm_profile(text)

    preamble_fired = preamble["count"] >= 1 and words >= POLICY["min_words"]
    numbered_fired = (
        numbered["lines"] >= POLICY["numbered_min_lines"]
        and numbered["ratio"] >= POLICY["numbered_min_ratio"]
        and numbered["run_ratio"] >= POLICY["numbered_min_run"]
    )
    starter_fired = (
        starters["sentences"] >= POLICY["min_sentences"]
        and starters["ratio"] >= POLICY["starter_min_ratio"]
    )
    headers_fired = headers["count"] >= POLICY["headers_min_count"]

    reasons: list[str] = []
    if preamble_fired:
        reasons.append("chatbot_preamble")
    if headers_fired:
        reasons.append("part_headers")
    if numbered_fired:
        reasons.append("numbered_list")
    if starter_fired:
        reasons.append("repeated_starters")

    gate = preamble_fired or headers_fired or (numbered_fired and starter_fired)
    floor = 0.0
    if gate:
        floor = POLICY["floor_with_preamble"] if preamble_fired else POLICY["floor_structural"]

    components = {
        "preamble": round(0.55 * min(1.0, preamble["count"]), 4),
        "headers": round(0.15 * min(1.0, headers["count"] / 2.0), 4),
        "numbered": round(
            0.20
            * _ramp(numbered["ratio"], 0.15, 0.50)
            * (1.0 if numbered["run_ratio"] >= POLICY["numbered_min_run"] else 0.5),
            4,
        ),
        "starters": round(0.10 * _ramp(starters["ratio"], 0.15, 0.45), 4),
        "shape": round(
            0.05 * _ramp(shape["short_sentence_ratio"], 0.55, 0.85)
            if numbered["lines"]
            else 0.0,
            4,
        ),
    }
    score = round(min(1.0, sum(components.values())), 4)

    return {
        "words": words,
        "preamble": preamble,
        "headers": headers,
        "numbered": numbered,
        "starters": starters,
        "shape": shape,
        "script": script,
        "rhythm": rhythm,
        "components": components,
        "score": score,
        "gate": bool(gate),
        "reasons": reasons,
        "floor": round(floor, 4) if floor else None,
        "policy": {
            "min_words": POLICY["min_words"],
            "headers_min_count": POLICY["headers_min_count"],
            "floor_with_preamble": POLICY["floor_with_preamble"],
            "floor_structural": POLICY["floor_structural"],
        },
    }


def apply_override(probability: float, signals: dict) -> tuple[float, dict]:
    """Raise a score to the structural floor; never lower it.

    Returns (final_probability, block). The block keeps `pre_override` so the
    UI and the report can show both numbers side by side.
    """
    floor = float(signals.get("floor") or 0.0)
    applied = 0.0
    final = float(probability)
    if signals.get("gate") and floor > final:
        final = floor
        applied = floor - float(probability)
    return round(final, 6), {
        "gate": bool(signals.get("gate")),
        "reasons": list(signals.get("reasons") or []),
        "score": signals.get("score"),
        "floor": floor if signals.get("gate") else None,
        "pre_override_percent": round(float(probability) * 100, 2),
        "applied_points": round(applied * 100, 2),
        "final_percent": round(final * 100, 2),
    }


def calibration_note() -> dict:
    """Serve the measured numbers from the artifact, never from constants."""
    if not OUT.exists():
        return {"available": False, "reason": "run `python -m tools.measure_formulaic` first"}
    payload = json.loads(OUT.read_text(encoding="utf-8"))
    effect = payload.get("effect") or {}
    return {
        "available": True,
        "documents": payload.get("split", {}).get("documents"),
        "policy": payload.get("policy"),
        "trigger": effect.get("gate"),
        "moved": effect.get("moved"),
        "thresholds": effect.get("thresholds"),
        "verdict": payload.get("verdict"),
        "generated_at": payload.get("generated_at"),
    }
