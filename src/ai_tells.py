"""Surface "signs of AI writing", taken from Wikipedia:Signs of AI writing.

Source: https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing
        (WikiProject AI Cleanup advice page, revision 1385702492, read 15 Nov 2026)

The page is explicit that these are descriptive observations, not rules, and
that "not all text featuring these indicators is AI-generated". Nothing here is
a verdict. Four uses only:

  * `tell_densities()`  -> measured densities used only by the ablation tool.
    The model that ships does not read them; the ablation is how that decision
    was made. Keys are stable because `tools/ablate_dense.py` names them.
  * `artifact_flags()`  -> copy-paste trails (chat preambles, hedging disclaimers,
    UTM parameters, unfilled template slots). Deliberately **not** model input:
    a student who strips the wrapper would erase a feature the model had learned
    to lean on, so this is provenance evidence, not style.
  * `human_signals()`   -> the §11 "signs of human writing" families, counted,
    plus the bounded relief they justify. The relief is applied below the high
    band only, and its measured cost is in models/tell_measurements.json. It is
    a tie-breaker for uncertain cases, not a human detector.
  * `surface_tells()`   -> counted, quoted evidence for the UI, so a reader can
    see *why* a document looked machine-shaped, with the section it came from.

Vocabulary is era-tagged exactly as the source page tags it, because the page
records that the word list moved: *delve* "dropped off sharply in 2025", and the
mid-2026 list is a different set entirely. A flat 2023 lexicon would be scoring
last year's model.

Deliberately excluded from the reported tells:
  * "In conclusion" / "Overall" / "In summary" — taught in school, written by
    humans constantly. Reporting them as tells would be dishonest.
  * Curly quotes and em dashes alone — both are word-processor artefacts. The
    em dash is kept only as a measured density, because the source page itself
    files it under *historical* indicators (2022 – September 2026).
  * Perfect grammar, "bland" prose, "fancy" prose and isolated transition words —
    the page's own §12 lists these as ineffective indicators.
"""
from __future__ import annotations

import re

from src import config as C

# ---------------------------------------------------------------------------
# AI vocabulary, era by era (source page: "High density of AI vocabulary words")
# Each entry is the literal term the page lists; nothing is inferred from a
# synonym, because the page says a word being overused does not implicate its
# synonyms.
# ---------------------------------------------------------------------------
VOCAB_2023_24 = [
    "boasts", "bolstered", "crucial", "delve", "delves", "emphasizing", "enduring",
    "garner", "garnered", "intricate", "intricacies", "interplay", "meticulously",
    "pivotal", "underscore", "underscores", "underscoring", "tapestry", "testament",
    "vibrant",
]
VOCAB_2024_25 = [
    "align with", "aligns with", "bolstered", "crucial", "emphasizing", "enhance",
    "enhances", "enduring", "fostering", "highlighting", "pivotal", "showcasing",
    "underscore", "vibrant",
]
VOCAB_2025_26 = ["emphasizing", "enhance", "highlighting", "showcasing"]
VOCAB_2026_ON = [
    "dependable", "echoed", "multifaceted", "prioritize", "prioritizes",
    "universally", "leverage", "leveraging",
]
# Terms the page lists for 2026+ that are ordinary English at essay frequencies
# ("challenge", "clearer", "matters", "practical", "quietly", "steady"). They are
# measured by tools/measure_tells.py but kept out of the density: on this corpus
# their per-term separation is indistinguishable from noise, and scoring them
# would flag every student who writes the word "practical". The measurement is
# in models/tell_measurements.json.
VOCAB_2026_GENERIC = ["challenge", "clearer", "matters", "practical", "quietly", "steady"]

# Abstract-noun use only: the page notes "landscape" is a tell as an *abstract*
# noun, and that the literal sense is not. Same for "testament".
ABSTRACT_LANDSCAPE = r"(?:evolving|digital|changing|shifting|broader|modern|current|global|competitive|educational|academic|political|economic|social|media|regulatory|technological)\s+landscape"

# ---------------------------------------------------------------------------
# Copula avoidance (source page: "Avoidance of basic copulatives")
# ---------------------------------------------------------------------------
COPULA_AVOIDANCE = [
    "serves as", "serve as", "stands as", "stand as", "marks a", "marking a",
    "functions as", "operates as", "represents a", "boasts a", "features a",
    "maintains a", "offers a", "refers to", "holds the distinction",
]

# ---------------------------------------------------------------------------
# Negative parallelism (source page: "Negative parallelisms", three sub-forms)
# ---------------------------------------------------------------------------
NEGATIVE_PARALLELISM_PATTERNS = [
    # Not just X, but also Y  /  not only X but Y
    r"\bnot\s+(?:only|just|merely|simply)\b[^.!?]{0,180}?\bbut\b",
    # It's not X, it's Y  /  this isn't just X — it's Y
    r"\b(?:it|this|that|they|he|she)(?:'s|\s+is|\s+are|\s+was|\s+were)\s+not\s+"
    r"(?:just|only|merely)?[^.!?]{0,100}?[,;:\u2014-]\s*(?:it|this|that|they)(?:'s|\s+is)\b",
    # Not X, but Y
    r"\bnot\s+[^.!?]{0,100}?,\s*but\s+(?:rather\s+)?",
    # Y rather than X
    r"\brather\s+than\b",
    # X isn't just Y — it's Z
    r"\b(?:isn't|aren't|wasn't|weren't|doesn't|don't)\s+(?:just|only|merely)\b",
]

# ---------------------------------------------------------------------------
# Superficial -ing tails (source page: "Superficial analyses")
# A present-participle clause attached after a comma, closing the sentence.
# ---------------------------------------------------------------------------
PARTICIPLE_TAIL = (
    r",\s+(?:highlighting|underscoring|emphasi[sz]ing|fostering|showcasing|"
    r"reflecting|symboli[sz]ing|ensuring|enabling|allowing|contributing|"
    r"demonstrating|illustrating|cementing|solidifying|shaping|driving|"
    r"serving|creating|offering|providing|paving|marking|underscored|"
    r"highlighted|demonstrating)\b[^.!?]{0,160}[.!?]"
)

# ---------------------------------------------------------------------------
# Rule of three (source page: "Rule of three")
# Three coordinated items: "X, Y, and Z". Items capped at three words each so a
# long clause with two commas is not counted as a triple.
# ---------------------------------------------------------------------------
RULE_OF_THREE = (
    r"\b[a-z][\w'-]*(?:\s+[\w'-]+){0,2},\s+[a-z][\w'-]*(?:\s+[\w'-]+){0,2}"
    r",\s+(?:and|or)\s+[a-z][\w'-]*(?:\s+[\w'-]+){0,2}"
)

# ---------------------------------------------------------------------------
# Signs of human writing (source page §11 "Syntax")
# The page lists these as empirically *more common in human text*. They are
# measured as evidence that a document is human, never as proof.
# ---------------------------------------------------------------------------
# Complex/stiff synonym on the AI side, plain verb on the human side.
STIFF_TO_PLAIN = [
    ("authored", "wrote"),
    ("relocated", "moved"),
    ("utilized", "used"),
    ("utilised", "used"),
    ("attempted", "tried"),
    ("passed away", "died"),
    ("facilitated", "helped"),
]
QUALIFIERS = ["very", "perhaps", "tends to", "tend to", "honestly", "kind of", "sort of"]
WORDY_CONSTRUCTIONS = ["as a result of", "in order to", "all of the", "a part of", "the fact that"]
SIMPLE_COPULA = [r"\bthere\s+(?:is|are)\s+(?:a|an|the)\b", r"\bit\s+(?:has|had)\s+(?:a|an)\b"]
SUPERLATIVE = (
    r"\b(?:one\s+of\s+the\s+(?:best|most|greatest|finest|largest|oldest|leading)|"
    r"(?:is|was)\s+the\s+only|(?:is|was)\s+the\s+first|the\s+only\s+one)\b"
)

# ---------------------------------------------------------------------------
# Copy-paste artefacts (source page §5 "Communication intended for the user",
# §5.3 "Phrasal templates", §7.6 "utm_source=")
# Evidence only — see the module docstring for why these are not model input.
# ---------------------------------------------------------------------------
CHATBOT_PREAMBLE = [
    "certainly!", "certainly,", "of course!", "here is a", "here's a",
    "i hope this helps", "i hope this message finds you well",
    "you're absolutely right", "is there anything else", "would you like me to",
    "let me know if", "more detailed breakdown", "as an ai language model",
    "i cannot browse", "i don't have access to real-time",
]
HEDGING_DISCLAIMER = [
    "while specific details are limited", "while specific information",
    "not widely available", "not widely documented", "not widely disclosed",
    "based on available information", "does not by itself establish",
    "in the provided sources", "in the available sources",
    "should be treated as", "should not be confused with",
    "the information provided does not",
]
SOURCE_TRACKING = [
    "utm_source=openai", "utm_source=chatgpt.com", "utm_source=copilot.com",
    "referrer=grok.com",
]


# ---------------------------------------------------------------------------
# Compilation helpers
# ---------------------------------------------------------------------------
def _phrase(term: str) -> str:
    return r"\b" + re.escape(term).replace(r"\ ", r"\s+") + r"\b"


def _compile(phrases: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    return [(p, re.compile(_phrase(p), re.IGNORECASE)) for p in phrases]


def _compile_terms(phrases: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    """Same as _compile but without the trailing boundary problem for "!" endings."""
    out = []
    for p in phrases:
        pattern = _phrase(p) if p[-1].isalnum() else r"\b" + re.escape(p).replace(r"\ ", r"\s+")
        out.append((p, re.compile(pattern, re.IGNORECASE)))
    return out


AI_VOCAB_ERA: dict[str, list[str]] = {
    "2023-24": VOCAB_2023_24,
    "2024-25": VOCAB_2024_25,
    "2025-26": VOCAB_2025_26,
    "2026+": VOCAB_2026_ON,
}

LEXICONS: dict[str, dict] = {
    "ai_vocab_2023": {
        "label": "AI vocabulary · 2023-24 (GPT-4)",
        "anchor": "Language and grammar § High density of \u201cAI vocabulary\u201d words",
        "note": "The GPT-4 era list. The page records that delve fell away in 2025.",
        "terms": _compile(VOCAB_2023_24),
    },
    "ai_vocab_2024": {
        "label": "AI vocabulary · 2024-25 (GPT-4o)",
        "anchor": "Language and grammar § High density of \u201cAI vocabulary\u201d words",
        "note": "The GPT-4o era list: align with, fostering, showcasing.",
        "terms": _compile(VOCAB_2024_25),
    },
    "ai_vocab_2025": {
        "label": "AI vocabulary · 2025-26 (GPT-5)",
        "anchor": "Language and grammar § High density of \u201cAI vocabulary\u201d words",
        "note": "The GPT-5 era list: emphasizing, enhance, highlighting, showcasing.",
        "terms": _compile(VOCAB_2025_26),
    },
    "ai_vocab_2026": {
        "label": "AI vocabulary · 2026+ (GPT-6)",
        "anchor": "Language and grammar § High density of \u201cAI vocabulary\u201d words",
        "note": "The current list. Only its distinctive members are scored; see VOCAB_2026_GENERIC.",
        "terms": _compile(VOCAB_2026_ON),
    },
    "copula_avoidance": {
        "label": "Copula avoidance",
        "anchor": "Language and grammar § Avoidance of basic copulatives",
        "note": "\u201cserves as\u201d where a human would write \u201cis\u201d.",
        "terms": _compile(COPULA_AVOIDANCE),
    },
    "vague_attribution": {
        "label": "Vague attribution",
        "anchor": "Content § Vague attributions and overgeneralization of opinions",
        "note": "Opinions pinned on unnamed experts or studies.",
        "terms": _compile([
            "experts argue", "experts say", "observers have", "critics argue",
            "studies show", "research suggests", "research shows", "industry reports",
            "many believe", "it is widely", "scholars note", "sources say",
            "has been described as", "is considered by many", "some argue",
        ]),
    },
    "formulaic_framing": {
        "label": "Formulaic framing",
        "anchor": "Content § Undue emphasis on significance, legacy, and broader trends",
        "note": "\u201cin today's\u2026\u201d, \u201cit is important to note\u2026\u201d openers.",
        "terms": _compile([
            "in today's", "in the realm of", "when it comes to", "it is important to note",
            "it's important to note", "it is worth noting", "it's worth noting",
            "at the end of the day", "let's dive", "dive into", "in an era of",
            "as we navigate", "plays a crucial role", "plays a vital role",
            "a testament to", "rich tapestry",
        ]),
    },
}

# Compiled detectors that are patterns rather than phrase lists.
NEGATIVE_RE = [re.compile(p, re.IGNORECASE) for p in NEGATIVE_PARALLELISM_PATTERNS]
PARTICIPLE_RE = re.compile(PARTICIPLE_TAIL, re.IGNORECASE)
RULE_OF_THREE_RE = re.compile(RULE_OF_THREE, re.IGNORECASE)
LANDSCAPE_RE = re.compile(ABSTRACT_LANDSCAPE, re.IGNORECASE)
SIMPLE_COPULA_RE = [re.compile(p, re.IGNORECASE) for p in SIMPLE_COPULA]
STIFF_RE = [(stiff, plain, re.compile(_phrase(stiff), re.IGNORECASE), re.compile(_phrase(plain), re.IGNORECASE))
            for stiff, plain in STIFF_TO_PLAIN]
QUALIFIER_RE = _compile(QUALIFIERS)
WORDY_RE = _compile(WORDY_CONSTRUCTIONS)
SUPERLATIVE_RE = re.compile(SUPERLATIVE, re.IGNORECASE)

# The five §11 families, as one table so the UI and the relief maths agree.
HUMAN_FAMILIES: dict[str, dict] = {
    "qualifiers": {
        "label": "Qualifiers and intensifiers",
        "anchor": "Signs of human writing § Syntax",
        "note": "\u201cvery\u201d, \u201cperhaps\u201d, \u201ctends to\u201d \u2014 listed as human-side.",
        "patterns": [p for _, p in QUALIFIER_RE],
        "terms": QUALIFIERS,
    },
    "simple_copula": {
        "label": "Simple is/has phrases",
        "anchor": "Signs of human writing § Syntax",
        "note": "\u201cthere is a\u201d, \u201cit has a\u201d \u2014 the construction LLMs avoid.",
        "patterns": SIMPLE_COPULA_RE,
        "terms": ["there is a", "it has a"],
    },
    "plain_verbs": {
        "label": "Plain verbs over stiff synonyms",
        "anchor": "Signs of human writing § Syntax",
        "note": "\u201cwrote\u201d not \u201cauthored\u201d, \u201cused\u201d not \u201cutilized\u201d.",
        "patterns": [plain_re for _, _, _, plain_re in STIFF_RE],
        "terms": [plain for _, plain in STIFF_TO_PLAIN],
    },
    "wordy": {
        "label": "Wordy constructions",
        "anchor": "Signs of human writing § Syntax",
        "note": "\u201cin order to\u201d, \u201cthe fact that\u201d \u2014 human-side padding.",
        "patterns": [p for _, p in WORDY_RE],
        "terms": WORDY_CONSTRUCTIONS,
    },
    "superlatives": {
        "label": "Superlative and definitive statements",
        "anchor": "Signs of human writing § Syntax",
        "note": "\u201cone of the best\u201d, \u201cis the only\u201d \u2014 listed as human-side.",
        "patterns": [SUPERLATIVE_RE],
        "terms": ["one of the best", "is the only", "is the first"],
    },
}

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]*")
EM_DASH_RE = re.compile(r"[\u2014\u2013]|(?:\s--\s)")
MARKDOWN_RE = re.compile(r"(\*\*|__|^#{1,6}\s|^\s*[-*+]\s|^\s*\d+\.\s|`{1,3})", re.MULTILINE)
EMOJI_RE = re.compile(
    "[" "\U0001F300-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F1E6-\U0001F1FF" "]"
)
CURLY_QUOTE_RE = re.compile(r"[\u2018\u2019\u201C\u201D]")
TEMPLATE_SLOT_RE = re.compile(
    r"\[(?:your|article|enter|insert|topic|specific|name|date|company|reason|brief)[^\]\n]{0,40}\]",
    re.IGNORECASE,
)
PREAMBLE_TERMS = _compile_terms(CHATBOT_PREAMBLE)
HEDGING_TERMS = _compile_terms(HEDGING_DISCLAIMER)
TRACKING_TERMS = _compile_terms(SOURCE_TRACKING)


def _count(text: str, pattern: re.Pattern[str]) -> int:
    return len(pattern.findall(text or ""))


def _sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_RE.findall(text or "") if s.strip()]


# ---------------------------------------------------------------------------
# Measured densities (ablation input)
# ---------------------------------------------------------------------------
def tell_densities(text: str) -> dict[str, float]:
    """Length-normalised measurements. Model input for the ablation only.

    Densities are per 100 words except the ones that are ratios by definition
    (copula avoidance, plain-verb preference) — a ratio is already independent
    of length, so dividing it again would be noise. Artifact flags are not here
    on purpose: see the module docstring.
    """
    text = text or ""
    words = WORD_RE.findall(text)
    n_words = max(1, len(words))
    per_100 = 100.0 / n_words
    sentences = _sentences(text)
    n_sentences = max(1, len(sentences))

    out: dict[str, float] = {}

    # Era-tagged vocabulary.
    for era in ("2023", "2024", "2025", "2026"):
        spec = LEXICONS[f"ai_vocab_{era}"]
        hits = sum(_count(text, pattern) for _, pattern in spec["terms"])
        out[f"ai_vocab_{era}_density"] = float(hits * per_100)

    # Abstract "landscape" is counted once, in the 2023 bucket's spirit.
    out["abstract_landscape_density"] = float(_count(text, LANDSCAPE_RE) * per_100)

    # Copula avoidance as a ratio against plain is/are/was/were.
    avoidance = sum(_count(text, pattern) for _, pattern in LEXICONS["copula_avoidance"]["terms"])
    plain = len(re.findall(r"\b(?:is|are|was|were)\b", text, re.IGNORECASE))
    out["copula_avoidance_ratio"] = float(avoidance / (avoidance + plain)) if (avoidance + plain) else 0.0

    # Negative parallelism, all three sub-forms, per sentence (the page's unit).
    out["negative_parallelism_density"] = float(
        sum(_count(text, p) for p in NEGATIVE_RE) * per_100
    )

    # Superficial -ing tail: per sentence, because the construction is one clause.
    out["participial_tail_density"] = float(_count(text, PARTICIPLE_RE) / n_sentences)

    # Rule of three: per sentence.
    out["rule_of_three_density"] = float(_count(text, RULE_OF_THREE_RE) / n_sentences)

    # Vague attribution and formulaic framing stay as phrase densities.
    for key in ("vague_attribution", "formulaic_framing"):
        hits = sum(_count(text, pattern) for _, pattern in LEXICONS[key]["terms"])
        out[f"{key}_density"] = float(hits * per_100)

    # Human-side signals (§11).
    stiff = plain_verbs = 0
    for _, _, stiff_re, plain_re in STIFF_RE:
        stiff += _count(text, stiff_re)
        plain_verbs += _count(text, plain_re)
    out["plain_verb_ratio"] = float(plain_verbs / (plain_verbs + stiff)) if (plain_verbs + stiff) else 0.0

    out["qualifier_density"] = float(
        sum(_count(text, p) for _, p in QUALIFIER_RE) * per_100
    )
    out["simple_copula_density"] = float(
        sum(_count(text, p) for p in SIMPLE_COPULA_RE) * per_100
    )
    out["wordy_construction_density"] = float(
        sum(_count(text, p) for _, p in WORDY_RE) * per_100
    )

    out["em_dash_density"] = float(_count(text, EM_DASH_RE) * 1000.0 / max(1, len(text)))
    return out


# ---------------------------------------------------------------------------
# Human-side signals (§11) and the relief they justify
# ---------------------------------------------------------------------------
def human_signals(text: str, limit: int = 3) -> dict:
    """Counts for the five §11 families, plus a bounded relief.

    `boost` is 0-1: hits per 100 words against `C.HUMAN_RELIEF["full_at_per_100"]`.
    `relative_drop` is the fraction of a score those signals may remove. The
    caller applies the absolute cap, because a corpus-free ratio must not be
    allowed to rewrite a confident number.

    Measured caveat, recorded in models/tell_measurements.json: on the held-out
    split these signals separate human from AI essays far less than the page's
    framing suggests (qualifiers is the only family with real signal; the rest
    sit at AUC 0.47-0.52). The relief is therefore capped and gated, never
    presented as evidence of authorship.
    """
    text = text or ""
    words = WORD_RE.findall(text)
    n_words = max(1, len(words))
    per_100_scale = 100.0 / n_words

    families: list[dict] = []
    total = 0
    for key, spec in HUMAN_FAMILIES.items():
        count = sum(_count(text, pattern) for pattern in spec["patterns"])
        if not count:
            continue
        total += count
        note = spec["note"]
        if key == "plain_verbs":
            stiff = sum(_count(text, pattern) for _, _, pattern, _ in STIFF_RE)
            note = (
                f"{count} plain verb(s) against {stiff} stiff synonym(s) — "
                "the page records the plain form as more common in human writing."
            )
        families.append({
            "key": key, "label": spec["label"], "anchor": spec["anchor"],
            "note": note, "count": count,
            "density": round(count * per_100_scale, 3),
            "examples": _snippets(text, spec["patterns"], limit),
        })

    per_100 = total * per_100_scale
    boost = 0.0
    if per_100 > 0:
        boost = min(1.0, per_100 / C.HUMAN_RELIEF["full_at_per_100"])
    return {
        "total": total,
        "per_100_words": round(per_100, 3),
        "boost": round(boost, 3),
        "relative_drop": round(C.HUMAN_RELIEF["max_relative"] * boost, 4),
        "families": families,
    }


# ---------------------------------------------------------------------------
# Artifact flags (evidence only)
# ---------------------------------------------------------------------------
def artifact_flags(text: str) -> list[dict]:
    """Copy-paste trails. Never model input — see the module docstring."""
    text = text or ""
    groups = (
        ("chatbot_preamble", "Chatbot preamble", CHATBOT_PREAMBLE, PREAMBLE_TERMS,
         "Communication intended for the user § Collaborative communication",
         "A reply wrapper travelled with the text: the student pasted the chat, not an essay."),
        ("hedging_disclaimer", "Hedging disclaimer", HEDGING_DISCLAIMER, HEDGING_TERMS,
         "Communication intended for the user § Hedging disclaimers",
         "A source-availability disclaimer an essay has no reason to contain."),
        ("source_tracking", "Source-tracking parameter", SOURCE_TRACKING, TRACKING_TERMS,
         "Citations § utm_source=",
         "A UTM or referrer parameter copied from a chatbot's link."),
    )
    found = []
    for key, label, phrases, compiled, anchor, note in groups:
        examples = []
        total = 0
        for phrase, pattern in compiled:
            hits = pattern.findall(text)
            if hits:
                total += len(hits)
                if phrase not in examples:
                    examples.append(phrase)
        if total:
            found.append({"key": key, "label": label, "anchor": anchor, "note": note,
                          "count": total, "examples": examples[:4]})

    slots = TEMPLATE_SLOT_RE.findall(text)
    if slots:
        found.append({
            "key": "template_slot", "label": "Unfilled template slot",
            "anchor": "Communication intended for the user § Phrasal templates and placeholder text",
            "note": "A fill-in-the-blank the user was supposed to replace.",
            "count": len(slots), "examples": sorted(set(s.lower() for s in slots))[:4],
        })
    return found


# ---------------------------------------------------------------------------
# UI evidence
# ---------------------------------------------------------------------------
def surface_tells(text: str, limit: int = 3) -> list[dict]:
    """Counted, quoted evidence for the UI. Ordered by hit count.

    `examples` are the literal matched phrases, lower-cased, de-duplicated —
    not paraphrases, so a reader can find them in the document.
    """
    text = text or ""
    words = WORD_RE.findall(text)
    n_words = max(1, len(words))
    per_100 = 100.0 / n_words
    sentences = _sentences(text)
    n_sentences = max(1, len(sentences))
    found: list[dict] = []

    # --- style: phrase lexicons -------------------------------------------
    for key, spec in LEXICONS.items():
        examples: list[str] = []
        total = 0
        for phrase, pattern in spec["terms"]:
            hits = pattern.findall(text)
            if hits:
                total += len(hits)
                if phrase not in examples:
                    examples.append(phrase)
        if total:
            found.append({
                "key": key, "kind": "style",
                "label": spec["label"], "anchor": spec["anchor"], "note": spec["note"],
                "count": total, "density": round(total * per_100, 3),
                "examples": examples[:limit],
            })

    # --- style: pattern detectors -----------------------------------------
    neg = sum(_count(text, p) for p in NEGATIVE_RE)
    if neg:
        found.append({
            "key": "negative_parallelism", "kind": "style",
            "label": "Negative parallelism",
            "anchor": "Language and grammar § Negative parallelisms",
            "note": "\u201cnot only X but also Y\u201d, \u201cnot X, but Y\u201d, \u201cY rather than X\u201d.",
            "count": neg, "density": round(neg * per_100, 3),
            "examples": _snippets(text, NEGATIVE_RE, limit),
        })

    tails = _count(text, PARTICIPLE_RE)
    if tails:
        found.append({
            "key": "participial_tail", "kind": "style",
            "label": "Superficial -ing tail",
            "anchor": "Content § Superficial analyses",
            "note": "A comma then a participle asserting significance, closing the sentence.",
            "count": tails, "density": round(tails / n_sentences, 3),
            "examples": _snippets(text, [PARTICIPLE_RE], limit),
        })

    triples = _count(text, RULE_OF_THREE_RE)
    if triples:
        found.append({
            "key": "rule_of_three", "kind": "style",
            "label": "Rule of three",
            "anchor": "Language and grammar § Rule of three",
            "note": "\u201cX, Y, and Z\u201d — three coordinated items.",
            "count": triples, "density": round(triples / n_sentences, 3),
            "examples": _snippets(text, [RULE_OF_THREE_RE], limit),
        })

    copula_hits = next((t for t in found if t["key"] == "copula_avoidance"), None)
    if copula_hits:
        plain = len(re.findall(r"\b(?:is|are|was|were)\b", text, re.IGNORECASE))
        ratio = copula_hits["count"] / max(1, copula_hits["count"] + plain)
        copula_hits["ratio"] = round(ratio, 3)
        copula_hits["note"] = (
            f"\u201cserves as\u201d where a human would write \u201cis\u201d — "
            f"{copula_hits['count']} substitution(s) against {plain} plain is/are/was/were."
        )

    # --- human-side signals (§11) ------------------------------------------
    # The same families, counts and notes that human_signals() returns, so the
    # evidence panel and the relief arithmetic cannot drift apart.
    for family in human_signals(text, limit)["families"]:
        found.append({**family, "kind": "human"})

    # --- artifacts: strongest evidence, reported separately ----------------
    for art in artifact_flags(text):
        found.append({**art, "kind": "artifact", "density": None})

    found.sort(key=lambda t: (t["kind"] != "artifact", -t["count"], t["key"]))

    # Markup irregularities are reported separately: they are formatting, not prose.
    markup = {
        "markdown_marks": _count(text, MARKDOWN_RE),
        "emoji": _count(text, EMOJI_RE),
        "curly_quotes": _count(text, CURLY_QUOTE_RE),
        "em_dashes": _count(text, EM_DASH_RE),
    }
    if any(markup.values()):
        found.append({
            "key": "markup", "kind": "format",
            "label": "Markup and typography",
            "anchor": "Markup irregularities",
            "note": "Formatting artefacts a chat window leaves behind.",
            "count": sum(markup.values()), "density": None,
            "examples": [f"{k.replace('_', ' ')} ×{v}" for k, v in markup.items() if v],
        })
    return found


def _snippets(text: str, patterns: list[re.Pattern[str]], limit: int) -> list[str]:
    """The literal matched span, trimmed — so a reader can find it in the text."""
    out: list[str] = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            span = match.group(0).strip()
            if len(span) > 70:
                span = span[:67].rstrip() + "…"
            if span.lower() not in out:
                out.append(span.lower())
            if len(out) >= limit:
                return out
    return out


def artifact_score(text: str) -> float:
    """0-1 confidence that the document still carries a chat wrapper.

    Not a probability: each artifact group contributes a fixed amount because
    the presence of any one of them is already unusual in a written essay.
    """
    groups = {a["key"] for a in artifact_flags(text)}
    if not groups:
        return 0.0
    weights = {"chatbot_preamble": 0.55, "hedging_disclaimer": 0.25,
               "source_tracking": 0.6, "template_slot": 0.35}
    return float(min(1.0, sum(weights.get(g, 0.2) for g in groups)))


def inventory() -> dict:
    """Every term the module scores, with its source section — used by the docs."""
    return {
        "eras": {era: terms for era, terms in AI_VOCAB_ERA.items()},
        "copula_avoidance": COPULA_AVOIDANCE,
        "negative_parallelism": NEGATIVE_PARALLELISM_PATTERNS,
        "participial_tail": list(dict.fromkeys(re.findall(r"[a-z]{4,}", PARTICIPLE_TAIL))),
        "rule_of_three": RULE_OF_THREE,
        "stiff_to_plain": [{"stiff": s, "plain": p} for s, p in STIFF_TO_PLAIN],
        "qualifiers": QUALIFIERS,
        "simple_copula": [p for p in SIMPLE_COPULA],
        "wordy": WORDY_CONSTRUCTIONS,
        "superlative": SUPERLATIVE,
        "human_families": {
            key: {"label": spec["label"], "anchor": spec["anchor"], "terms": spec["terms"]}
            for key, spec in HUMAN_FAMILIES.items()
        },
        "relief": dict(C.HUMAN_RELIEF),
        "artifacts": {
            "chatbot_preamble": CHATBOT_PREAMBLE,
            "hedging_disclaimer": HEDGING_DISCLAIMER,
            "source_tracking": SOURCE_TRACKING,
        },
        "excluded_generic_2026": VOCAB_2026_GENERIC,
    }
