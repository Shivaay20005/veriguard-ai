"""Readability and closed-class lexical profile for English prose.

Grounded in Georgiou (2025), *Differentiating Between Human-Written and
AI-Generated Texts Using Automatically Extracted Linguistic Features*,
Information 16(11), 979 — the significant morphology/lexicon contrasts
(pronouns, auxiliaries, coordinating conjunctions, prepositions, function
words, difficult words) plus the readability spread.

Two honest limits, stated here rather than buried in a paper:
  * The paper is exploratory (5 human / 5 AI essays). It supplies hypotheses,
    not thresholds. Nothing below is hard-coded from its effect sizes.
  * Syllables are counted orthographically, not acoustically. The paper admits
    the same limitation for its grapheme-to-phoneme measures.

Everything returned is a ratio or an index computed from the text itself.
No model, no lookup table, no invented constants beyond the published formulas.
"""
from __future__ import annotations

import re

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
VOWEL_GROUP_RE = re.compile(r"[aeiouy]{1,2}")

# Closed classes. Deliberately conservative: a word joins a class only when its
# part of speech is unambiguous in running prose, because we have no tagger.
COORD_CONJ = frozenset({"and", "but", "or", "nor", "yet"})

PRONOUNS = frozenset({
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "mine", "yours", "hers", "ours",
    "theirs", "myself", "yourself", "himself", "herself", "itself", "ourselves",
    "themselves", "this", "these", "those", "who", "whom", "whose", "which",
    "someone", "something", "anyone", "anything", "everyone", "everything",
    "nobody", "nothing", "anybody", "everybody",
})

AUXILIARIES = frozenset({
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
})

PREPOSITIONS = frozenset({
    "of", "to", "in", "for", "on", "with", "at", "by", "from", "about", "as",
    "into", "through", "over", "between", "against", "during", "without",
    "before", "after", "under", "above", "across", "behind", "beyond", "within",
    "upon", "toward", "towards", "among", "around", "along", "beside", "despite",
    "except", "since", "until", "via", "per", "off", "out", "up", "down",
})

DETERMINERS = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "some", "any", "no",
    "every", "each", "either", "neither", "both", "all", "few", "many", "much",
    "more", "most", "other", "another", "such", "what", "whatever", "whichever",
})

# Function words = the grammatical scaffolding. Content words are its complement.
FUNCTION_WORDS = frozenset(
    COORD_CONJ
    | PRONOUNS
    | AUXILIARIES
    | PREPOSITIONS
    | DETERMINERS
    | {
        "if", "because", "than", "then", "so", "though", "although", "while",
        "where", "when", "unless", "whether", "not", "very", "too", "also",
        "just", "only", "own", "same", "there", "here", "now", "still", "even",
    }
)


def syllables(word: str) -> int:
    """Orthographic syllable estimate for one token.

    Standard vowel-group heuristic: strip a silent final -e / -es / -ed, count
    vowel groups, restore the syllabic -le ("table", "little"). Hyphens split
    first so "well-known" counts twice.
    """
    total = 0
    for part in re.split(r"[-']", word.lower()):
        token = re.sub(r"[^a-z]", "", part)
        if not token:
            continue
        if len(token) <= 3:
            total += 1
            continue
        stripped = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", token)
        stripped = re.sub(r"^y", "y", stripped)
        count = len(VOWEL_GROUP_RE.findall(stripped))
        if stripped.endswith("le") and len(stripped) > 2 and stripped[-3] not in "aeiouy":
            count += 1
        total += max(1, count)
    return max(1, total)


def lexical_profile(text: str) -> dict[str, float]:
    """Eight measured ratios/indices — the linguistic half of ESSAY_DENSE_FEATURES."""
    words = [w.lower() for w in WORD_RE.findall(text or "")]
    n_words = len(words)
    if not n_words:
        return {
            "avg_syllables_per_word": 0.0,
            "polysyllable_ratio": 0.0,
            "flesch_reading_ease": 0.0,
            "function_word_ratio": 0.0,
            "pronoun_ratio": 0.0,
            "auxiliary_ratio": 0.0,
            "coord_conjunction_ratio": 0.0,
            "preposition_ratio": 0.0,
        }

    syllable_counts = [syllables(w) for w in words]
    n_syllables = sum(syllable_counts)
    polysyllables = sum(1 for c in syllable_counts if c >= 3)

    # Sentence count from terminal punctuation; a fragment still counts as one.
    sentences = max(1, len(re.findall(r"[.!?]+(?:\s|$)", text or "")))
    words_per_sentence = n_words / sentences
    syllables_per_word = n_syllables / n_words

    # Flesch Reading Ease (1948). Higher = easier. Clamped only at the ends
    # where the formula would print an unreadable number for a fragment.
    flesch = 206.835 - 1.015 * words_per_sentence - 84.6 * syllables_per_word

    counts = {name: 0 for name in ("function", "pronoun", "auxiliary", "coord", "prep")}
    for w in words:
        if w in FUNCTION_WORDS:
            counts["function"] += 1
        if w in PRONOUNS:
            counts["pronoun"] += 1
        if w in AUXILIARIES:
            counts["auxiliary"] += 1
        if w in COORD_CONJ:
            counts["coord"] += 1
        if w in PREPOSITIONS:
            counts["prep"] += 1

    return {
        "avg_syllables_per_word": float(syllables_per_word),
        "polysyllable_ratio": float(polysyllables / n_words),
        "flesch_reading_ease": float(max(-60.0, min(120.0, flesch))),
        "function_word_ratio": float(counts["function"] / n_words),
        "pronoun_ratio": float(counts["pronoun"] / n_words),
        "auxiliary_ratio": float(counts["auxiliary"] / n_words),
        "coord_conjunction_ratio": float(counts["coord"] / n_words),
        "preposition_ratio": float(counts["prep"] / n_words),
    }
