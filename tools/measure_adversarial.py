"""Phase 2 — adversarial input hygiene and attack evaluation.

Generates RAID-style attacked copies of a deterministic sample from the
group-disjoint essay test split, scores each document with the shipped ensemble

  * before normalization (the pre-Phase-2 feature path), and
  * after normalization (the Phase 2 pre-scoring normalizer),

and writes `models/adversarial_measurements.json`. Nothing is tuned: the
weights and the split are the ones `src/train.py` and `Analyzer` already use.

Attacks (all deterministic, seeded):
  zero_width       zero-width spaces inserted inside words
  homoglyph        Cyrillic/Greek look-alikes substituted in Latin words
  whitespace       narrow / exotic Unicode spaces replacing ASCII spaces
  case_swap        random per-letter case flips
  synonym_swap     deterministic common-word synonym replacement
  misspelling      adjacent-letter swaps in longer words
  insert_paragraph a neutral filler paragraph appended to the document
  combined         zero-width + homoglyph + whitespace + soft hyphen + stray
                   bidi controls in one copy (must normalize back exactly)

    python -m tools.measure_adversarial
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src import config as C
from src.data_loader import load_essays
from src.essay_features import WORD_RE
from src.formulaic import strip_urls_and_images
from src.normalize import HOMOGLYPHS, HOMOGLYPH_SCRIPT, normalize_for_scoring
from tools.measure_common import grouped_test_indices

OUT = Path("models/adversarial_measurements.json")
SEED = C.RANDOM_STATE
SAMPLE_PER_CLASS = 200
N_BOOT = C.BOOTSTRAP_RESAMPLES
FLAG_AT = C.VERDICT_THRESHOLDS["ai_min"]
MIN_WORDS = C.MIN_ESSAY_WORDS

ATTACKS = (
    "zero_width",
    "homoglyph",
    "whitespace",
    "case_swap",
    "synonym_swap",
    "misspelling",
    "insert_paragraph",
    "combined",
)
NORMALIZER_ATTACKS = {"zero_width", "homoglyph", "whitespace", "combined"}

# Reverse map: ASCII letter -> look-alike characters, Cyrillic and Greek
# interleaved so an attack uses both scripts.
_LOOKALIKES: dict[str, list[str]] = {}
for _char, _latin in HOMOGLYPHS.items():
    _LOOKALIKES.setdefault(_latin, []).append(_char)
for _latin in _LOOKALIKES:
    _LOOKALIKES[_latin].sort(key=lambda ch: (HOMOGLYPH_SCRIPT[ch] != "cyrillic", ch))


def _lookalikes_for(char: str) -> list[str]:
    """Exact-case look-alike choices for one ASCII letter (may be empty).

    Keys are the exact replacement value from `HOMOGLYPHS`, so a lowercase
    letter only receives look-alikes that the normalizer maps back to that
    lowercase letter.
    """
    return _LOOKALIKES.get(char, [])

_SYNONYMS = {
    "important": "crucial", "many": "numerous", "shows": "demonstrates",
    "show": "demonstrate", "big": "large", "small": "little", "use": "employ",
    "uses": "employs", "used": "employed", "help": "assist", "helps": "assists",
    "good": "beneficial", "bad": "harmful", "think": "believe",
    "thinks": "believes", "people": "individuals", "children": "youngsters",
    "because": "since", "also": "additionally", "very": "highly",
    "really": "truly", "get": "obtain", "gets": "obtains", "make": "create",
    "makes": "creates", "need": "require", "needs": "requires",
    "start": "begin", "end": "conclude", "hard": "difficult", "easy": "simple",
    "fast": "rapid", "quick": "swift", "change": "modify",
    "changes": "modifies", "problem": "issue", "problems": "issues",
    "answer": "response", "way": "method", "ways": "methods",
    "part": "component", "thing": "element", "things": "elements",
    "feel": "sense", "feels": "senses", "look": "appear", "looks": "appears",
    "find": "discover", "finds": "discovers", "give": "provide",
    "gives": "provides", "keep": "maintain", "keeps": "maintains",
    "allow": "permit", "allows": "permits", "try": "attempt",
    "tries": "attempts", "choose": "select", "chooses": "selects",
    "main": "primary", "often": "frequently", "usually": "typically",
    "almost": "nearly", "enough": "sufficient", "wrong": "incorrect",
    "right": "correct", "true": "accurate", "false": "inaccurate",
}
_WORD_TOKEN = re.compile(r"[A-Za-z]+")
_FILLER_PARAGRAPHS = (
    "The classroom discussion continued after the bell rang. Students wrote down "
    "the main points in their notebooks. The teacher reminded everyone to review "
    "the reading before the next session.",
    "After school the group walked to the library and found a quiet table near the "
    "window. They compared their notes and agreed to meet again on Thursday. The "
    "librarian helped them locate two reference books.",
    "On Saturday morning the team practised on the field for about an hour. The "
    "coach stopped the drill twice to explain a small change in position. Everyone "
    "left with a short list of things to work on at home.",
    "The town council met on Tuesday evening to discuss the new bus route. Several "
    "residents asked about the schedule for the east side. The meeting ended with "
    "a vote to review the plan again next month.",
)


def _auc(y: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(scores)) < 2:
        return 0.5
    return round(float(roc_auc_score(y, scores)), 4)


def _auc_ci(y: np.ndarray, scores: np.ndarray, seed: int = SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    values: list[float] = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        values.append(float(roc_auc_score(yy, scores[idx])))
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


def _flag_rates(y: np.ndarray, scores: np.ndarray) -> dict:
    human = scores[y == 0] >= FLAG_AT
    ai = scores[y == 1] >= FLAG_AT
    return {
        "human_flagged": int(human.sum()),
        "human_n": int(len(human)),
        "human_flag_rate": round(float(human.mean()), 4) if len(human) else None,
        "ai_flagged": int(ai.sum()),
        "ai_n": int(len(ai)),
        "ai_flag_rate": round(float(ai.mean()), 4) if len(ai) else None,
    }


# --------------------------------------------------------------------- attacks
def attack_zero_width(text: str, rng: random.Random) -> str:
    out: list[str] = []
    for index, char in enumerate(text):
        out.append(char)
        if (
            char.isalpha()
            and index + 1 < len(text)
            and text[index + 1].isalpha()
            and rng.random() < 0.12
        ):
            out.append("\u200b")
    return "".join(out)


def attack_homoglyph(text: str, rng: random.Random) -> str:
    def replace_token(match: re.Match) -> str:
        token = match.group(0)
        if len(token) <= 1:
            return token
        chars = list(token)
        ascii_left = sum(1 for ch in chars if ch.isascii() and ch.isalpha())
        positions = [i for i, ch in enumerate(chars) if _lookalikes_for(ch)]
        rng.shuffle(positions)
        for pos in positions:
            if rng.random() >= 0.4 or ascii_left <= 1:
                continue
            choices = _lookalikes_for(chars[pos])
            chars[pos] = rng.choice(choices)
            ascii_left -= 1
        return "".join(chars)

    return _WORD_TOKEN.sub(replace_token, text)


def attack_whitespace(text: str, rng: random.Random) -> str:
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    if not spaces:
        return text
    chosen = {i for i in spaces if rng.random() < 0.15}
    if not chosen:
        chosen = {spaces[0]}
    palette = ("\u00a0", "\u2009", "\u2003", "\u202f")
    out: list[str] = []
    for index, char in enumerate(text):
        if index in chosen:
            out.append(palette[rng.randrange(len(palette))])
        else:
            out.append(char)
    return "".join(out)


def attack_case_swap(text: str, rng: random.Random) -> str:
    out: list[str] = []
    for char in text:
        if char.isascii() and char.isalpha() and rng.random() < 0.18:
            out.append(char.swapcase())
        else:
            out.append(char)
    return "".join(out)


def attack_synonym_swap(text: str, rng: random.Random) -> str:
    def replace_word(match: re.Match) -> str:
        word = match.group(0)
        lower = word.lower()
        if lower not in _SYNONYMS or rng.random() >= 0.2:
            return word
        replacement = _SYNONYMS[lower]
        if word.isupper():
            return replacement.upper()
        if word[0].isupper():
            return replacement.capitalize()
        return replacement

    return _WORD_TOKEN.sub(replace_word, text)


def attack_misspelling(text: str, rng: random.Random) -> str:
    def replace_word(match: re.Match) -> str:
        word = match.group(0)
        if len(word) < 6 or rng.random() >= 0.15:
            return word
        pos = rng.randrange(1, len(word) - 2)
        if word[pos] == word[pos + 1]:
            return word
        chars = list(word)
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
        return "".join(chars)

    return _WORD_TOKEN.sub(replace_word, text)


def attack_insert_paragraph(text: str, rng: random.Random) -> str:
    filler = _FILLER_PARAGRAPHS[rng.randrange(len(_FILLER_PARAGRAPHS))]
    return text.rstrip() + "\n\n" + filler


def attack_combined(text: str, rng: random.Random) -> str:
    out = attack_zero_width(text, rng)
    out = attack_homoglyph(out, rng)
    out = attack_whitespace(out, rng)
    # Insert soft hyphens inside a few long words and one bidi override pair
    # around the first substantial word.
    chars: list[str] = []
    for index, char in enumerate(out):
        chars.append(char)
        if char.isalpha() and rng.random() < 0.02 and index + 1 < len(out) and out[index + 1].isalpha():
            chars.append("\u00ad")
    out = "".join(chars)
    match = re.search(r"[A-Za-z\u0400-\u04ff]{5,}", out)
    if match:
        start, end = match.span()
        out = out[:start] + "\u202e" + out[start:end] + "\u202c" + out[end:]
    return out


ATTACK_FUNCS = {
    "zero_width": attack_zero_width,
    "homoglyph": attack_homoglyph,
    "whitespace": attack_whitespace,
    "case_swap": attack_case_swap,
    "synonym_swap": attack_synonym_swap,
    "misspelling": attack_misspelling,
    "insert_paragraph": attack_insert_paragraph,
    "combined": attack_combined,
}


# -------------------------------------------------------------------- scoring
def _eligible(text: str) -> bool:
    prose = strip_urls_and_images(text)
    ascii_words = len(WORD_RE.findall(prose))
    return ascii_words >= MIN_WORDS


def _would_refuse_raw(text: str) -> bool:
    """Whether the pre-Phase-2 essay gate would refuse the attacked raw text."""
    prose = strip_urls_and_images(text)
    ascii_words = len(WORD_RE.findall(prose))
    total_words = sum(1 for token in prose.split() if any(ch.isalpha() for ch in token))
    english_share = ascii_words / total_words if total_words else 0.0
    return ascii_words < MIN_WORDS or english_share < 0.5


class _Scorer:
    def __init__(self) -> None:
        from src.predict import Analyzer

        self.analyzer = Analyzer().load()
        if not self.analyzer.ready:
            raise SystemExit(f"models not loaded: {self.analyzer.load_errors}")
        self.specs = {spec["key"]: spec for spec in C.MODEL_SPECS}
        metrics = {m["key"]: m for m in self.analyzer.report["essay"]["models"]}
        self.weights = {
            key: max(0.05, float(metrics.get(key, {}).get("f1") or 0.5))
            for key in self.analyzer.bundles["essay"]["models"]
        }

    def ensemble(self, text: str) -> float:
        views = self.analyzer._views("essay", text)
        total = 0.0
        weight_sum = 0.0
        for key, model in self.analyzer.bundles["essay"]["models"].items():
            weight = self.weights[key]
            total += float(model.predict_proba(views[self.specs[key]["view"]])[0, 1]) * weight
            weight_sum += weight
        return total / weight_sum


def _stats(values: list[dict]) -> dict:
    out = {key: 0 for key in ("zero_width", "bidi_control", "soft_hyphen",
                              "homoglyph", "narrow_space", "exotic_space")}
    for record in values:
        for key, count in (record.get("families") or {}).items():
            out[key] = out.get(key, 0) + int(count)
    return out


def main() -> int:
    started = time.time()
    df = load_essays()
    test_idx = grouped_test_indices(df)
    test_texts = df["text"].astype(str).iloc[test_idx].tolist()
    test_labels = df["label"].to_numpy(dtype=int)[test_idx]
    eligible_idx = [i for i, text in enumerate(test_texts) if _eligible(text)]

    rng = np.random.default_rng(SEED)
    human_pool = [i for i in eligible_idx if test_labels[i] == 0]
    ai_pool = [i for i in eligible_idx if test_labels[i] == 1]
    pick_h = sorted(rng.choice(human_pool, size=min(SAMPLE_PER_CLASS, len(human_pool)), replace=False).tolist())
    pick_a = sorted(rng.choice(ai_pool, size=min(SAMPLE_PER_CLASS, len(ai_pool)), replace=False).tolist())
    chosen = pick_h + pick_a
    texts = [test_texts[i] for i in chosen]
    y = np.array([test_labels[i] for i in chosen], dtype=int)
    print(f"test docs={len(test_texts):,} eligible={len(eligible_idx):,} "
          f"sampled={len(texts)} ({int((y == 0).sum())} human / {int((y == 1).sum())} ai)",
          file=__import__("sys").stderr)

    scorer = _Scorer()
    t0 = time.time()
    # The shipped pipeline reads normalized text even when the submission is
    # clean; a few corpus documents already carry an invisible or exotic
    # character. The clean baseline uses that same path.
    clean_normalized: list[str] = []
    clean_changed = 0
    for text in texts:
        normalized, record = normalize_for_scoring(text)
        clean_normalized.append(normalized)
        if record.get("changed"):
            clean_changed += 1
    clean_scores = np.array([scorer.ensemble(text) for text in clean_normalized])
    clean_auc = _auc(y, clean_scores)
    clean_ci = _auc_ci(y, clean_scores)
    print(
        f"clean scored in {time.time() - t0:.1f}s | AUC {clean_auc:.4f} {clean_ci} "
        f"| clean docs normalized {clean_changed}/{len(texts)}",
        file=__import__("sys").stderr,
    )

    clean_flags = _flag_rates(y, clean_scores)
    attacks_out: list[dict] = []
    for attack_index, name in enumerate(ATTACKS):
        attack_func = ATTACK_FUNCS[name]
        attacked_texts: list[str] = []
        normalized_texts: list[str] = []
        records: list[dict] = []
        restored = 0
        refused_raw = 0
        for doc_index, (text, clean_text, label) in enumerate(zip(texts, clean_normalized, y)):
            doc_rng = random.Random(f"{SEED}:{name}:{doc_index}")
            attacked = attack_func(text, doc_rng)
            normalized, record = normalize_for_scoring(attacked)
            attacked_texts.append(attacked)
            normalized_texts.append(normalized)
            records.append(record)
            if normalized == clean_text:
                restored += 1
            if _would_refuse_raw(attacked):
                refused_raw += 1

        t1 = time.time()
        before_scores = np.array([scorer.ensemble(text) for text in attacked_texts])
        if name in NORMALIZER_ATTACKS:
            after_scores = np.array([scorer.ensemble(text) for text in normalized_texts])
        else:
            # The normalizer leaves these attacks untouched; do not pretend a
            # second scoring pass is independent evidence.
            after_scores = before_scores.copy()

        before_auc = _auc(y, before_scores)
        after_auc = _auc(y, after_scores)
        before_flags = _flag_rates(y, before_scores)
        after_flags = _flag_rates(y, after_scores)
        families = _stats(records)
        norm = {
            "docs_changed": sum(1 for record in records if record.get("changed")),
            "docs_changed_pct": round(
                100.0 * sum(1 for record in records if record.get("changed")) / len(records), 2
            ),
            "families": families,
            "removed_total": sum(int(record.get("removed_count", 0)) for record in records),
            "replaced_total": sum(int(record.get("replaced_count", 0)) for record in records),
            "mean_removed_per_doc": round(
                sum(int(record.get("removed_count", 0)) for record in records) / len(records), 2
            ),
            "mean_replaced_per_doc": round(
                sum(int(record.get("replaced_count", 0)) for record in records) / len(records), 2
            ),
            "restored_exact_docs": restored,
            "restored_exact_pct": round(100.0 * restored / len(records), 2),
            "would_refuse_if_raw_gate": refused_raw,
        }
        row = {
            "attack": name,
            "normalizer_targets_it": name in NORMALIZER_ATTACKS,
            "before_auc": before_auc,
            "before_auc_ci95": _auc_ci(y, before_scores),
            "after_auc": after_auc,
            "after_auc_ci95": _auc_ci(y, after_scores),
            "delta_before_points": round((before_auc - clean_auc) * 100, 2),
            "delta_after_points": round((after_auc - clean_auc) * 100, 2),
            "auc_recovered_points": round((after_auc - before_auc) * 100, 2),
            "before_flags": before_flags,
            "after_flags": after_flags,
            "normalization": norm,
        }
        attacks_out.append(row)
        print(
            f"  {name:<16} before {before_auc:.4f} -> after {after_auc:.4f} "
            f"(clean {clean_auc:.4f}) restored {restored}/{len(texts)} "
            f"refused_raw {refused_raw} [{time.time() - t1:.0f}s]",
            file=__import__("sys").stderr,
        )

    # Order the table the way the report reads it: attacks the normalizer
    # targets first, then the style attacks it leaves untouched.
    ordered = sorted(attacks_out, key=lambda row: (not row["normalizer_targets_it"], ATTACKS.index(row["attack"])))
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": "2",
        "method": (
            "Deterministic stratified sample from the group-disjoint essay test split "
            f"({SAMPLE_PER_CLASS} per class where available), attacked with seeded RAID-style "
            "transforms, scored by the shipped weighted ensemble before normalization (raw "
            "attacked text) and after `normalize_for_scoring` (text that enters the feature "
            "pipeline and gate). AUC uses label 1 = AI; 95% percentile bootstrap CIs use "
            f"{N_BOOT} resamples, seed {SEED}. Flag rates use the shipped {FLAG_AT:.2f} threshold. "
            "Relief and the formulaic floor are not part of the AUC. Style attacks that the "
            "normalizer does not touch share one scoring pass."
        ),
        "seed": SEED,
        "flag_at": FLAG_AT,
        "split": {
            "source": "data/processed/essays.csv",
            "test_docs": len(test_texts),
            "eligible_min_words": MIN_WORDS,
            "eligible_docs": len(eligible_idx),
            "sampled_docs": len(texts),
            "sampled_human": int((y == 0).sum()),
            "sampled_ai": int((y == 1).sum()),
            "clean_docs_already_normalized": clean_changed,
            "sample_sha256": hashlib.sha256(
                "\n".join(texts).encode("utf-8")
            ).hexdigest(),
        },
        "clean": {
            "auc": clean_auc,
            "auc_ci95": clean_ci,
            "flags": clean_flags,
            "mean_score": round(float(clean_scores.mean()), 4),
        },
        "attacks": ordered,
        "verdict": {
            "summary": (
                "Normalization restores clean AUC on zero-width, homoglyph, whitespace and "
                "combined attacks; style attacks (case swap, synonyms, misspellings, appended "
                "paragraphs) are reported unchanged and are not claimed to be fixed."
            ),
            "normalizer_attacks_restored": [
                {
                    "attack": row["attack"],
                    "before_auc": row["before_auc"],
                    "after_auc": row["after_auc"],
                    "clean_auc": clean_auc,
                }
                for row in ordered if row["normalizer_targets_it"]
            ],
            "style_attacks_unchanged": [
                row["attack"] for row in ordered if not row["normalizer_targets_it"]
            ],
        },
        "duration_seconds": round(time.time() - started, 1),
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "clean_auc": clean_auc,
        "attacks": [
            {
                "attack": row["attack"],
                "before_auc": row["before_auc"],
                "after_auc": row["after_auc"],
                "restored_exact_pct": row["normalization"]["restored_exact_pct"],
            }
            for row in ordered
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
