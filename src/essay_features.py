"""Stylometric essay features + TF-IDF, combined into one sparse matrix.

Unit 2 of the syllabus lives here: dense statistical features are standardised,
high-dimensional text features are kept sparse, and the two blocks are hstacked.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import StandardScaler

from src.config import AI_BUZZWORDS, ESSAY_DENSE_FEATURES, MAX_FEATURES_ESSAY, SELECT_K
from src.linguistic import lexical_profile

# Documents used to build the n-gram vocabulary. Only the vocabulary; every
# document in the split is still transformed.
VOCAB_SAMPLE = 3000

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])|(?<=[.!?])\s*$")
PUNCT_RE = re.compile(r"[^\w\s]")
BUZZWORD_RE = {
    phrase: re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
    for phrase in AI_BUZZWORDS
}


def split_sentences(text: str) -> list[str]:
    """Sentence splitter that survives abbreviations reasonably well."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    raw = SENTENCE_RE.split(text)
    out: list[str] = []
    for chunk in raw:
        chunk = chunk.strip()
        if len(chunk) < 2:
            continue
        # Re-join fragments split after common abbreviations or initials.
        if out and re.search(r"\b(Mr|Mrs|Ms|Dr|Prof|vs|etc|e\.g|i\.e|Fig|No)\.$", out[-1]):
            out[-1] = f"{out[-1]} {chunk}"
        else:
            out.append(chunk)
    return out


def buzzword_hits(text: str) -> list[dict]:
    hits: list[dict] = []
    for phrase, pattern in BUZZWORD_RE.items():
        count = len(pattern.findall(text or ""))
        if count:
            hits.append({"term": phrase, "count": count, "weight": AI_BUZZWORDS[phrase]})
    hits.sort(key=lambda h: -(h["count"] * h["weight"]))
    return hits


def dense_features(text: str) -> dict[str, float]:
    """The eight numbers the model reasons over, plus nothing synthetic."""
    text = text or ""
    sentences = split_sentences(text)
    words = WORD_RE.findall(text.lower())
    n_words = len(words)
    n_chars = max(1, len(text))

    sentence_lengths = [len(WORD_RE.findall(s)) for s in sentences] or [0]
    counts = Counter(words)
    hapax = sum(1 for _, c in counts.items() if c == 1)
    buzz = sum(h["count"] * h["weight"] for h in buzzword_hits(text))

    return {
        "sentence_count": float(len(sentences)),
        "avg_sentence_length": float(np.mean(sentence_lengths)),
        "burstiness_std": float(np.std(sentence_lengths)),
        "type_token_ratio": float(len(counts) / n_words) if n_words else 0.0,
        "hapax_legomena_ratio": float(hapax / n_words) if n_words else 0.0,
        "avg_word_length": float(np.mean([len(w) for w in words])) if words else 0.0,
        "punctuation_density": float(len(PUNCT_RE.findall(text)) / n_chars),
        # Normalised per 100 words so essay length does not dominate the signal.
        "ai_buzzword_score": float(buzz / max(1.0, n_words / 100.0)),
        **lexical_profile(text),
    }


def dense_matrix(texts: list[str]) -> np.ndarray:
    rows = [dense_features(t) for t in texts]
    return np.array(
        [[r[name] for name in ESSAY_DENSE_FEATURES] for r in rows], dtype=np.float32
    )


class EssayFeaturizer:
    """Fitted preprocessing bundle: scaler + TF-IDF + chi2 selector.

    Sub-matrices exposed separately because each classifier family needs a
    different representation (MultinomialNB needs raw counts, KNN needs dense).
    """

    def __init__(
        self,
        max_features: int = MAX_FEATURES_ESSAY,
        top_k: int = SELECT_K,
        ngram_range: tuple[int, int] = (1, 3),
    ) -> None:
        self.max_features = max_features
        self.top_k = top_k
        self.ngram_range = ngram_range
        self.scaler = StandardScaler()
        self.tfidf = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            sublinear_tf=True,
            min_df=2,
            max_df=0.9,
            strip_accents="unicode",
            lowercase=True,
        )
        self.selector = SelectKBest(chi2, k=top_k)
        self.selected_names: list[str] = []
        self.selected_scores: list[float] = []
        self.class_feature_means: dict[str, dict[str, float]] = {}
        self.fitted = False
        # Populated by fit(); cleared before the bundle is pickled.
        self.train_dense: np.ndarray | None = None

    # ------------------------------------------------------------------ training
    def fit(self, texts: list[str], y: np.ndarray) -> "EssayFeaturizer":
        dense = dense_matrix(texts)
        self.scaler.fit(dense)
        # The training split is already featurised here; keeping the scaled copy
        # stops training from measuring all 12,800 texts a second time.
        self.train_dense = self.scaler.transform(dense)

        # The vocabulary pass allocates one Python entry per n-gram occurrence
        # before max_features is applied. Fitting it on a shuffled prefix bounds
        # that peak; the retained 3,000 terms are still the highest-frequency
        # 1-3 grams, and the matrix itself is built from every document.
        if len(texts) > VOCAB_SAMPLE:
            self.tfidf.fit(texts[:VOCAB_SAMPLE])
            tfidf = self.tfidf.transform(texts)
        else:
            tfidf = self.tfidf.fit_transform(texts)
        self.selector.fit(tfidf, y)
        names = np.array(self.tfidf.get_feature_names_out())
        support = self.selector.get_support(indices=True)
        self.selected_names = [str(names[i]) for i in support]
        scores = self.selector.scores_
        self.selected_scores = [float(scores[i]) if np.isfinite(scores[i]) else 0.0 for i in support]

        y = np.asarray(y)
        for label, key in ((0, "human"), (1, "ai")):
            subset = dense[y == label]
            if len(subset):
                self.class_feature_means[key] = {
                    name: float(subset[:, i].mean()) for i, name in enumerate(ESSAY_DENSE_FEATURES)
                }
        self.fitted = True
        return self

    # ----------------------------------------------------------------- inference
    def transform_dense(self, texts: list[str]) -> np.ndarray:
        return self.scaler.transform(dense_matrix(texts))

    def transform_tfidf(self, texts: list[str]) -> sparse.csr_matrix:
        tfidf = self.tfidf.transform(texts)
        return self.selector.transform(tfidf).tocsr()

    def transform_tfidf_full(self, texts: list[str]) -> sparse.csr_matrix:
        return self.tfidf.transform(texts).tocsr()

    def transform_hybrid(self, texts: list[str]) -> sparse.csr_matrix:
        return sparse.hstack(
            [sparse.csr_matrix(self.transform_dense(texts)), self.transform_tfidf(texts)],
            format="csr",
        )

    def transform(self, texts: list[str]) -> sparse.csr_matrix:
        return self.transform_hybrid(texts)

    def top_tfidf_terms(self, text: str, k: int = 6) -> list[dict]:
        """Terms actually present in `text` with the highest fitted chi2 weight."""
        if not self.fitted:
            return []
        vec = self.tfidf.transform([text])
        indices = vec.indices
        data = vec.data
        weight_by_feature = {
            int(idx): score for idx, score in zip(self.selector.get_support(indices=True), self.selected_scores)
        }
        scored = []
        for idx, tfidf_val in zip(indices, data):
            chi = weight_by_feature.get(int(idx), 0.0)
            if chi > 0:
                scored.append((chi * tfidf_val, self.tfidf.get_feature_names_out()[idx]))
        scored.sort(reverse=True)
        return [{"term": term, "score": round(float(val), 4)} for val, term in scored[:k]]


def sentence_report(text: str) -> list[dict]:
    """Per-sentence raw features used by the attribution inspector."""
    out = []
    for i, sentence in enumerate(split_sentences(text)):
        feats = dense_features(sentence)
        hits = buzzword_hits(sentence)
        out.append(
            {
                "index": i,
                "text": sentence,
                "words": len(WORD_RE.findall(sentence)),
                "features": feats,
                "buzzwords": [h["term"] for h in hits[:4]],
            }
        )
    return out
