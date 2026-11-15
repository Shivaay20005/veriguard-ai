"""Source-code stylometry: four line-level statistics plus TF-IDF.

Deliberately parser-free. No AST, no tokeniser, no language model — every number
below comes from one pass over the lines, so the same code path works for Python,
Java, C++ and JavaScript on a machine that only has scikit-learn installed.

The heavy lifting is done by two TF-IDF views:
  * word-level tokens (identifiers, keywords, operators), 1-2 grams;
  * character n-grams (spacing, quoting, punctuation habits), 2-5 grams inside
    word boundaries.
Together they carry vocabulary and typography; the four dense statistics carry
formatting discipline, which is the part a token count cannot see.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import StandardScaler

from src.config import CODE_DENSE_FEATURES, CODE_SELECT_K, MAX_FEATURES_CODE


# ------------------------------------------------------------------------- helpers
def _comment_lines(code: str) -> int:
    """Lines that are comments only — a trailing `x = 1  # note` is still code."""
    count = 0
    in_block = False
    for line in code.splitlines():
        stripped = line.strip()
        if in_block:
            count += 1
            if "*/" in stripped:
                in_block = False
            continue
        if stripped.startswith("/*"):
            count += 1
            in_block = "*/" not in stripped
        elif stripped.startswith(("#", "//", "*", "<!--")):
            count += 1
    return count


def _indent_consistency(lines: list[str]) -> float:
    """Share of indented lines that land on the file's own indent step.

    The step is inferred from the file rather than assumed to be four spaces,
    because humans writing two-space JavaScript are not mis-indenting.
    """
    indents = [len(line) - len(line.lstrip(" ")) for line in lines if line.strip()]
    indented = [i for i in indents if i > 0]
    if len(indents) < 3 or not indented:
        return 1.0

    steps = [b - a for a, b in zip(indents, indents[1:]) if b > a]
    step = 4
    if steps:
        values, counts = np.unique(steps, return_counts=True)
        step = int(values[int(np.argmax(counts))])
        step = step if step in (2, 3, 4, 8) else 4
    return float(sum(1 for i in indented if i % step == 0) / len(indented))


def dense_features(code: str) -> dict[str, float]:
    """Four formatting statistics. Keys match CODE_DENSE_FEATURES exactly."""
    code = code or ""
    lines = code.splitlines()
    n_lines = max(1, len(lines))
    non_empty = [line for line in lines if line.strip()]
    blank = len(lines) - len(non_empty)
    comments = _comment_lines(code)
    code_lines = max(1, len(non_empty) - comments)

    return {
        "comment_to_code_ratio": float(min(comments / code_lines, 5.0)),
        "avg_line_length": float(np.mean([len(line) for line in non_empty])) if non_empty else 0.0,
        "blank_line_ratio": float(blank / n_lines),
        "indentation_consistency": _indent_consistency(lines),
    }


def dense_matrix(codes: list[str]) -> np.ndarray:
    rows = [dense_features(c) for c in codes]
    return np.array(
        [[r[name] for name in CODE_DENSE_FEATURES] for r in rows], dtype=np.float32
    )


class CodeFeaturizer:
    """Fitted preprocessing bundle for source code: scaler + word/char TF-IDF + chi2."""

    def __init__(self, max_features: int = MAX_FEATURES_CODE, top_k: int = CODE_SELECT_K) -> None:
        self.max_features = max_features
        self.top_k = top_k
        self.scaler = StandardScaler()
        self.tfidf = TfidfVectorizer(
            token_pattern=r"\w+|[^\w\s]",
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
            min_df=2,
            max_df=0.95,
            lowercase=False,
        )
        self.char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            max_features=3000,
            sublinear_tf=True,
            min_df=2,
            lowercase=False,
        )
        self.selector = SelectKBest(chi2, k=top_k)
        self.selected_names: list[str] = []
        self.selected_scores: list[float] = []
        self.class_feature_means: dict[str, dict[str, float]] = {}
        self.fitted = False
        # Populated by fit(); cleared before the bundle is pickled.
        self.train_dense: np.ndarray | None = None

    def _text_features(self, codes: list[str], fit: bool = False) -> sparse.csr_matrix:
        if fit:
            word = self.tfidf.fit_transform(codes)
            char = self.char_tfidf.fit_transform(codes)
        else:
            word = self.tfidf.transform(codes)
            char = self.char_tfidf.transform(codes)
        return sparse.hstack([word, char], format="csr")

    def _text_names(self) -> np.ndarray:
        return np.concatenate(
            [self.tfidf.get_feature_names_out(), self.char_tfidf.get_feature_names_out()]
        )

    def fit(self, codes: list[str], y: np.ndarray) -> "CodeFeaturizer":
        dense = dense_matrix(codes)
        self.scaler.fit(dense)
        # Retained so training does not featurise the train split twice.
        self.train_dense = self.scaler.transform(dense)
        tfidf = self._text_features(codes, fit=True)
        self.selector.fit(tfidf, y)
        names = self._text_names()
        support = self.selector.get_support(indices=True)
        self.selected_names = [str(names[i]) for i in support]
        scores = self.selector.scores_
        self.selected_scores = [float(scores[i]) if np.isfinite(scores[i]) else 0.0 for i in support]

        y = np.asarray(y)
        for label, key in ((0, "human"), (1, "ai")):
            subset = dense[y == label]
            if len(subset):
                self.class_feature_means[key] = {
                    name: float(subset[:, i].mean()) for i, name in enumerate(CODE_DENSE_FEATURES)
                }
        self.fitted = True
        return self

    def transform_dense(self, codes: list[str]) -> np.ndarray:
        return self.scaler.transform(dense_matrix(codes))

    def transform_tfidf(self, codes: list[str]) -> sparse.csr_matrix:
        return self.selector.transform(self._text_features(codes)).tocsr()

    def transform_tfidf_full(self, codes: list[str]) -> sparse.csr_matrix:
        return self._text_features(codes)

    def transform_hybrid(self, codes: list[str]) -> sparse.csr_matrix:
        return sparse.hstack(
            [sparse.csr_matrix(self.transform_dense(codes)), self.transform_tfidf(codes)],
            format="csr",
        )

    def transform(self, codes: list[str]) -> sparse.csr_matrix:
        return self.transform_hybrid(codes)

    def top_tfidf_terms(self, code: str, k: int = 6) -> list[dict]:
        if not self.fitted:
            return []
        vec = self._text_features([code])
        weight_by_feature = {
            int(idx): score for idx, score in zip(self.selector.get_support(indices=True), self.selected_scores)
        }
        names = self._text_names()
        scored = []
        for idx, val in zip(vec.indices, vec.data):
            chi = weight_by_feature.get(int(idx), 0.0)
            if chi > 0:
                scored.append((chi * val, names[idx]))
        scored.sort(reverse=True)
        return [{"term": t, "score": round(float(v), 4)} for v, t in scored[:k]]


def line_units(code: str) -> list[dict]:
    """Non-empty source lines with their original line numbers."""
    out = []
    for i, line in enumerate((code or "").splitlines(), start=1):
        if line.strip():
            out.append({"index": i, "text": line, "indent": len(line) - len(line.lstrip())})
    return out
