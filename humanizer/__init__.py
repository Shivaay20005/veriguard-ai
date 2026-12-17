"""Humanizer Lab — detection-guided rewriting for AI-sounding prose.

Compiled from seven MIT-licensed open-source projects. Attribution lives in
``humanizer/references/sources.md`` and ``humanizer/THIRD_PARTY_NOTICES.md``.

Quick start::

    from humanizer import scan, humanize

    scan("In today's fast-paced world, we must delve into the tapestry.")
    humanize(text)                       # deterministic rule pass
    humanize(text, rewriter=LLMRewriter(...))   # LLM rewrite, guarded

Nothing here guarantees a detector score. The scan is a pattern index, not a
verdict, and every rewrite is checked for missing facts before it is accepted.
"""
from __future__ import annotations

from .lexicon import compile_patterns, load_lexicon, load_swaps
from .metrics import metrics, burstiness
from .pipeline import (
    LLMRewriter,
    MixedRewriter,
    RuleRewriter,
    TranslationChain,
    fact_guard,
    humanize,
    veriguard_detector,
)
from .scanner import scan
from .transforms import humanize_locally

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "compile_patterns",
    "load_lexicon",
    "load_swaps",
    "metrics",
    "burstiness",
    "scan",
    "humanize",
    "humanize_locally",
    "fact_guard",
    "RuleRewriter",
    "LLMRewriter",
    "TranslationChain",
    "MixedRewriter",
    "veriguard_detector",
]
