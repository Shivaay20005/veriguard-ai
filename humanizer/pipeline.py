"""Detection-guided humanization loop.

Implements the four methodologies catalogued by lynote-ai/humanize-text (MIT)
and the verification habits shared by harshaneel/humanize and
ilyautov/humanizer-ru:

1. Translation chain         -> :class:`TranslationChain`
2. Multi-turn LLM rewriting  -> :class:`LLMRewriter`
3. Detection-guided loop     -> :func:`humanize`
4. Mixed engine              -> :class:`MixedRewriter`

Plus a dependency-free :class:`RuleRewriter` for offline use.

Every candidate must pass :func:`fact_guard` before it can replace the current
draft: numbers, URLs, citations and ALL-CAPS tokens from the original have to
survive. With a detector callback (for example :func:`veriguard_detector`),
a rewrite is accepted only when its score goes down; without one, the scanner
score is the tie-breaker.

Nothing here promises a particular score on any external detector.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence

from .lexicon import load_lexicon, load_swaps
from .metrics import metrics
from .scanner import scan
from .transforms import humanize_locally

Detector = Callable[[str], Any]

DEFAULT_INSTRUCTION = (
    "Rewrite the text so it reads like a specific human wrote it. Keep every fact, "
    "number, name, date, quote, citation and URL exactly as it is. Do not add or "
    "remove claims. Vary sentence length sharply: put a short sentence next to a "
    "longer one. Prefer plain verbs and nouns over stock vocabulary. Cut filler "
    "openers, hedges, stock transitions and claims of significance. No em dashes, "
    "no semicolons, straight quotes only. Use contractions where a person would."
)

SYSTEM_PROMPT = (
    "You are a careful line editor. You never pad, never add facts, never drop facts. "
    "You return only the rewritten text, with no preamble and no code fences."
)

_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_CITATION_RE = re.compile(r"\[\d+\]|\([A-Z][A-Za-z\-]+(?:\s+et al\.)?,?\s+\d{4}\)")
_CAPS_RE = re.compile(r"\b[A-Z]{2,}\b")


# --------------------------------------------------------------------- guards


def anchors(text: str) -> Dict[str, List[str]]:
    """Extract the factual anchors a rewrite must not lose."""
    text = text or ""
    return {
        "numbers": sorted(_NUMBER_RE.findall(text)),
        "urls": sorted(set(_URL_RE.findall(text))),
        "citations": sorted(set(_CITATION_RE.findall(text))),
        "caps": sorted(set(_CAPS_RE.findall(text))),
    }


def fact_guard(original: str, candidate: str) -> Dict[str, List[str]]:
    """Return anchors present in ``original`` but missing from ``candidate``.

    An empty dict means the candidate passed the guard. The check is
    mechanical: it catches dropped numbers, links, citations and acronyms, not
    a changed meaning.
    """
    left = anchors(original)
    right = anchors(candidate)
    missing: Dict[str, List[str]] = {}
    for key, values in left.items():
        present = set(right.get(key, []))
        lost = [value for value in values if value not in present]
        if lost:
            missing[key] = lost
    return missing


# ------------------------------------------------------------------ rewriters


class RuleRewriter:
    """Deterministic offline rewriter (no network, no model)."""

    name = "rules"

    def __init__(
        self,
        options: Optional[Dict[str, Any]] = None,
        lexicon: Optional[Dict[str, Any]] = None,
        swaps: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.options = options
        self.lexicon = lexicon
        self.swaps = swaps

    def rewrite(self, text: str, instruction: str = "") -> str:
        result = humanize_locally(
            text, options=self.options, lexicon=self.lexicon, swaps=self.swaps
        )
        return result["text"]


def _strip_fences(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class LLMRewriter:
    """OpenAI-compatible chat-completions rewriter (any base URL, any model)."""

    name = "llm"

    def __init__(
        self,
        model: Optional[str] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 1.0,
        timeout: int = 90,
        system_prompt: str = SYSTEM_PROMPT,
        instruction: str = DEFAULT_INSTRUCTION,
    ) -> None:
        self.model = model or os.environ.get("HUMANIZER_MODEL") or "gpt-4o-mini"
        self.api_base = (
            api_base
            or os.environ.get("HUMANIZER_API_BASE")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )
        self.api_key = (
            api_key
            or os.environ.get("HUMANIZER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        self.temperature = float(temperature)
        self.timeout = int(timeout)
        self.system_prompt = system_prompt
        self.instruction = instruction

    def rewrite(self, text: str, instruction: str = "") -> str:
        prompt = instruction or self.instruction
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt + "\n\nTEXT:\n" + text},
            ],
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = urllib.request.Request(
            self.api_base.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"LLM request failed: HTTP {exc.code}: {detail}") from exc
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM response had no choices[0].message.content") from exc
        return _strip_fences(str(content))


class LibreTranslate:
    """Minimal LibreTranslate client (POST /translate)."""

    name = "libretranslate"

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 60,
    ) -> None:
        self.url = (
            url or os.environ.get("LIBRETRANSLATE_URL") or "https://libretranslate.com"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("LIBRETRANSLATE_API_KEY") or ""
        self.timeout = int(timeout)

    def translate(self, text: str, source: str, target: str) -> str:
        payload: Dict[str, str] = {
            "q": text,
            "source": source,
            "target": target,
            "format": "text",
        }
        if self.api_key:
            payload["api_key"] = self.api_key
        request = urllib.request.Request(
            self.url + "/translate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        translated = body.get("translatedText", "")
        if not translated:
            raise RuntimeError("translation service returned empty text")
        return str(translated)


DEFAULT_CHAIN = ("zh", "ja", "fi", "en")


class TranslationChain:
    """Method 1: bounce the text through distant languages and back."""

    name = "translation_chain"

    def __init__(
        self,
        translator: Any = None,
        chain: Sequence[str] = DEFAULT_CHAIN,
        source: str = "en",
    ) -> None:
        self.translator = translator or LibreTranslate()
        self.chain = tuple(chain)
        self.source = source

    def rewrite(self, text: str, instruction: str = "") -> str:
        current = text
        source = self.source
        for language in self.chain:
            current = self.translator.translate(current, source, language)
            source = language
        return current


class MixedRewriter:
    """Method 4: run several rewriters in order (for example chain, then rules)."""

    name = "mixed"

    def __init__(self, rewriters: Optional[Sequence[Any]] = None) -> None:
        self.rewriters = list(rewriters or [RuleRewriter()])

    def rewrite(self, text: str, instruction: str = "") -> str:
        current = text
        for rewriter in self.rewriters:
            candidate = rewriter.rewrite(current, instruction)
            if candidate and candidate.strip():
                current = candidate
        return current


def veriguard_detector(mode: str = "essay") -> Detector:
    """Return a detector callback backed by VeriGuard's shipped Analyzer.

    Raises ``RuntimeError`` if the VeriGuard dependencies (joblib, numpy) or
    model artifacts are not importable in this environment.
    """
    try:
        from src.predict import Analyzer  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on local install
        raise RuntimeError(f"VeriGuard Analyzer unavailable: {exc}") from exc

    analyzer = Analyzer().load()

    def detect(text: str) -> float:
        result = analyzer.analyze(text, mode=mode)
        return float(result["verdict"]["ai_probability"])

    return detect


# ---------------------------------------------------------------- the loop


def _scan_brief(result: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in result.items() if key != "findings"}


def _safe_detect(detector: Optional[Detector], text: str) -> Optional[float]:
    if detector is None:
        return None
    try:
        value = detector(text)
    except Exception:
        return None
    if isinstance(value, dict):
        value = value.get("ai_probability", value.get("score"))
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def _is_better(current_det: Optional[float], cand_det: Optional[float], cur_scan: float, cand_scan: float) -> bool:
    if current_det is not None and cand_det is not None:
        if cand_det < current_det - 1e-9:
            return True
        if cand_det > current_det + 1e-9:
            return False
        return cand_scan <= cur_scan
    return cand_scan <= cur_scan


def humanize(
    text: str,
    rewriter: Any = None,
    detector: Optional[Detector] = None,
    max_rounds: int = 2,
    target_score: Optional[float] = None,
    options: Optional[Dict[str, Any]] = None,
    lexicon: Optional[Dict[str, Any]] = None,
    swaps: Optional[Dict[str, Any]] = None,
    instruction: Optional[str] = None,
    require_guard: bool = True,
) -> Dict[str, Any]:
    """Rewrite ``text`` for at most ``max_rounds`` rounds and keep the best draft.

    ``detector`` is any callable returning an AI probability (lower is better),
    or a dict with ``ai_probability`` / ``score``. ``None`` means fall back to
    the scanner score. ``target_score`` stops the loop early once reached.

    Returns ``{text, rewriter, rounds, accepted_round, before, after, history, warnings}``.
    """
    text = text or ""
    lex = lexicon or load_lexicon()
    sw = swaps or load_swaps()
    rw = rewriter or RuleRewriter(options=options, lexicon=lex, swaps=sw)
    rw_name = str(getattr(rw, "name", rw.__class__.__name__))

    before_scan = scan(text)
    before_metrics = metrics(text)
    before_det = _safe_detect(detector, text)

    current = text
    current_scan = before_scan
    current_det = before_det
    history: List[Dict[str, Any]] = []
    warnings: List[str] = []
    accepted_round = 0
    rounds_run = 0

    for round_no in range(1, int(max_rounds) + 1):
        rounds_run = round_no
        try:
            candidate = rw.rewrite(current, instruction or "")
        except Exception as exc:  # a failed rewrite keeps the current draft
            history.append({"round": round_no, "error": str(exc), "accepted": False})
            warnings.append(f"round {round_no}: rewriter error: {exc}")
            break
        candidate = (candidate or "").strip()
        if not candidate or candidate == current.strip():
            history.append({"round": round_no, "accepted": False, "unchanged": True})
            break

        missing = fact_guard(text, candidate)
        if missing and require_guard:
            history.append(
                {
                    "round": round_no,
                    "accepted": False,
                    "rejected": "fact_guard",
                    "missing_anchors": missing,
                }
            )
            warnings.append(f"round {round_no}: rejected, anchors missing: {sorted(missing)}")
            continue

        cand_scan = scan(candidate)
        cand_det = _safe_detect(detector, candidate)
        better = _is_better(current_det, cand_det, current_scan["score"], cand_scan["score"])
        entry: Dict[str, Any] = {
            "round": round_no,
            "accepted": bool(better),
            "words": cand_scan["words"],
            "scan_score": cand_scan["score"],
            "weighted": cand_scan["weighted"],
            "detector": cand_det,
        }
        if missing:
            entry["guard_warnings"] = missing
        history.append(entry)
        if better:
            current = candidate
            current_scan = cand_scan
            current_det = cand_det
            accepted_round = round_no
        if target_score is not None and current_det is not None and current_det <= float(target_score):
            break

    return {
        "text": current,
        "rewriter": rw_name,
        "rounds": rounds_run,
        "accepted_round": accepted_round,
        "before": {
            "detector": before_det,
            "scan": _scan_brief(before_scan),
            "metrics": before_metrics,
        },
        "after": {
            "detector": current_det,
            "scan": _scan_brief(current_scan),
            "metrics": metrics(current),
        },
        "history": history,
        "warnings": warnings,
    }
