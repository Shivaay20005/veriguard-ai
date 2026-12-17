"""Command line entry point.

    python -m humanizer.cli info
    python -m humanizer.cli scan   essay.txt
    python -m humanizer.cli check  essay.txt
    python -m humanizer.cli rewrite essay.txt --mode rules
    python -m humanizer.cli rewrite essay.txt --mode llm --model gpt-4o-mini
    python -m humanizer.cli rewrite essay.txt --mode mixed --detector veriguard

Environment variables for the model-backed modes:
    HUMANIZER_API_BASE, HUMANIZER_API_KEY, HUMANIZER_MODEL
    LIBRETRANSLATE_URL, LIBRETRANSLATE_API_KEY
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, List, Optional

from .lexicon import stats
from .metrics import metrics
from .pipeline import (
    LLMRewriter,
    MixedRewriter,
    RuleRewriter,
    TranslationChain,
    humanize,
    veriguard_detector,
)
from .scanner import scan


def _read(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def cmd_scan(args: argparse.Namespace) -> int:
    result = scan(_read(args.path))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    print(
        "words %d  findings %d  weighted %d  per-100w %s  tell-index %s"
        % (
            result["words"],
            result["total"],
            result["weighted"],
            result["per_100_words"],
            result["score"],
        )
    )
    if not result["total"]:
        print("no tells fired")
        return 0
    print("by category: " + ", ".join("%s=%d" % kv for kv in result["counts"].items()))
    for finding in result["findings"]:
        print(
            "[%d] %s/%s: %r  <- %s"
            % (
                finding["severity"],
                finding["category"],
                finding["id"],
                finding["match"],
                finding["hint"],
            )
        )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    text = _read(args.path)
    result = scan(text)
    measured = metrics(text)
    if args.json:
        print(json.dumps({"scan": result, "metrics": measured}, ensure_ascii=False, indent=2))
        return 0
    burst = measured["burstiness"]
    print(
        "words %d  sentences %d  stdev %s  range %d  mid-band %s"
        % (
            measured["words"],
            burst["sentences"],
            burst["stdev"],
            burst["range"],
            burst["mid_band_share"],
        )
    )
    print("punctuation: " + " ".join("%s=%d" % kv for kv in measured["punctuation"].items()))
    print(
        "tells: %d (weighted %d, index %s)"
        % (result["total"], result["weighted"], result["score"])
    )
    return 1 if result["total"] else 0


def cmd_rewrite(args: argparse.Namespace) -> int:
    text = _read(args.path)
    options = {"contractions": False} if args.no_contractions else None
    if args.mode == "llm":
        rewriter: Any = LLMRewriter(
            model=args.model,
            api_base=args.api_base,
            api_key=args.api_key,
            temperature=args.temperature,
        )
    elif args.mode == "translate":
        rewriter = TranslationChain()
    elif args.mode == "mixed":
        rewriter = MixedRewriter([TranslationChain(), RuleRewriter(options=options)])
    else:
        rewriter = RuleRewriter(options=options)

    detector = veriguard_detector() if args.detector == "veriguard" else None
    result = humanize(
        text,
        rewriter=rewriter,
        detector=detector,
        max_rounds=args.rounds,
        target_score=args.target,
        options=options,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.out:
        Path(args.out).write_text(result["text"], encoding="utf-8")
        print("wrote " + args.out)
    else:
        print(result["text"])

    before = result["before"]
    after = result["after"]
    print(
        "\n-- tells %d -> %d | index %s -> %s | detector %s -> %s"
        % (
            before["scan"]["total"],
            after["scan"]["total"],
            before["scan"]["score"],
            after["scan"]["score"],
            before["detector"],
            after["detector"],
        ),
        file=sys.stderr,
    )
    for warning in result["warnings"]:
        print("warning: " + warning, file=sys.stderr)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    print(json.dumps(stats(), ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m humanizer.cli",
        description="Humanizer Lab — tell scanner and guarded rewriter.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="locate tells in a text file")
    p_scan.add_argument("path", help="text file, or - for stdin")
    p_scan.add_argument("--json", action="store_true", help="machine-readable output")
    p_scan.set_defaults(func=cmd_scan)

    p_check = sub.add_parser("check", help="scan + stylometric metrics; exit 1 if a tell fires")
    p_check.add_argument("path", help="text file, or - for stdin")
    p_check.add_argument("--json", action="store_true")
    p_check.set_defaults(func=cmd_check)

    p_rewrite = sub.add_parser("rewrite", help="rewrite with the detection-guided loop")
    p_rewrite.add_argument("path", help="text file, or - for stdin")
    p_rewrite.add_argument("--out", "-o", help="write the rewritten text here")
    p_rewrite.add_argument("--mode", choices=("rules", "llm", "translate", "mixed"), default="rules")
    p_rewrite.add_argument("--model", help="model name for --mode llm/mixed")
    p_rewrite.add_argument("--api-base", help="OpenAI-compatible base URL")
    p_rewrite.add_argument("--api-key", help="API key (else env HUMANIZER_API_KEY / OPENAI_API_KEY)")
    p_rewrite.add_argument("--temperature", type=float, default=1.0)
    p_rewrite.add_argument("--rounds", type=int, default=2)
    p_rewrite.add_argument("--target", type=float, default=None, help="stop once detector score <= target")
    p_rewrite.add_argument("--detector", choices=("none", "veriguard"), default="none")
    p_rewrite.add_argument("--no-contractions", action="store_true")
    p_rewrite.add_argument("--json", action="store_true")
    p_rewrite.set_defaults(func=cmd_rewrite)

    p_info = sub.add_parser("info", help="lexicon inventory")
    p_info.set_defaults(func=cmd_info)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
