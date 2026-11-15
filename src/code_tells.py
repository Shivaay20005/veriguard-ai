"""Code-side signatures that survive a language change.

The brief names three habits that are supposed to separate machine-written code
from a student's: alphabetical import blocks, over-defensive argument guards, and
a total absence of debug residue. This module measures all three, plus the
scaffolding that usually travels with them (docstrings, type hints, a `__main__`
guard).

It parses by regex on purpose. The project removed `ast`-based parsing because it
broke on Java and C++; these readings have to work on whatever text the router
accepts. `tools/measure_code_tells.py` then answers the only question that
matters: on the held-out code split, does any of this separate the classes?

Nothing here is a verdict. `code_signals()` returns numbers, `code_surface_tells()`
returns quoted evidence for the UI, and the model still reads what it was trained
on until a measurement earns a change.
"""
from __future__ import annotations

import re
from collections import Counter

PY_IMPORT = re.compile(r"^\s*(?:import|from)\s+([A-Za-z_][\w.]*)")
JAVA_IMPORT = re.compile(r"^\s*import\s+(?:static\s+)?([A-Za-z_][\w.*]*)")
CPP_INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')
COMMENT_LINE = re.compile(r"^\s*(?:#|//|/\*|\*)")
BLOCK_COMMENT_START = re.compile(r"/\*")
FUNCTION_DEF = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", re.M)
FUNCTION_DEF_BRACE = re.compile(
    r"^\s*(?:(?:public|private|protected|static|final|synchronized|abstract)\s+)*"
    r"[A-Za-z_<>\[\],.]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*\{?\s*$",
    re.M,
)
GUARD_RAISE = re.compile(r"\b(?:raise|throw)\s+(?:new\s+)?([A-Za-z_][\w.]*)")
ISINSTANCE = re.compile(r"\bisinstance\s*\(")
ASSERT = re.compile(r"^\s*assert\s+", re.M)
NONE_CHECK = re.compile(r"\bif\s+[^:\n]{0,80}\bis\s+None\b")
NEGATIVE_CHECK = re.compile(r"\bif\s+[^:\n]{0,40}(?:<\s*0|<=?\s*0)\b")
TRY_BLOCK = re.compile(r"^\s*try\s*[:{]", re.M)
TYPE_HINT = re.compile(r"def\s+\w+\s*\([^)]*:\s*[A-Za-z_\[(]")
RETURN_HINT = re.compile(r"def\s+\w+\s*\([^)]*\)\s*->")
MAIN_GUARD = re.compile(r"""if\s+__name__\s*==\s*['"]__main__['"]""")
DOCSTRING = re.compile(r'"""|\'\'\'')
BREAKPOINT = re.compile(r"\b(?:pdb\.set_trace|breakpoint|ipdb\.set_trace)\s*\(")
TODO = re.compile(r"\b(?:TODO|FIXME|XXX|HACK)\b", re.IGNORECASE)
DEBUG_MARK = re.compile(
    r"^\s*(?:#|//)\s*(?:print\s*\(|console\.log|System\.out\.print|printf\s*\(|cout\s*<<|"
    r"debug(?:ger)?\b|pdb\b|breakpoint\s*\(|dbg!\s*\()",
    re.IGNORECASE,
)
COMMENTED_CODE = re.compile(
    r"^\s*(?:#|//)\s*(?:return\b|if\b|for\b|while\b|def\b|import\b|from\b|"
    r"[A-Za-z_]\w*\s*=|print\s*\(|console\.log|System\.out\.print)"
)
STRING_OR_COMMENT = re.compile(r"^\s*(?:#|//)")

STDLIB = {
    "sys", "os", "re", "math", "random", "time", "datetime", "collections",
    "itertools", "functools", "heapq", "bisect", "string", "typing", "copy",
    "decimal", "fractions", "statistics", "json", "csv", "io", "pathlib",
    "subprocess", "threading", "queue", "unittest", "pytest", "abc", "enum",
    "dataclasses", "logging", "warnings", "traceback", "inspect", "operator",
}


def _lines(text: str) -> list[str]:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _is_blank(line: str) -> bool:
    return not line.strip()


def _is_comment(line: str) -> bool:
    return bool(COMMENT_LINE.match(line)) or not line.strip()


def _import_name(line: str) -> tuple[str, str] | None:
    for kind, pattern in (("python", PY_IMPORT), ("java", JAVA_IMPORT), ("cpp", CPP_INCLUDE)):
        match = pattern.match(line)
        if match:
            return kind, match.group(1)
    return None


def import_profile(text: str) -> dict:
    """Import count, block order and position relative to the first code line.

    A "block" is a run of import lines separated only by blanks or comments. The
    alphabetical check is per block, because two unrelated blocks in a script are
    not expected to sort against each other.
    """
    lines = _lines(text)
    imports: list[tuple[int, str, str]] = []
    first_code = None
    in_docstring = False
    for index, line in enumerate(lines):
        stripped = line.strip()
        if in_docstring:
            if '"""' in stripped or "'''" in stripped:
                in_docstring = False
            continue
        docstring = re.match(r'^[rRuUbB]{0,2}("""|\'\'\')', stripped)
        if docstring:
            if stripped.count(docstring.group(1)) < 2:
                in_docstring = True
            continue
        parsed = _import_name(line)
        if parsed is None and _is_comment(line):
            continue
        if parsed:
            kind, name = parsed
            imports.append((index, kind, name))
        elif first_code is None:
            first_code = index

    blocks: list[list[str]] = []
    current: list[str] = []
    previous_index = None
    for index, _kind, name in imports:
        if previous_index is not None:
            between = lines[previous_index + 1 : index]
            if any(line.strip() and not _is_comment(line) for line in between):
                if current:
                    blocks.append(current)
                current = []
        current.append(name)
        previous_index = index
    if current:
        blocks.append(current)

    sorted_blocks = sum(1 for block in blocks if block == sorted(block, key=str.lower))
    after_code = 0 if first_code is None else sum(1 for index, _k, _n in imports if index > first_code)
    python_names = [name for _i, kind, name in imports if kind == "python"]
    stdlib = sum(1 for name in python_names if name.split(".")[0] in STDLIB)
    star = sum(1 for _i, _k, name in imports if name.endswith("*"))

    return {
        "import_count": len(imports),
        "import_blocks": len(blocks),
        "import_sorted_blocks": sorted_blocks,
        "import_sorted_ratio": round(sorted_blocks / len(blocks), 4) if blocks else None,
        "imports_after_code": after_code,
        "import_star": star,
        "import_stdlib_share": round(stdlib / len(python_names), 4) if python_names else None,
        "import_names": [name for _i, _k, name in imports][:8],
    }


def guard_profile(text: str, line_count: int) -> dict:
    """Defensive checks, normalised by function count where one exists.

    Competitive-programming solutions often have no functions at all, so the
    per-function rate is `None` there and the per-100-lines rate carries the
    reading instead.
    """
    body = text or ""
    functions = FUNCTION_DEF.findall(body)
    if not functions:
        functions = [
            name for name in FUNCTION_DEF_BRACE.findall(body)
            if name not in {"if", "for", "while", "switch", "catch"}
        ]
    n_functions = len(functions)
    raises = GUARD_RAISE.findall(body)
    isinstance_hits = len(ISINSTANCE.findall(body))
    asserts = len(ASSERT.findall(body))
    none_checks = len(NONE_CHECK.findall(body))
    negative_checks = len(NEGATIVE_CHECK.findall(body))
    try_blocks = len(TRY_BLOCK.findall(body))
    guards = len(raises) + isinstance_hits + asserts + none_checks + negative_checks + try_blocks
    per_function = round(guards / n_functions, 4) if n_functions else None
    raise_types = Counter(raises)
    return {
        "function_count": n_functions,
        "guard_count": guards,
        "guard_per_function": per_function,
        "guard_per_100_lines": round(guards / max(1, line_count) * 100, 4),
        "raise_count": len(raises),
        "raise_per_function": round(len(raises) / n_functions, 4) if n_functions else None,
        "raise_value_or_type": sum(raise_types[name] for name in ("ValueError", "TypeError")),
        "isinstance_count": isinstance_hits,
        "assert_count": asserts,
        "none_check_count": none_checks,
        "negative_check_count": negative_checks,
        "try_block_count": try_blocks,
        "guard_types": [name for name, _ in raise_types.most_common(4)],
    }


def scaffolding_profile(text: str) -> dict:
    """Docstrings, type hints, `__main__` guard, breakpoints and debug residue."""
    lines = _lines(text)
    body = "\n".join(lines)
    functions = FUNCTION_DEF.findall(body)
    docstrings = len(DOCSTRING.findall(body)) // 2
    documented = 0
    for index, line in enumerate(lines):
        if not FUNCTION_DEF.match(line):
            continue
        for follow in lines[index + 1 : index + 4]:
            if not follow.strip():
                continue
            if follow.lstrip().startswith(('"""', "'''")):
                documented += 1
            break
    type_hints = len(TYPE_HINT.findall(body)) + len(RETURN_HINT.findall(body))
    commented_code = [
        line.strip() for line in lines
        if COMMENTED_CODE.match(line) and not DEBUG_MARK.match(line)
    ]
    debug_comments = [line.strip() for line in lines if DEBUG_MARK.match(line)]
    todos = TODO.findall(body)
    comment_lines = sum(1 for line in lines if COMMENT_LINE.match(line))
    blank_lines = sum(1 for line in lines if not line.strip())
    breakpoints = len(BREAKPOINT.findall(body))

    return {
        "line_count": len(lines),
        "docstring_count": docstrings,
        "documented_function_share": round(documented / len(functions), 4) if functions else None,
        "type_hint_count": type_hints,
        "type_hint_share": round(type_hints / (2 * len(functions)), 4) if functions else None,
        "main_guard": int(bool(MAIN_GUARD.search(body))),
        "breakpoint_count": breakpoints,
        "commented_code_lines": len(commented_code),
        "commented_code_ratio": round(len(commented_code) / max(1, len(lines)), 4),
        "debug_comment_count": len(debug_comments),
        "todo_count": len(todos),
        "comment_ratio": round(comment_lines / max(1, len(lines)), 4),
        "blank_ratio": round(blank_lines / max(1, len(lines)), 4),
        "debug_examples": (debug_comments + commented_code)[:4],
    }


def code_signals(text: str) -> dict:
    """Every code reading in one deterministic payload."""
    lines = _lines(text)
    return {
        "imports": import_profile(text),
        "guards": guard_profile(text, len(lines)),
        "scaffolding": scaffolding_profile(text),
    }


def code_surface_tells(text: str, limit: int = 3, signals: dict | None = None) -> list[dict]:
    """Quoted evidence for the UI. Kinds stay inside the tell contract."""
    signals = signals or code_signals(text)
    imports = signals["imports"]
    guards = signals["guards"]
    scaffold = signals["scaffolding"]
    rows: list[dict] = []

    if imports["import_count"]:
        blocks = imports["import_blocks"]
        ratio = imports["import_sorted_ratio"]
        note = (
            f"{imports['import_count']} import(s) in {blocks} block(s); "
            f"{imports['import_sorted_blocks']} block(s) alphabetical"
        )
        if ratio is not None:
            note += f" ({ratio:.2f})"
        if imports["imports_after_code"]:
            note += f"; {imports['imports_after_code']} below the first code line"
        note += ". Sorted imports are a convention, not authorship."
        rows.append({
            "key": "import_order", "kind": "code",
            "label": "Import block order",
            "anchor": "Code structure",
            "note": note,
            "count": imports["import_count"], "density": None,
            "examples": imports["import_names"][:limit],
        })

    if guards["guard_count"]:
        rows.append({
            "key": "defensive_guards", "kind": "code",
            "label": "Defensive guards",
            "anchor": "Code structure",
            "note": (
                f"{guards['guard_count']} guard(s): {guards['raise_count']} raise/throw, "
                f"{guards['isinstance_count']} isinstance, {guards['assert_count']} assert, "
                f"{guards['none_check_count']} None-check, {guards['try_block_count']} try. "
                "A simple task rarely needs all of them."
            ),
            "count": guards["guard_count"], "density": guards["guard_per_function"],
            "examples": guards["guard_types"][:limit] or [
                f"{guards['guard_per_100_lines']}/100 lines"
            ],
        })

    if scaffold["docstring_count"] or scaffold["type_hint_count"] or scaffold["main_guard"]:
        count = scaffold["docstring_count"] + scaffold["type_hint_count"] + scaffold["main_guard"]
        rows.append({
            "key": "textbook_scaffolding", "kind": "code",
            "label": "Textbook scaffolding",
            "anchor": "Code structure",
            "note": (
                f"{scaffold['docstring_count']} docstring(s), "
                f"{scaffold['type_hint_count']} type hint(s), "
                f"main guard {'present' if scaffold['main_guard'] else 'absent'}. "
                "Tidy structure is evidence of care, not proof of a machine."
            ),
            "count": count, "density": None,
            "examples": [
                value for value in (
                    f"documented functions {scaffold['documented_function_share']}"
                    if scaffold["documented_function_share"] is not None else "",
                    f"hinted functions {scaffold['type_hint_share']}"
                    if scaffold["type_hint_share"] is not None else "",
                ) if value
            ][:limit],
        })

    if scaffold["debug_comment_count"] or scaffold["commented_code_lines"] or scaffold["todo_count"]:
        count = (scaffold["debug_comment_count"] + scaffold["commented_code_lines"]
                 + scaffold["todo_count"])
        rows.append({
            "key": "debug_residue", "kind": "code",
            "label": "Debug residue",
            "anchor": "Code structure",
            "note": (
                f"{scaffold['debug_comment_count']} commented debug line(s), "
                f"{scaffold['commented_code_lines']} commented-out code line(s), "
                f"{scaffold['todo_count']} TODO/FIXME. Leftovers are a human habit."
            ),
            "count": count, "density": None,
            "examples": scaffold["debug_examples"][:limit],
        })

    if scaffold["breakpoint_count"]:
        rows.append({
            "key": "breakpoints", "kind": "code",
            "label": "Breakpoints left in",
            "anchor": "Code structure",
            "note": f"{scaffold['breakpoint_count']} pdb/breakpoint call(s) shipped in the file.",
            "count": scaffold["breakpoint_count"], "density": None,
            "examples": ["pdb.set_trace / breakpoint()"],
        })
    return rows


def calibration_note() -> dict:
    """Measured verdict for the code readings, read from the artifact."""
    from pathlib import Path
    import json

    path = Path(__file__).resolve().parent.parent / "models" / "code_tell_measurements.json"
    if not path.exists():
        return {"available": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    signals = [row for row in data.get("signals", []) if row.get("auc") is not None]
    signals.sort(key=lambda row: -(row.get("separation") or 0.0))
    return {
        "available": True,
        "generated_at": data.get("generated_at"),
        "documents": data.get("split", {}).get("documents"),
        "top_signals": signals[:4],
        "ensemble_auc": data.get("stacked", {}).get("ensemble_auc"),
        "stacked_auc": data.get("stacked", {}).get("ensemble_plus_code_tells_auc"),
        "cv_auc": data.get("stacked", {}).get("cv_auc"),
        "verdict": data.get("verdict"),
    }


def inventory() -> dict:
    return {
        "imports": [
            "import_count", "import_blocks", "import_sorted_blocks",
            "import_sorted_ratio", "imports_after_code", "import_star",
            "import_stdlib_share",
        ],
        "guards": [
            "function_count", "guard_count", "guard_per_function",
            "guard_per_100_lines", "raise_count", "raise_per_function",
            "raise_value_or_type", "isinstance_count", "assert_count",
            "none_check_count", "negative_check_count", "try_block_count",
        ],
        "scaffolding": [
            "docstring_count", "documented_function_share", "type_hint_count",
            "type_hint_share", "main_guard", "breakpoint_count",
            "commented_code_lines", "commented_code_ratio", "debug_comment_count",
            "todo_count", "comment_ratio", "blank_ratio",
        ],
    }
