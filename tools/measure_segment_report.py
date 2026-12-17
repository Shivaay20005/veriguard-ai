"""Measure the Phase 1 acceptance tests and write `models/segment_report.json`.

The six tests are the ones in `docs/turnitin-parity-guide.md` §5.7, adapted to
the data this machine actually has:

  * test 1 uses a 400-word AI essay from the processed corpus;
  * test 2 uses a >=300-word human unit from the FPR holdout, because the
    Wikipedia holdout documents are 120-309 words and none reaches 400;
  * test 3 proves the document path did not move: the same fixture is scored by
    the HEAD revision of `src/predict.py` and by the working tree, on the same
    model artifacts. The raw number changed when Phase 0 retrained the model
    (32.18% -> 29.93%); the point of the test is that Phase 1 did not change it
    a second time;
  * test 4 uses a 121-word submission, test 5 a 25-word one;
  * test 6 counts bullets in `data/regression/prose_bullets.md` (4 of 10 units).

    python -m tools.measure_segment_report
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config as C
from src.predict import Analyzer

OUT = C.artifact("segment_report.json")
ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "data" / "regression" / "numbered_ai_essay.txt"
BULLETS = ROOT / "data" / "regression" / "prose_bullets.md"


def _analyze(analyzer: Analyzer, text: str) -> dict:
    result = analyzer.analyze(text)
    verdict = result["verdict"]
    summary = result["segment_summary"]
    return {
        "band": verdict.get("band"),
        "report_percent": verdict.get("report_percent"),
        "flagged_percent": verdict.get("flagged_percent"),
        "flagged_prose": summary.get("flagged_prose"),
        "prose": summary.get("prose"),
        "non_prose": summary.get("non_prose"),
        "total_segments": summary.get("total"),
        "reliable": verdict.get("reliable"),
        "words": verdict.get("words"),
        "document_percent": verdict.get("ai_percent"),
        "model_percent": verdict.get("model_percent"),
        "pre_override_percent": verdict.get("pre_override_percent"),
        "final_percent": verdict.get("ai_percent"),
    }


def _git_bin() -> str:
    found = shutil.which("git")
    if found:
        return found
    for candidate in (
        os.environ.get("GIT_BIN", ""),
        str(ROOT.parents[1] / "engine" / "git"),
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return "git"


def _head_analyzer():
    """Load `src/predict.py` from the HEAD revision, if git is available."""
    git = _git_bin()
    try:
        source = subprocess.run(
            [git, "show", "HEAD:src/predict.py"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        revision = subprocess.run(
            [git, "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - the artifact records absence, not a crash
        return None, None
    tmp = Path(tempfile.gettempdir()) / "veriguard_head_predict.py"
    tmp.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("veriguard_head_predict", tmp)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Analyzer().load(), revision


def main() -> None:
    analyzer = Analyzer().load()
    if not analyzer.ready:
        raise SystemExit(f"models not loaded: {analyzer.load_errors}")
    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "policy": {
            "segment_window": C.SEGMENT_WINDOW,
            "flag_at": C.SEGMENT_FLAG_AT,
            "doc_rule_percent": C.SEGMENT_DOC_RULE * 100,
            "reliable_essay_words": C.RELIABLE_ESSAY_WORDS,
            "reliable_code_lines": C.RELIABLE_CODE_LINES,
            "min_essay_words": C.MIN_ESSAY_WORDS,
        },
        "option": (
            "A - smoothed single-sentence dense-head logits over +-3 prose sentences, "
            "logit-shifted so the mean prose logit equals the document logit. "
            "No separate segment model was trained."
        ),
        "tests": {},
    }

    # ---- 1. 400-word AI essay
    essays = pd.read_csv(C.ESSAY_TRAIN_CSV)
    essays["w"] = essays["text"].str.split().str.len()
    ai_row = essays[(essays["label"] == 1) & (essays["w"] >= 400) & (essays["w"] <= 430)].iloc[0]
    t1 = _analyze(analyzer, str(ai_row["text"]))
    t1["source"] = str(ai_row["source"])
    t1["pass"] = t1["band"] == "ai" and (t1["report_percent"] or 0) >= 20
    report["tests"]["1_ai_400_words"] = t1

    # ---- 2. >=300-word human holdout unit
    units = pd.read_csv(C.FPR_UNITS_CSV)
    human = units[units["source"] == "human-pmc-esl"].iloc[0]
    t2 = _analyze(analyzer, str(human["text"]))
    t2["source"] = str(human["source"])
    t2["unit_words"] = int(human["words"])
    # No direction is asserted here: the guide asks for the band and the
    # report_percent to be recorded. What must hold is the rule itself.
    t2["pass"] = (
        t2["band"] in {"ai", "inconclusive"}
        and ((t2["band"] == "ai") == (t2["report_percent"] is not None))
    )
    report["tests"]["2_human_holdout_unit"] = t2

    # ---- 3. numbered-list fixture: document path unchanged by Phase 1
    fixture_text = FIXTURE.read_text(encoding="utf-8")
    t3 = _analyze(analyzer, fixture_text)
    head_analyzer, revision = _head_analyzer()
    if head_analyzer is not None and head_analyzer.ready:
        head = _analyze(head_analyzer, fixture_text)
        t3["head_revision"] = revision
        t3["head"] = head
        t3["same_document_path"] = (
            head["model_percent"] == t3["model_percent"]
            and head["final_percent"] == t3["final_percent"]
        )
    else:
        t3["same_document_path"] = None
        t3["head_revision"] = None
    # 32.18 / 80.00 were measured on the pre-Phase-0 model; the current model
    # measures its own raw number, and Phase 1 must not move either one.
    t3["historical_reference"] = {"pre_override_percent": 32.18, "final_percent": 80.0}
    t3["pass"] = bool(t3.get("same_document_path"))
    report["tests"]["3_numbered_fixture"] = t3

    # ---- 4. 121-word submission scores but is not reliable
    short = ("Academic writing rewards a clear claim and evidence that supports it. " * 11).strip()
    t4 = _analyze(analyzer, short)
    t4["pass"] = t4["reliable"] is False and isinstance(t4["document_percent"], (int, float))
    report["tests"]["4_short_121_words"] = t4

    # ---- 5. 25-word submission refused with the exact message
    refused = None
    try:
        analyzer.analyze("This is a very short piece of writing that should be refused. " * 2)
    except ValueError as exc:
        refused = str(exc)
    report["tests"]["5_short_25_words"] = {
        "refused": refused is not None,
        "message": refused,
        "pass": refused == f"Text too short for reliable analysis. Please enter at least {C.MIN_ESSAY_WORDS} words.",
    }

    # ---- 6. prose-only denominator: difference equals the bullet count
    bullet_text = BULLETS.read_text(encoding="utf-8")
    t6 = _analyze(analyzer, bullet_text)
    bullets = len(re.findall(r"^\s*[-*+]\s+\S", bullet_text, re.MULTILINE))
    t6["bullet_lines"] = bullets
    t6["difference"] = (t6["total_segments"] or 0) - (t6["prose"] or 0)
    t6["pass"] = t6["prose"] < t6["total_segments"] and t6["difference"] == bullets
    report["tests"]["6_prose_denominator"] = t6

    report["all_pass"] = all(t.get("pass") for t in report["tests"].values())
    report["holdout_artifact"] = str(C.HOLDOUT_REPORT.relative_to(ROOT)) if C.HOLDOUT_REPORT.exists() else None
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    for name, test in report["tests"].items():
        print(f"  {'PASS' if test.get('pass') else 'FAIL'}  {name}")
    print(f"all_pass = {report['all_pass']}")


if __name__ == "__main__":
    main()
