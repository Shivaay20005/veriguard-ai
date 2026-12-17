"""Regenerate `frontend/calibration.json` from the measured model artifacts.

The Evidence Jury tab quotes one measured AUC per signal family. When the live
backend is present the page fetches calibration notes from the API; on the
static deployment those endpoints return 404, so the same numbers are baked
from the artifacts by this script. `tools/audit_docs.py` checks the file still
matches its sources.

    python -m tools.render_frontend_calibration
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUT = ROOT / "frontend" / "calibration.json"


def _load(name: str) -> dict:
    return json.loads((MODELS / name).read_text(encoding="utf-8"))


def _top_by_family(signals: list[dict], family: str) -> dict | None:
    rows = [
        row for row in signals
        if str(row.get("signal", "")).startswith(family + ".")
        and isinstance(row.get("auc"), (int, float))
    ]
    if not rows:
        return None
    best = max(rows, key=lambda row: max(row["auc"], 1.0 - row["auc"]))
    return {"signal": best["signal"], "auc": best["auc"], "orientation": best.get("orientation")}


def build_calibration() -> dict:
    report = _load("evaluation_report.json")
    tells = _load("tell_measurements.json")
    forensic = _load("forensic_measurements.json")
    compression = _load("compression_measurements.json")
    code = _load("code_tell_measurements.json")
    formulaic = _load("formulaic_measurements.json")

    models: dict[str, dict] = {}
    for mode in ("essay", "code"):
        block = report.get(mode, {})
        best_key = block.get("best_model")
        best = next((m for m in block.get("models", []) if m.get("key") == best_key), {})
        rows = block.get("rows", {})
        models[mode] = {
            "best_model": best_key,
            "name": best.get("name"),
            "roc_auc": best.get("roc_auc"),
            "accuracy": best.get("accuracy"),
            "f1": best.get("f1"),
            "test_documents": rows.get("test") if isinstance(rows, dict) else None,
        }

    tell_map = {
        row["signal"]: {"auc": row["auc"], "orientation": row.get("orientation")}
        for row in tells.get("univariate_auc", [])
        if isinstance(row.get("auc"), (int, float))
    }
    forensic_signals = {
        row["signal"]: {"auc": row["auc"], "orientation": row.get("orientation")}
        for row in forensic.get("signals", [])
        if isinstance(row.get("auc"), (int, float))
    }
    code_signals = {
        row["signal"]: {"auc": row["auc"], "orientation": row.get("orientation")}
        for row in code.get("signals", [])
        if isinstance(row.get("auc"), (int, float))
    }
    comp_rows = [
        row for row in compression.get("signals", [])
        if isinstance(row.get("auc"), (int, float))
    ]
    comp_best = max(comp_rows, key=lambda row: max(row["auc"], 1.0 - row["auc"])) if comp_rows else {}

    gate = (formulaic.get("effect") or {}).get("gate") or {}
    stacked_f = forensic.get("stacked") or {}
    stacked_c = code.get("stacked") or {}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "generated from models/*.json by tools/render_frontend_calibration.py",
        "models": models,
        "tells": tell_map,
        "forensics": {
            "documents": (forensic.get("split") or {}).get("documents"),
            "signals": forensic_signals,
            "best": {
                "punctuation": _top_by_family(forensic.get("signals", []), "punctuation"),
                "drift": _top_by_family(forensic.get("signals", []), "drift"),
            },
            "ensemble_auc": stacked_f.get("ensemble_auc"),
            "ensemble_plus_forensics_auc": stacked_f.get("ensemble_plus_forensics_auc"),
            "cv_auc": stacked_f.get("cv_auc"),
            "verdict": forensic.get("verdict"),
        },
        "compression": {
            "documents": (compression.get("split") or {}).get("documents"),
            "best": {
                "signal": comp_best.get("signal"),
                "auc": comp_best.get("auc"),
                "orientation": comp_best.get("orientation"),
            },
            "verdict": compression.get("verdict"),
        },
        "code_tells": {
            "documents": (code.get("split") or {}).get("documents"),
            "signals": code_signals,
            "best": {
                family: _top_by_family(code.get("signals", []), family)
                for family in ("imports", "guards", "scaffolding")
            },
            "ensemble_auc": stacked_c.get("ensemble_auc"),
            "cv_auc": stacked_c.get("cv_auc"),
            "verdict": code.get("verdict"),
        },
        "formulaic": {
            "documents": (formulaic.get("split") or {}).get("documents"),
            "human_rate": gate.get("human_rate"),
            "ai_rate": gate.get("ai_rate"),
            "verdict": formulaic.get("verdict"),
        },
    }


def main() -> None:
    data = build_calibration()
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
