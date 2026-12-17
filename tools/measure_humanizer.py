"""Phase 4a — score the public humanizer benchmark with the shipped Analyzer.

Mirrors `research/humanizer-bench.js`: load the 2026-09
`wasitaigenerated/ai-detector-benchmark-2026-09` rows, take the same
deterministic even sample (≤300 humanized, ≤120 raw AI, ≤120 human), score
each document, and write `models/humanizer_measurements.json`.

The harness in `research/` calls `/analyze` in the browser; no API server is
available in the offline verification environment, so this tool calls the same
`Analyzer.analyze(text, mode="auto")` code path that `/analyze` uses. Results are
labelled as such and carry 95 % percentile bootstrap CIs for every flagged rate.

This is Phase 4a evidence only: it measures how the current detector behaves on
humanizer output before any paraphrase-aware head exists. It does not train a
paraphraser head and does not claim the detector "detects humanizers".

    python -m tools.measure_humanizer
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src import config as C
from src.predict import Analyzer

DATASET = "wasitaigeneratedcom/ai-detector-benchmark-2026-09"
EDITION = "2026-09"
CACHE = Path("data/raw/humanizer_benchmark_2026_09.json")
OUT = Path("models/humanizer_measurements.json")
CAP_HUMANIZED = 300
CAP_RAW = 120
CAP_HUMAN = 120
FLAG_AT = C.VERDICT_THRESHOLDS["ai_min"]
N_BOOT = C.BOOTSTRAP_RESAMPLES
SEED = C.RANDOM_STATE


def _get_json(url: str, attempts: int = 6) -> dict:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                return json.load(response)
        except Exception as exc:  # noqa: BLE001 - retried with backoff
            last = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"fetch failed: {last}")


def load_rows(refresh: bool = False) -> list[dict]:
    """All rows of the benchmark table, cached under the git-ignored data/raw."""
    if CACHE.exists() and not refresh:
        cached = json.loads(CACHE.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and cached.get("dataset") == DATASET:
            return cached["rows"]
    rows: list[dict] = []
    offset = 0
    while True:
        url = (
            "https://datasets-server.huggingface.co/rows?dataset="
            + urllib.parse.quote(DATASET, safe="")
            + f"&config=default&split=train&offset={offset}&length=100"
        )
        page = _get_json(url)
        batch = [item["row"] for item in page.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < 100:
            break
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(
        json.dumps({"dataset": DATASET, "edition": EDITION, "fetched_at": _now(), "rows": rows}),
        encoding="utf-8",
    )
    return rows


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sample(rows: list[dict], cap: int) -> list[dict]:
    """Same deterministic even sample as research/humanizer-bench.js::sample."""
    ordered = sorted(rows, key=lambda r: str(r.get("id", "")))
    if len(ordered) <= cap:
        return ordered
    step = len(ordered) / cap
    return [ordered[int(i * step)] for i in range(cap)]


def _ci(flags: list[int], n_boot: int = N_BOOT, seed: int = SEED) -> list[float]:
    arr = np.asarray(flags, dtype=float)
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    stats = [float(arr[rng.integers(0, len(arr), size=len(arr))].mean()) for _ in range(n_boot)]
    return [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


def _mean(values: list[float]) -> float | None:
    return round(float(np.mean(values)), 2) if values else None


def _median(values: list[float]) -> float | None:
    return round(float(np.median(values)), 2) if values else None


def describe(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["status"] == "scored" and isinstance(r.get("ai_percent"), (int, float))]
    flags = [1 if r["ai_percent"] >= FLAG_AT * 100 else 0 for r in scored]
    vals = [float(r["ai_percent"]) for r in scored]
    ensemble = [float(r["model_percent"]) for r in scored if isinstance(r.get("model_percent"), (int, float))]
    return {
        "n": len(rows),
        "scored": len(scored),
        "refused_short": sum(1 for r in rows if r["status"] == "refused_short"),
        "failed": sum(1 for r in rows if r["status"] == "failed"),
        "mean_ai_percent": _mean(vals),
        "median_ai_percent": _median(vals),
        "mean_ensemble_percent": _mean(ensemble),
        "band_human": sum(1 for r in scored if r["ai_percent"] < 65),
        "band_mixed": sum(1 for r in scored if 65 <= r["ai_percent"] < 80),
        "band_ai": sum(1 for r in scored if r["ai_percent"] >= 80),
        "flagged_at_80": sum(flags),
        "pct_flagged_at_80": round(100.0 * sum(flags) / len(flags), 2) if flags else None,
        "pct_flagged_at_80_ci95": _ci(flags) if flags else [0.0, 0.0],
        "reliable_n": sum(1 for r in scored if r.get("reliable") is True),
        "formulaic_gate_n": sum(1 for r in scored if r.get("gate") is True),
    }


def _thin(row: dict) -> dict:
    def num(key: str):
        value = row.get(key)
        return float(value) if isinstance(value, (int, float)) else None

    return {
        "id": row.get("id"),
        "arm": row.get("group"),
        "humanizer": row.get("humanizer") or None,
        "generator": row.get("generator"),
        "label": row.get("label"),
        "words": row.get("words"),
        "text": row.get("text"),
        "their_tropa3": num("tropa3_display"),
        "their_zerogpt": num("zerogpt_ai_pct"),
    }


def main(refresh: bool = False) -> int:
    started = time.time()
    rows = load_rows(refresh=refresh)
    usable = [
        r for r in rows
        if r.get("text_available") is True and isinstance(r.get("text"), str) and r["text"].strip()
    ]
    humanized = _sample([r for r in usable if r.get("humanizer")], CAP_HUMANIZED)
    ai_raw = _sample([r for r in usable if not r.get("humanizer") and r.get("label") == "ai"], CAP_RAW)
    human = _sample([r for r in usable if r.get("label") == "human"], CAP_HUMAN)

    queue = []
    for group, batch in (("humanized", humanized), ("ai_raw", ai_raw), ("human", human)):
        for row in batch:
            item = _thin(row)
            item["group"] = group
            queue.append(item)

    meta = {
        "dataset": DATASET,
        "edition": EDITION,
        "total_rows": len(rows),
        "usable": len(usable),
        "humanized_available": sum(1 for r in usable if r.get("humanizer")),
        "ai_raw_available": sum(1 for r in usable if not r.get("humanizer") and r.get("label") == "ai"),
        "human_available": sum(1 for r in usable if r.get("label") == "human"),
        "caps": {"humanized": CAP_HUMANIZED, "ai_raw": CAP_RAW, "human": CAP_HUMAN},
        "sampled": {"humanized": len(humanized), "ai_raw": len(ai_raw), "human": len(human)},
        "flag_at": FLAG_AT,
        "engine": "shipped Analyzer.analyze(mode='auto') — same code path as POST /analyze",
    }
    print(f"benchmark rows={len(rows)} usable={len(usable)} queue={len(queue)}", file=sys.stderr)

    analyzer = Analyzer().load()
    items: list[dict] = []
    for index, item in enumerate(queue, 1):
        text = str(item["text"]).strip()
        record = {
            "id": item["id"], "group": item["group"], "arm": item["arm"],
            "humanizer": item["humanizer"], "generator": item["generator"],
            "words": item["words"], "status": "scored",
            "ai_percent": None, "model_percent": None, "label": None,
            "band": None, "gate": None, "report_percent": None,
            "reliable": None, "ensemble_percent": None, "detail": None,
        }
        try:
            res = analyzer.analyze(text, mode="auto")
            verdict = res["verdict"]
            record.update({
                "ai_percent": round(float(verdict["ai_percent"]), 2),
                "model_percent": round(float(verdict["model_percent"]), 2),
                "ensemble_percent": round(float(verdict["model_probability"]) * 100, 2),
                "label": verdict.get("label"),
                "band": verdict.get("band"),
                "gate": (res.get("formulaic") or {}).get("gate"),
                "report_percent": verdict.get("report_percent"),
                "reliable": verdict.get("reliable"),
                "mode": res.get("mode"),
            })
        except ValueError as exc:
            record["status"] = "refused_short"
            record["detail"] = str(exc)[:160]
        except Exception as exc:  # noqa: BLE001 - recorded per row, never hidden
            record["status"] = "failed"
            record["detail"] = f"{type(exc).__name__}: {exc}"[:160]
        items.append(record)
        if index % 50 == 0 or index == len(queue):
            print(f"  scored {index}/{len(queue)} ({time.time() - started:.1f}s)", file=sys.stderr)

    groups = [{"group": g, **describe([r for r in items if r["group"] == g])}
              for g in ("human", "ai_raw", "humanized")]
    by_hz: dict[str, list[dict]] = {}
    for record in items:
        if record["group"] == "humanized":
            key = record.get("humanizer") or "?"
            by_hz.setdefault(key, []).append(record)
    humanizers = sorted(
        ({"humanizer": key, **describe(val)} for key, val in by_hz.items()),
        key=lambda entry: (entry["mean_ai_percent"] if entry["mean_ai_percent"] is not None else 999.0),
    )

    their_side: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        if row.get("text_available") is not True:
            continue
        key = "humanized" if row.get("humanizer") else ("ai_raw" if row.get("label") == "ai" else "human")
        bucket = their_side.setdefault(key, {"t3": [], "zg": []})
        if isinstance(row.get("tropa3_display"), (int, float)):
            bucket["t3"].append(float(row["tropa3_display"]))
        if isinstance(row.get("zerogpt_ai_pct"), (int, float)):
            bucket["zg"].append(float(row["zerogpt_ai_pct"]))
    their_detectors = {
        key: {"n": len(val["t3"]), "tropa3_mean": _mean(val["t3"]), "zerogpt_mean": _mean(val["zg"])}
        for key, val in sorted(their_side.items())
    }

    gmap = {g["group"]: g for g in groups}
    raw_rate = (gmap["ai_raw"]["pct_flagged_at_80"] or 0.0) / 100.0
    hz_rate = (gmap["humanized"]["pct_flagged_at_80"] or 0.0) / 100.0
    report = {
        "generated_at": _now(),
        "phase": "4a",
        "dataset": DATASET,
        "edition": EDITION,
        "method": (
            "Deterministic even sample over id-sorted usable rows (same plan as "
            "research/humanizer-bench.js), scored with the shipped Analyzer; "
            "flagged means shipped ai_percent >= 80. Percentile bootstrap 95% CIs "
            f"with {N_BOOT} resamples, seed {SEED}."
        ),
        "meta": meta,
        "groups": groups,
        "humanizers": humanizers,
        "their_detectors": their_detectors,
        "verdict": {
            "summary": (
                f"Raw AI flagged at 80: {raw_rate * 100:.1f}% ({gmap['ai_raw']['flagged_at_80']}/{gmap['ai_raw']['scored']}); "
                f"humanized flagged at 80: {hz_rate * 100:.1f}% ({gmap['humanized']['flagged_at_80']}/{gmap['humanized']['scored']}). "
                f"Human false-flag rate: {gmap['human']['pct_flagged_at_80']}% ({gmap['human']['flagged_at_80']}/{gmap['human']['scored']})."
            ),
            "raw_ai_flagged_rate": round(raw_rate, 4),
            "humanized_flagged_rate": round(hz_rate, 4),
            "absolute_drop_points": round((raw_rate - hz_rate) * 100, 2),
            "human_flagged_rate": round((gmap["human"]["pct_flagged_at_80"] or 0.0) / 100.0, 4),
            "note": "Phase 4a baseline only: no paraphrase-aware head is trained or claimed.",
        },
        "duration_seconds": round(time.time() - started, 1),
        "items": items,
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("generated_at", "verdict", "groups")}, indent=2))
    return 0


if __name__ == "__main__":
    refresh_flag = "--refresh" in sys.argv[1:]
    sys.exit(main(refresh=refresh_flag))
