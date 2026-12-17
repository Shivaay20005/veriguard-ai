"""VeriGuard AI — FastAPI service.

Endpoints
    GET  /health                 liveness + model/dataset status
    GET  /metrics                full evaluation report (Unit 1-4 evidence)
    GET  /dataset-stats          provenance and class balance
    GET  /samples                list of bundled demo submissions
    GET  /samples/{name}         raw demo text
    POST /analyze                JSON body {text, mode}
    POST /anchor-diff            JSON body {original, revised} — factual-anchor check
    POST /analyze-file           multipart upload (.txt .pdf .docx .py .java .cpp ...)
    GET  /report/{id}.txt|.csv   forensic report for a recent submission

The frontend is mounted at "/" so `uvicorn backend.main:app` serves the whole app.
"""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from functools import partial
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src import config as C
from src.coach import anchor_diff
from src.code_tells import calibration_note as code_tell_calibration
from src.compression import calibration_note
from src.data_loader import dataset_stats
from src.forensics import calibration_note as forensic_calibration
from src.formulaic import calibration_note as formulaic_calibration
from src.parser import MAX_UPLOAD_BYTES, ParseError, extract_text_from_bytes
from src.predict import Analyzer

MAX_TEXT_CHARS = 200_000
MAX_RESULTS = 50

app = FastAPI(
    title="VeriGuard AI",
    description="AI-generated essay & code detector — four-unit ML pipeline",
    version=C.APP_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

analyzer = Analyzer()
_results: "OrderedDict[str, dict]" = OrderedDict()
_results_lock = threading.Lock()
_started_at = time.time()


@app.on_event("startup")
def _load_models() -> None:
    analyzer.load()


# ------------------------------------------------------------------------ payloads
class AnalyzeRequest(BaseModel):
    # Length is enforced by the analyzer so a too-short paste gets the actionable
    # "at least 30 words" message instead of a schema error naming characters.
    text: str = Field(..., max_length=MAX_TEXT_CHARS)
    mode: str = Field("auto", pattern="^(auto|essay|code)$")
    filename: str | None = None


class AnchorDiffRequest(BaseModel):
    original: str = Field(..., max_length=MAX_TEXT_CHARS)
    revised: str = Field(..., max_length=MAX_TEXT_CHARS)


# --------------------------------------------------------------------- meta routes
@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if analyzer.ready else "degraded",
        "app": C.APP_NAME,
        "version": C.APP_VERSION,
        "models_loaded": list(analyzer.bundles.keys()),
        "ready": analyzer.ready,
        "errors": analyzer.load_errors,
        "uptime_seconds": round(time.time() - _started_at, 1),
        "modes": ["essay", "code"],
        "max_text_chars": MAX_TEXT_CHARS,
    }


@app.get("/metrics")
def metrics() -> dict:
    if not C.EVAL_REPORT.exists():
        raise HTTPException(503, "evaluation_report.json not found — run `python src/train.py`")
    return json.loads(C.EVAL_REPORT.read_text(encoding="utf-8"))


@app.get("/dataset-stats")
def stats() -> dict:
    return dataset_stats()


@app.get("/compression-calibration")
def compression_calibration() -> dict:
    """The measured verdict for the zero-shot compression readings.

    Served from `models/compression_measurements.json` so the dashboard cannot
    quote a number that the calibration run did not produce.
    """
    return calibration_note()


@app.get("/forensics-calibration")
def forensics_calibration() -> dict:
    """Measured verdict for the punctuation, transport and drift readings."""
    return forensic_calibration()


@app.get("/code-tell-calibration")
def code_tell_calibration_route() -> dict:
    """Measured verdict for the import, guard and scaffolding readings."""
    return code_tell_calibration()


@app.get("/formulaic-calibration")
def formulaic_calibration_route() -> dict:
    """Measured trigger rate and operating-point cost of the formulaic floor."""
    return formulaic_calibration()


# ------------------------------------------------------------------ sample corpus
@app.get("/samples")
def samples() -> dict:
    folder = C.ROOT / "data" / "samples"
    items = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() not in {".txt", ".py", ".java", ".cpp", ".md"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        items.append(
            {
                "name": path.name,
                "mode": "code" if path.suffix.lower() in {".py", ".java", ".cpp"} else "essay",
                "chars": len(text),
                "preview": text[:140].replace("\n", " "),
            }
        )
    return {"samples": items}


@app.get("/samples/{name}")
def sample(name: str) -> Response:
    folder = C.ROOT / "data" / "samples"
    path = (folder / name).resolve()
    if folder.resolve() not in path.parents or not path.exists():
        raise HTTPException(404, "sample not found")
    return PlainTextResponse(path.read_text(encoding="utf-8", errors="replace"))


# ------------------------------------------------------------------- analyse routes
@app.post("/analyze")
def analyze(payload: AnalyzeRequest) -> dict:
    if not analyzer.ready:
        raise HTTPException(503, "Models are not loaded. Run `python src/train.py` first.")
    try:
        result = analyzer.analyze(payload.text, mode=payload.mode, filename=payload.filename)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    _remember(result)
    return result


@app.post("/anchor-diff")
def anchor_diff_route(payload: AnchorDiffRequest) -> dict:
    """Check a proposed rewrite for changed numbers, citations, negation or
    malformed formatting. Never scores the rewrite and never edits anything."""
    return anchor_diff(payload.original, payload.revised)


@app.post("/analyze-file")
async def analyze_file(
    file: UploadFile = File(...),
    mode: str = Form("auto"),
) -> dict:
    if not analyzer.ready:
        raise HTTPException(503, "Models are not loaded. Run `python src/train.py` first.")
    if mode not in {"auto", "essay", "code"}:
        raise HTTPException(400, "mode must be auto, essay or code")

    # `file.size` is the byte count Starlette already parsed, so this refuses a
    # large upload before it is copied into the process heap and handed to the
    # extractors. The parsed body itself is spooled to a temp file by then; disk
    # exhaustion above 25 MB belongs to the server/proxy body limit, not here.
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "File exceeds the 25 MB upload limit")

    # Read in bounded chunks as well: a missing or lying size must not pull an
    # oversized body into memory just to reject it one line later.
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(64 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(400, "File exceeds the 25 MB upload limit")
        chunks.append(chunk)
    raw = b"".join(chunks)
    try:
        parsed = await run_in_threadpool(
            extract_text_from_bytes, raw, file.filename or "upload.txt"
        )
    except ParseError as exc:
        raise HTTPException(400, str(exc)) from exc

    try:
        result = await run_in_threadpool(
            partial(analyzer.analyze, parsed["text"], mode=mode, filename=file.filename)
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc

    file_block = {k: parsed[k] for k in ("filename", "extension", "chars", "words", "lines")}
    if parsed.get("notes"):
        file_block["notes"] = parsed["notes"]
        result.setdefault("telemetry", {})["notes"] = parsed["notes"]
    result["file"] = file_block
    _remember(result)
    return result


# ------------------------------------------------------------------- report routes
def _remember(result: dict) -> None:
    sid = result["submission_id"]
    with _results_lock:
        _results[sid] = result
        while len(_results) > MAX_RESULTS:
            _results.popitem(last=False)


def _recall(submission_id: str) -> dict | None:
    with _results_lock:
        return _results.get(submission_id)


@app.get("/report/{submission_id}.txt")
def report_txt(submission_id: str) -> PlainTextResponse:
    result = _recall(submission_id)
    if not result:
        raise HTTPException(404, "report expired or unknown submission id")
    return PlainTextResponse(
        Analyzer.report_text(result),
        headers={"Content-Disposition": f'attachment; filename="veriguard-{submission_id}.txt"'},
    )


@app.get("/report/{submission_id}.csv")
def report_csv(submission_id: str) -> Response:
    result = _recall(submission_id)
    if not result:
        raise HTTPException(404, "report expired or unknown submission id")
    return Response(
        Analyzer.report_csv(result),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="veriguard-{submission_id}.csv"'},
    )


# ----------------------------------------------------------------- static frontend
_frontend = C.FRONTEND_DIR
if _frontend.exists():
    app.mount("/", StaticFiles(directory=str(_frontend), html=True), name="frontend")
else:  # pragma: no cover - only before the frontend folder exists
    @app.get("/")
    def _no_frontend() -> JSONResponse:
        return JSONResponse({"detail": "frontend/ folder missing"}, status_code=503)
