"""Dataset acquisition and normalisation.

All training data is real. Nothing here synthesises text.

Sources (all public, no credentials):
  * train_essays.csv    — Kaggle DAIGT original mirror (1,378 records)
  * daigt_external.csv  — DAIGT v2 external (~41k human + LLM essays)
  * daigt_v4_magic.csv  — DAIGT v4 magic generations (8,306 records)
  * modern_llm_2026.csv — 2026 LLM benchmark + public-domain human baselines
  * aig_codeset.csv     — AIGCodeSet: AI code vs human Codeforces submissions

Run directly:
    python -m src.data_loader            # download what is missing, rebuild processed CSVs
    python -m src.data_loader --force    # re-download everything
    python -m src.data_loader --stats    # print provenance + class balance
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):  # allow `python src/data_loader.py`
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from src import config as C

USER_AGENT = "VeriGuardAI/1.0 (academic integrity research; local use)"


# --------------------------------------------------------------------------- helpers
def _log(msg: str) -> None:
    print(f"[data] {msg}", file=sys.stderr, flush=True)


def download(url: str, dest: Path, *, force: bool = False, timeout: int = 120) -> Path:
    """Download `url` to `dest` atomically. Skips when a non-empty file already exists."""
    if dest.exists() and dest.stat().st_size > 1024 and not force:
        _log(f"cached  {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None

    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status not in (200, 206):
                    raise urllib.error.HTTPError(url, status, "unexpected status", resp.headers, None)
                total = int(resp.headers.get("Content-Length") or 0)
                written = 0
                with open(tmp, "wb") as fh:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        fh.write(chunk)
                        written += len(chunk)
                        if total and written % (4 << 20) < (1 << 16):
                            _log(f"  {dest.name}: {written / 1e6:.1f}/{total / 1e6:.1f} MB")
            if tmp.stat().st_size < 512:
                raise ValueError(f"download too small ({tmp.stat().st_size} bytes)")
            tmp.replace(dest)
            _log(f"saved   {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
            return dest
        except Exception as exc:  # noqa: BLE001 - retried below, then surfaced
            last_err = exc
            _log(f"retry {attempt}/3 {dest.name}: {exc}")
            time.sleep(1.5 * attempt)

    raise RuntimeError(f"failed to download {url} -> {dest}: {last_err}")


def _read_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, on_bad_lines="skip", engine="python")
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="utf-8", on_bad_lines="skip", engine="python")


def _pick(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lowered = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def _coerce_label(series: pd.Series) -> pd.Series:
    """Map ints, floats, bools and string labels onto {0, 1}."""
    def one(v) -> int | None:
        if isinstance(v, bool):
            return int(v)
        if isinstance(v, (int, float)) and not pd.isna(v):
            return 1 if float(v) >= 0.5 else 0
        s = str(v).strip().lower()
        if s in {"1", "ai", "ai-generated", "generated", "llm", "machine"}:
            return 1
        if s in {"0", "human", "human-written", "real", "authentic"}:
            return 0
        return None

    return series.map(one)


def _english_ratio(text: str) -> float:
    if not text:
        return 0.0
    letters = sum(ch.isascii() and ch.isalpha() for ch in text)
    spaces = sum(ch.isspace() for ch in text)
    denom = max(1, len(text))
    return (letters + spaces) / denom


def _clean_text(text: str) -> str:
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_code(text: str) -> str:
    """Normalise line endings only.

    Leading whitespace is the signal (indentation consistency, block depth), so this
    never collapses runs of spaces or tabs. Trailing whitespace and 3+ blank lines are
    removed because they carry no information.
    """
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n")


# ------------------------------------------------------------------- dataset builders
def _build_bench_2026(raw_dir: Path, force: bool) -> Path:
    """Convert the 2026 JSONL benchmark into modern_llm_2026.csv."""
    dest = raw_dir / "modern_llm_2026.csv"
    if dest.exists() and not force:
        _log(f"cached  {dest.name}")
        return dest

    records: list[dict] = []
    for fname in C.BENCH_2026_FILES:
        src = raw_dir / fname
        download(f"{C.BENCH_2026_BASE}/{fname}", src, force=force)
        with open(src, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = _clean_text(row.get("text", ""))
                if len(text) < C.MIN_ESSAY_CHARS or _english_ratio(text) < 0.82:
                    continue
                label = _coerce_label(pd.Series([row.get("label", "human")])).iloc[0]
                if label is None:
                    continue
                records.append(
                    {
                        "id": row.get("id", ""),
                        "text": text,
                        "label": int(label),
                        "source": row.get("source", "bench2026"),
                        "genre": row.get("genre", ""),
                        "topic": row.get("topic", ""),
                    }
                )
    df = pd.DataFrame.from_records(records).drop_duplicates(subset=["text"])
    df.to_csv(dest, index=False, encoding="utf-8")
    _log(f"built   {dest.name}: {len(df):,} rows ({int(df['label'].sum()):,} AI / {int((1 - df['label']).sum()):,} human)")
    return dest


def _build_aig_codeset(raw_dir: Path, force: bool) -> Path:
    """Merge the two AIGCodeSet CSVs into one aig_codeset.csv with code,label,source."""
    dest = raw_dir / "aig_codeset.csv"
    if dest.exists() and not force:
        _log(f"cached  {dest.name}")
        return dest

    frames: list[pd.DataFrame] = []
    for kind, url in C.AIGCODE_FILES.items():
        src = raw_dir / f"aigcode_{kind}.csv"
        download(url, src, force=force)
        df = _read_csv(src)
        code_col = _pick(df, ["code", "source_code", "solution"])
        label_col = _pick(df, ["label", "is_ai"])
        if code_col is None or label_col is None:
            _log(f"skip {src.name}: missing code/label column ({list(df.columns)[:6]})")
            continue
        model_col = _pick(df, ["llm", "model"])
        problem_col = _pick(df, ["problem_id", "problem", "task_id"])
        out = pd.DataFrame(
            {
                "text": df[code_col].astype(str).map(_clean_code),
                "label": _coerce_label(df[label_col]),
                "source": (
                    df[model_col].fillna("human").astype(str)
                    if model_col and kind == "ai"
                    else pd.Series(["codeforces"] * len(df))
                ),
                "language": "python",
                # Both AIGCodeSet files share the same 317 Codeforces problem ids.
                # Carrying the id lets the split keep every solution to a problem
                # on one side, so a memorised problem cannot leak across train/test.
                "problem_id": (
                    df[problem_col].astype(str)
                    if problem_col is not None
                    else pd.Series([""] * len(df))
                ),
            }
        )
        out = out[out["label"].notna()]
        frames.append(out)

    if not frames:
        raise RuntimeError("AIGCodeSet: no usable frames produced")

    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["label"].astype(int)
    df = df[df["text"].str.len() >= C.MIN_CODE_CHARS]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df.to_csv(dest, index=False, encoding="utf-8")
    _log(f"built   {dest.name}: {len(df):,} rows ({int(df['label'].sum()):,} AI / {int((1 - df['label']).sum()):,} human)")
    return dest


# ------------------------------------------------------------------------ normalisers
# `modern_llm_2026.csv` is deliberately NOT in this tuple. Its 640 filter-passing
# human documents are the pre-2022 / public-domain FPR holdout and its 56 modern
# AI rows are the OOD smoke test; neither may be seen during training.
TRAIN_ESSAY_FILES = ("train_essays.csv", "daigt_external.csv", "daigt_v4_magic.csv")


def _essay_groups(df: pd.DataFrame, fname: str, prompt_col: str | None, source_col: str | None) -> pd.Series:
    """Stable group key carried into processed data and the train/test split.

    Arguments to external and magic share the same 15 prompt names, so both use
    the `prompt::` namespace; the same prompt must never sit on both sides of the
    split. `train_essays.csv` only carries numeric prompt ids (`prompt_id` 0/1)
    whose mapping to the named prompts is not published, so those get their own
    namespace instead of being guessed at.
    """
    stem = fname.replace(".csv", "")
    if prompt_col is not None:
        vals = df[prompt_col].astype(str).str.strip()
        prefix = "train_essays::prompt_id::" if stem == "train_essays" else "prompt::"
        groups = prefix + vals
    elif source_col is not None:
        groups = f"{stem}::source::" + df[source_col].astype(str).str.strip()
    else:
        groups = pd.Series([f"{stem}::row::{i}" for i in range(len(df))], index=df.index)
    bad = groups.str.lower().isin({"", "nan", "none", "prompt::nan", "train_essays::prompt_id::nan"})
    if bad.any():
        if source_col is not None:
            fallback = f"{stem}::source::" + df[source_col].astype(str).str.strip()
        else:
            fallback = pd.Series([f"{stem}::row::{i}" for i in range(len(df))], index=df.index)
        groups = groups.where(~bad, fallback)
    return groups


def _normalise_essays() -> tuple[pd.DataFrame, list[dict]]:
    frames: list[pd.DataFrame] = []
    ledger: list[dict] = []

    for fname in TRAIN_ESSAY_FILES:
        path = C.DATA_RAW / fname
        if not path.exists():
            _log(f"missing {fname} (skipped)")
            continue
        stem = fname.replace(".csv", "")
        df = _read_csv(path)
        text_col = _pick(df, ["text", "essay", "content", "essay_text"])
        label_col = _pick(df, ["generated", "label", "is_ai", "ai_generated"])
        if text_col is None or label_col is None:
            _log(f"skip {fname}: columns not recognised -> {list(df.columns)[:8]}")
            continue

        source_col = _pick(df, ["source", "model", "prompt_name", "prompt_id"])
        prompt_col = _pick(df, ["prompt_name", "prompt_id", "prompt"])
        groups = _essay_groups(df, fname, prompt_col, source_col)
        out = pd.DataFrame(
            {
                "text": df[text_col].astype(str).map(_clean_text),
                "label": _coerce_label(df[label_col]),
                "source": (
                    df[source_col].astype(str).str.slice(0, 60)
                    if source_col is not None
                    else pd.Series([stem] * len(df))
                ),
                "origin": fname,
                "group": groups,
            }
        )
        out = out[out["label"].notna()]
        out["label"] = out["label"].astype(int)
        out = out[out["text"].str.len() >= C.MIN_ESSAY_CHARS]
        out = out[out["text"].map(_english_ratio) >= 0.80]
        ledger.append(
            {
                "file": fname,
                "rows_used": int(len(out)),
                "human": int((out["label"] == 0).sum()),
                "ai": int((out["label"] == 1).sum()),
                "groups": int(out["group"].nunique()),
            }
        )
        _log(f"loaded  {fname}: {len(out):,} usable rows, {out['group'].nunique()} groups")
        frames.append(out)

    if not frames:
        raise RuntimeError(
            "No essay datasets found. Run `python -m src.data_loader --force` to download them."
        )

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["modality"] = "essay"
    return df, ledger


def _benchmark_frame(raw_dir: Path) -> pd.DataFrame:
    """Build the 2026 benchmark rows (640 human + 56 AI) with the same filters
    used by `_build_bench_2026`, reading the raw JSONL directly so `esl` survives."""
    records: list[dict] = []
    for fname in C.BENCH_2026_FILES:
        src = raw_dir / fname
        if not src.exists():
            continue
        with open(src, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = _clean_text(row.get("text", ""))
                if len(text) < C.MIN_ESSAY_CHARS or _english_ratio(text) < 0.82:
                    continue
                label = _coerce_label(pd.Series([row.get("label", "human")])).iloc[0]
                if label is None:
                    continue
                records.append(
                    {
                        "id": str(row.get("id", "")),
                        "text": text,
                        "label": int(label),
                        "source": str(row.get("source", "bench2026")),
                        "genre": str(row.get("genre", "")),
                        "topic": str(row.get("topic", "")),
                        "esl": bool(row.get("esl", False)),
                    }
                )
    df = pd.DataFrame.from_records(records)
    if len(df):
        df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return df


def _concat_units(df: pd.DataFrame, min_words: int = 300, min_tail_words: int = 30) -> pd.DataFrame:
    """Concatenate short human documents of one source into >= `min_words` units.

    The benchmark's pre-2022 human documents average 158-250 words, below the
    300-word reliability floor. Both views are kept: the per-document FPR (n
    documents) and this length-reliable unit view (n units, every document used
    exactly once, source never mixed inside a unit).
    """
    units: list[dict] = []
    for source, grp in df.groupby("source", sort=True):
        buf: list[str] = []
        words = 0
        for _, row in grp.iterrows():
            buf.append(str(row["text"]))
            words += len(str(row["text"]).split())
            if words >= min_words:
                units.append(
                    {
                        "unit_id": f"{source}::u{sum(1 for u in units if u['source'] == source):03d}",
                        "source": source,
                        "label": 0,
                        "docs": len(buf),
                        "words": words,
                        "text": "\n\n".join(buf),
                    }
                )
                buf, words = [], 0
        if buf and words >= min_tail_words:
            same = [u for u in units if u["source"] == source]
            if same:
                last = same[-1]
                last["text"] = last["text"] + "\n\n" + "\n\n".join(buf)
                last["docs"] += len(buf)
                last["words"] += words
            else:
                units.append(
                    {
                        "unit_id": f"{source}::u{len(units):03d}",
                        "source": source,
                        "label": 0,
                        "docs": len(buf),
                        "words": words,
                        "text": "\n\n".join(buf),
                    }
                )
    return pd.DataFrame.from_records(units)


def _build_eval_sets(raw_dir: Path) -> dict:
    """Write the two held-out essay evaluation sets + the provenance block.

    * fpr_holdout.csv  — pre-2022 / public-domain human docs, document level
    * fpr_units.csv    — the same docs concatenated per source to >=300 words
    * ood_2026_ai.csv  — 56 modern-generator rows (5 generators), smoke test only
    """
    bench = _benchmark_frame(raw_dir)
    if bench.empty:
        _log("2026 benchmark: no raw JSONL files, skipping holdout sets")
        return {}
    human = bench[bench["label"] == 0].reset_index(drop=True)
    ood = bench[bench["label"] == 1].reset_index(drop=True)
    human.insert(0, "doc_id", [f"fpr-{i:04d}" for i in range(len(human))])
    units = _concat_units(human)

    human.to_csv(C.FPR_HOLDOUT_CSV, index=False, encoding="utf-8")
    units.to_csv(C.FPR_UNITS_CSV, index=False, encoding="utf-8")
    ood.to_csv(C.OOD_2026_CSV, index=False, encoding="utf-8")
    _log(
        f"holdout: {len(human):,} pre-2022 human docs ({human['source'].value_counts().to_dict()})"
        f" -> {len(units):,} >=300-word units; OOD AI {len(ood):,}"
    )
    return {
        "fpr_holdout_docs": int(len(human)),
        "fpr_holdout_by_source": {k: int(v) for k, v in human["source"].value_counts().items()},
        "fpr_holdout_words_mean": round(float(human["text"].str.split().str.len().mean()), 1),
        "fpr_units": int(len(units)),
        "fpr_units_words_mean": round(float(units["words"].mean()), 1) if len(units) else 0.0,
        "ood_2026_ai": int(len(ood)),
        "ood_2026_ai_by_generator": {k: int(v) for k, v in ood["source"].value_counts().items()},
    }


def _normalise_code() -> tuple[pd.DataFrame, list[dict]]:
    path = C.DATA_RAW / "aig_codeset.csv"
    if not path.exists():
        raise RuntimeError("aig_codeset.csv missing. Run `python -m src.data_loader --force`.")
    df = pd.read_csv(path)
    df["text"] = df["text"].astype(str).map(_clean_code)
    df["label"] = df["label"].astype(int)
    df["modality"] = "code"
    df["origin"] = "aig_codeset.csv"
    if "problem_id" in df.columns:
        df["group"] = "codeforces::" + df["problem_id"].fillna("").astype(str)
    else:
        df["group"] = ["code::row::" + str(i) for i in range(len(df))]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    ledger = [
        {
            "file": "aig_codeset.csv",
            "rows_used": int(len(df)),
            "human": int((df["label"] == 0).sum()),
            "ai": int((df["label"] == 1).sum()),
            "groups": int(df["group"].nunique()),
        }
    ]
    return df, ledger


def balance(df: pd.DataFrame, per_class_cap: int, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    """Cap each class at `per_class_cap` (random sample, seeded) and shuffle."""
    parts = []
    for label, group in df.groupby("label"):
        n = min(len(group), per_class_cap)
        parts.append(group.sample(n=n, random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ------------------------------------------------------------------------- public API
def ensure_raw_datasets(force: bool = False) -> None:
    """Download every raw CSV that is not cached yet."""
    for fname, meta in C.DATASET_SOURCES.items():
        if fname == "aig_codeset.csv":
            continue  # built from two upstream files below
        download(meta["url"], C.DATA_RAW / fname, force=force)
    _build_aig_codeset(C.DATA_RAW, force)
    _build_bench_2026(C.DATA_RAW, force)


def build_processed(per_class_cap: int = C.DEFAULT_PER_CLASS_CAP, force: bool = False) -> dict:
    """Normalise raw CSVs into data/processed/{essays,code}.csv plus provenance.json."""
    if C.ESSAY_TRAIN_CSV.exists() and C.CODE_TRAIN_CSV.exists() and not force:
        prov = json.loads(C.PROVENANCE_JSON.read_text(encoding="utf-8")) if C.PROVENANCE_JSON.exists() else {}
        if prov.get("per_class_cap") == per_class_cap:
            _log("processed datasets already built (use --force to rebuild)")
            return prov

    ensure_raw_datasets(force=False)

    essays, essay_ledger = _normalise_essays()
    code, code_ledger = _normalise_code()
    eval_provenance = _build_eval_sets(C.DATA_RAW)

    essays_bal = balance(essays, per_class_cap)
    code_bal = balance(code, per_class_cap)

    essays_bal.to_csv(C.ESSAY_TRAIN_CSV, index=False, encoding="utf-8")
    code_bal.to_csv(C.CODE_TRAIN_CSV, index=False, encoding="utf-8")

    provenance = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "per_class_cap": per_class_cap,
        "essay": {
            "total_available": int(len(essays)),
            "balanced_rows": int(len(essays_bal)),
            "human": int((essays_bal["label"] == 0).sum()),
            "ai": int((essays_bal["label"] == 1).sum()),
            "groups": int(essays_bal["group"].nunique()),
            "sources": essay_ledger,
        },
        "code": {
            "total_available": int(len(code)),
            "balanced_rows": int(len(code_bal)),
            "human": int((code_bal["label"] == 0).sum()),
            "ai": int((code_bal["label"] == 1).sum()),
            "groups": int(code_bal["group"].nunique()),
            "sources": code_ledger,
        },
        "eval": eval_provenance,
        "split_policy": {
            "group_column": "group",
            "essay_group": "prompt name for daigt_external + daigt_v4_magic (shared namespace); train_essays prompt_id in its own namespace",
            "code_group": "codeforces problem_id — every solution to a problem stays on one side",
            "strategy": C.SPLIT_STRATEGY,
            "train_pool": "train_essays + daigt_external + daigt_v4_magic only; modern_llm_2026 excluded",
        },
        "raw_sources": {k: v["url"] for k, v in C.DATASET_SOURCES.items()},
        "note": "All rows are real public research data. No synthetic samples are generated.",
    }
    C.PROVENANCE_JSON.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    _log(f"processed essays: {len(essays_bal):,} rows | code: {len(code_bal):,} rows")
    return provenance


def load_essays() -> pd.DataFrame:
    if not C.ESSAY_TRAIN_CSV.exists():
        build_processed()
    return pd.read_csv(C.ESSAY_TRAIN_CSV)


def load_code() -> pd.DataFrame:
    if not C.CODE_TRAIN_CSV.exists():
        build_processed()
    return pd.read_csv(C.CODE_TRAIN_CSV)


def dataset_stats() -> dict:
    """Provenance + live class balance, keyed by modality.

    Shape is the one the dashboard and `verify.py` both consume:
    `{essay: {...}, code: {...}, provenance: {...}}`, where each modality entry
    carries `balanced_rows`, `human`, `ai` and live row counts read from the
    processed CSV (so a tampered CSV cannot hide behind a stale provenance file).
    """
    stats: dict = {"provenance": {}}
    if C.PROVENANCE_JSON.exists():
        provenance = json.loads(C.PROVENANCE_JSON.read_text(encoding="utf-8"))
        stats["provenance"] = provenance
        for key in ("essay", "code"):
            if isinstance(provenance.get(key), dict):
                stats[key] = dict(provenance[key])
    for key, path in (("essay", C.ESSAY_TRAIN_CSV), ("code", C.CODE_TRAIN_CSV)):
        if path.exists():
            df = pd.read_csv(path)
            entry = stats.setdefault(key, {})
            entry.update(
                {
                    "rows": int(len(df)),
                    "balanced_rows": int(len(df)),
                    "human": int((df["label"] == 0).sum()),
                    "ai": int((df["label"] == 1).sum()),
                    "avg_chars": int(df["text"].str.len().mean()),
                }
            )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and normalise VeriGuard datasets")
    ap.add_argument("--force", action="store_true", help="re-download and rebuild everything")
    ap.add_argument("--stats", action="store_true", help="print dataset statistics only")
    ap.add_argument("--per-class-cap", type=int, default=C.DEFAULT_PER_CLASS_CAP)
    args = ap.parse_args()

    if args.stats:
        print(json.dumps(dataset_stats(), indent=2))
        return

    start = time.time()
    prov = build_processed(per_class_cap=args.per_class_cap, force=args.force)
    print(json.dumps(prov, indent=2))
    _log(f"done in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
