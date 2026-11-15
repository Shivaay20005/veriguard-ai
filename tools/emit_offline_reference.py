"""Emit the browser's offline reference block from measured corpus statistics.

The frontend runs a rule-based fallback when the Python API is unreachable. Its
per-feature reference means and weight magnitudes must not be invented, so this
tool derives them from the same processed matrices the models train on:

    human_mean / ai_mean  <- class means of the measured matrix
    weight                <- sign(ai_mean - human_mean) scaled by the feature's
                             univariate ROC-AUC: w = (auc - 0.5) * 4, clipped to
                             [0.05, 1.20]. A feature that does not separate the
                             two classes gets a weight near zero, which is the
                             honest outcome rather than a hand-tuned number.

Both modalities are emitted. Code uses the four parser-free line statistics, so
the fallback never claims an AST signal the trained model does not have.

    python -m tools.emit_offline_reference

The block is written in place between the REFERENCE markers in frontend/app.js.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.code_features import dense_matrix as code_matrix
from src.config import CODE_DENSE_FEATURES, ESSAY_DENSE_FEATURES
from src.essay_features import dense_matrix as essay_matrix

APP_JS = Path("frontend/app.js")
BEGIN = "    /* REFERENCE-BEGIN */"
END = "    /* REFERENCE-END */"


def js_number(v: float, digits: int = 4) -> str:
    out = f"{v:.{digits}g}"
    return out if ("." in out or "e" in out or "E" in out) else out + ".0"


def measured_block(csv_path: Path, names: list[str], matrix_fn) -> str:
    frame = pd.read_csv(csv_path)
    texts = frame["text"].astype(str).tolist()
    labels = frame["label"].to_numpy(dtype=int)
    X = matrix_fn(texts)

    human: dict[str, float] = {}
    ai: dict[str, float] = {}
    weights: dict[str, float] = {}
    aucs: dict[str, float] = {}
    for i, name in enumerate(names):
        column = X[:, i]
        h = float(column[labels == 0].mean())
        a = float(column[labels == 1].mean())
        auc = float(roc_auc_score(labels, column)) if len(set(column)) > 1 else 0.5
        # Directional AUC: a feature that separates just as well in reverse is
        # equally strong, so magnitude uses |auc - 0.5| and the sign comes from
        # the class means.
        magnitude = max(0.05, min(1.2, abs(auc - 0.5) * 4.0))
        human[name] = h
        ai[name] = a
        aucs[name] = auc
        weights[name] = round((1.0 if a >= h else -1.0) * magnitude, 3)

    def obj(values: dict[str, float], digits: int = 4) -> str:
        return ", ".join(f"{k}: {js_number(v, digits)}" for k, v in values.items())

    print(f"  {csv_path.name}: {len(labels):,} rows · " + ", ".join(
        f"{k}={aucs[k]:.3f}" for k in names
    ))
    return (
        "      human: {\n"
        f"        {obj(human)}\n"
        "      },\n"
        "      ai: {\n"
        f"        {obj(ai)}\n"
        "      },\n"
        "      weights: {\n"
        f"        {obj(weights)}\n"
        "      },"
    )


def main() -> None:
    if not APP_JS.exists():
        raise SystemExit(f"missing {APP_JS} — run from the project root")

    print("measuring reference statistics")
    essay = measured_block(Path("data/processed/essays.csv"), ESSAY_DENSE_FEATURES, essay_matrix)
    code = measured_block(Path("data/processed/code.csv"), CODE_DENSE_FEATURES, code_matrix)

    block = (
        f"{BEGIN}\n"
        "    essay: {\n"
        f"{essay}\n"
        "    },\n"
        "    code: {\n"
        f"{code}\n"
        "    },\n"
        f"{END}"
    )

    source = APP_JS.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(source):
        raise SystemExit(f"REFERENCE markers not found in {APP_JS}")

    APP_JS.write_text(pattern.sub(block, source), encoding="utf-8")
    print(f"wrote REFERENCE block to {APP_JS}")
    print(json.dumps({"essay_features": len(ESSAY_DENSE_FEATURES), "code_features": len(CODE_DENSE_FEATURES)}))


if __name__ == "__main__":
    main()
