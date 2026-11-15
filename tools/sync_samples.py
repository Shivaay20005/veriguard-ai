"""Replace the frontend's embedded fallback samples with the real corpus rows.

The four files in data/samples/ are the single source of truth. The browser cannot
read them under file://, so their text is mirrored into app.js. This script performs
that mirror so the copies can never be hand-edited out of sync.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "frontend" / "app.js"
SAMPLES = ROOT / "data" / "samples"

ENTRIES = [
    ("Human essay", "essay", "sample_essay.txt"),
    ("AI-style essay", "essay", "sample_essay_ai.txt"),
    ("Human code", "code", "sample_code.py"),
    ("AI-style code", "code", "sample_code_ai.py"),
]

START = "  const EMBEDDED_SAMPLES = ["
END = "\n  ];\n"


def main() -> None:
    source = APP.read_text(encoding="utf-8")
    start = source.index(START)
    end = source.index(END, start) + len(END)

    chunks = [START]
    for label, mode, name in ENTRIES:
        text = (SAMPLES / name).read_text(encoding="utf-8").replace("\r\n", "\n")
        body = json.dumps(text, ensure_ascii=False)
        chunks.append(
            "\n    {\n"
            f"      label: {json.dumps(label)},\n"
            f"      mode: {json.dumps(mode)},\n"
            f"      file: {json.dumps(name)},\n"
            f"      text: {body},\n"
            "    },"
        )
    chunks.append("\n  ];\n")

    APP.write_text(source[:start] + "".join(chunks) + source[end:], encoding="utf-8")
    print(f"mirrored {len(ENTRIES)} samples into {APP.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
