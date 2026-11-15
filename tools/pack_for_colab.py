"""Build the archive that is uploaded to Google Colab for training.

The processed corpora are 38 MB, the raw downloads are 120 MB, and training never
reads `data/raw/` when `data/processed/*.csv` already exist. The archive therefore
ships the processed frames only.

    python -m tools.pack_for_colab

Writes dist/veriguard-colab.zip. Upload that file in colab/train_colab.ipynb.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "veriguard-colab.zip"

INCLUDE_DIRS = ["src", "backend", "frontend", "tools", "colab", "data/processed", "data/samples"]
INCLUDE_FILES = ["README.md", "requirements.txt", "verify.py", "run.ps1"]
SKIP_SUFFIXES = {".pyc", ".png", ".zip"}
SKIP_PARTS = {"__pycache__", ".git", "models"}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in INCLUDE_FILES:
            path = ROOT / name
            if path.exists():
                archive.write(path, name)
                count += 1
        for directory in INCLUDE_DIRS:
            for path in sorted((ROOT / directory).rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(ROOT)
                if SKIP_PARTS & set(rel.parts):
                    continue
                if path.suffix in SKIP_SUFFIXES:
                    continue
                archive.write(path, str(rel))
                count += 1
    size = OUT.stat().st_size / (1024 * 1024)
    print(f"wrote {OUT.relative_to(ROOT)} — {count} files, {size:.1f} MB")
    print("upload this file in colab/train_colab.ipynb")


if __name__ == "__main__":
    main()
