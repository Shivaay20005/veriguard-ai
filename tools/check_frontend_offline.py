"""Run the offline browser-heuristic parity checks under Node.

Python writes the reference `segment_units()` output for both regression
fixtures, then `tools/frontend_offline_check.mjs` loads `frontend/app.js` under a
minimal DOM stub and compares units, Phase 1 contract fields, reliability and
the 30-word refusal. Needs a Node binary (``VG_NODE`` or ``node`` on PATH).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    node = os.environ.get("VG_NODE") or shutil.which("node")
    if not node:
        print("SKIP  node not found (set VG_NODE to run frontend parity)")
        return 0

    from src.segment_model import segment_units

    fixtures = {
        "numbered_ai_essay": ROOT / "data/regression/numbered_ai_essay.txt",
        "prose_bullets": ROOT / "data/regression/prose_bullets.md",
    }
    expected = {k: segment_units(p.read_text(encoding="utf-8")) for k, p in fixtures.items()}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(expected, fh, ensure_ascii=False)
        tmp = fh.name
    try:
        env = os.environ.copy()
        node_dir = str(Path(node).resolve().parent)
        lib_dir = str(Path(node_dir).parent / "lib")
        if Path(lib_dir).is_dir():
            env["LD_LIBRARY_PATH"] = lib_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        proc = subprocess.run(
            [node, str(ROOT / "tools/frontend_offline_check.mjs"), tmp],
            cwd=ROOT,
            env=env,
        )
        return proc.returncode
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
