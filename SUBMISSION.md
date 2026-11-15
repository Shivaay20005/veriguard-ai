# VeriGuard AI — submission sheet

Everything a reviewer needs, on one page. The long build record — every measured
number, every rejected idea — is in [`README.md`](README.md). This file is the map.
The explanation a teacher or examiner needs — every website feature, the data
provenance, the training steps, and 100 answered viva questions — is in
[`docs/COMPLETE-GUIDE.md`](docs/COMPLETE-GUIDE.md).

| | |
|---|---|
| **Project** | VeriGuard AI — AI-generated essay and source-code detector |
| **Author** | Shivaay Developer (`Shivaay20005`) |
| **Roll number** | _fill on the portal_ |
| **Course / class** | _fill on the portal_ |
| **Submitted** | 2026-11-15 |
| **Stack** | Python 3.10+ (built on 3.14.4, Windows 11) · scikit-learn · FastAPI · vanilla JS |
| **Entry point** | `scripts\run.ps1` → <http://127.0.0.1:8000> |
| **Offline checks** | `python verify.py` → **187 passed**; `python -m tools.audit_docs` → **74 assertions, 0 failed** |

---

## 1. What it does

Paste an essay, upload a `.pdf` / `.docx`, or drop in a source file. The app answers
with one number and the evidence behind it:

- **AI probability** on a three-band scale — `LIKELY HUMAN` `< 0.65`,
  `MIXED / UNCERTAIN` `0.65–0.80`, `HIGH AI PROBABILITY` `≥ 0.80`.
- **Which parts pushed the score** — sentence-level attribution for essays,
  line-level for code.
- **Per-model consensus** — all five estimators with their individual probabilities.
- **Stylometric and forensic evidence** — punctuation skeleton, invisible characters,
  compression ratios, code-structure readings, each with its measured AUC, so a
  reader can see what the number is actually based on.

The score is a probabilistic signal, not proof of misconduct. Every report prints
that sentence.

## 2. How to run it

```powershell
cd VeriGuard-AI
python -m pip install -r requirements.txt
.\scripts\run.ps1
```

Open <http://127.0.0.1:8000>. API docs: <http://127.0.0.1:8000/docs>.

`run.ps1` installs missing dependencies, trains only if `models/` is empty, and
serves. `-Retrain` forces a fresh fit, `-Port 9000` changes the port.

Other entry points:

| Command | What it does |
|---|---|
| `scripts\start-server.cmd` | same server, auto-restarts on crash, logs to `logs\server-last.log` |
| `scripts\verify-all.cmd` | all four verification runs, offline and live |
| `python verify.py` | 187 contract checks (schema, bands, ordering, relief, floor) |
| `python -m tools.audit_docs` | re-reads every number quoted in the docs against the artifacts |

## 3. Folder map

```
VeriGuard-AI/
├── README.md              build record: every number, every rejected idea
├── SUBMISSION.md          this sheet
├── requirements.txt       runtime dependencies, pinned ranges
├── verify.py              187 offline / 241 live contract checks
├── scripts/
│   ├── run.ps1            install → train if needed → serve  (main entry point)
│   ├── start-server.cmd   server with crash-restart and a log file
│   └── verify-all.cmd     the full verification sweep
├── backend/main.py        FastAPI service, static frontend mount
├── frontend/              dashboard: index.html, styles.css, app.js, fonts/
├── src/                   the model: 16 modules (features, tells, training, inference)
├── models/                trained joblib bundles + evaluation_report.json
├── data/
│   ├── samples/           four demo submissions used by the API
│   ├── regression/        the numbered-essay regression fixture
│   ├── raw/               downloaded corpora (gitignored, not in the zip)
│   └── processed/         normalised CSVs (gitignored, not in the zip)
├── tools/                 measurement, audit and packaging scripts
├── docs/                  COMPLETE-GUIDE.md (viva), field guide, parity analysis
├── research/              humanizer benchmark + verification log
└── colab/train_colab.ipynb  train on Colab when the local machine runs out of RAM
```

## 4. Verified results

Held-out test split, read from `models/evaluation_report.json`.

| Modality | Test rows | Best model | Accuracy | F1 | ROC-AUC |
|---|---:|---|---:|---:|---:|
| Essays | 3,200 | Logistic Regression (L2) | **0.9131** | **0.9101** | **0.9649** |
| Code | 1,445 | Logistic Regression (L2) | **0.7156** | **0.6502** | **0.7756** |

The code view is deliberately weaker: four line statistics plus TF-IDF, no parser and
no AST, so the same feature set works on Python, Java, C++ and JavaScript. Quoting
`0.91` for code means the modalities were mixed up — §3 of the README says so.

Verification, run in this project:

| Check | Command | Result |
|---|---|---|
| Contract, offline | `python verify.py` | **187 / 187** |
| Docs numbers, offline | `python -m tools.audit_docs` | **74 assertions, 0 failed** |

The live variants (`--api http://127.0.0.1:8000`) run the same assertions against a
served instance; they are not quoted here because they were not run for this zip.

## 5. Datasets and licences

The published release is **9,099 rows / 8,834,790 bytes** across three tables — 700
essays, 7,171 code submissions, 1,228 humanizer rows:

| Where | Link |
|---|---|
| Hugging Face (canonical, carries `manifest.json` with per-file sha256) | <https://huggingface.co/datasets/Shivaay200005/veriguard-ai-text-detection> |
| Kaggle (mirror, v3) | <https://www.kaggle.com/datasets/shivaay20005/veriguard-ai-text-detection> |
| Release repository (card, evidence, publisher) | <https://github.com/Shivaay20005/veriguard-dataset> |

The training corpus is larger (16,000 essays / 7,224 code rows) but most of it cannot
be re-licensed: two of the four essay sources grant no redistribution right. The
release ships only what the licences allow, and the README names every held-back
block with its reason. A smaller honest release beats a bigger one with a false
licence claim.

## 6. What is not in the zip, and why

| Excluded | Reason | How to restore |
|---|---|---|
| `data/raw/*.csv` | third-party corpora, ~120 MB, licences do not allow redistribution | `python src/data_loader.py` |
| `data/processed/*.csv` | derived from the corpora, same licence position | `python src/data_loader.py` |
| `dist/` | regenerable Colab archive | `python -m tools.pack_for_colab` |
| `logs/`, `__pycache__/` | runtime noise | recreated automatically |

The zip **does** include `models/`, so the app runs and scores immediately without
downloading or training anything.

## 7. Demo script for the viva

1. `.\scripts\run.ps1` → open <http://127.0.0.1:8000>.
2. Paste `data/samples/sample_essay.txt` → score lands in the human band, evidence
   panel lists the human-side signals that were found.
3. Paste `data/samples/sample_essay_ai.txt` → machine band, sentence attribution
   highlights the generated passages.
4. Paste `data/samples/sample_code_ai.py` (code mode) → line-level attribution; the
   code panel shows import/guard/comment readings instead of stylometry.
5. Paste `data/regression/numbered_ai_essay.txt` → **80.00 %**, not 32 %: the formulaic
   floor catches the numbered-list skeleton that stylometry alone reads as learner
   prose. This is the regression the README documents.
6. Open `/docs` for the API schema and print a report as `.txt` / `.csv`.

## 8. Honest limits

- Trained on English essays and competitive-programming source code. Poetry, dialogue,
  non-English text and heavily edited AI output are outside the measured range.
- Humanizers move the score, not the truth; relief is capped at 5 points and switched
  off when a chat wrapper is present.
- The code view is a formatting-and-token model, not a semantics model.
- The bands were calibrated on one balanced research corpus. Re-calibrate before any
  use where a false positive has a real cost.
