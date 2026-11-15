# VeriGuard AI

**AI-generated essay & source-code detector.** A complete four-unit machine-learning
project: real public corpora, a reproducible training pipeline, five classifiers, an
inference API, and a zero-dependency forensic dashboard.

Paste an essay or a code file, run a scan, and the app reports an AI probability, the
sentences (or lines) that pushed the score, per-model consensus, and the stylometric
evidence behind every point of it.

> The score is a **probabilistic signal**, not proof of misconduct. Every report says so.

**Map:** §1 panels · §2 syllabus mapping · §3 datasets · §4 quick start · §5 CLI · §6 API · §7 layout · §8 pipeline · §9 decision bands · §10 measured results · §11 limitations · §12 reproducibility · §13 viva answers · §14 sources · §15 public release · §16 change log.

---

## Read this first — what was added, and what each addition measured

Every row below landed after the first working build. None of them is claimed on faith:
the effect column is the number that produced it, measured on the same 3,200-document
held-out split the ensemble is tested on, and §10 regenerates those numbers from the
artifacts rather than from memory.

| Addition | What it does | Measured effect | What it cost | Code |
|---|---|---|---|---|
| **Three-band verdict** at 0.65 / 0.80 | Prints `LIKELY HUMAN`, `MIXED / UNCERTAIN`, `HIGH AI PROBABILITY` and always prints the raw number beside the label | Human essays wrongly flagged: **5.19 % at the 0.50 argmax → 0.38 % at the 0.80 band**. AI essays caught: **85.38 % → 66.69 %** | 18.7 points of recall — the price of not accusing people, printed in §10 | `src/config.py` `VERDICT_THRESHOLDS` |
| **Seven Wikipedia tell families** | Counts and quotes what the advice page lists: multi-era vocabulary, copula avoidance, negative parallelism, `-ing` tails, rule of three, paste artifacts, human-side signals | 21 measured signals; only `qualifiers` separates the classes (**AUC 0.351**), everything else sits between 0.468 and 0.629 | ~960 lines of detector code (Python + mirrored JS) for **+0.0003 AUC** if used as model input — so it is evidence, not input | `src/ai_tells.py` |
| **Era-tagged AI vocabulary** | Four lists (2023-24, 2024-25, 2025-26, 2026+) instead of one flat lexicon | 2024 list **AUC 0.556**, 2023 list **0.540**; the 2026 list is flat noise at **0.517** | Nothing — a flat 2023 list would have mis-scored current text | `src/ai_tells.py` |
| **Compression & entropy readings** | The zero-shot trick — `len(zlib.compress(text)) / len(text)` — plus gzip, prefix-normalised ratio and byte entropy, shown on every scan | `zlib_ratio` AUC **0.446**, only **0.320** inside a length-matched band; the best-looking reading is a word-length proxy | **+0.0032** stacked AUC in an optimistic held-out fit — filtered out of the score, displayed as evidence | `src/compression.py`, `tools/measure_compression.py` |
| **Advanced text signals** | Punctuation skeleton (counts, Shannon entropy, 3-mark n-gram reuse), transport characters (zero-width, NBSP, smart quotes), and adjacent-sentence cosine drift with document-local IDF | Comma density **AUC 0.756** (**0.748** inside word-count quartiles); punctuation density 0.642; drift spread 0.347 — real, but stacked out-of-fold **0.9613 → 0.9604**, i.e. no gain | Displayed as a measured panel; never scored, and the foot line quotes the calibration | `src/forensics.py`, `tools/measure_forensics.py` |
| **Invisible-character provenance** | Counts every character a reader cannot see — zero-width space/joiner/BOM/word-joiner, bidi controls, narrow and exotic spaces, soft hyphens — with codepoint, count, first offset and a context window; flags a zero-width character *inside* an ASCII word and a bidi control on a page with no right-to-left script | Presence is not authorship on this corpus: zero-width presence **AUC 0.505** (**0.507** length-controlled), non-breaking space **0.393** (**0.419**) because Word and web exports leave them too; smart quotes **0.514** | Exact inventory in the panel and both reports; never scored; Devanagari joiners and Arabic bidi are carved out of the suspicious rule | `src/provenance.py` |
| **Code structure signals** | Import-block order, defensive guards (`raise`/`isinstance`/`assert`/None/negative/try), docstrings, type hints, `__main__`, commented-out code and debug residue | Strongest readings are import count **0.463** (0.474 length-controlled), import blocks **0.465** and debug comments **0.468**; function count is **0.519** (**0.535**) and points the other way — all inside noise | Stacked out-of-fold **0.7375 → 0.7360**: the "AI code is tidy" story does not reproduce on this corpus, so it stays evidence | `src/code_tells.py`, `tools/measure_code_tells.py` |
| **Human-side relief** | Bounded discount when §11 human habits appear: `max(p·(1−0.40·boost), p−0.05)` | Human essays flagged at all: **1.81 % → 1.56 %**. 4 of 23 amber human essays rescued; recall at 0.80 unchanged | 24 of 183 amber AI essays described as human instead of uncertain | `src/predict.py`, `src/config.py` |
| **Formulaic structure floor** | A chat wrapper in the opening lines, two or more `Part N` headers, or a consecutive numbered list plus one repeated sentence frame, sets a floor of 0.80 / 0.75 on the essay score | Fires on **0 of 1,600 human** and **16 of 1,600 AI** held-out essays; FPR unchanged at both bands, recall **+0.25 / +0.44 pts**. The reported 213-line essay moves **32.18 % → 80.00 %** | 8 AI essays lifted, 0 human; the floor only raises, and the raw model number stays on screen | `src/formulaic.py`, `tools/measure_formulaic.py` |
| **30-word floor** | Refuses prose under 30 words with an explicit message instead of printing a confident-looking percentage; an explicit code mode still passes a short snippet | Below 30 words one clause drives every feature and the router itself is guessing, so the tool says so instead of inventing a verdict | A very short paste gets no score — the honest answer, not a bug | `src/config.py`, `src/predict.py` |
| **Paste-artifact gate** | Chat preamble, hedging disclaimer, `utm_source=`, unfilled `[your topic]` slot | Present on **115 of 3,200** held-out documents; where present, relief is switched off entirely | A chat wrapper is stronger evidence than any style habit, so it wins | `src/ai_tells.py` |
| **Raw vs adjusted score** | Payload, UI and `.txt`/`.csv` report always carry `model_probability`, `pre_override_probability` and `ai_probability` | Nothing is hidden: the reader can see exactly how many points relief removed or the formulaic floor added, and why | — | `src/predict.py`, `frontend/app.js` |
| **Grouped evidence panel** | Artifacts → style → human-side → character/discourse rhythm → formatting → code, each row with count, quote and source section | A tell is checkable in one look instead of a flat list sorted by frequency | — | `frontend/app.js` |
| **Contract checks for all of it** | `verify.py` asserts relief can only lower, the floor can only raise, neither can cross its own direction, only known tell kinds ship, the short-text guard refuses prose but passes a code snippet, and the README still quotes the shipped numbers | **187** offline checks and **241** with the API pass | — | `verify.py` |

### Worked example — the same document, two honest numbers

Held-out human essay, 464 words, picked from the amber band with no cherry-picking
(it is the amber human document with the strongest human-side signal):

```
raw ensemble score                     67.74 %
human families found                   qualifiers ×1, wordy ×1
                                       → 0.435 hits per 100 words
boost                                  min(1, 0.435 / 2.0) = 0.217
relative term                          67.74 × (1 − 0.40 × 0.217) = 61.85 %
absolute term                          67.74 − 5.00 = 62.74 %   ← binding
final                                 62.74 % → LIKELY HUMAN
raw still on screen                    67.74 % (`model_probability`)
```

Two terms, `max()` between them: the relative one punishes long documents less, the
absolute one stops a flood of *very* and *perhaps* from buying more than five points.
The gate above it is what makes the number defensible — relief cannot run on a document
already at 0.80, and cannot run on a document carrying a chat wrapper.

### Tried and rejected — the part a viva will ask about

| Idea | What it did | Why it was dropped |
|---|---|---|
| Flat human discount on every human signal | Human flagged-at-all rate **1.81 % → 1.31 %** | Recall at 0.80 fell **66.7 % → 61.6 %** (−5.1 pp). Buying 0.5 points of false-accusation rate with 5 points of detection is the wrong trade for a triage tool |
| Feeding the 16 tell densities to the classifier | Dense-only AUC **0.8905 → 0.8964**; stacked ensemble **0.9613 → 0.9616** | Both inside one standard deviation. The TF-IDF vocabulary already carries what these phrases proxy; adding them would have made the model harder to explain for no measured gain |
| Scoring every tell as its own weighted feature | Only 4 of 21 signals sit more than 0.05 AUC away from a coin flip; the other 17 are noise | A per-signal weight table would have been 21 numbers pretending 17 of them mean something |
| A global humanness classifier | — | The corpus cannot support it: the "human" half of DAAIG is largely non-native learner writing, so the model would learn *register*, not *authorship* (§11) |

---

## 1. What the dashboard shows

| Panel | What it proves |
|---|---|
| **Verdict band** | Weighted ensemble AI probability, the band it falls in, the raw score before human-side relief, and confidence |
| **Document heatmap** | Per-sentence / per-line AI probability with hover attribution |
| **Model consensus** | All five classifiers, each with its own held-out accuracy / F1 / ROC-AUC |
| **Stylometry table** | Feature value vs human mean vs AI mean, contribution share, direction |
| **Surface tells** | Wikipedia-derived signals grouped as paste artifacts, style, human-side, formatting — each counted and quoted |
| **Compression block** | zlib / gzip / entropy readings with their measured AUC, length control and verdict — displayed, never scored |
| **Benchmark tab** | Full evaluation table, confusion matrices, Unit-3 experiment charts |
| **Unit evidence tab** | Where each unit of the syllabus lives in the code and in the UI |
| **Reports** | Download the forensic report as `.txt` or `.csv`; SHA-256 of the submission |

---

## 2. Four-unit mapping

| Unit | Requirement | Implementation | Visible in |
|---|---|---|---|
| **U1** | Binary classification (`0 = human`, `1 = AI`) | `src/train.py` → `train_modality()`, stratified 80/20 split | Band, benchmark |
| **U2** | `StandardScaler`, `SelectKBest(chi2)` feature selection | `src/essay_features.py`, `src/code_features.py` | Stylometry tab |
| **U3** | Gradient descent + L1/L2 regularisation | `gradient_descent_curve()`, `regularization_sweep()`, `overfitting_curve()` | Three charts under Benchmark |
| **U4** | Logistic Regression, Decision Tree, Naive Bayes, KNN | `MODEL_SPECS` in `src/config.py`, trained in `train_modality()` | Consensus panel, benchmark table |

Naive Bayes is fitted twice — Multinomial on the sparse count view and Gaussian on the
scaled stylometric block — because the two assume different likelihoods and the
comparison is the lesson. The UI therefore compares **five** fitted estimators covering
the four required families.

### What was deliberately removed

An earlier version of this project carried PCA, TruncatedSVD, K-Means, an MLP and an
SVM-RBF, and parsed code with `ast`. All of it is gone, on purpose:

| Removed | Why |
|---|---|
| `PCA`, `TruncatedSVD` | Nothing needed a projection. The sparse view feeds the linear models directly, the scaled 16-feature view feeds Gaussian NB and the tree. A projection between the text and the classifier only made the pipeline harder to explain without adding held-out accuracy. |
| `KMeans` + `/scatter/{modality}` | The cluster tab described the corpus, not the submission. It was the one panel that could not change what a reader does with a flagged submission. |
| `MLPClassifier` | Fourth-best on this corpus and the slowest thing in the pipeline. Its presence made the ensemble look more sophisticated than the evidence supported. |
| `SVC(kernel="rbf")` | The single largest cost in the whole run (~150 s of a 640 s build) for a model that was third on F1 and could not produce calibrated probabilities without an extra wrapper. |
| `ast` parsing of submissions | It broke on every language that is not Python 3, threw on syntactically invalid code, and the features it produced were largely recoverable from line statistics. Code is now measured without a parser. |

`verify.py` asserts the removal: the response contract no longer contains `projection`
or `cluster`, and `GET /scatter/essay` must return **404**.

---

## 3. Datasets — real public corpora only

No synthetic rows, no self-generated text. `src/data_loader.py` downloads the raw
files, normalises the schemas, removes duplicates / too-short rows, and writes a
balanced training frame plus `data/processed/provenance.json`.

| Raw file | Modality | Source | Rows used | Human | AI |
|---|---|---|---|---|---|
| `train_essays.csv` | Essay | [Kaggle DAIGT `train_essays.csv`](https://raw.githubusercontent.com/iamjr15/Ensemble-AI-Text-Detection/master/train_essays.csv) | 1,378 | 1,375 | 3 |
| `daigt_external.csv` | Essay | [DAIGT v2 `train_v2_drcat_02.csv`](https://raw.githubusercontent.com/iamjr15/Ensemble-AI-Text-Detection/master/train_v2_drcat_02.csv) — PERSUADE human essays + Llama/Mistral/Falcon generations | 44,863 | 27,370 | 17,493 |
| `daigt_v4_magic.csv` | Essay | [DAIGT v4 magic generations](https://huggingface.co/datasets/ramensoft/daigt_v4/resolve/main/daigt_magic_generations.csv) | 8,306 | 0 | 8,306 |
| `modern_llm_2026.csv` | Essay | [AI-text-detection benchmark 2026](https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026) — 2026 generations + public-domain / PMC / Wikipedia human text | 696 | 640 | 56 |
| `aig_codeset.csv` | Code | [AIGCodeSet](https://huggingface.co/datasets/basakdemirok/AIGCodeSet) — LLM-written (Gemini/GPT) vs human Codeforces submissions | 7,224 | 4,455 | 2,769 |

**Total available:** 53,861 essay records → balanced to **16,000** (8,000 / 8,000).
**Code:** 7,224 records, kept unbalanced because the AI class caps out at 2,769.
Code rows keep their leading whitespace — indentation is a measured feature; prose rows
are whitespace-collapsed.

`daigt_external.csv` **is** the Kaggle DAIGT v2 file (`train_v2_drcat_02.csv`) and it
supplies 44,863 of the 53,861 available essay rows. The corpus is the real Kaggle
research data, not a toy set — which is also why the held-out numbers in §9 are not
flattering: real PERSUADE student essays and real Llama/Mistral output are hard to
separate.

### Why the first file matters (viva point)

`train_essays.csv` is the original Kaggle file and contains **only 3 AI essays** out of
1,378. A pipeline that trains on that file alone learns a 99.8 % "human" prior and is
useless. That is exactly why the loader pulls the larger DAIGT and 2026 corpora, and
why the class balance is enforced *before* splitting. The provenance panel in the UI
reports the real counts, not a cleaned-up fiction.

Raw downloads are cached in `data/raw/` (about 120 MB); rerunning training does not
download them again. Use `--force-data` to rebuild the processed frames.

---

## 4. Quick start

### Fresh clone — no training run needed

The trained artifacts live in `models/` (5 MB), so a clone is runnable as-is. The 180 MB
of raw corpora are not in the repo; they are training input, not application state.

```powershell
git clone https://github.com/Shivaay20005/veriguard-ai.git
cd veriguard-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-deploy.txt

# serve dashboard + API
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. API docs at **http://127.0.0.1:8000/docs**.

`requirements-deploy.txt` pins `scikit-learn==1.9.1`, the version that wrote
`models/*.pkl`; loading the pickles with a different minor version prints a warning and
can change scores. Python 3.10 or newer works; this build was verified on 3.14.4.

### One command, or a retrain

```powershell
.\scripts\run.ps1            # installs deps if missing, trains only if models are absent, serves
.\scripts\run.ps1 -Retrain   # force a fresh training run
```

`python src/train.py` is also self-sufficient: if `data/processed/*.csv` are missing
it calls the downloader first (~120 MB of real corpora), then trains both modalities.
That path needs the machine to hold the vocabulary pass in RAM; see below.

### Training on a machine that cannot hold the fit

The essay vocabulary pass is the one allocation that needs real RAM. On the 8 GB
machine this project was built on, `python src/train.py` peaks near the commit limit;
on a smaller box it raises `MemoryError` inside scikit-learn's `_count_vocab`. Two
supported answers:

| Situation | Command |
|---|---|
| Tight RAM, want full artifacts anyway | `python src/train.py --quick` — 2,000 rows per class, complete and honestly labelled |
| Tight RAM, want the full 16,000-row fit | train on Colab, download `models/` |

For Colab:

```powershell
python -m tools.pack_for_colab      # writes dist/veriguard-colab.zip (~12 MB)
```

Upload that archive in `colab/train_colab.ipynb` and run the cells. The notebook trains,
prints the metrics, regenerates the README tables and downloads `veriguard-models.zip`.
Unzip it into `models/`, run `python -m tools.render_readme_results`, then
`python verify.py`. Nothing in the notebook is Colab-specific except the upload and
download calls; the training code is the same `src/train.py`.

### Frontend without the backend

`frontend/index.html` opens directly from `file://`. It detects that the API is
unreachable and switches to a bundled heuristic engine (the same measured line and
stylometric statistics, weighted by per-feature ROC-AUC computed from the training
corpus). Every panel still works; the consensus panel honestly reports that the Python
ensemble is offline. The trained ensemble activates automatically the moment the
FastAPI server is up.

The browser's per-feature human mean, AI mean and weight are **not hand-written**. They
are emitted by `python -m tools.emit_offline_reference`, which reads the processed
matrices and writes the numbers between the `REFERENCE-BEGIN` / `REFERENCE-END` markers
in `app.js`. Weight magnitude is `|AUC − 0.5| × 4` clipped to `[0.05, 1.20]`, so a
measurement that does not separate the classes gets a weight near zero instead of a
number somebody liked.

That rule produces an honest result for code: the four line statistics have univariate
ROC-AUCs of 0.488, 0.596, 0.529 and 0.480 on this corpus, so the offline code verdict is
close to noise and says so. In backend mode the code score is carried by TF-IDF through
the trained models; under `file://` there is no TF-IDF, so the offline code path is a
formatting read and nothing more. Measured with the API blocked, the bundled pair comes
out at **63.2 % for the human file and 54.7 % for the AI file** — the offline scorer ranks
the machine-written file *below* the human one, and both land in LIKELY HUMAN. That is not
a bug to hide; it is the measured cost of dropping TF-IDF, and the UI appends
`no TF-IDF offline: formatting read only` to that verdict. The essay path is the one that
survives the loss of the API, because its stylometric features do carry signal on their
own: **2.0 % for the human essay, 98.0 % for the AI essay** with the same API blocked.

In backend mode **Load Sample** fetches the real corpus rows from `/samples/*`; under
`file://` the browser cannot read `data/samples/`, so a small embedded fallback pair is
used instead and the toast says so.

### Training options

| Command | Meaning |
|---|---|
| `python src/train.py` | Default: up to 8,000 rows per class, full pipeline |
| `python src/train.py --quick` | 2,000 rows per class, all experiments at reduced scale (fast smoke run) |
| `python src/train.py --full-data` | Every available row per class |
| `python src/train.py --modality code` | Train one modality only |
| `python src/train.py --per-class-cap 4000` | Custom cap |
| `python src/train.py --force-data` | Rebuild `data/processed/` from raw CSVs |
| `python src/data_loader.py` | Download + process only, no training |
| `python -m tools.render_readme_results` | Regenerate the §10 tables from the trained artifacts |

All runs are seeded (`RANDOM_STATE = 42`), stratified, and write
`models/evaluation_report.json` — the single source the dashboard reads.

---

## 5. Command-line inference

```powershell
python src/predict.py --demo essay        # human-written sample
python src/predict.py --demo ai-essay     # AI-written sample
python src/predict.py --demo code
python src/predict.py --demo ai-code
python src/predict.py --file C:\path\submission.pdf
python src/predict.py --text "paste text here" --mode essay
python src/predict.py --demo ai-essay --json          # full payload
python src/predict.py --demo ai-essay --report out.txt
```

Supported upload formats: `.txt`, `.md`, `.pdf`, `.docx`, `.py`, `.java`, `.cpp`,
`.js`. PDFs are parsed with `pypdf`; DOCX is parsed with the standard library
(`zipfile` + `xml.etree`), so no extra dependency is needed.

The four demo files in `data/samples/` are real corpus rows. The essay pair is the
median-length human and median-length AI essay of their class; the code pair is the
median-length human and median-length LLM solution **to the same Codeforces problem**,
so problem difficulty is held constant and neither pair was picked to flatter the
model. Two clean demos are not an accuracy estimate — §10 is the accuracy estimate.

---

## 6. API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | liveness, loaded bundles, model errors |
| `GET` | `/metrics` | full evaluation report |
| `GET` | `/dataset-stats` | provenance and class balance |
| `GET` | `/samples` | bundled demo submissions |
| `GET` | `/samples/{name}` | raw demo text |
| `POST` | `/analyze` | JSON `{ "text": "...", "mode": "auto" }` |
| `POST` | `/analyze-file` | multipart `file` + `mode` |
| `GET` | `/report/{id}.txt` | downloadable text report |
| `GET` | `/report/{id}.csv` | downloadable CSV report |

```powershell
curl.exe -s http://127.0.0.1:8000/health
curl.exe -s -X POST http://127.0.0.1:8000/analyze `
  -H "Content-Type: application/json" `
  -d "{\"text\":\"The river runs through the town and the fields drink slowly every spring. The river runs through the town and the fields drink slowly every spring. The river runs through the town and the fields drink slowly every spring.\",\"mode\":\"auto\"}"
```

---

## 7. Project layout

```
VeriGuard-AI/
├── README.md                   this file — the full build record
├── SUBMISSION.md               one-page sheet for a reviewer: run, map, results
├── requirements.txt            pinned dependency ranges
├── verify.py                   end-to-end smoke test (schema + ordering + API)
├── scripts/
│   ├── run.ps1                 install → train if needed → serve (main entry point)
│   ├── start-server.cmd        server with crash-restart and a log file
│   └── verify-all.cmd          the four verification runs, offline and live
├── backend/
│   └── main.py                 FastAPI service + static frontend mount
├── frontend/
│   ├── index.html              dashboard markup
│   ├── styles.css              editorial paper design system
│   └── app.js                  scan flow, charts, exports, offline engine
├── src/
│   ├── config.py               paths, constants, MODEL_SPECS, feature contracts
│   ├── data_loader.py          real dataset download + normalisation + balancing
│   ├── parser.py               .txt/.md/.pdf/.docx/.py/.java/.cpp extraction
│   ├── router.py               essay-vs-code routing (no parser)
│   ├── essay_features.py       16 stylometric features + TF-IDF + featurizer
│   ├── linguistic.py           syllables, Flesch, closed-class ratios
│   ├── ai_tells.py             Wikipedia:Signs of AI writing — counted evidence
│   ├── compression.py          zlib/gzip/entropy readings — zero-shot evidence
│   ├── forensics.py            punctuation, transport characters, semantic drift
│   ├── provenance.py           invisible-character inventory (exact count, never scored)
│   ├── code_tells.py           import order, guards, scaffolding, debug residue
│   ├── code_features.py        4 line statistics + word & char TF-IDF, no parser
│   ├── train.py                Units 1–4 training pipeline + artefact export
│   └── predict.py              inference, segments, attribution, reports, CLI
├── tools/
│   ├── audit_docs.py           re-checks every docs number against the artifacts (§12)
│   ├── ablate_dense.py         feature-block ablation (§10)
│   ├── emit_offline_reference.py  derives app.js REFERENCE from measured statistics
│   ├── measure_tells.py        held-out AUC + relief calibration for the tells (§10)
│   ├── measure_compression.py  compression AUC, length control, stacked test (§10)
│   ├── measure_forensics.py    punctuation / transport / drift AUC (§10)
│   ├── measure_code_tells.py   import / guard / scaffolding AUC (§10)
│   ├── measure_common.py       quartile AUC + out-of-fold stacking helpers
│   ├── measure_formulaic.py    formulaic-floor trigger rates and their cost (§10)
│   ├── pack_for_colab.py       builds the Colab archive for the Colab path
│   ├── render_readme_results.py   regenerates the §10 tables from the artifacts
│   ├── smoke_api.py            live API smoke run
│   └── sync_samples.py         mirrors data/samples into the offline demo set
├── colab/
│   └── train_colab.ipynb       upload → train → download models, no Drive mount
├── data/
│   ├── raw/                    downloaded corpora (gitignored, not shipped)
│   ├── processed/              essays.csv, code.csv, provenance.json (gitignored)
│   ├── regression/             the numbered-essay regression fixture
│   └── samples/                four demo submissions used by the API
├── docs/
│   ├── COMPLETE-GUIDE.md              full project guide: every feature, the data, training, 100 viva answers
│   ├── how-ai-text-detection-works.txt   plain-language field guide (§10 numbers)
│   └── turnitin-parity-guide.md          build plan: report shape, transformer head, measurement protocol
├── models/                     joblib bundles + evaluation_report.json + measurements
├── research/
│   ├── humanizer-bench.js      humanizer benchmark harness
│   └── verification-2026-11-15.md        the verification log
└── .gitignore
```

---

## 8. How the pipeline works

```
submission
   │
   ├─ parser  (txt / md / pdf / docx / source code)
   ├─ router  (auto: essay or code — extension, syntax patterns, typography)
   │
   ├─ featurizer
   │    ├─ dense stylometry     16 essay features / 4 code line statistics
   │    ├─ TF-IDF word 1–3-grams                     (essay, 3,000 terms)
   │    ├─ TF-IDF word 1–2-grams + char_wb 2–5-grams  (code)
   │    └─ StandardScaler on the dense block
   │
   ├─ SelectKBest(chi2)         400 essay terms / 1,200 code terms
   │
   ├─ Unit 4 classifiers
   │    LogisticRegression · DecisionTree · MultinomialNB · GaussianNB · KNN
   │
   ├─ weighted ensemble         weights = held-out F1, floor 0.05
   │
   ├─ human-side relief (§11)   only below 0.80, no paste artifacts, ≤5 points
   │
   └─ explanation layer
        top stylometric drivers · per-sentence/line probabilities ·
        decision band · counted tells with quotes · SHA-256 · report
```

**Three views, one per estimator class.** The dense view is the scaled stylometric
block; the TF-IDF view is the chi²-selected sparse matrix; the hybrid view is the two
horizontally stacked. `MODEL_SPECS` names which view each estimator reads, and nothing
sits between the matrix and the model:

| Estimator | View | Why that view |
|---|---|---|
| Logistic Regression | hybrid | Needs both the sparse vocabulary and the scaled measurements to reach its held-out number |
| Decision Tree | hybrid | Splits on whichever column is most informative, so it can use both |
| Multinomial NB | TF-IDF | Its likelihood is a multinomial over counts; a standardised column is not a count |
| Gaussian NB | dense | Its likelihood is a Gaussian per feature — the opposite assumption |
| KNN (cosine) | hybrid | Cosine distance over the stacked sparse matrix is a well-behaved similarity |

**The essay feature block.** Eight of the sixteen measurements are the original
stylometry — sentence rhythm, lexical diversity, punctuation, buzzword density. The
other eight come from the closed-class and readability families that Georgiou (2025)
reports as significant: syllables per word, polysyllable ratio, Flesch Reading Ease,
and the function-word, pronoun, auxiliary, coordinating-conjunction and preposition
ratios. They are *measured*, not thresholded: no number in `src/linguistic.py` is
copied from that paper's effect sizes, because a 5-vs-5 study cannot supply a
threshold. Syllables are counted orthographically from vowel groups — the same
limitation the paper states for its own grapheme-to-phoneme measures.

The 1–3-gram vocabulary is built from a 6,000-document prefix of the shuffled training
split and then applied to all 12,800 documents. That is a memory bound, not a modelling
choice: scikit-learn allocates one Python entry per n-gram *occurrence* before
`max_features` is applied, which peaks above 1 GB on full-length essays on an 8 GB
machine. The retained 3,000 terms are still the most frequent 1–3 grams.

**The code feature block is four numbers, and none of them needs a parser.**

| Feature | What it measures | Why it is here |
|---|---|---|
| `comment_to_code_ratio` | comment-only lines ÷ code lines, capped at 5 | LLM code arrives pre-documented; competitive code usually is not |
| `avg_line_length` | mean characters over non-blank lines | Generated code tends to wrap at a consistent column |
| `blank_line_ratio` | blank lines ÷ all lines | LLMs insert paragraph breaks between every block |
| `indentation_consistency` | share of indented lines landing on the file's *own* inferred indent step | Uniform spacing is a machine habit; the step is inferred so two-space JavaScript is not punished |

The two TF-IDF views carry the rest: word tokens (1–2 grams) carry identifiers and
keywords, `char_wb` (2–5 grams) carries quoting and punctuation habits. An earlier
version of this file had 25 features including AST node counts and depth. Dropping 21
of them cost a small amount of held-out F1 and removed the dependency on a Python
parser, which was the correct trade: the detector now measures Java and C++ with the
same code path it measures Python with.

The Wikipedia "signs of AI writing" phrase families are deliberately **not** model
features. They are counted, quoted and shown in the Stylometry tab as evidence a
reader can check for themselves; §10 records the ablation that kept them out of the
classifier.

**Unit 3 experiments** (rendered as charts in the Benchmark tab):

* mini-batch gradient-descent logistic classifier (`SGDClassifier`, batch 256), train/validation log-loss per epoch;
* **L1 vs L2** regularisation sweep at `C = 0.01 … 100`, train vs test accuracy for
  both penalties, plus the non-zero coefficient counts that show L1 sparsifying;
* decision-tree depth sweep `2 … unbounded`, showing the overfitting gap.

### Why essay accuracy is higher than code accuracy

Essays carry strong surface signals (burstiness, buzzword density, lexical diversity)
that generalise across prompts. Code is semantically dense and short: two correct
solutions to the same problem can share almost every token, and the AIGCodeSet human
class is competitive-programming code — terse, idiomatic, unlike the verbose style most
LLMs emit by default. With four line statistics plus TF-IDF the detector reports a
lower but honest accuracy on code. See §11 for what would actually move that number.

---

## 9. Decision bands — why 65 and 80

The dashboard's band is a **policy**, not a probability. `P(AI) = 0.637` is reported as
`63.7 %` and labelled **LIKELY HUMAN**, and both facts are on screen together, because
hiding the number under the label would be the dishonest version of this feature.

| Band | Label | Colour | What it means |
|---|---|---|---|
| `p < 0.65` | LIKELY HUMAN | Moss green | The evidence does not support a call. Not a clearance certificate. |
| `0.65 ≤ p < 0.80` | MIXED / UNCERTAIN | Ochre | Contested. Some models flagged it, some did not. |
| `p ≥ 0.80` | HIGH AI PROBABILITY | Oxide red | The ensemble agrees with margin. Still a signal, not a finding. |

Why these numbers rather than the natural 0.50 argmax: a false accusation against a
human writer costs more than a missed machine. Formal, Latinate, well-structured human
prose is exactly the register this feature set finds machine-shaped — §11 states that
plainly — so the threshold sits where precision is bought with recall, and §10 shows
the measured size of that trade on the held-out split.

The 0.50 argmax is still computed and still reported: it is what `best_model` is
selected on and what the confusion matrices describe. The *band* is the extra,
deliberately conservative call layered on top.

**What `confidence` means here.** The payload's `confidence` is `2·|p − 0.5|` — the
margin above a coin flip, not a calibrated probability of being right. At `p = 0.499`
the dashboard prints `49.9 %` with *0.3 % confidence* next to LIKELY HUMAN, which is
the tool saying out loud that it cannot separate the two classes for that text. A
calibrated confidence would need Platt scaling or isotonic regression fitted on
held-out data; that is not claimed here.

**Where relief sits in this ladder.** The §11 human-side relief is applied *before*
the band, and only to raw scores already below 0.80 — so its whole operating range is
the amber band. A 0.6774 human essay with two human-side families becomes 0.6274 and
prints LIKELY HUMAN at 62.7 %, while the raw 67.74 % stays in the payload as
`model_probability`. Nothing can be pushed up, nothing can cross 0.80 in either
direction, and a document carrying a paste artifact gets no relief at all. The cost
of that rescue is the row marked **shipped** in §10: 1.81 % → 1.56 % human
false-accusation rate, paid for by describing 24 amber AI essays as human rather than
uncertain.

**What the band does to code is not subtle, and it is stated here rather than buried.**
At 0.80 the code ensemble flags 6.1 % of the held-out set with 97.7 % precision — it
misses roughly 85 % of the AI-written code. At 0.65 it catches 30.5 % with 85.4 %
precision. A weaker detector plus a conservative band means code is a
*screening* signal: it will not accuse a student wrongly, and it will let most
machine-written code through. On the bundled pair that shows up as 49.9 % versus
53.2 % — the ranking is right, the margin is not there.

---

## 10. Results

<!-- RESULTS-BEGIN -->
Default run, seeded (`RANDOM_STATE = 42`), held-out test set never seen during
training or model selection. No projection sits between the text and any
classifier: each model reads the representation it was trained on.

Essay: 16,000 balanced rows → 12,800 train / 3,200 test. Code: 7,224 rows → 5,779 train / 1,445 test, stratified.

### Essay — 16 stylometric features + chi²-selected TF-IDF

| Classifier | Representation | Accuracy | Precision | Recall | F1 | ROC-AUC | Fit |
|---|---|---:|---:|---:|---:|---:|---:|
| **LogReg (best F1)** | TF-IDF + scaled stylometry | 91.31% | 94.30% | 87.94% | 0.910 | 0.965 | 0.6 s |
| Tree | TF-IDF + scaled stylometry | 86.41% | 89.02% | 83.06% | 0.859 | 0.898 | 3.9 s |
| NB | chi2-selected TF-IDF | 88.28% | 95.54% | 80.31% | 0.873 | 0.960 | 0.0 s |
| GNB | scaled stylometry | 78.66% | 81.38% | 74.31% | 0.777 | 0.871 | 0.0 s |
| KNN | TF-IDF + scaled stylometry | 87.28% | 89.01% | 85.06% | 0.870 | 0.937 | 0.0 s |

### Code — 4 line statistics + chi²-selected word & char TF-IDF

| Classifier | Representation | Accuracy | Precision | Recall | F1 | ROC-AUC | Fit |
|---|---|---:|---:|---:|---:|---:|---:|
| **LogReg (best F1)** | TF-IDF + scaled stylometry | 71.56% | 61.51% | 68.95% | 0.650 | 0.776 | 0.3 s |
| Tree | TF-IDF + scaled stylometry | 65.12% | 54.61% | 53.43% | 0.540 | 0.678 | 2.1 s |
| NB | chi2-selected TF-IDF | 71.49% | 70.52% | 44.04% | 0.542 | 0.766 | 0.0 s |
| GNB | scaled stylometry | 63.94% | 57.14% | 23.83% | 0.336 | 0.583 | 0.0 s |
| KNN | TF-IDF + scaled stylometry | 60.62% | 48.71% | 51.08% | 0.499 | 0.597 | 0.0 s |

`best_model` is chosen by **held-out F1**, not accuracy, because the code classes are imbalanced (4,455 human / 2,769 AI) and accuracy alone rewards the majority class.

### Decision bands — what the 65 / 80 thresholds cost

The dashboard does not call a submission AI until the weighted ensemble reaches **0.80**. That is a policy choice, so its price is measured on the held-out split rather than asserted. `human rows wrongly flagged` is the false-accusation rate — the number that matters when the subject is a student.

**Essay ensemble**

| Threshold | Precision | Recall | F1 | Rows flagged | Human rows wrongly flagged |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.943 | 0.854 | 0.896 | 45.28% | 5.19% |
| 0.65 | 0.977 | 0.781 | 0.868 | 39.97% | 1.81% |
| 0.80 | 0.994 | 0.667 | 0.798 | 33.53% | 0.38% |

**Code ensemble**

| Threshold | Precision | Recall | F1 | Rows flagged | Human rows wrongly flagged |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.625 | 0.560 | 0.590 | 34.33% | 20.88% |
| 0.65 | 0.854 | 0.305 | 0.449 | 13.70% | 3.25% |
| 0.80 | 0.977 | 0.155 | 0.268 | 6.09% | 0.22% |

Moving from the 0.50 argmax to the 0.80 band cuts false accusations against human essays by the margin shown above and buys precision with recall. Both numbers are in the table because hiding either one would make the trade look free.

### Unit 3 — optimisation and regularisation

| Modality | GD final val accuracy (30 epochs, batch 256) | L1 test acc @ C=1 | L2 test acc @ C=1 | L1 non-zero coefs @ C=1 |
|---|---:|---:|---:|---:|
| Essay | 91.66% | 93.12% | 92.19% | 212 |
| Code | 74.19% | 72.87% | 73.56% | 181 |

The sweep curves, the descending train/validation loss trace and the tree-depth overfitting gap are plotted in the Benchmark tab; the values above are the endpoints, not the evidence — the shape of the curves is the evidence.

### Feature-block ablation — what earns a place in the 16

`python -m tools.ablate_dense` fixes one 5-fold stratified split and scores a logistic regression on the **dense block alone** (no TF-IDF), so the comparison is between measurement sets, not between classifiers.

| Dense block | Features | CV ROC-AUC | Standard deviation |
|---|---:|---:|---:|
| base (8) | 8 | 0.8905 | ±0.0019 |
| base + linguistic (16) | 16 | 0.9080 | ±0.0034 |
| base + tells (24) | 24 | 0.8964 | ±0.0026 |
| base + all (32) | 32 | 0.9110 | ±0.0035 |
| linguistic only (8) | 8 | 0.8527 | ±0.0038 |
| tells only (16) | 16 | 0.7482 | ±0.0067 |

The closed-class and readability block is the largest gain available from hand-measured features, and it clears the fold-to-fold noise. The sixteen tell densities this ablation tests do not: the whole block moves the dense-only AUC from 0.8905 to 0.8964, inside one standard deviation. They are computed and displayed as evidence, not scored by the model that ships.

Strongest single measurements (univariate ROC-AUC on the training matrix):

| Feature | ROC-AUC | Human mean | AI mean |
|---|---:|---:|---:|
| avg syllables per word | 0.805 | 1.452 | 1.619 |
| polysyllable ratio | 0.799 | 0.1082 | 0.1667 |
| avg word length | 0.786 | 4.446 | 4.905 |
| function word ratio | 0.739 | 0.5324 | 0.4861 |
| flesch reading ease | 0.737 | 61.12 | 49.26 |
| burstiness std | 0.736 | 11.51 | 7.753 |
| ai buzzword score | 0.729 | 0.05637 | 0.2656 |
| auxiliary ratio | 0.664 | 0.09608 | 0.08179 |

### Wikipedia tells — measured first, bounded second

`python -m tools.measure_tells` re-scores every tell on the same held-out split the ensemble was tested on. Univariate AUC is oriented so 0.5 is no signal; the `reads as` column names the direction. Signals are sorted by how far they sit from 0.5, not by how interesting they sound.

| Signal | ROC-AUC | Human mean | AI mean | Reads as |
|---|---:|---:|---:|---|
| human:qualifiers | 0.344 | 0.7588 | 0.1856 | human-leaning |
| qualifier density | 0.351 | 0.184 | 0.0595 | human-leaning |
| rule of three density | 0.629 | 0.0254 | 0.0643 | AI-leaning |
| ai vocab 2024 density | 0.556 | 0.0043 | 0.0498 | AI-leaning |
| ai vocab 2023 density | 0.540 | 0.0031 | 0.034 | AI-leaning |
| participial tail density | 0.532 | 0.0017 | 0.007 | AI-leaning |
| human:plain verbs | 0.468 | 0.5619 | 0.3956 | human-leaning |
| human:wordy | 0.468 | 0.2494 | 0.1594 | human-leaning |
| plain verb ratio | 0.468 | 0.2237 | 0.16 | human-leaning |
| human:simple copula | 0.472 | 0.1512 | 0.0944 | human-leaning |

**Every signal, including the ones that carry nothing.** `density` rows are the measurements the classifier ablation used; the `human:` rows are the §11 family aggregates the relief reads. Both describe the same text on a different counting basis, which is why a family can appear twice with slightly different numbers.

| Signal | What it counts | Human mean | AI mean | ROC-AUC | Reads as |
|---|---|---:|---:|---:|---|
| `human:qualifiers` | §11 family aggregate — qualifiers and intensifiers | 0.7588 | 0.1856 | 0.344 | human |
| `qualifier_density` | *very*, *perhaps*, *tends to* | 0.184 | 0.0595 | 0.351 | human |
| `rule_of_three_density` | three coordinated items: X, Y, and Z | 0.0254 | 0.0643 | 0.629 | AI |
| `ai_vocab_2024_density` | 2024–25 list (*intricate*, *pivotal*, *showcase*) per 100 words | 0.0043 | 0.0498 | 0.556 | AI |
| `ai_vocab_2023_density` | 2023–24 list (*delve*, *tapestry*, *testament*) per 100 words | 0.0031 | 0.034 | 0.540 | AI |
| `participial_tail_density` | comma + `-ing` clause closing a sentence | 0.0017 | 0.007 | 0.532 | AI |
| `human:plain_verbs` | §11 family aggregate — plain verbs over stiff synonyms | 0.5619 | 0.3956 | 0.468 | human |
| `human:wordy` | §11 family aggregate — wordy padding | 0.2494 | 0.1594 | 0.468 | human |
| `plain_verb_ratio` | *wrote* / *used* / *tried* against *authored* / *utilized* | 0.2237 | 0.16 | 0.468 | human |
| `human:simple_copula` | §11 family aggregate — plain is/has constructions | 0.1512 | 0.0944 | 0.472 | human |
| `simple_copula_density` | *there is a*, *it has a* | 0.0364 | 0.0269 | 0.473 | human |
| `wordy_construction_density` | *in order to*, *the fact that* | 0.0545 | 0.0523 | 0.473 | human |
| `formulaic_framing_density` | *In today's …*, *It is important to note* | 0.0145 | 0.0314 | 0.518 | AI |
| `ai_vocab_2026_density` | 2026+ list (*multifaceted*, *holistic*, *nuanced*) per 100 words | 0.001 | 0.0135 | 0.517 | AI |
| `negative_parallelism_density` | *not only … but also*, *not X, but Y*, *rather than* | 0.0889 | 0.1367 | 0.514 | AI |
| `copula_avoidance_ratio` | avoidance of plain is/are against *serves as*, *stands as* | 0.0007 | 0.0053 | 0.512 | AI |
| `ai_vocab_2025_density` | 2025–26 list (*emphasizing*, *enhancing*) per 100 words | 0.0014 | 0.0102 | 0.511 | AI |
| `vague_attribution_density` | *experts say*, *studies show* with no named source | 0.0043 | 0.0128 | 0.510 | AI |
| `human:superlatives` | §11 family aggregate — *one of the best*, *is the only* | 0.0706 | 0.0963 | 0.510 | AI |
| `em_dash_density` | em dash, en dash and spaced `--` | 0.0284 | 0.0179 | 0.504 | AI |
| `abstract_landscape_density` | *landscape*, *realm*, *tapestry* as abstract-noun padding | 0 | 0.0002 | 0.500 | AI |

Stacked on top of the shipped ensemble (fitted and scored on the held-out split, so this is an optimistic upper bound) the whole block moves AUC **0.9613 → 0.9616**. That is the measured reason no tell density is model input: the TF-IDF vocabulary and the syllabic block already carry the signal these phrases proxied.

The §11 human-side families are the one part allowed to move a score, and only inside the uncertain band: below the high threshold, with zero paste artifacts, capped at 5 probability points. `rescued` counts human essays in the amber band that fall below 65; `talked down` counts AI essays in that band that fall below it. Both are reported because the trade is real.

Each cell: **false-accusation rate** · humans rescued (of 23) · AI described as human (of 183). Recall at 0.80 is 66.69% in every cell, because the gate is structural.

| Relative drop | cap 3 pts | cap 5 pts | cap 8 pts |
|---|---:|---:|---:|
| 0.20 × boost | 1.62% · 3 · 13 | 1.62% · 3 · 18 | 1.62% · 3 · 23 |
| 0.30 × boost | 1.62% · 3 · 13 | 1.62% · 3 · 20 | 1.62% · 3 · 28 |
| 0.40 × boost | 1.62% · 3 · 14 | **1.56% · 4 · 24** | 1.50% · 5 · 32 |
| 0.50 × boost | 1.62% · 3 · 14 | 1.56% · 4 · 24 | 1.50% · 5 · 35 |
| 0.60 × boost | 1.62% · 3 · 14 | 1.56% · 4 · 25 | 1.50% · 5 · 40 |

Baseline without relief: 1.81% human false-accusation rate at the same 66.69% recall. The shipped setting saves 4 accusations per 24 AI essays described as human instead of uncertain, and recall at the 0.80 line cannot move because that gate is structural. It is a small effect and it is reported as small.

Paste artifacts appear on 115 of the 3,200 held-out documents; where one is present, relief is switched off rather than allowed to soften a document that carries a chat wrapper.

### Compression and entropy — zero-shot, measured, mostly length

`python -m tools.measure_compression` applies the two-line trick `len(zlib.compress(text)) / len(text)` to every held-out essay. It needs no training data and it is deterministic (fixed levels, `mtime=0`), so the only open question is whether the reading means anything. It is measured here the same way the tells were: univariate AUC, then again inside word-count quartiles where length is roughly constant.

| Reading | ROC-AUC | Length-controlled AUC | Human mean | AI mean | Reads as |
|---|---:|---:|---:|---:|---|
| `compressed_bytes_per_100_words` | 0.624 | 0.601 | 243.9 | 259.4 | AI-leaning |
| `zlib_ratio` | 0.446 | 0.384 | 0.4409 | 0.4287 | human-leaning |
| `gzip_ratio` | 0.449 | 0.382 | 0.4472 | 0.4355 | human-leaning |
| `zlib_ratio_level9` | 0.450 | 0.389 | 0.4454 | 0.4339 | human-leaning |
| `entropy_bits_per_byte` | 0.539 | 0.542 | 4.295 | 4.303 | AI-leaning |
| `zlib_prefix_ratio` | 0.491 | 0.501 | 0.4807 | 0.4774 | human-leaning |

A **lower** ratio means the compressor removed more. AI essays score lower in every band, so the claimed direction holds — but the encoded AUC sits below 0.5 because the raw number rises for human text; flipped, the separation is only 0.554. Byte entropy points the other way (AI slightly higher) and carries almost nothing. `compressed_bytes_per_100_words` looks strongest and is largely a word-length proxy (Spearman 0.43 against average word length), which the dense block already contains.

| Word-count quartile | Documents | Human ratio | AI ratio | ROC-AUC |
|---|---:|---:|---:|---:|
| 53–271 | 807 | 0.4831 | 0.4628 | 0.398 |
| 271–342 | 807 | 0.4525 | 0.4329 | 0.379 |
| 342–434 | 809 | 0.4362 | 0.4055 | 0.307 |
| 434–1447 | 801 | 0.4129 | 0.3959 | 0.453 |

Length-matched band (400–520 words, 652 documents): ratio AUC **0.320**, i.e. no usable separation once the documents are the same size. Stacked on the ensemble it moves AUC 0.9613 → 0.9645 in-sample and 0.9636 out-of-fold. The out-of-fold number is the one that counts: the gain over the ensemble is a rounding error.

**Verdict recorded by the run:** real but small: AI text compresses better in every length band, yet the effect is far below the ensemble and adds little when fitted on held-out data. The dashboard still shows the readings, because they are cheap independent evidence; the verdict is never computed from them.

### Character, discourse and code — measured, never scored

`python -m tools.measure_forensics` reads the punctuation skeleton, hidden transport characters (zero-width, non-breaking space, smart quotes) and adjacent-sentence cosine drift on all held-out essays. `python -m tools.measure_code_tells` reads import blocks, defensive guards, scaffolding and debug residue on the held-out code split. Both write an artifact, and both are quoted by the dashboard through `/forensics-calibration` and `/code-tell-calibration`.

| Reading | ROC-AUC | Length-controlled AUC | Human mean | AI mean |
|---|---:|---:|---:|---:|
| `punctuation.comma_per_100` | 0.756 | 0.748 | 3.6629 | 5.7226 |
| `drift.max_cosine` | 0.341 | 0.354 | 0.3505 | 0.2983 |
| `drift.flatness` | 0.652 | 0.653 | 0.9167 | 0.9276 |
| `drift.stdev_cosine` | 0.347 | 0.347 | 0.0915 | 0.0790 |
| `drift.jump_rate` | 0.647 | 0.651 | 0.7474 | 0.8273 |
| `drift.range_cosine` | 0.354 | 0.371 | 0.3303 | 0.2807 |

Measured on 3,200 held-out documents. Punctuation rows cover only the documents with at least 20 marks; drift rows cover those with at least four usable sentences, so `n` differs by family even though the split is the same. Stacked on the shipped ensemble: 0.9613 → 0.9614 in-sample, 0.9604 out-of-fold. The out-of-fold number is the one that counts, and it is the ensemble's own level — so these blocks are evidence, not model input. **Verdict recorded by the run:** real but small: a few readings separate weakly, and the block adds little over the ensemble.

**Code split — same discipline:**

| Reading | ROC-AUC | Length-controlled AUC | Human mean | AI mean |
|---|---:|---:|---:|---:|
| `imports.import_count` | 0.463 | 0.474 | 0.6622 | 0.4097 |
| `imports.import_blocks` | 0.465 | 0.479 | 0.3569 | 0.2780 |
| `imports.has_imports` | 0.465 | 0.479 | 0.3244 | 0.2545 |
| `scaffolding.residue_score` | 0.466 | 0.474 | 0.3704 | 0.1408 |
| `scaffolding.line_count` | 0.466 | 0.476 | 22.2581 | 19.1625 |
| `scaffolding.debug_comment_count` | 0.468 | 0.472 | 0.1953 | 0.0451 |

Measured on 1,445 held-out documents. Submission counts differ by reading because each one needs its own minimum amount of code (an import block, a guard, a comment); the split is the same. Stacked on the shipped ensemble: 0.7375 → 0.7568 in-sample, 0.7360 out-of-fold. The out-of-fold number is the one that counts, and it is the ensemble's own level — so these blocks are evidence, not model input. **Verdict recorded by the run:** no usable single signal: the strongest reading is within noise of a coin flip.

### Invisible characters — exact provenance, never a probability

`src/provenance.py` runs inside every analysis and fills the top-level `provenance` object. It answers one question exactly: which characters are in the text that the editor does not draw, where the first one sits, and what surrounds it. `ord(char)` does not guess, so the counts cannot be argued with: U+200B zero-width space, U+200C/U+200D joiners, U+2060 word joiner, U+FEFF BOM, U+180E, the bidi controls (U+061C, U+200E/F, U+202A–E, U+2066–9), U+00A0/U+202F/U+2007 narrow spaces, the U+2000–U+200A and U+3000 exotic spaces, and U+00AD soft hyphen.

The scan separates *presence* from *shape*. Two shapes are treated as suspicious because legitimate text does not usually produce them: a zero-width character sitting between two ASCII letters or digits (`river\u200bwas`), and a bidi control on a page with no Arabic or Hebrew character at all. Devanagari ZWJ/ZWNJ after a letter is ordinary orthography and Arabic bidi controls are required, so neither fires without the surrounding evidence. Each finding carries its codepoint, name, family, count, first offset and up to three context windows with the invisible characters rendered as `[U+200B]`, which is what makes the panel checkable by eye.

The measurement is the reason this stays evidence. On the 3,200 held-out essays, zero-width presence scored **AUC 0.505** (**0.507** inside word-count quartiles) — no separation at all — and non-breaking-space presence scored **0.393** (**0.419**), which leans *human*: a Word or web export leaves NBSP behind. Smart quotes scored **0.514**. So the inventory is displayed, exported to `.txt` and `.csv`, and never fed to the model. **Verdict recorded by the run:** exact but non-diagnostic: the character count is certain, authorship is not.

### Formulaic structure — a measured floor, not a style score

`python -m tools.measure_formulaic` profiles every held-out essay with the same rule the app ships. Three patterns are treated as structure rather than style: a chat wrapper in the opening lines of a document of at least 120 words; two or more `Part N` / `Section N` headers; and a consecutive numbered list covering at least 30% of content lines plus one repeated two-word sentence frame in at least 30% of sentences. The wrapper raises the score to 0.80, the other two to 0.75. The floor only raises; the raw ensemble probability is untouched and still displayed.

| Reading | ROC-AUC | Human mean | AI mean | Human > 0 | AI > 0 |
|---|---:|---:|---:|---:|---:|
| gate score | 0.582 | 0.0047 | 0.0193 | 13.50% | 29.00% |
| repeated-starter share | 0.564 | 0.0469 | 0.0953 | 24.50% | 34.06% |
| short-sentence share | 0.468 | 0.0544 | 0.0492 | 50.44% | 42.62% |
| one-line paragraph share | 0.527 | 0.0898 | 0.1027 | 27.94% | 33.81% |
| preamble hits | 0.505 | 0.0000 | 0.0100 | 0.00% | 1.00% |
| enumerator line share | 0.503 | 0.0003 | 0.0038 | 0.12% | 0.81% |
| consecutive-run share | 0.503 | 0.0013 | 0.0078 | 0.12% | 0.81% |
| Part/Section headers | 0.500 | 0.0000 | 0.0037 | 0.00% | 0.06% |

The gate fired on **0 of 1,600 human essays (0.00%)** and **16 of 1,600 AI essays (1.00%)**, against a pre-registered human ceiling of 1.0%. This gate is a rare-pattern rule, so those counts are the whole argument: a rule that fired on ordinary student prose would be a false-accusation machine no matter how good its rationale sounds.

| Operating point | FPR before | FPR after | Recall before | Recall after | False positives added |
|---|---:|---:|---:|---:|---:|
| 0.65 | 1.562% | 1.562% | 76.625% | 76.875% | +0 |
| 0.80 | 0.375% | 0.375% | 66.688% | 67.125% | +0 |

Documents moved: 0 human, 8 AI (mean lift +0.000 pts on human documents, +0.096 pts on AI). **Verdict recorded by the run:** bounded: gate fires on 0.00% of human and 1.00% of AI essays; worst-case FPR rise +0.00 pts, AI recall change +0.44 pts.

Full training run on this machine: **405.6 s**.
<!-- RESULTS-END -->

---

## 11. Limitations and honest failure modes

* **Invisible characters prove a path, not an author.** A zero-width space inside a word is worth investigating, but the same characters arrive from Word, Google Docs, PDF extraction and ordinary web copy. The scan reports an exact inventory; it never adds points to the score, and `0` does not mean the text is human.
* **Domain shift.** A detector trained on PERSUADE/DAIGT essays and Codeforces code
  will drift on other genres (lab reports, legal text, enterprise Java).
* **Style is not authorship.** The syllabic and closed-class features separate
  *registers* as well as *authors*: a human writing in a formal, Latinate register
  will look machine-shaped to this model, and an LLM told to write plainly will not
  look machine-shaped at all. This is a property of stylometry, not a tuning bug, and
  it is the reason the decision band exists.
* **The 65 / 80 band is a policy, not a fix.** It moves the false-accusation rate down
  and the miss rate up by a measured amount (§10). No threshold makes a 63.7 % score
  into evidence, and no threshold makes a 91 % score into proof.
* **Surface tells are evidence, not proof.** The Wikipedia-derived phrase families
  are reported because readers ask for them, quoted so they can be checked. The
  ablation in §10 shows most of them carry almost no signal on this corpus; treating
  an em dash as a confession would be exactly the error the source page warns about.
* **Human-side relief is a bounded tie-breaker, not a humanness detector.** The
  five §11 families are the only tells allowed to lower a score. Measured on the
  held-out split, the shipped setting rescues **4 of 23** amber-band human essays
  and describes **24 of 183** amber-band AI essays as human rather than uncertain;
  recall at the 0.80 line is unchanged. Qualifiers is the only family with real
  univariate signal (AUC 0.351, human-leaning); the rest sit between 0.47 and 0.52.
  The DAAIG "human" essays are largely non-native learner writing, so that qualifier
  effect is partly a register effect, not a universal property of human prose. Two
  consequences are documented rather than hidden: the relief is capped at 5
  probability points, and it is switched off entirely when a paste artifact is
  present — a wrapper is stronger evidence than any stylistic habit.
* **Adversarial paraphrasing.** Rewriting AI text through a second model can defeat
  surface-style detectors. This is a known property of the whole class of tools, not
  a bug in this one.
* **Short inputs.** Prose under 30 words is refused with an explicit message, because
  one or two clauses decide every feature at that length; code needs roughly 40
  characters because syntax itself is evidence. The API returns a 400 with the reason
  rather than a confident guess.
* **English input only.** Essay mode counts English words before scoring; a submission
  with fewer than 30 is refused rather than judged on an empty feature row. The old
  path returned **0.87 "HIGH AI"** for Hindi and emoji pastes the featurizer could not
  read at all — a number with no content behind it.
* **Class imbalance in the wild.** The model is trained balanced; real submissions are
  not. Probability is not a prior-calibrated misconduct rate.
* **Code ceiling.** Four line statistics plus TF-IDF is a thin representation. Better
  approaches exist — CodeBERT/GraphCodeBERT fine-tuning, execution traces, per-problem
  contrastive pairs — and each of them is a heavier dependency than this project wants.
  Surface style has a ceiling and this is where it sits.
* **Ethics.** Use as triage for human review. Never as automatic punishment. The
  report footer and the UI disclaimer state this explicitly.

---

## 12. Reproducibility

* `RANDOM_STATE = 42`, `TEST_SIZE = 0.20`, stratified split.
* Data provenance (URLs, row counts, per-source human/AI counts) is written to
  `data/processed/provenance.json` and surfaced in the dashboard.
* Every model artefact is a plain joblib file; `evaluation_report.json` records
  training seconds, per-model metrics, confusion matrices, the decision bands, the
  Unit-3 curves and the per-feature class means.
* `python verify.py` runs the end-to-end check: loads the bundles, analyses the four
  demo submissions, validates the response contract, checks the README drift guard,
  and prints a pass/fail table. Add `--api http://127.0.0.1:8000` to also exercise
  every HTTP route and the live `/analyze` contract. Current counts: **193** offline,
  **247** with the API.
* Eleven of those checks read this README back: the shipped relief rate, the rescue and
  demotion counts, the stacked AUC pair, the compression AUC and its length control,
  the strongest forensic reading and its length control, the code-tell verdict and its
  out-of-fold AUC, the formulaic trigger rates and moved counts, the 21 signal names and
  the change-log heading must still be present.
  A number that changes in the artifacts but not here fails the gate.
* The §10 tables are generated by `python -m tools.render_readme_results` from
  `evaluation_report.json`, `dense_ablation.json`, `tell_measurements.json`,
  `compression_measurements.json`, `forensic_measurements.json`,
  `code_tell_measurements.json` and `formulaic_measurements.json`. Hand-copied metrics
  drift; these cannot.
* `python -m tools.measure_tells` re-derives every tell AUC and the relief sweep on
  the held-out split. It caches the 3,200 ensemble predictions in the system temp
  directory, so a second run takes ~40 s instead of ~5 min.
* `python -m tools.audit_docs [--api http://127.0.0.1:8000]` cross-checks every number
  quoted in this file and in the plain-language guide against the artifacts, and
  verifies the API serves those same numbers. `verify.py` guards the behaviour;
  this guards the prose.
* `data/regression/numbered_ai_essay.txt` is the 213-line essay that scored
  **32.18 %** and printed `LIKELY HUMAN`. Two offline checks in `verify.py` pin the
  fix: the gate must fire, the score must clear 0.80, the raw model number must stay
  under 0.50, and relief must remain switched off.
* `python -m tools.measure_compression` re-derives the compression/entropy readings,
  the per-quartile length profile and the stacked test in about two seconds. It needs
  no training run; the readings are deterministic.
* `python -m tools.measure_forensics` and `python -m tools.measure_code_tells` do the
  same for the character/discourse and code-structure families, including the
  out-of-fold blend that shows neither block improves the shipped ensemble.
* Measured on the 8 GB machine this was built on, one uvicorn worker, five warm calls
  each after a warm-up: `POST /analyze` returns in **148 ms median** (139–166 ms) for a
  1,397-character essay and **124 ms median** (117–153 ms) for a 1,218-character Python
  file. Frontend → API → verdict, no cache.
* Rebuild from scratch:

```powershell
Remove-Item models\*.pkl, models\*.json -ErrorAction SilentlyContinue
python src/train.py
python -m tools.ablate_dense
python -m tools.measure_tells
python -m tools.measure_compression
python -m tools.measure_forensics
python -m tools.measure_code_tells
python -m tools.measure_formulaic
python -m tools.render_readme_results
python verify.py
```

---

## 13. Viva quick answers

**Why balance the classes?** The raw essay corpus is overwhelmingly human. Without
balancing, a majority-class classifier scores >95 % accuracy while detecting nothing.

**Why `SelectKBest(chi2)`?** Chi-square keeps the terms that actually separate the
classes and drops rare-word noise, which cuts memory and makes every model faster.
Without it the 3,000-term TF-IDF matrix is mostly terms that appear in four documents.

**Why no PCA or SVD?** Because nothing needed one. TruncatedSVD was previously used to
push the sparse matrix into the RBF SVM, and PCA existed only to draw a scatter plot.
Remove the kernel model and the plot, and the projection has no consumer. Each
estimator now reads a representation whose assumptions it satisfies: a multinomial
model reads counts, a Gaussian model reads scaled measurements, the linear and
instance-based models read the stacked view.

**Why five models?** The syllabus names four families. Naive Bayes is shown in both
Multinomial (counts) and Gaussian (continuous) form because the assumptions differ and
the comparison is instructive. The ensemble weights each model by held-out F1 so a weak
learner cannot dominate.

**What is burstiness?** The standard deviation of sentence lengths. Human writing tends
to vary sentence length; LLM output is more uniform. It is one feature among many, not
a verdict on its own.

**Why is the code model weaker than the essay model?** See §8. Code is short,
semantically constrained, and the human class is competitive-programming code that is
itself highly templated. Four line statistics cannot see what a 25-feature AST block
could see, and the AST block was not worth the parser dependency.

**Why 65 and 80?** See §9. A false accusation costs more than a missed flag, so the
call is deliberately conservative and the cost of that conservatism is measured in §10.

**Which Wikipedia signals became features?** Seven families, listed in §14. The
vocabulary is era-tagged (2023-24 → 2026+) because the page records that the word
list moved. Copula avoidance is a ratio against plain *is/are/was/were*, negative
parallelism is five regex sub-forms, the `-ing` tail and rule of three are per-sentence
patterns, and paste artifacts (`Certainly!`, `utm_source=chatgpt.com`, `[your topic]`)
are grouped separately because a wrapper is stronger evidence than a style habit.

**Do the tells change the score?** Only the §11 human-side ones, and only inside the
uncertain band. Measured on the held-out split, the block as a whole adds 0.0003 AUC
to the ensemble (0.9613 → 0.9616) — that is why it is not model input. The relief is
capped at 5 points, disabled when a paste artifact is present, and its measured cost
is in §10: 4 amber human essays rescued, 24 amber AI essays described as human,
recall at 0.80 unchanged.

**Is a high score proof?** No. It is a probability from a model trained on a specific
corpus. The correct action is human review, which is what the report recommends.

---

## 14. Attribution and sources

### Data

* DAIGT / PERSUADE-derived essay corpora — public Kaggle research data, mirrored in
  the `iamjr15/Ensemble-AI-Text-Detection` repository. `daigt_external.csv` is
  `train_v2_drcat_02.csv` verbatim.
* DAIGT v4 magic generations — `ramensoft/daigt_v4` on Hugging Face.
* 2026 benchmark — `textsightai/ai-text-detection-benchmark-2026` on Hugging Face.
* AIGCodeSet — `basakdemirok/AIGCodeSet` on Hugging Face (AI vs human Codeforces).
* Built with scikit-learn, NumPy, pandas, SciPy, FastAPI. Frontend is hand-written
  HTML/CSS/JS with no framework, no build step and no external assets.

### Linguistic grounding — Georgiou (2025)

Georgiou, G. P. (2025). *Differentiating Between Human-Written and AI-Generated
Texts Using Automatically Extracted Linguistic Features.* **Information**, 16(11),
979. <https://doi.org/10.3390/info16110979>

The paper's design sets the weight it can carry here: **10 essays** (5 human,
written by IELTS teachers at B2–C1, 5 GPT-4), 94 Open Brain AI measures, Wilcoxon
signed-rank tests with Hedges' *g*, then LASSO. With five observations per class the
confidence intervals on those effect sizes are wide, and a LASSO over three dozen
predictors on ten rows cannot select reliably. It is an exploratory
proof-of-concept, not a source of thresholds — and to its credit the paper says so.

What was adopted: the **feature families** it identifies as significant, recomputed
on 16,000 labelled essays instead of 10.

| Paper finding | Implemented as | Why this form |
|---|---|---|
| Pronouns, auxiliaries, coordinating conjunctions, prepositions differ | `pronoun_ratio`, `auxiliary_ratio`, `coord_conjunction_ratio`, `preposition_ratio` | Closed-class counts need no tagger; each word's class is unambiguous in prose. |
| Function words vs content words | `function_word_ratio` | Union of the closed classes above plus determiners and subordinators. |
| Difficult / polysyllabic vocabulary | `avg_syllables_per_word`, `polysyllable_ratio`, `flesch_reading_ease` | Orthographic syllable count plus the published Flesch (1948) formula. |
| Readability differs between classes | `flesch_reading_ease` | Same formula, clamped to a printable range for fragments. |

Deliberately not implemented:

| Paper measure | Why not |
|---|---|
| POS-tagged noun/verb/adjective ratios | Needs a tagger; a rule-based guess would add error, not signal. The closed-class ratios cover the same contrast without one. |
| Parser-level measures (dependency depth, conjunct counts) | Needs a full dependency parser — heavy, and the SPaCy model is not a dependency we want in a `pip install`. |
| Grapheme-to-phoneme / phonological measures | Needs a pronunciation lexicon; the paper itself concedes its G2P tool is approximate. |
| Sentence-level syntactic complexity indices | Highly correlated with the readability block already present; the ablation showed no room for another correlated block. |

### Descriptive source — Wikipedia:Signs of AI writing

<https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing> (WikiProject AI
Cleanup advice page, revision 1385702492, read 15 November 2026). Used for the
phrase families reported in the Stylometry tab. Seven families are implemented:

| Family | Implemented as | Era / section |
|---|---|---|
| Multi-era AI vocabulary | `ai_vocab_2023` … `ai_vocab_2026`, tagged as the page tags them | Language and grammar |
| Copula avoidance | `copula_avoidance_ratio` against plain is/are/was/were | Language and grammar |
| Negative parallelism | five regex sub-forms (`not only… but`, `not X, but Y`, `rather than`, …) | Language and grammar |
| Superficial `-ing` tails | comma + participle clause closing a sentence | Content |
| Rule of three | `X, Y, and Z`, items capped at three words | Language and grammar |
| Paste artifacts | chat preamble, hedging disclaimer, `utm_source=`, unfilled `[your topic]` slot | Communication intended for the user · Citations |
| Human-side signals | qualifiers, simple is/has, plain verbs, wordy constructions, superlatives | Signs of human writing § Syntax |

The vocabulary is era-tagged because the page records that the list moved:
*delve* "dropped off sharply in 2025", and the mid-2026 list is a different set.
A flat 2023 lexicon would be scoring last year's model. Six terms the page lists
for 2026 are ordinary English at essay frequencies (`challenge`, `clearer`,
`matters`, `practical`, `quietly`, `steady`); they are measured but not scored,
because on this corpus their per-term separation is indistinguishable from noise.

That page states plainly that these are **signs, not proof**, and that human
writing exhibits them too. The project therefore reports them as counted, quoted
evidence with the source section attached to each row, and — per the ablation in
§10 — does not feed them to the classifier. Two families were left out on purpose:
`In conclusion` / `Overall` (taught in school, written by humans constantly) and
curly quotes alone (a word-processor artefact); em dashes are counted but only as
the page's own *historical* indicator, and the ablation shows they carry no signal
on this corpus.

The one exception is the bounded human-side relief described in §10 and §11: it
can lower a score by at most 5 points, only below the high band, and never when a
paste artifact is present. Its measured cost is printed in the §10 table rather
than asserted as an improvement.

---

## 15. Public release — what was published, and why it is smaller than the training set

The training corpus and the publishable corpus are **not the same set**, and the
difference is the whole point of this section.

The pipeline that produced it — builder, card generator, Hub uploader, Kaggle
publisher, model card and the evaluation evidence — now lives in its own repository,
<https://github.com/Shivaay20005/veriguard-dataset>. This repo keeps the model, the
features and the application; that one keeps the release.

### What is live

Hugging Face: <https://huggingface.co/datasets/Shivaay200005/veriguard-ai-text-detection>
Kaggle: <https://www.kaggle.com/datasets/shivaay20005/veriguard-ai-text-detection>

| File | Rows | Human / machine | Bytes | sha256 |
|---|---:|---|---:|---|
| `data/veriguard_essays_2026.csv` | 700 | 644 / 56 | 1,101,339 | `dc9a4826ed4ae9c0…` |
| `data/veriguard_code.csv` | 7,171 | 4,425 / 2,746 | 4,877,432 | `02fa45a726e05278…` |
| `data/veriguard_humanized.csv` | 1,228 | 416 rewritten · 741 raw AI · 71 human | 2,856,019 | `c08533b3f4d0962e…` |

Verified after upload: each file was re-downloaded from
`huggingface.co/datasets/Shivaay200005/veriguard-ai-text-detection/resolve/main/…`
and re-hashed — all three matched the build manifest byte for byte. `README.md`
(dataset card) and `manifest.json` are in the repo root.

A developer guide ships with the data: `USAGE.md` on the Hub (**12,769 bytes**,
sha256 `725c80a3…`, re-downloaded and re-hashed: **match**), the same file in the
[dataset repository](https://github.com/Shivaay20005/veriguard-dataset) and in the
Kaggle v3 copy. It covers loading, the split rule and where it breaks, the columns that
must never be features, three recipes, the humanized label direction, and how to
report a number that survives review.

### Why 9,099 rows and not 23,000

The essay half of the training set is a merge of four third-party files and only
two of them grant a redistribution right this project can point at:

| Origin file | Rows in training | Rows published | Licence | Why |
|---|---:|---:|---|---|
| `aig_codeset.csv` | 7,224 | 7,171 | CDLA-Permissive-2.0 | permissive, attribution only |
| `modern_llm_2026.csv` | 696 | 700 (fresh pull) | CC-BY-SA-4.0 | share-alike, carried forward |
| `daigt_external.csv` | 44,863 | **0** | uploader states none | the generated half cannot be re-licensed by the uploader |
| `daigt_v4_magic.csv` | 8,306 | **0** | repository has no licence tag | nothing to point at |
| `train_essays.csv` | 1,378 | **0** | mirror copy of PERSUADE | upstream terms conflict between copies |
| humanized rows | — | 1,228 | per row, CC-BY-4.0 / MIT only | 977 rows are `text_available: false`, the rest carry NC/SA/unknown |

Publishing the merged 16,000-essay file under a single CC-BY-4.0 label would have
been a false licence claim on someone else's data. A smaller honest release beats a
bigger one with a lie in the metadata.

### Three defects found while building this

All three were caught by measurement, not by reading the code:

1. **Label leak in the code table.** The source ships a submission verdict and a
   generator name. `verdict` separated the classes perfectly (human rows are
   `Accepted` / `Wrong Answer`, machine rows are `Generate` / `Runtime`) and the
   generator name exists only on machine rows. A model trained on either scores
   100 % without reading a line of code. Both columns, and the per-file `origin`
   (also purity **1.0**), are **dropped**; the shipped `origin` is a constant and
   the manifest's `label_leak_audit` reports purity **0.6171** for it.
2. **Provenance that is also a label.** `source` on the essays table still has
   purity **1.0** — it names the generator for machine rows and the corpus for
   human rows. It is kept because attribution is a licence obligation, and the
   dataset card says in plain words: *provenance only, never a feature*.
3. **The hash split is not stratified, and on essays it is unusable.** Counted from
   the shipped bytes: essays train 575 (528/47), validation 63 (58/**5**), test 62
   (58/**4**). ROC-AUC over four positives moves in steps of **0.25** — it cannot
   rank two models, and a single flipped row shifts it by a quarter. The code table
   is fine (test 712 = 466/246). This cannot be fixed by rewriting the split, because
   the 56 machine essays are the whole machine half; it is fixed by telling the
   reader: the guide now teaches repeated stratified 5×5 CV over all 700 rows with a
   stated seed, or a bootstrap CI on the 62-row test, and the card and Kaggle
   description say so before the baseline. Perfect hash splits are still not
   stratified splits, and a release that hides that hands people a meaningless
   number to publish.

### Verified after publication

| Claim | Evidence |
|---|---|
| Hub bytes equal the manifest | all three files re-downloaded from `resolve/main` and re-hashed in the browser with `crypto.subtle` — **3/3 match** (`dc9a4826`, `02fa45a7`, `c08533b3`) |
| Viewer indexes the data | `datasets-server.huggingface.co/splits` returns **200** with configs `code`, `essays_2026`, `humanized`; `first-rows?config=essays_2026` returns `vg-essay-000001`, `label 0`, `split train` with all 20 columns |
| Kaggle holds the same files | `api/v1/datasets/list/shivaay20005/veriguard-ai-text-detection` → 3 files, byte sizes **4,877,432 / 1,101,339 / 2,856,019**, sum **8,834,790** |
| Kaggle metadata | `licenseName: Other (specified in description)`, `isPrivate: false`, ref `shivaay20005/veriguard-ai-text-detection` |

### Rejected on the way

A single `sklearn.Pipeline` "for simplicity", so `predict_proba()` would equal the
product's number. It cannot: the number is five estimators over three different
feature views (`hybrid`, `tfidf`, `dense`), then an F1-weighted vote, then relief,
then the formulaic floor, then provenance. A pipeline that reproduces one of those
numbers reproduces none of the others — and the published `0.65 / 0.80` bands were
calibrated against the composite, not against any single estimator's probability.

### How it was built (and the honest gap)

`tools/build_release_browser.js` in the
[dataset repository](https://github.com/Shivaay20005/veriguard-dataset) runs inside a
browser tab: it pulls the three
upstream sources, parses the CSVs with an RFC 4180 reader, deduplicates on a
normalised-text SHA-256, screens email / phone / `@handle` / "my name is…", computes
the same stylometry as `src/essay_features.py` and `src/code_features.py`, assigns
the hash-derived 80/10/10 split, and writes the card from the manifest. Build time
**31.7 s**, 22 held-back reasons recorded.

`tools/legacy/prepare_hf_release.py` is the offline equivalent and was written first,
but **it has never been executed**: every number above comes from the browser run, not
from the Python script. That gap is stated rather than papered over. It sits in the
dataset repository's `tools/legacy/` for reference only; the browser builder is the
reference implementation.

### Kaggle

Live: <https://www.kaggle.com/datasets/shivaay20005/veriguard-ai-text-detection> —
licence `Other (specified in description)`. **Version 3** carries four files: the three
CSVs at 4,877,432 / 1,101,339 / 2,856,019 bytes plus `USAGE.md` at 12,769 bytes, total
8,847,559. The owner view and the public search index reported `currentVersionNumber 3`
at `08:16Z`; the unauthenticated `datasets/view` caught up at `08:31Z` with the same
number, a 3,615-character description and `totalBytes 8,847,559`. The rendered public
page can lag behind that cache; signed in, version 3 is immediate. Details in the
dataset repository's `RELEASE-LOG.md`.

Kaggle could not be pushed from this browser: their API sends no
`Access-Control-Allow-Origin` header on `POST`, so an upload from a page is blocked
by design. `publish-kaggle.cmd` in the dataset repository does it instead — it
re-downloads the three CSVs from
the Hub, verifies each sha256 with `certutil`, parses `dataset-metadata.json` with
`json.load` (so a bad metadata field fails before five megabytes are uploaded), asks
the API whether the dataset exists (`dataset/view` → HTTP 200 means push a version,
anything else means create), runs the matching CLI command, greps its output for
`creation error` / `Invalid Owner` / `403`, and finally re-reads the API to print the
version number and timestamp it now serves.

That HTTP probe exists because the CLI **lies in its exit code**: `kaggle datasets
create` printed `Dataset creation error: The requested slug … is already in use` and
still exited **0**, so an `if errorlevel` guard treated the failure as success and
never reached the version fallback. The exit status of a command that reports
failure in prose is not evidence; the API is.

Three CLI constraints were read out of `kaggle_api_extended.py` rather than guessed:
title must be 6–50 chars, subtitle 20–80, slug 6–50; `dataset_create_version()` sets
`body.subtitle`, `body.description` and `body.files` but **never** `body.title`, so a
title can only be changed in the web UI; and Kaggle has no free-text tags — `keywords`
are mapped onto a fixed numeric category list, rejected when they do not match
(`invalid tags could not be added`), and `tags` stays `[]` in the API response. Search
runs on title, subtitle and description, which is why the description carries the
author and the search terms.

## 16. Change log — what changed, why, and how it was proven

Append-only. Every entry names the command or artifact that proves it, so a later
reader can re-run the proof instead of trusting the paragraph.

| Date | Change | Why it was made | Proof |
|---|---|---|---|
| 2026-11-15 | **Release pipeline left this repository** — the dataset repository now holds the model card, the evaluation evidence, the builder, the Hub uploader and the Kaggle publisher; this repo keeps the model, the features and the application | The publish path and the application have different lifetimes: the app changes constantly, the release changes once per dataset version. Keeping both in one tree meant every app edit sat next to 8.8 MB of re-downloaded CSVs | `github.com/Shivaay20005/veriguard-dataset` — initial commit `b58de3d`, 16 files; this repository's tree holds no publisher, no CSV cache and no release staging; §15 |
| 2026-11-15 | **The Kaggle publisher stopped trusting the CLI's exit code** — it probes `dataset/view` for HTTP 200 to choose version vs create, greps the upload output for `creation error` / `Invalid Owner` / `403`, and re-reads the owner API to print the version it now serves | `kaggle datasets create` printed `Dataset creation error: The requested slug … is already in use` and exited **0**, so an `if errorlevel` guard declared success and the version fallback never ran — the metadata update silently did nothing | `dataset/view` answers **200** for the slug; the publisher lives in `veriguard-dataset`; §15 |
| 2026-11-15 | **Card audited against the bytes it describes** — code column count corrected 19 → 16, a "Read this before you report a number" section added (essays test = 62 rows / 4 machine, humanized `label 0` covers rewritten rows), and a `node tools/check_release.js` command removed from the card because that file does not exist | The card is the first thing a downloader reads; a wrong column count and a copy-pasteable command that 404s are exactly the kind of small lie that costs trust in the big numbers | card commit `da7569c6dae2368f…` (8,411 B); re-fetched `raw/main/README.md` shows `| 7,171 | 16 |`, the trap table, and no `check_release.js`; §15 |
| 2026-11-15 | **Card generation moved from hand-typed counts to computed ones** — the builder emits `splits_by_label` and the card renders it, column counts are read from the CSV header, and the uploader gained a `window.__hfDryRun` preview mode (both scripts live in `veriguard-dataset`) | Hand-typed counts are how 19 got into a 16-column file; the split table is the evidence behind the essays warning, so it has to be generated from rows, not prose | builder rerun: 28,035 ms, same three byte sizes (1,101,339 / 4,877,432 / 2,856,019), `splits_by_label` = `{train|0:528, train|1:47, validation|0:58, validation|1:5, test|0:58, test|1:4}`; dry run rendered an 8,520 B card |
| 2026-11-15 | **Developer guide added and published as `USAGE.md`** — on the Hub, in the Kaggle file list, and in `veriguard-dataset`; the Kaggle metadata is validated with `json.load` before any upload | A dataset without a how-to gets loaded wrongly, and the two ways to get a meaningless 0.99 here (leak columns, random split) are not obvious from the header row | Hub `USAGE.md` re-downloaded and re-hashed → **match**, 12,769 bytes, sha256 `725c80a3…`, commit `1156691426519eff…`; identical bytes in Kaggle v3; §15 |
| 2026-11-15 | **Kaggle release live** — `shivaay20005/veriguard-ai-text-detection`, licence `Other (specified in description)`, three CSVs | Discovery mirror; the Hub stays canonical because it carries per-file sha256 | `api/v1/datasets/list/shivaay20005/veriguard-ai-text-detection` → 3 files, bytes 4,877,432 / 1,101,339 / 2,856,019, sum 8,834,790; §15 |
| 2026-11-15 | **Public release published** — `Shivaay200005/veriguard-ai-text-detection` on Hugging Face: 700 essay rows, 7,171 code rows, 1,228 humanizer rows, plus a generated card and `manifest.json` | The corpus is only useful to other people if it is reachable and honestly labelled; the training set cannot be published as-is, so what *can* be published had to be separated from what cannot | all three files re-downloaded from `resolve/main` and re-hashed → **sha256 match**; commit `45405ab6e098fa7a…`; §15 |
| 2026-11-15 | **Label-leak audit added to the release builder** — `verdict`, generator name and per-file `origin` dropped from the code table after each scored purity **1.0** against the label; `origin` now constant at purity **0.6171** | A column that exists for one class only is a cheat code: a model trained on the Codeforces verdict scores 100 % without reading a line of code, and that number would have been published as a detection result | `manifest.json` → `label_leak_audit`; the three donor columns are absent from `data/veriguard_code.csv`'s header; §15 |
| 2026-11-15 | **Licence audit became a build gate** — 977 humanized rows (`text_available: false`), 123 CC-BY-NC-SA, 43 CC-BY-NC, and the entire DAIGT/Persuade block are held back and named in the card instead of shipped | A merged CSV published under one CC-BY-4.0 label is a false licence claim on 54,000 rows of someone else's data; a smaller release with a correct metadata table is the only defensible version | dataset card "Held back on purpose" table; `manifest.json` → `held_back_counts` (22 distinct reasons); §15 |
| 2026-11-15 | **Advanced text signals** added to the payload, reports and UI: punctuation skeleton (counts, entropy, 3-mark reuse), transport characters (zero-width, NBSP, smart quotes), adjacent-sentence cosine drift; mirrored in JS for the offline path | Paraphrase tools rewrite words before punctuation, and transport characters survive a copy-paste; each claim was measured before it was shown | `python -m tools.measure_forensics` → §10 table; `models/forensic_measurements.json`; `/forensics-calibration` |
| 2026-11-15 | **Code structure readings** added for imports, guards, scaffolding and debug residue, with a held-out measurement of the 2026 "AI code is tidy" claim | The brief named three code habits; the corpus says students leave more debug residue, but the strongest reading is only 0.549, so the block is evidence and not input | `python -m tools.measure_code_tells` → §10 table; `models/code_tell_measurements.json`; `/code-tell-calibration` |
| 2026-11-15 | **Out-of-fold stacking** replaced the in-sample stacked AUC in every measurement tool (`tools/measure_common.py`) | The earlier stack fitted a blender on the held-out labels; the honest gain is the fold the blender never saw, and for all three evidence blocks that gain is zero or negative | §10 stacked lines now quote in-sample and out-of-fold side by side |
| 2026-11-15 | **Compression & entropy readings** added as zero-shot evidence: zlib-6, zlib-9, gzip, 1,200-char prefix ratio, byte entropy, compressed bytes per 100 words; measured before display | The brief asked for the two-line zlib trick; the honest question was whether it separates these classes once length is controlled, so it was measured first | `python -m tools.measure_compression` → §10 table; `models/compression_measurements.json` |
| 2026-11-15 | **Plain-language field guide** at `docs/how-ai-text-detection-works.txt`: what detectors measure, AI/human signals, compression, bands, metrics, failure modes | The README is a build record; the guide is the thing a reader can hand to someone who has never seen the project | the file itself; its numbers are the same artifact-derived numbers as §10 |
| 2026-11-15 | README restructured around measured effects: §Read-this-first table, full 21-signal dictionary in §10, changelog here | A list of features is not a record; the effect and its cost are | this file, §10 tables regenerated by `python -m tools.render_readme_results` |
| 2026-11-14 | **Human-side relief** shipped: `max(p·(1−0.40·boost), p−0.05)`, gated below 0.80 and off when a paste artifact is present | Human writing kept landing in the amber band; a bounded, measured discount was the only defensible fix | `models/tell_measurements.json` → `relief.operating`; table in §10 |
| 2026-11-14 | **Paste-artifact detection** (preamble, hedging disclaimer, `utm_source=`, template slot) as its own group, above style signals | A chat wrapper is a stronger provenance signal than any stylistic habit, and it should stop relief rather than shade it | `tools/measure_tells.py` → `artifacts_in_corpus: 115`; §11 |
| 2026-11-14 | **Raw vs adjusted score** exposed everywhere (`model_probability`, `human_relief`), plus `SURFACE TELLS` section in the `.txt` report and tell rows in the `.csv` | A discount the reader cannot see is indistinguishable from a bug | `python -m src.predict --file <amber human essay>` prints both lines; `verify.py` asserts the caps |
| 2026-11-14 | **Seven Wikipedia tell families** implemented in Python and mirrored in JS (21 measured signals, era-tagged vocabulary) | The brief asked which signals from the source page are buildable; each one had to become a real detector, not a bullet point | `src/ai_tells.py`; JS↔Python parity 19/19 entries on a fixed fixture |
| 2026-11-14 | **Tells measured before being trusted**: univariate AUC, stacked AUC, dense-block ablation | The honest answer was "almost no model signal", and shipping them as features would have hidden that | `models/tell_measurements.json`, `models/dense_ablation.json`; §10 |
| 2026-11-14 | **Contract grew to 15 keys** and `verify.py` gained relief invariants and tell-kind validation | New surfaces need assertions or the next edit silently breaks them | `python verify.py` → 78 passed; `python verify.py --api …` → 103 passed |
| 2026-11-15 | **README drift checks** added to `verify.py`: shipped relief rate, rescue counts, stacked AUC pair and the 21-signal dictionary must all still appear in this file | A README that quotes stale numbers is worse than no README | `python verify.py` → 83 passed; `--api` → 108 passed |
| 2026-11-13 | **Decision bands** moved from the 0.50 argmax to 0.65 / 0.80 | A false accusation costs more than a missed flag, and the price of that policy had to be visible | `models/evaluation_report.json` → `essay.decision_policy`; §10 band table |
| before 2.0.0 | Removed PCA, TruncatedSVD, K-Means, MLP, RBF-SVM and `ast` parsing | None of them had a consumer, and the parser broke on every non-Python submission | §2 table; `verify.py` asserts `GET /scatter/essay` returns 404 |
| before 2.0.0 | Offline engine for `file://` use, with reference numbers emitted from the corpus | The dashboard should still work with no server, and its fallback weights must not be invented | `tools/emit_offline_reference.py`; §4 |
| 2026-11-15 | **Punctuation panel availability lowered** from 40 marks to 20 (Python and JS mirror kept in step) | A 180-word paragraph carries about 30 marks, so the panel was hiding its strongest reading on exactly the short essays students submit; the threshold is a display floor, not a scoring gate | `src/forensics.py` → `MIN_PUNCT_CHARS`; `frontend/app.js` |
| 2026-11-15 | **Field guide extended** with §3.7: punctuation skeleton, transport characters, adjacent-sentence drift and code structure, each with its measured AUC and the out-of-fold stack; stacked numbers in §3.5 now quote out-of-fold | The UI shows these panels, so the guide has to explain them in the same plain language; quoting an in-sample stack as a gain overstates a block that adds nothing | `docs/how-ai-text-detection-works.txt`, `models/forensic_measurements.json`, `models/code_tell_measurements.json` |
| 2026-11-15 | **Line-anchored code regexes fixed** (`FUNCTION_DEF`, `FUNCTION_DEF_BRACE` were compiled without `re.MULTILINE`, so a file not starting with `def` reported zero functions) and the code split re-measured | `function_count` was a parsing artifact: **0.549 → 0.519** (0.535 controlled), and the stack moved 0.7551 → **0.7553** in-sample, 0.7341 → **0.7346** out-of-fold; the strongest readings are now import count / commented code / debug comments at 0.466, and the guide's direction claim was corrected | `python -m tools.measure_code_tells` → `models/code_tell_measurements.json`; README §10 table |
| 2026-11-15 | **Formulaic structure floor** shipped: a chat wrapper in the opening lines raises the essay score to 0.80; two or more `Part N` headers, or a consecutive numbered list plus one repeated sentence frame, raise it to 0.75. The floor runs after relief, only ever raises, and leaves `model_percent` untouched | The reported 213-line numbered essay scored **32.18 %** and printed **LIKELY HUMAN**: 213 one-line "It teaches / It encourages / It promotes" paragraphs read to the stylometric ensemble as short-sentence learner prose. Relief was **not** applied at all (`blocked_by_artifacts: true`, `applied_points: 0`), so the fix had to be structural rather than a larger discount | fixture **32.18 % → 80.00 %**; held-out **0/1,600 human** (0.00 %), **16/1,600 AI** (1.00 %), FPR unchanged at both bands, recall **+0.25 / +0.44 pts**, 8 AI documents moved, 0 human; `python -m tools.measure_formulaic` → `models/formulaic_measurements.json`; `/formulaic-calibration`; README §10 |
| 2026-11-15 | **Regression fixture and docs audit shipped** — the reported essay now lives at `data/regression/numbered_ai_essay.txt`, two `verify.py` checks pin the 32.18 % → 80.00 % behaviour, and `tools/audit_docs.py` re-checks every number quoted in the README and the guide against the artifacts | The fix was provable only from a temp file, and the prose numbers were guarded by a throwaway harness — neither survives a fresh clone | `python verify.py` **168 / 168**; `--api` **217 / 217**; `python -m tools.audit_docs --api` **87 assertions, 0 failed** |
| 2026-11-15 | **Invisible-character provenance shipped** — exact inventory of zero-width, bidi, narrow/exotic space and soft-hyphen characters with codepoint, offset and context; suspicious only when a zero-width sits inside an ASCII word or bidi appears with no RTL script | Copy-paste residue is the one reading `ord()` can prove, but the corpus says presence is not authorship (zero-width AUC 0.505, NBSP 0.393 human-leaning), so it is evidence and never model input | `verify.py` **187 / 187**; `--api` **241 / 241**; browser mirror parity **13 fixtures / 316 fields / 0 issues**; `.txt` + `.csv` reports carry the block |
| 2026-11-15 | **`Part N` / `Section N` headers added to the floor** — two or more line headers raise the essay score to 0.75 even without a chat wrapper | The fixture carried `Part 1` and `Part 2` and only the preamble rule was firing; a multi-part skeleton is the same generator habit as the numbered list, and it needed its own auditable rule rather than a wider preamble window | Re-measured on the same 3,200 held-out essays: headers fire on **0/1,600 human** and **1/1,600 AI**; the overall gate stays at **0 human / 16 AI**, FPR unchanged, recall unchanged. Fixture reasons are now `chatbot_preamble, part_headers, numbered_list, repeated_starters` |
| 2026-11-15 | **Two proposed causes tested and rejected** — line numbers breaking burstiness, and the Hindi/emoji tail dragging the score down | The fixture's rhythm moves by only **Δ mean 0.036 words / Δ std 0.064** after enumerators are stripped, and relief was already blocked by paste artifacts, so neither theory explains the 32.18 %. Inventing a cause that does not reproduce would have hidden the real one. Enumerator stripping stayed as hygiene (segment features no longer count "12." as a word); the tail is displayed and never scored | `src/formulaic.py` → `rhythm_profile()`, `script_profile()`; fixture probe prints both deltas and the blocked relief block |
| 2026-11-15 | **30-word floor** on prose analysis: below it the tool refuses with "Text too short for reliable analysis. Please enter at least 30 words." instead of returning a band; explicit code mode still accepts a short snippet | A five-word greeting used to produce a confident-looking percentage off a single clause. A number with no evidence behind it is worse than no number | `verify.py` → "short prose refused" and "short explicit code allowed"; `src/config.py` → `MIN_ESSAY_WORDS`, `SHORT_TEXT_CODE_BYPASS` |
| 2026-11-15 | **Formulaic gate measured before shipping**, not argued for: trigger rate on both classes and the FPR/recall cost at each shipped band | A rare-pattern rule earns trust through its false-trigger rate. A rule that fired on ordinary student prose would be a false-accusation machine regardless of how good its rationale sounds | `models/formulaic_measurements.json`; verdict recorded as "bounded" by the run; README §10 formulaic table |
| 2026-11-15 | **Code-tell mirrors reconciled and re-measured**: debug/commented lines were double-counted, import blocks broke on a blank line, docstrings before imports were misread, `type_hint_share` divided by two | Python and JS counters must agree before either number means anything. After the fixes the strongest reading is import count **0.463** (0.474 controlled) and the out-of-fold stack is **0.7360** — still the ensemble's own level, so the block remains evidence | JS↔Python parity harness: 7 fixtures, 359 fields, 0 issues; `python -m tools.measure_code_tells` → `models/code_tell_measurements.json` |
| 2026-11-15 | **Gauge honours `prefers-reduced-motion`**: the counting numeral is skipped for users who ask for reduced motion | The first browser pass reported 29 score mismatches. The cause was the count-up animation under a throttled frame clock — the harness read the numeral mid-flight (2.6 % where the API said 5.25 %). The number is the product; the animation is decoration, so the value is now printed directly when motion is reduced | 29 mismatches → **0** on the same 31 cases; `frontend/app.js` → `animateNumber()` |
| 2026-11-15 | **Complete project guide** at `docs/COMPLETE-GUIDE.md` — 1,970 lines / 105 KB: every website feature and its purpose, data provenance, cleaning steps, training stages, five-model rationale, honest metric meanings, internet-detector comparison, 100 viva answers, Hinglish scripts, glossary and a command/file map | The README records what was built; the guide answers what a teacher or examiner actually asks, in one file, with every number tied to an artifact | the file itself; linked from §7 and `SUBMISSION.md`; numbers re-read this session from `models/evaluation_report.json`, `data/processed/provenance.json` and the measurement JSONs |
| 2026-11-15 | **Turnitin-parity guide** added at `docs/turnitin-parity-guide.md`: what the vendor publishes, the four behavioural gaps in the current segment algorithm, the corpus defects that block any FPR claim, and a three-phase build plan with acceptance gates | The comparison gets asked in every viva, and the answer had lived only in chat: the report shape is a day of work, the transformer is a week on a GPU, and document-level FPR is not measurable at all while the 644 pre-2022 human documents sit inside the training set | the file itself; its MEASURED rows come from `models/evaluation_report.json`, `data/processed/provenance.json` and the raw corpus counts |
| 2026-11-16 | **Runtime hardening from a red-team pass** — linear markdown-image stripper (an unmatched `![` used to rescan to end-of-line from every occurrence), `/analyze-file` CPU work moved off the event loop, essay mode refuses text with fewer than 30 readable English words instead of scoring an all-zero row, corrupt bundles record a load error instead of killing startup, the 25 MB cap is checked before `await file.read()`, ensemble failures and failed PDF pages are surfaced, and the result cache is locked | Every defect sat inside an advertised limit: the 200k character cap, the 25 MB upload cap, and the "false accusation costs more" operating point. The worst was non-Latin input: a Hindi or emoji paste returned **0.8679 HIGH AI PROBABILITY** from content the featurizer never saw | `verify.py` **189 / 189** offline, **243 / 243** with `--api`; adversarial 200k paste **7.33 s** end-to-end (quadratic before: 2.45 s at 64k); `/health` max **0.217 s** during a 5.57 s upload (was blocked for the whole analysis); 26 MB upload **HTTP 400 before read**; corrupt bundle `ready=False`, 2 `load_errors` |
| 2026-11-16 | **Second red-team pass: corrupt containers and the English gate** — pypdf open failures and damaged DOCX streams become `ParseError` (HTTP 400) instead of 500; the gate measures the English *share* of words after stripping links, so 35 English words inside 400 Hindi ones and bare-URL pastes are refused instead of scored; a syntactically valid but non-object `evaluation_report.json` fails closed; the upload cap is enforced in a bounded chunked read; failed PDF pages reach `telemetry` and the text report | The first pass hardened the happy path; this one closed the paths where a user-supplied file or a bad artifact produced a 500, or a confident number about content the model cannot read. The live API reproduced four 500s (`PdfStreamError`, `FileNotDecryptedError`, `zlib.error`, `NotImplementedError`) before the fix | `verify.py` **193 / 193** offline, **247 / 247** with `--api`; corrupt PDF/DOCX → `ParseError`; 35 English + 400 Hindi refused (`Only 35 of 435`); 40 bare URLs refused; uploaded files still hit `/health` in **0.217 s** during a 5.6 s analysis |

**How to keep this file honest.** After a code change that alters behaviour, run:

```powershell
python -m tools.render_readme_results      # §10 tables from the artifacts
python -m tools.measure_tells              # tells + relief, only if the detectors changed
python -m tools.measure_compression        # compression readings, only if that code changed
python -m tools.measure_forensics          # punctuation / transport / drift, only if that code changed
python -m tools.measure_code_tells         # code structure, only if that code changed
python -m tools.measure_formulaic          # formulaic gate rates and operating-point cost
python verify.py                           # 187 contract + README checks
python verify.py --api http://127.0.0.1:8000   # 241 with the live API
```

Then add one row above with the date, what changed, why, and the artifact that proves
it. A change with no row here is a change nobody can audit later.

---

Use responsibly. The tool exists to support academic-integrity review, not to replace it.
