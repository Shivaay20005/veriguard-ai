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
the effect column is the number that produced it, measured on the 2,734-essay /
1,445-code group-disjoint held-out split the ensemble is tested on (plus the separate
640-document pre-2022 holdout), and §10 regenerates those numbers from the artifacts
rather than from memory.

| Addition | What it does | Measured effect | What it cost | Code |
|---|---|---|---|---|
| **Group-disjoint split + bootstrap CIs** | Prompts (essays) and Codeforces problems (code) stay on one side of the split (`StratifiedGroupKFold`, fold 0); `modern_llm_2026.csv` moved out of training into a separate honest holdout; every headline rate carries a 95% percentile bootstrap CI (1,000 resamples, seed 42) | 16,000 essays → 13,266 train / 2,734 test (14 prompt groups train / 3 test, overlap 0); 7,224 code → 5,779 train / 1,445 test; holdout 640 pre-2022 humans / 56 modern-AI essays | Every earlier number was re-measured; the older random-split numbers in the change log are kept only as history | `src/data_loader.py`, `src/train.py`, `tools/measure_common.py` |
| **Three-band verdict** at 0.65 / 0.80 | Prints `LIKELY HUMAN`, `MIXED / UNCERTAIN`, `HIGH AI PROBABILITY` and always prints the raw number beside the label | Human essays wrongly flagged: **4.43 % at the 0.50 argmax → 0.18 % at the 0.80 band**. AI essays caught: **84.53 % → 61.39 %** | 23.1 points of recall — the price of not accusing people, printed in §10 | `src/config.py` `VERDICT_THRESHOLDS` |
| **Seven Wikipedia tell families** | Counts and quotes what the advice page lists: multi-era vocabulary, copula avoidance, negative parallelism, `-ing` tails, rule of three, paste artifacts, human-side signals | 21 measured signals; only `qualifiers` sits more than 0.05 AUC away from a coin flip (**0.358**), everything else sits between 0.457 and 0.606 | ~960 lines of detector code (Python + mirrored JS) for **+0.0011 AUC** (optimistic held-out fit, 0.9620 → 0.9631) if used as model input — so it is evidence, not input | `src/ai_tells.py` |
| **Era-tagged AI vocabulary** | Four lists (2023-24, 2024-25, 2025-26, 2026+) instead of one flat lexicon | 2024 list **AUC 0.580**, 2023 list **0.569**; the 2026 list is flat noise at **0.516** (2025 list 0.503) | Nothing — a flat 2023 list would have mis-scored current text | `src/ai_tells.py` |
| **Compression & entropy readings** | The zero-shot trick — `len(zlib.compress(text)) / len(text)` — plus gzip, prefix-normalised ratio and byte entropy, shown on every scan | `zlib_ratio` AUC **0.519** (a coin flip on the grouped split), only **0.310** inside a length-matched band; the best-looking reading is a word-length proxy | **+0.0038** stacked AUC in-sample / **+0.0031** out-of-fold in an optimistic held-out fit — filtered out of the score, displayed as evidence | `src/compression.py`, `tools/measure_compression.py` |
| **Advanced text signals** | Punctuation skeleton (counts, Shannon entropy, 3-mark n-gram reuse), transport characters (zero-width, NBSP, smart quotes), and adjacent-sentence cosine drift with document-local IDF | Comma density **AUC 0.783** (**0.784** inside word-count quartiles); punctuation density 0.688; drift spread 0.334 — real, but stacked out-of-fold **0.9620 → 0.9616**, i.e. no gain | Displayed as a measured panel; never scored, and the foot line quotes the calibration | `src/forensics.py`, `tools/measure_forensics.py` |
| **Invisible-character provenance** | Counts every character a reader cannot see — zero-width space/joiner/BOM/word-joiner, bidi controls, narrow and exotic spaces, soft hyphens — with codepoint, count, first offset and a context window; flags a zero-width character *inside* an ASCII word and a bidi control on a page with no right-to-left script | Presence is not authorship on this corpus: zero-width presence **AUC 0.503** (**0.503** length-controlled), non-breaking space **0.369** (**0.404**) because Word and web exports leave them too; smart quotes **0.524** | Exact inventory in the panel and both reports; never scored; Devanagari joiners and Arabic bidi are carved out of the suspicious rule | `src/provenance.py` |
| **Code structure signals** | Import-block order, defensive guards (`raise`/`isinstance`/`assert`/None/negative/try), docstrings, type hints, `__main__`, commented-out code and debug residue | Strongest readings are function count **0.538** (**0.556** length-controlled, human-leaning), import count **0.474** (0.480) and commented-out code **0.480** (0.479); all weak | Stacked out-of-fold **0.7296 → 0.7357** (+0.006): small, still weak; the "AI code is tidy" story does not reproduce on this corpus, so it stays evidence | `src/code_tells.py`, `tools/measure_code_tells.py` |
| **Human-side relief** | Bounded discount when §11 human habits appear: `max(p·(1−0.40·boost), p−0.05)` | Human essays flagged at all: **1.63 % → 1.18 %**. 5 of 16 amber human essays rescued; recall at 0.80 unchanged at 61.39 % | 28 of 233 amber AI essays described as human instead of uncertain; mean drop 0.72 points | `src/predict.py`, `src/config.py` |
| **Formulaic structure floor** | A chat wrapper in the opening lines, two or more `Part N` headers, or a consecutive numbered list plus one repeated sentence frame, sets a floor of 0.80 / 0.75 on the essay score | Fires on **0 of 1,105 human** and **40 of 1,629 AI** held-out essays; FPR unchanged at both bands, recall **+1.04 / +1.66 pts**. The reported 213-line essay moves **29.93 % → 80.00 %** (pre-Phase-0 model: 32.18 % → 80.00 %) | 27 AI essays lifted, 0 human; the floor only raises, and the raw model number stays on screen | `src/formulaic.py`, `tools/measure_formulaic.py` |
| **30-word floor → reliability floor** | Refuses prose under 30 words with an explicit message; from 30 to 299 words it scores but marks `reliable: false`; an explicit code mode still passes a short snippet (code under 12 lines is marked unreliable) | Below 30 words one clause drives every feature and the router itself is guessing, so the tool refuses; below 300 words the sentence aggregate is not a document verdict | A short paste gets a warning instead of a clean verdict — the honest answer, not a bug | `src/config.py`, `src/predict.py` |
| **Paste-artifact gate** | Chat preamble, hedging disclaimer, `utm_source=`, unfilled `[your topic]` slot | Present on **80 of 2,734** held-out documents; where present, relief is switched off entirely | A chat wrapper is stronger evidence than any style habit, so it wins | `src/ai_tells.py` |
| **Raw vs adjusted score** | Payload, UI and `.txt`/`.csv` report always carry `model_probability`, `pre_override_probability` and `ai_probability` | Nothing is hidden: the reader can see exactly how many points relief removed or the formulaic floor added, and why | — | `src/predict.py`, `frontend/app.js` |
| **Report parity + segment attribution** | Two deliberately different numbers: whole-document model probability (`ai_percent`) and flagged prose sentences (`report_percent`); prose sentences are flagged at 0.80, non-prose units stay out of the denominator, and report % is numeric only at or above the 20% document rule (otherwise band `inconclusive`, UI `*%`) | Shipped Option A: smoothed single-sentence dense-head logits over ±3 prose sentences, logit-shifted so the mean prose logit equals the document logit; six acceptance tests all pass in `models/segment_report.json`; document path unchanged | A human ≥300-word holdout unit is a recorded false positive (93.95% document score, 100% report %); non-prose units carry the document probability but never count toward prose % | `src/segment_model.py`, `src/predict.py`, `frontend/app.js` |
| **Grouped evidence panel** | Artifacts → style → human-side → character/discourse rhythm → formatting → code, each row with count, quote and source section | A tell is checkable in one look instead of a flat list sorted by frequency | — | `frontend/app.js` |
| **Pre-scoring normalization + adversarial evaluation (Phase 2)** | `src/normalize.py` strips and records zero-width characters, stray bidi controls, soft hyphens, exotic spaces and look-alike Cyrillic/Greek letters inside Latin tokens before scoring; SHA-256 and provenance still describe the original bytes; pure-script and RTL/Indic text are left alone | On a 400-document held-out sample (200 human / 200 AI, seed 42) across eight seeded attacks: clean AUC **0.9542**; zero-width **0.8772 → 0.9542**, homoglyph **0.9209 → 0.9542**, combined **0.7760 → 0.9542**, whitespace 0.9552 → 0.9542, all with **100 % exact text restoration**; style attacks (case, synonyms, misspelling, appended paragraph) reported unchanged with no claim of immunity | `models/adversarial_measurements.json`, `src/normalize.py`, `tools/measure_adversarial.py`, `frontend/app.js` |
| **Evidence jury + Student Coach + margin/agreement honesty (Phase 5)** | `src/coach.py` builds a no-auto-act Coach for flagged prose sentences (named surface tell, 2–3 plain-language hints, optional mechanical edits checked by `anchor_diff`) and never re-scores a suggestion; the Evidence jury tab lists each measured signal family with AUC, direction, count, quote and "what this means"; `confidence` is labelled `confidence_kind: "margin"` (`2·|p−0.5|`, not a calibrated probability of authorship); a split five-model vote forces the visible label to `MIXED / UNCERTAIN` (UI `Not sure`) without changing `ai_probability`; static site reads the measured snapshot `frontend/calibration.json` | Held-out sample 600 essays / 400 code files: models split on **31.5 %** of essays (189/600) and **67.5 %** of code (270/400); essay accuracy **94.16 %** unanimous vs **80.42 %** split; high-band override moves **19 of 188** essay documents and **18 of 41** code files to MIXED; Coach audit (80 essays, 306 prose sentences flagged, 256 shown): **37/256** (**14.45 %**) sentences carried a named tell, 2–3 hints each, **10 mechanical edit** candidates all passed the anchor check, score unchanged on 80/80 documents | The margin is not calibrated confidence, the Coach flags patterns not authorship, and the split override lowers some correct high-band calls deliberately — all three labelled in the UI and reports | `src/coach.py`, `src/predict.py`, `backend/main.py`, `frontend/app.js`, `frontend/calibration.json`, `tools/measure_agreement.py`, `tools/render_frontend_calibration.py` |
| **Contract checks for all of it** | `verify.py` asserts relief can only lower, the floor can only raise, neither can cross its own direction, only known tell kinds ship, the short-text guard refuses prose but passes a code snippet, the report-parity contract holds, pre-scoring normalization restores the four targeted attacks while keeping the original SHA-256 and provenance, the Coach cannot change the score or escape the factual-anchor check, split votes only change the label, and the README still quotes the shipped numbers | **258** offline checks pass (the live `--api` run adds the HTTP contract checks) | — | `verify.py` |

### Worked example — the same document, two honest numbers

Held-out human essay, 383 words, amber band. It is one of the two ≥300-word amber
human essays that the capped relief moves below 65, and it has the stronger human-side
signal of the two — no cherry-picking beyond choosing the example that shows the rescue:

```
raw ensemble score                     66.99 %
human families found                   qualifiers ×2, plain verbs ×2
                                       → 1.044 hits per 100 words
boost                                  min(1, 1.044 / 2.0) = 0.522
relative term                          66.99 × (1 − 0.40 × 0.522) = 53.00 %
absolute term                          66.99 − 5.00 = 61.99 %   ← binding
final                                  61.99 % → LIKELY HUMAN
raw still on screen                    66.99 % (`model_probability`)
flagged prose sentences                1 of 18 (5.56%) → below the 20% rule
                                       → band `inconclusive`, report `*%`
reliability                            reliable: true (383 words ≥ 300)
```

Two terms, `max()` between them: the relative one punishes long documents less, the
absolute one stops a flood of *very* and *perhaps* from buying more than five points.
The gate above it is what makes the number defensible — relief cannot run on a document
already at 0.80, and cannot run on a document carrying a chat wrapper.

### Tried and rejected — the part a viva will ask about

| Idea | What it did | Why it was dropped |
|---|---|---|
| Flat human discount on every human signal | Not re-shipped; the bounded relief table in §10 sweeps the relative share and absolute cap instead | The shipped form is capped at 5 points and gated below 0.80; the old random-split comparison (1.81 % → 1.31 % flagged at all, recall 66.7 % → 61.6 %) is kept only as history in §16 |
| Feeding the 16 tell densities to the classifier | Dense-only CV AUC **0.8899 → 0.8879**; stacked ensemble **0.9620 → 0.9631** | Both inside one standard deviation. The TF-IDF vocabulary already carries what these phrases proxy; adding them would have made the model harder to explain for no measured gain |
| Scoring every tell as its own weighted feature | Only 4 of 21 signals sit more than 0.05 AUC away from a coin flip; the other 17 sit between 0.457 and 0.534 | A per-signal weight table would have been 21 numbers pretending 17 of them mean something |
| A global humanness classifier | — | The corpus cannot support it: the "human" half of DAAIG is largely non-native learner writing, so the model would learn *register*, not *authorship* (§11) |

---

## 1. What the dashboard shows

| Panel | What it proves |
|---|---|
| **Verdict band** | Weighted ensemble AI probability, the band it falls in, the raw score before human-side relief, and the margin (`confidence_kind: "margin"`, `2·|p−0.5|`, labelled as a margin — not a calibrated probability) |
| **Agreement banner** | Whether the five models agree; a split vote displays `MIXED / UNCERTAIN` (UI `Not sure`) with `band_override: "model_disagreement"` while the probability stays put |
| **Document heatmap** | Per-sentence / per-line AI probability with hover attribution |
| **Model consensus** | All five classifiers, each with its own held-out accuracy / F1 / ROC-AUC and an "calls AI"/"calls human" vote at 0.50 |
| **Evidence jury** | Every measured signal family as its own row: held-out AUC, direction, count, quote and a plain-language "what this means" (reads `frontend/calibration.json` on the static site, API calibration routes when the backend runs) |
| **Coach** | For flagged prose sentences (≥ 0.80): the named surface tell, 2–3 rewrite hints, and optional mechanical edits vetted by the factual-anchor diff (changed numbers, dropped citations, changed negation, malformed formatting, URLs); never auto-applied and never re-scored |
| **Stylometry table** | Feature value vs human mean vs AI mean, contribution share, direction |
| **Surface tells** | Wikipedia-derived signals grouped as paste artifacts, style, human-side, formatting — each counted and quoted |
| **Compression block** | zlib / gzip / entropy readings with their measured AUC, length control and verdict — displayed, never scored |
| **Benchmark tab** | Full evaluation table, confusion matrices, Unit-3 experiment charts |
| **Unit evidence tab** | Where each unit of the syllabus lives in the code and in the UI |
| **Reports** | Download the forensic report as `.txt` or `.csv`; SHA-256 of the submission; both carry margin, agreement and Coach fields |
| **Report parity + reliability** | Document model probability vs flagged prose sentences (20% rule, `*%` below it), non-prose units excluded from the prose denominator, and a muted `not a document verdict` banner under 300 words / 12 code lines |

---

## 2. Four-unit mapping

| Unit | Requirement | Implementation | Visible in |
|---|---|---|---|
| **U1** | Binary classification (`0 = human`, `1 = AI`) | `src/train.py` → `train_modality()`, grouped 80/20 split | Band, benchmark |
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
| `modern_llm_2026.csv` | Essay | [AI-text-detection benchmark 2026](https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026) — 2026 generations + public-domain / PMC / Wikipedia human text | **Holdout only** (696 rows: 640 human / 56 AI) | 640 | 56 |
| `aig_codeset.csv` | Code | [AIGCodeSet](https://huggingface.co/datasets/basakdemirok/AIGCodeSet) — LLM-written (Gemini/GPT) vs human Codeforces submissions | 7,224 | 4,455 | 2,769 |

**Total available:** 53,165 unique essay training records → balanced to **16,000** (8,000 / 8,000), after duplicate removal across the three training files. `modern_llm_2026.csv` is excluded from training and kept as the separate honest holdout.
**Code:** 7,224 records, kept unbalanced because the AI class caps out at 2,769.
Code rows keep their leading whitespace — indentation is a measured feature; prose rows
are whitespace-collapsed.

`daigt_external.csv` **is** the Kaggle DAIGT v2 file (`train_v2_drcat_02.csv`) and it
supplies 44,863 of the 53,165 available essay rows. The corpus is the real Kaggle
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
| `POST` | `/anchor-diff` | JSON `{ "original": "...", "revised": "..." }` — factual-anchor check for a suggested rewrite (changed numbers, dropped citations, changed negation, malformed formatting tokens, URLs); never scores the rewrite |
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
│   ├── app.js                  scan flow, charts, exports, offline engine + Coach mirror
│   └── calibration.json        measured-AUC snapshot for the Evidence jury (generated)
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
│   ├── segment_model.py        Phase 1 Option A report-parity scoring
│   ├── normalize.py            Phase 2 pre-scoring input hygiene (strip + record)
│   ├── coach.py                Phase 5 Coach hints + factual anchor diff (never scored)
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
│   ├── measure_holdout.py      pre-2022 human + 2026 AI honest holdout (§10)
│   ├── measure_segment_report.py  Phase 1 report-parity acceptance tests (§10)
│   ├── measure_humanizer.py    Phase 4a humanizer benchmark baseline (§10)
│   ├── measure_adversarial.py  Phase 2 before/after normalizer attack evaluation (§10)
│   ├── measure_agreement.py    Phase 5 cross-model agreement + Coach held-out audit (§10)
│   ├── pack_for_colab.py       builds the Colab archive for the Colab path
│   ├── render_readme_results.py   regenerates the §10 tables from the artifacts
│   ├── render_frontend_calibration.py  writes frontend/calibration.json from the artifacts
│   ├── check_frontend_offline.py   runs the Node offline-parity harness
│   ├── frontend_offline_check.mjs  offline JS ↔ Python parity assertions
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
   ├─ pre-scoring normalizer  (strip + record zero-width, stray bidi, soft
   │    hyphen, exotic spaces, look-alike letters in Latin tokens; SHA-256
   │    and provenance still describe the original submission)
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
   ├─ formulaic floor           only raises; 0.80 / 0.75 for wrapper / skeleton
   │
   ├─ report parity             prose sentences at 0.80, 20% doc rule,
   │                            300-word reliability floor (Option A smoothing)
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

The 1–3-gram vocabulary is built from a 3,000-document prefix of the shuffled training
split and then applied to all 13,266 training documents (and every test document). That is a memory bound, not a modelling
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
the amber band. A 0.6699 human essay with two human-side families becomes 0.6199 and
prints LIKELY HUMAN at 62.0 %, while the raw 66.99 % stays in the payload as
`model_probability`. Nothing can be pushed up, nothing can cross 0.80 in either
direction, and a document carrying a paste artifact gets no relief at all. The cost
of that rescue is the row marked **shipped** in §10: 1.63 % → 1.18 % human
false-accusation rate, paid for by describing 28 of 233 amber AI essays as human rather
than uncertain.

**What the band does to code is not subtle, and it is stated here rather than buried.**
At 0.80 the code ensemble flags 6.85 % of the held-out set with 98.0 % precision — it
misses 82.5 % of the AI-written code. At 0.65 it catches 29.96 % with 83.4 %
precision. A weaker detector plus a conservative band means code is a
*screening* signal: it will not accuse a student wrongly, and it will let most
machine-written code through. On the bundled pair that shows up as 27.5 % versus
61.6 % — the ranking is right, but both land in the LIKELY HUMAN band; the margin is
not there.

---

## 10. Results

<!-- RESULTS-BEGIN -->
Default run, seeded (`RANDOM_STATE = 42`). The split is **group-disjoint**: every
prompt (essays) or Codeforces problem (code) stays on one side only, so the test
rows were never seen during training or model selection. No projection sits between
the text and any classifier: each model reads the representation it was trained on.

Split policy: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), fold 0 held out`. Essay: 16,000 balanced rows → 13,266 train / 2,734 test (14 prompt groups train / 3 test, overlap 0; test mix 1105 human / 1629 AI). Code: 7,224 rows → 5,779 train / 1,445 test (1445 problem groups test, overlap 0).

The split changed in Phase 0: the previous release used a random row split, which let rows from the same prompt sit on both sides. Everything below is re-measured on the group-disjoint split, and every model row and operating point carries a 95% percentile bootstrap CI (1,000 resamples, seed 42).

### Essay — 16 stylometric features + chi²-selected TF-IDF

| Classifier | Representation | Accuracy | Precision | Recall | F1 | ROC-AUC (95% CI) | Fit |
|---|---|---:|---:|---:|---:|---:|---:|
| **LogReg (best F1)** | TF-IDF + scaled stylometry | 91.70% | 96.00% | 89.81% | 0.928 | 0.972 [0.966–0.977] | 0.4 s |
| Tree | TF-IDF + scaled stylometry | 83.50% | 89.64% | 81.77% | 0.855 | 0.872 [0.856–0.885] | 1.6 s |
| NB | chi2-selected TF-IDF | 81.31% | 93.07% | 74.16% | 0.825 | 0.932 [0.923–0.941] | 0.0 s |
| GNB | scaled stylometry | 78.49% | 92.42% | 69.61% | 0.794 | 0.903 [0.892–0.913] | 0.0 s |
| KNN | TF-IDF + scaled stylometry | 87.31% | 94.51% | 83.55% | 0.887 | 0.944 [0.936–0.952] | 0.0 s |

### Code — 4 line statistics + chi²-selected word & char TF-IDF

| Classifier | Representation | Accuracy | Precision | Recall | F1 | ROC-AUC (95% CI) | Fit |
|---|---|---:|---:|---:|---:|---:|---:|
| **LogReg (best F1)** | TF-IDF + scaled stylometry | 71.07% | 61.64% | 64.98% | 0.633 | 0.767 [0.740–0.794] | 0.1 s |
| Tree | TF-IDF + scaled stylometry | 63.53% | 51.91% | 66.06% | 0.581 | 0.690 [0.660–0.720] | 0.9 s |
| NB | chi2-selected TF-IDF | 71.28% | 70.75% | 42.78% | 0.533 | 0.751 [0.724–0.777] | 0.0 s |
| GNB | scaled stylometry | 60.55% | 46.46% | 18.95% | 0.269 | 0.558 [0.526–0.589] | 0.0 s |
| KNN | TF-IDF + scaled stylometry | 59.58% | 47.40% | 49.28% | 0.483 | 0.591 [0.560–0.622] | 0.0 s |

`best_model` is chosen by **held-out F1**, not accuracy, because the code classes are imbalanced (4,455 human / 2,769 AI) and accuracy alone rewards the majority class.

### Decision bands — what the 65 / 80 thresholds cost

The dashboard does not call a submission AI until the weighted ensemble reaches **0.80**. That is a policy choice, so its price is measured on the held-out split rather than asserted. `human rows wrongly flagged` is the false-accusation rate — the number that matters when the subject is a student.

**Essay ensemble**

| Threshold | Precision | Recall | Recall 95% CI | F1 | Rows flagged | Human rows wrongly flagged | Human-FPR 95% CI |
|---:|---:|---:|---|---:|---:|---:|---|
| 0.50 | 0.966 | 0.845 | 82.9–86.2% | 0.901 | 52.16% | 4.43% | 3.3–5.8% |
| 0.65 | 0.986 | 0.757 | 73.8–77.7% | 0.856 | 45.76% | 1.63% | 0.9–2.4% |
| 0.80 | 0.998 | 0.614 | 59.1–63.9% | 0.760 | 36.65% | 0.18% | 0.0–0.4% |

**Code ensemble**

| Threshold | Precision | Recall | Recall 95% CI | F1 | Rows flagged | Human rows wrongly flagged | Human-FPR 95% CI |
|---:|---:|---:|---|---:|---:|---:|---|
| 0.50 | 0.649 | 0.554 | 51.2–59.6% | 0.598 | 32.73% | 18.63% | 16.1–21.1% |
| 0.65 | 0.834 | 0.300 | 26.3–33.8% | 0.441 | 13.77% | 3.70% | 2.5–4.9% |
| 0.80 | 0.980 | 0.175 | 14.2–20.6% | 0.297 | 6.85% | 0.22% | 0.0–0.6% |

Moving from the 0.50 argmax to the 0.80 band cuts false accusations against human essays by the margin shown above and buys precision with recall. Both numbers are in the table because hiding either one would make the trade look free.

### Honest holdout — pre-2022 human false positives and 2026 AI generators

The split above still draws from the same pools the model trains on. `models/holdout_report.json` is the harder test: 640 human documents written before 2022 and 56 AI documents from five 2026 generators, none of them in training. Every rate carries a 95% percentile bootstrap CI (1,000 resamples, seed 42); `ensemble` is the weighted model before relief and the formulaic floor.

| Pre-2022 human set | n | Flagged ≥ 0.80 | 95% CI | Flagged ≥ 0.65 | 95% CI | Sentence band `ai` |
|---|---:|---:|---|---:|---|---:|
| All holdout documents | 640 | 33.9% | 30.3–37.5% | 48.0% | 44.4–51.9% | 38.8% |
| — human-pmc-esl | 179 | 71.5% | 65.4–78.2% | 89.9% | 85.5–93.9% | 76.0% |
| — human-wikipedia-pre2022 | 155 | 56.1% | 48.4–63.9% | 82.6% | 76.1–89.0% | 60.7% |
| — pd-literature | 306 | 0.7% | 0.0–1.6% | 5.9% | 3.6–8.5% | 5.9% |
| Documents ≥ 300 words | 77 | 7.8% | 2.6–14.3% | 10.4% | 3.9–16.9% | 7.8% |
| Concatenated ≥ 300-word units | 310 | 23.5% | 19.0–28.1% | 39.4% | 34.5–44.2% | 34.8% |
| — human-pmc-esl | 78 | 65.4% | 53.8–76.9% | 93.6% | 87.2–98.7% | 85.9% |
| — human-wikipedia-pre2022 | 64 | 34.4% | 21.9–46.9% | 75.0% | 64.1–85.9% | 59.4% |
| — pd-literature | 168 | 0.0% | 0.0–0.0% | 0.6% | 0.0–1.8% | 1.8% |

The holdout documents average 206.1 words (median 188), so the 300-word reliability floor marks most of them `reliable: false`; the 310 concatenated units average 425.5 words and are the fairer read of the sentence-level tool. On those units **23.5%** of pre-2022 human writing is still flagged at 0.80. That is a false-accusation rate, not a rounding error: the 65/80 band is a screening signal and never a misconduct finding.

2026 AI generators (never in training; 56 documents, 197–298 words, mean 245.6 — all below the 300-word reliability floor):

| Generator | n | Recall ≥ 0.80 | 95% CI | Recall ≥ 0.65 | Sentence band `ai` |
|---|---:|---:|---|---:|---:|
| claude-haiku-4-5 | 12 | 100.0% | 100.0–100.0% | 100.0% | 16.7% |
| claude-opus-5 | 12 | 100.0% | 100.0–100.0% | 100.0% | 100.0% |
| gpt-4.1 | 12 | 100.0% | 100.0–100.0% | 100.0% | 100.0% |
| gpt-oss-120b | 12 | 100.0% | 100.0–100.0% | 100.0% | 100.0% |
| qwen-3.8-27b | 8 | 100.0% | 100.0–100.0% | 100.0% | 100.0% |
| **All generators** | 56 | **100.0%** | 100.0–100.0% | 100.0% | 82.1% |

### Report parity — document model vs flagged sentences

The dashboard reports two numbers that measure different things: the **document model** probability (`ai_percent`, the weighted ensemble after relief and the formulaic floor) and **flagged prose sentences** (`report_percent`). A prose sentence is flagged at **0.80**; the report percent is flagged prose ÷ prose sentences and is only numeric at or above the **20% document rule** — below that the band is `inconclusive` and the UI renders `*%`. Code blocks, bullets, numbered items, headings, tables, quotes, HTML lines, fragments under five words and inline-code lines stay out of the prose denominator. Scores under **300 words** still appear, marked `reliable: false`; the 30-word hard refusal is unchanged.

Segment scoring shipped as Option A: single-sentence dense-head logits averaged over ±3 prose sentences and logit-shifted so the mean prose logit equals the document logit. No separate segment model was trained, and the document path was verified unchanged (the numbered-list fixture scores 29.93% before the floor and 80.00% after, identical under the HEAD revision of `src/predict.py` on the same artifact; the pre-Phase-0 model measured 32.18% → 80.00%). The six acceptance tests in `models/segment_report.json` all pass: `417`-word AI essay → band `ai`, 100.0%; a 338-word human holdout unit → band `ai`, 100.0% (a recorded false positive, document score 93.95%); 121-word submission → `reliable: false`; 25-word submission refused; markdown bullets excluded (10 units → 6 prose, 4 bullets).

### Unit 3 — optimisation and regularisation

| Modality | GD final val accuracy (30 epochs, batch 256) | L1 test acc @ C=1 | L2 test acc @ C=1 | L1 non-zero coefs @ C=1 |
|---|---:|---:|---:|---:|
| Essay | 91.19% | 92.50% | 92.14% | 197 |
| Code | 72.87% | 73.43% | 73.56% | 189 |

The sweep curves, the descending train/validation loss trace and the tree-depth overfitting gap are plotted in the Benchmark tab; the values above are the endpoints, not the evidence — the shape of the curves is the evidence.

### Feature-block ablation — what earns a place in the 16

`python -m tools.ablate_dense` fixes one 5-fold stratified split and scores a logistic regression on the **dense block alone** (no TF-IDF), so the comparison is between measurement sets, not between classifiers.

| Dense block | Features | CV ROC-AUC | Standard deviation |
|---|---:|---:|---:|
| base (8) | 8 | 0.8899 | ±0.0461 |
| base + linguistic (16) | 16 | 0.9000 | ±0.0512 |
| base + tells (24) | 24 | 0.8879 | ±0.0493 |
| base + all (32) | 32 | 0.9004 | ±0.0501 |
| linguistic only (8) | 8 | 0.8454 | ±0.0548 |
| tells only (16) | 16 | 0.7298 | ±0.0318 |

The closed-class and readability block is the largest gain available from hand-measured features, and it clears the fold-to-fold noise. The sixteen tell densities this ablation tests do not: the whole block moves the dense-only AUC from 0.8899 to 0.8879, inside one standard deviation. They are computed and displayed as evidence, not scored by the model that ships.

Strongest single measurements (univariate ROC-AUC on the training matrix):

| Feature | ROC-AUC | Human mean | AI mean |
|---|---:|---:|---:|
| avg syllables per word | 0.809 | 1.454 | 1.631 |
| polysyllable ratio | 0.802 | 0.1077 | 0.1684 |
| avg word length | 0.789 | 4.463 | 4.944 |
| function word ratio | 0.747 | 0.5329 | 0.4802 |
| flesch reading ease | 0.742 | 61.08 | 48.14 |
| burstiness std | 0.734 | 11.47 | 7.752 |
| ai buzzword score | 0.726 | 0.05832 | 0.2605 |
| auxiliary ratio | 0.678 | 0.09761 | 0.08081 |

### Wikipedia tells — measured first, bounded second

`python -m tools.measure_tells` re-scores every tell on the same held-out split the ensemble was tested on. Univariate AUC is oriented so 0.5 is no signal; the `reads as` column names the direction. Signals are sorted by how far they sit from 0.5, not by how interesting they sound.

| Signal | ROC-AUC | Human mean | AI mean | Reads as |
|---|---:|---:|---:|---|
| human:qualifiers | 0.358 | 0.6869 | 0.1805 | human-leaning |
| qualifier density | 0.367 | 0.1627 | 0.0594 | human-leaning |
| rule of three density | 0.606 | 0.0241 | 0.0547 | AI-leaning |
| ai vocab 2024 density | 0.580 | 0.0039 | 0.0781 | AI-leaning |
| ai vocab 2023 density | 0.569 | 0.0029 | 0.0614 | AI-leaning |
| plain verb ratio | 0.457 | 0.2171 | 0.1307 | human-leaning |
| human:plain verbs | 0.457 | 0.4534 | 0.2996 | human-leaning |
| formulaic framing density | 0.534 | 0.0174 | 0.0501 | AI-leaning |
| human:simple copula | 0.467 | 0.1113 | 0.035 | human-leaning |
| simple copula density | 0.468 | 0.0232 | 0.0127 | human-leaning |

**Every signal, including the ones that carry nothing.** `density` rows are the measurements the classifier ablation used; the `human:` rows are the §11 family aggregates the relief reads. Both describe the same text on a different counting basis, which is why a family can appear twice with slightly different numbers.

| Signal | What it counts | Human mean | AI mean | ROC-AUC | Reads as |
|---|---|---:|---:|---:|---|
| `human:qualifiers` | §11 family aggregate — qualifiers and intensifiers | 0.6869 | 0.1805 | 0.358 | human |
| `qualifier_density` | *very*, *perhaps*, *tends to* | 0.1627 | 0.0594 | 0.367 | human |
| `rule_of_three_density` | three coordinated items: X, Y, and Z | 0.0241 | 0.0547 | 0.606 | AI |
| `ai_vocab_2024_density` | 2024–25 list (*intricate*, *pivotal*, *showcase*) per 100 words | 0.0039 | 0.0781 | 0.580 | AI |
| `ai_vocab_2023_density` | 2023–24 list (*delve*, *tapestry*, *testament*) per 100 words | 0.0029 | 0.0614 | 0.569 | AI |
| `plain_verb_ratio` | *wrote* / *used* / *tried* against *authored* / *utilized* | 0.2171 | 0.1307 | 0.457 | human |
| `human:plain_verbs` | §11 family aggregate — plain verbs over stiff synonyms | 0.4534 | 0.2996 | 0.457 | human |
| `formulaic_framing_density` | *In today's …*, *It is important to note* | 0.0174 | 0.0501 | 0.534 | AI |
| `human:simple_copula` | §11 family aggregate — plain is/has constructions | 0.1113 | 0.035 | 0.467 | human |
| `simple_copula_density` | *there is a*, *it has a* | 0.0232 | 0.0127 | 0.468 | human |
| `human:wordy` | §11 family aggregate — wordy padding | 0.2715 | 0.2032 | 0.479 | human |
| `ai_vocab_2026_density` | 2026+ list (*multifaceted*, *holistic*, *nuanced*) per 100 words | 0.0017 | 0.0147 | 0.516 | AI |
| `wordy_construction_density` | *in order to*, *the fact that* | 0.0624 | 0.0719 | 0.486 | human |
| `em_dash_density` | em dash, en dash and spaced `--` | 0 | 0.0217 | 0.510 | AI |
| `copula_avoidance_ratio` | avoidance of plain is/are against *serves as*, *stands as* | 0.0002 | 0.0037 | 0.509 | AI |
| `negative_parallelism_density` | *not only … but also*, *not X, but Y*, *rather than* | 0.0919 | 0.1334 | 0.509 | AI |
| `human:superlatives` | §11 family aggregate — *one of the best*, *is the only* | 0.0697 | 0.0884 | 0.505 | AI |
| `vague_attribution_density` | *experts say*, *studies show* with no named source | 0.0047 | 0.0047 | 0.496 | human |
| `participial_tail_density` | comma + `-ing` clause closing a sentence | 0.0016 | 0.0049 | 0.503 | AI |
| `ai_vocab_2025_density` | 2025–26 list (*emphasizing*, *enhancing*) per 100 words | 0.0011 | 0.0045 | 0.502 | AI |
| `abstract_landscape_density` | *landscape*, *realm*, *tapestry* as abstract-noun padding | 0 | 0.0005 | 0.501 | AI |

Stacked on top of the shipped ensemble (fitted and scored on the held-out split, so this is an optimistic upper bound) the whole block moves AUC **0.9620 → 0.9631**. That is the measured reason no tell density is model input: the TF-IDF vocabulary and the syllabic block already carry the signal these phrases proxied.

The §11 human-side families are the one part allowed to move a score, and only inside the uncertain band: below the high threshold, with zero paste artifacts, capped at 5 probability points. `rescued` counts human essays in the amber band that fall below 65; `talked down` counts AI essays in that band that fall below it. Both are reported because the trade is real.

Each cell: **false-accusation rate** · humans rescued (of 16) · AI described as human (of 233). Recall at 0.80 is 61.39% in every cell, because the gate is structural.

| Relative drop | cap 3 pts | cap 5 pts | cap 8 pts |
|---|---:|---:|---:|
| 0.20 × boost | 1.27% · 4 · 17 | 1.18% · 5 · 21 | 1.18% · 5 · 23 |
| 0.30 × boost | 1.27% · 4 · 18 | 1.18% · 5 · 24 | 1.18% · 5 · 27 |
| 0.40 × boost | 1.27% · 4 · 19 | **1.18% · 5 · 28** | 1.18% · 5 · 35 |
| 0.50 × boost | 1.27% · 4 · 19 | 1.18% · 5 · 31 | 1.18% · 5 · 40 |
| 0.60 × boost | 1.27% · 4 · 19 | 1.18% · 5 · 31 | 1.18% · 5 · 42 |

Baseline without relief: 1.63% human false-accusation rate at the same 61.39% recall. The shipped setting saves 5 accusations per 28 AI essays described as human instead of uncertain, and recall at the 0.80 line cannot move because that gate is structural. It is a small effect and it is reported as small.

Paste artifacts appear on 80 of the 2,734 held-out documents; where one is present, relief is switched off rather than allowed to soften a document that carries a chat wrapper.

### Compression and entropy — zero-shot, measured, mostly length

`python -m tools.measure_compression` applies the two-line trick `len(zlib.compress(text)) / len(text)` to every held-out essay. It needs no training data and it is deterministic (fixed levels, `mtime=0`), so the only open question is whether the reading means anything. It is measured here the same way the tells were: univariate AUC, then again inside word-count quartiles where length is roughly constant.

| Reading | ROC-AUC | Length-controlled AUC | Human mean | AI mean | Reads as |
|---|---:|---:|---:|---:|---|
| `compressed_bytes_per_100_words` | 0.682 | 0.660 | 235.1 | 258.6 | AI-leaning |
| `zlib_prefix_ratio` | 0.537 | 0.566 | 0.4788 | 0.4832 | AI-leaning |
| `entropy_bits_per_byte` | 0.534 | 0.548 | 4.285 | 4.297 | AI-leaning |
| `gzip_ratio` | 0.523 | 0.452 | 0.442 | 0.4467 | AI-leaning |
| `zlib_ratio` | 0.519 | 0.455 | 0.4357 | 0.4391 | AI-leaning |
| `zlib_ratio_level9` | 0.519 | 0.455 | 0.4357 | 0.439 | AI-leaning |

A **lower** ratio means the compressor removed more. AI essays score lower in every band, so the claimed direction holds — but the encoded AUC sits below 0.5 because the raw number rises for human text; flipped, the separation is only 0.554. Byte entropy points the other way (AI slightly higher) and carries almost nothing. `compressed_bytes_per_100_words` looks strongest and is largely a word-length proxy (Spearman 0.48 against average word length), which the dense block already contains.

| Word-count quartile | Documents | Human ratio | AI ratio | ROC-AUC |
|---|---:|---:|---:|---:|
| 68–260 | 689 | 0.4721 | 0.4817 | 0.574 |
| 260–330 | 690 | 0.4413 | 0.4350 | 0.461 |
| 330–410 | 703 | 0.4327 | 0.4148 | 0.388 |
| 410–1334 | 687 | 0.4205 | 0.3999 | 0.397 |

Length-matched band (400–520 words, 451 documents): ratio AUC **0.310**, i.e. no usable separation once the documents are the same size. Stacked on the ensemble it moves AUC 0.9620 → 0.9658 in-sample and 0.9651 out-of-fold. The out-of-fold number is the one that counts: the gain over the ensemble is a rounding error.

**Verdict recorded by the run:** real but small: AI text compresses better in every length band, yet the effect is far below the ensemble and adds little when fitted on held-out data. The dashboard still shows the readings, because they are cheap independent evidence; the verdict is never computed from them.

### Character, discourse and code — measured, never scored

`python -m tools.measure_forensics` reads the punctuation skeleton, hidden transport characters (zero-width, non-breaking space, smart quotes) and adjacent-sentence cosine drift on all held-out essays. `python -m tools.measure_code_tells` reads import blocks, defensive guards, scaffolding and debug residue on the held-out code split. Both write an artifact, and both are quoted by the dashboard through `/forensics-calibration` and `/code-tell-calibration`.

| Reading | ROC-AUC | Length-controlled AUC | Human mean | AI mean |
|---|---:|---:|---:|---:|
| `punctuation.comma_per_100` | 0.783 | 0.784 | 3.6025 | 6.0951 |
| `punctuation.dash_per_100` | 0.717 | 0.713 | 0.0534 | 0.3930 |
| `punctuation.punct_per_100_words` | 0.688 | 0.658 | 11.0034 | 14.2063 |
| `drift.max_cosine` | 0.313 | 0.338 | 0.3767 | 0.3067 |
| `drift.jump_rate` | 0.682 | 0.697 | 0.7131 | 0.8267 |
| `drift.range_cosine` | 0.325 | 0.363 | 0.3566 | 0.2885 |

Measured on 2,734 held-out documents. Punctuation rows cover only the documents with at least 20 marks; drift rows cover those with at least four usable sentences, so `n` differs by family even though the split is the same. Stacked on the shipped ensemble: 0.9620 → 0.9618 in-sample, 0.9616 out-of-fold. The out-of-fold number is the one that counts, and it is the ensemble's own level — so these blocks are evidence, not model input. **Verdict recorded by the run:** real but small: a few readings separate weakly, and the block adds little over the ensemble.

**Code split — same discipline:**

| Reading | ROC-AUC | Length-controlled AUC | Human mean | AI mean |
|---|---:|---:|---:|---:|
| `scaffolding.blank_ratio` | 0.554 | 0.570 | 0.0956 | 0.1122 |
| `guards.function_count` | 0.538 | 0.556 | 0.8013 | 0.6877 |
| `scaffolding.residue_score` | 0.466 | 0.473 | 0.3490 | 0.1173 |
| `imports.import_sorted_ratio` | 0.533 | 0.523 | 0.7327 | 0.7877 |
| `imports.import_count` | 0.474 | 0.480 | 0.7093 | 0.3827 |
| `scaffolding.line_count` | 0.476 | 0.507 | 21.5578 | 18.4946 |

Measured on 1,445 held-out documents. Submission counts differ by reading because each one needs its own minimum amount of code (an import block, a guard, a comment); the split is the same. Stacked on the shipped ensemble: 0.7296 → 0.7517 in-sample, 0.7357 out-of-fold. The out-of-fold number is the one that counts, and it is the ensemble's own level — so these blocks are evidence, not model input. **Verdict recorded by the run:** real but small: a few code readings separate weakly, and the block adds little over the ensemble.

### Invisible characters — exact provenance, never a probability

`src/provenance.py` runs inside every analysis and fills the top-level `provenance` object. It answers one question exactly: which characters are in the text that the editor does not draw, where the first one sits, and what surrounds it. `ord(char)` does not guess, so the counts cannot be argued with: U+200B zero-width space, U+200C/U+200D joiners, U+2060 word joiner, U+FEFF BOM, U+180E, the bidi controls (U+061C, U+200E/F, U+202A–E, U+2066–9), U+00A0/U+202F/U+2007 narrow spaces, the U+2000–U+200A and U+3000 exotic spaces, and U+00AD soft hyphen.

The scan separates *presence* from *shape*. Two shapes are treated as suspicious because legitimate text does not usually produce them: a zero-width character sitting between two ASCII letters or digits (`river\u200bwas`), and a bidi control on a page with no Arabic or Hebrew character at all. Devanagari ZWJ/ZWNJ after a letter is ordinary orthography and Arabic bidi controls are required, so neither fires without the surrounding evidence. Each finding carries its codepoint, name, family, count, first offset and up to three context windows with the invisible characters rendered as `[U+200B]`, which is what makes the panel checkable by eye.

The measurement is the reason this stays evidence. On the 2,734 held-out essays, zero-width presence scored **AUC 0.503** (**0.503** inside word-count quartiles) — no separation at all — and non-breaking-space presence scored **0.369** (**0.404**), which leans *human*: a Word or web export leaves NBSP behind. Smart quotes scored **0.524**. So the inventory is displayed, exported to `.txt` and `.csv`, and never fed to the model. **Verdict recorded by the run:** exact but non-diagnostic: the character count is certain, authorship is not.

### Formulaic structure — a measured floor, not a style score

`python -m tools.measure_formulaic` profiles every held-out essay with the same rule the app ships. Three patterns are treated as structure rather than style: a chat wrapper in the opening lines of a document of at least 120 words; two or more `Part N` / `Section N` headers; and a consecutive numbered list covering at least 30% of content lines plus one repeated two-word sentence frame in at least 30% of sentences. The wrapper raises the score to 0.80, the other two to 0.75. The floor only raises; the raw ensemble probability is untouched and still displayed.

| Reading | ROC-AUC | Human mean | AI mean | Human > 0 | AI > 0 |
|---|---:|---:|---:|---:|---:|
| gate score | 0.585 | 0.0042 | 0.0264 | 12.31% | 28.42% |
| one-line paragraph share | 0.431 | 0.1419 | 0.0806 | 37.74% | 26.15% |
| short-sentence share | 0.440 | 0.0586 | 0.0496 | 55.66% | 40.45% |
| repeated-starter share | 0.553 | 0.0454 | 0.0848 | 24.71% | 31.80% |
| preamble hits | 0.512 | 0.0000 | 0.0239 | 0.00% | 2.39% |
| enumerator line share | 0.507 | 0.0000 | 0.0057 | 0.00% | 1.35% |
| consecutive-run share | 0.507 | 0.0000 | 0.0133 | 0.00% | 1.35% |
| Part/Section headers | 0.501 | 0.0000 | 0.0061 | 0.00% | 0.12% |

The gate fired on **0 of 1,105 human essays (0.00%)** and **40 of 1,629 AI essays (2.46%)**, against a pre-registered human ceiling of 1.0%. This gate is a rare-pattern rule, so those counts are the whole argument: a rule that fired on ordinary student prose would be a false-accusation machine no matter how good its rationale sounds.

| Operating point | FPR before | FPR after | Recall before | Recall after | False positives added |
|---|---:|---:|---:|---:|---:|
| 0.65 | 1.177% | 1.177% | 73.972% | 75.015% | +0 |
| 0.80 | 0.181% | 0.181% | 61.387% | 63.045% | +0 |

Documents moved: 0 human, 27 AI (mean lift +0.000 pts on human documents, +0.358 pts on AI). **Verdict recorded by the run:** bounded: gate fires on 0.00% of human and 2.46% of AI essays; worst-case FPR rise +0.00 pts, AI recall change +1.66 pts.

### Humanizer benchmark — Phase 4a baseline

`python -m tools.measure_humanizer` mirrors `research/humanizer-bench.js`: it loads the 2,572-row `wasitaigeneratedcom/ai-detector-benchmark-2026-09` table, keeps its 1,595 usable rows, takes the same deterministic even sample (300 humanized / 120 raw AI / 120 human) and scores each document through the shipped `Analyzer.analyze(mode="auto")` path that `POST /analyze` calls. A document is flagged when the shipped score is at least 0.80; brackets are 95 % percentile bootstrap CIs (1,000 resamples, seed 42).

| Group | n | Mean score | Flagged ≥ 0.80 (95% CI) | Reliable n |
|---|---:|---:|---|---:|
| Human (benchmark) | 120 | 40.48% | 15.83% · 10.0–22.5% | 54 |
| Raw AI | 120 | 78.28% | 64.17% · 55.0–72.5% | 29 |
| Humanized | 300 | 57.85% | 33.00% · 28.0–38.3% | 144 |

| Humanizer | n | Mean score | Flagged ≥ 0.80 (95% CI) |
|---|---:|---:|---|
| stealthgpt | 67 | 35.10% | 10.45% · 3.0–17.9% |
| undetectedgpt | 48 | 56.59% | 16.67% · 8.3–29.2% |
| cleverhumanizer | 60 | 60.84% | 33.33% · 21.7–45.0% |
| rephrasy | 44 | 63.46% | 45.45% · 31.8–61.4% |
| writehuman | 35 | 66.11% | 57.14% · 40.0–71.4% |
| undetectableai | 1 | 66.33% | 0.00% · 0.0–0.0% |
| walterwrites | 45 | 76.95% | 53.33% · 37.8–68.9% |

**What the baseline says.** Raw AI is flagged at 0.80 on **64.17%** (77/120) and humanized text on **33.00%** (99/300) — a drop of **31.17 points** at the same threshold. That gap is what a paraphrase-aware head would have to close; no such head is trained here and this artifact makes no detection claim about humanizers. Read the limits plainly: the benchmark humans are flagged at **15.83%** (19/120), far above the grouped-split false-accusation rate, because these are short, diverse web samples (only 54 of 120 reach the 300-word reliability floor) and the domain differs from the training corpus. Per-humanizer counts are small (one arm has n=1), so the CIs are wide; the table is a baseline for the next phase, not a product claim.

### Adversarial input hygiene — Phase 2 attack evaluation

`python -m tools.measure_adversarial` draws a deterministic stratified sample from the group-disjoint essay test split (400 documents: 200 human / 200 AI), applies eight seed-fixed RAID-style attacks, and scores each copy through the shipped ensemble twice: **before** normalization (the raw attacked text, which is what the pre-Phase-2 pipeline read) and **after** `src.normalize.normalize_for_scoring`. Clean AUC on the same sample is **0.9542** [0.934–0.972], with 95% percentile bootstrap CIs (1,000 resamples, seed 42); flag rates use the shipped 0.80 threshold.

| Attack | Before AUC (95% CI) | After AUC (95% CI) | Change | Exact text restored | Human / AI flagged ≥ 0.80 before → after |
|---|---|---|---:|---:|---|
| `zero_width` | 0.8772 [0.839–0.908] | 0.9542 [0.934–0.972] | +7.70 pts | 100.0% | 4.5% / 52.5% → 0.5% / 60.0% |
| `homoglyph` | 0.9209 [0.892–0.946] | 0.9542 [0.934–0.972] | +3.33 pts | 100.0% | 0.0% / 0.0% → 0.5% / 60.0% |
| `whitespace` | 0.9552 [0.936–0.972] | 0.9542 [0.934–0.972] | -0.10 pts | 100.0% | 0.5% / 60.0% → 0.5% / 60.0% |
| `combined` | 0.7760 [0.726–0.822] | 0.9542 [0.934–0.972] | +17.82 pts | 100.0% | 0.0% / 3.0% → 0.5% / 60.0% |
| `case_swap` | 0.9498 [0.930–0.968] | 0.9498 [0.930–0.968] | +0.00 pts | 0.0% | 0.5% / 56.5% → 0.5% / 56.5% |
| `synonym_swap` | 0.9523 [0.932–0.970] | 0.9523 [0.932–0.970] | +0.00 pts | 5.0% | 0.5% / 65.0% → 0.5% / 65.0% |
| `misspelling` | 0.9583 [0.941–0.974] | 0.9583 [0.941–0.974] | +0.00 pts | 0.0% | 0.5% / 56.5% → 0.5% / 56.5% |
| `insert_paragraph` | 0.9647 [0.949–0.978] | 0.9647 [0.949–0.978] | +0.00 pts | 0.0% | 0.5% / 54.5% → 0.5% / 54.5% |

**What normalization fixes, and what it does not.** For the four attacks the normalizer targets (`zero_width`, `homoglyph`, `whitespace`, `combined`) the attacked text is restored exactly to the clean normalized text on every sampled document and AUC returns to the clean **0.9542**. Before normalization the old pipeline read the raw attacked bytes: zero-width spacing, look-alike letters and the combined mix visibly damage ranking and flag rates (table above), while exotic spaces leave the ranking close to clean on this sample (0.9552 vs 0.9542 AUC, +0.10 points, overlapping CIs) — the normalizer still restores the text exactly. The SHA-256 in the response stays the hash of the original submission and the provenance inventory still describes the submitted bytes. The other four attacks (`case_swap`, `synonym_swap`, `misspelling`, `insert_paragraph`) change wording, spelling, case or length, not invisible characters, so the normalizer cannot undo them: their before and after AUC are identical and exact restoration is 0–5% (the 64 sampled documents whose clean corpus text already contained invisible characters normalize the same way in every row). This project makes no claim to fix style attacks — that is a model limitation, not a hygiene bug.

### Cross-model agreement, margin label and Coach mode — Phase 5

`python -m tools.measure_agreement` scores a deterministic sample of the group-disjoint held-out split (600 essays: 300 human / 300 AI; 400 code files: 200 human / 200 AI) with the same five model probabilities and weights `Analyzer.analyze` uses. A document is **split** when at least one model is at or above 0.50 and at least one is below (0 < votes_ai < 5); a split vote forces the visible label to `MIXED / UNCERTAIN` (UI: `Not sure`) with `band_override: "model_disagreement"`, while `ai_probability` is left untouched. The verdict's `confidence` is labelled `confidence_kind: "margin"` — `2·|p−0.5|`, not a calibrated probability of authorship — and `margin` carries the same number under its honest name. Brackets are 95 % percentile bootstrap CIs (1,000 resamples, seed 42).

| Mode | Held-out sample | Ensemble AUC | Split vote | Correct when unanimous | Correct when split | High band (≥ 0.80) moved to MIXED |
|---|---:|---:|---|---:|---:|---|
| Essay | 600 | 0.9542 [0.9376–0.9694] | 189/600 = **31.5 %** [27.7–35.2%] | **94.16 %** | **80.42 %** | **19 of 188** (human 0/0, AI 19/188) |
| Code | 400 | 0.7522 [0.7069–0.8000] | 270/400 = **67.5 %** [62.7–72.0%] | **73.08 %** | **68.89 %** | **18 of 41** (human 0/1, AI 18/40) |

**What agreement buys and costs.** On essays the five models split on **31.5 %** of the sample (189/600), and when they agree the ensemble is right **94.16 %** of the time versus **80.42 %** when split. The override moves **19 of 188** essay documents out of the high band — all 19 of them AI in this sample, with 0 human high-band documents touched because none of the 300 sampled human essays reached the high band. Code is far noisier: the models split on **67.5 %** of code files and the override pulls **18 of 41** high-band code results to MIXED. Changing the label never changes the probability; the score, relief, formulaic floor and report parity remain the same numbers.

**Coach is a pattern index, not a probability of authorship.** The Coach tab reads the already-computed segments and never re-scores a suggestion: in the held-out audit (80 essays, 306 prose sentences flagged at ≥ 0.80 across them, first 256 shown) every flagged sentence got 2–3 plain-language rewrite hints. **37/256** (**14.45 %**) carried a named surface tell (`rule_of_three` ×22, `copula_avoidance` ×3, `ai_vocab_2026` ×3, `ai_vocab_2024` ×3, `formulaic_framing` ×3, `negative_parallelism` ×3); the rest get generic clarity hints. Only mechanical edits are offered as text replacements — **10 mechanical edit** candidates in the slice, 10 passing the factual-anchor check and 0 warned (the anchor check flags changed numbers, dropped citations, changed negation, malformed formatting tokens and URLs). The detector score was unchanged on 80/80 documents, and a regression test monkeypatches `coach_report` out to prove the Coach cannot feed back into `ai_probability`. Suggestions are never shown as "will now pass": the panel prints "Pattern index, not a probability of authorship." Writing help is for clarity and voice, not for defeating academic-integrity checks.

Full training run on this machine: **342.6 s**.
<!-- RESULTS-END -->

---

## 11. Limitations and honest failure modes

* **Invisible characters prove a path, not an author.** A zero-width space inside a word is worth investigating, but the same characters arrive from Word, Google Docs, PDF extraction and ordinary web copy. The scan reports an exact inventory; it never adds points to the score, and `0` does not mean the text is human.
* **Adversarial attacks have two halves.** Invisible-character, exotic-space and look-alike-letter attacks are neutralised before scoring by the Phase 2 normalizer (`src/normalize.py`), which records every change in `normalization` while `sha256` and `provenance` describe the original upload. Attacks that change wording, spelling, case or length (rephrasing, synonym swaps, misspellings, appended paragraphs) are **not** fixed by normalization: §10 reports their before/after AUC unchanged and makes no claim of immunity.
* **Normalization is deterministic hygiene, not authorship evidence.** It does not lower a score by itself and does not hide an attack: the report prints what was removed or replaced, the original SHA-256 stays on the response, and the attack table in §10 shows what returns to the clean score and what does not.
* **Margin is not calibrated confidence.** `verdict.confidence` is `2·|p−0.5|` and is explicitly labelled `confidence_kind: "margin"` (with the same number in `verdict.margin`). A 70 % probability gives a 40-point margin; that is distance from a coin flip, not a calibrated probability of authorship. Platt/isotonic calibration on the held-out split was not shipped, and nothing in the UI or reports calls the margin a probability of being right.
* **Cross-model agreement is a label guard, not a fix.** When the five models split (at least one vote ≥ 0.50 and one below), the visible band is overridden to `MIXED / UNCERTAIN` (UI `Not sure`, `band_override: "model_disagreement"`) while `ai_probability` is unchanged. On the held-out sample that happens on 31.5 % of essays and 67.5 % of code files; the override moves 19/188 high-band essay documents and 18/41 high-band code files to MIXED. Some of those were AI correct calls — that is the deliberate price of not printing a confident label over a split jury.
* **Coach is a pattern index, not a probability of authorship.** Coach hints describe surface patterns (rule of three, copula avoidance, vocabulary, paste artifacts, formatting) and offer clarity rewrites; they are never re-scored, never shown as "will now pass", and the detector score is unchanged on every audited document. Mechanical edits are checked by `anchor_diff` for changed numbers, dropped citations, changed negation, malformed formatting tokens and URLs, but the check is mechanical: a human still reads the sentence. Code mode gets no line rewrites. This is a writing-clarity tool, not a humanizer or an evasion tool.
* **Evidence jury AUCs measure separation, not authorship.** Each row quotes a family's held-out ROC-AUC, direction, count and an example quote; an AUC of 0.5 is a coin flip. The static deployment loads the measured snapshot `frontend/calibration.json` (generated from the same artifacts by `tools.render_frontend_calibration`), so what the jury shows on Vercel is what the measurement tools wrote.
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
* **No threshold clears the domain-shift problem.** On the separate
  `models/holdout_report.json` set (640 pre-2022 human documents, never trained on),
  33.9 % of documents are flagged at 0.80 — mostly short documents, and the rate falls
  to 7.8 % on the 77 documents that reach 300 words. On the 310 concatenated
  ≥300-word units the false-accusation rate is **23.5 %** (95 % CI 19.0–28.1 %).
  That is a false-accusation rate, not a rounding error: the 65/80 band is a screening
  signal and never a misconduct finding. The 2026 AI holdout (56 essays from five
  generators, all below the 300-word reliable floor) is recalled at 100 % at 0.80,
  sentence band `ai` on 82.1 %.
* **Surface tells are evidence, not proof.** The Wikipedia-derived phrase families
  are reported because readers ask for them, quoted so they can be checked. The
  ablation in §10 shows most of them carry almost no signal on this corpus; treating
  an em dash as a confession would be exactly the error the source page warns about.
* **Human-side relief is a bounded tie-breaker, not a humanness detector.** The
  five §11 families are the only tells allowed to lower a score. Measured on the
  held-out split, the shipped setting rescues **5 of 16** amber-band human essays
  and describes **28 of 233** amber-band AI essays as human rather than uncertain;
  recall at the 0.80 line is unchanged (1.63 % → 1.18 % false-accusation rate).
  Qualifiers is the only family with real
  univariate signal (AUC 0.358, human-leaning); the rest sit between 0.457 and 0.486.
  The DAAIG "human" essays are largely non-native learner writing, so that qualifier
  effect is partly a register effect, not a universal property of human prose. Two
  consequences are documented rather than hidden: the relief is capped at 5
  probability points, and it is switched off entirely when a paste artifact is
  present — a wrapper is stronger evidence than any stylistic habit.
* **Adversarial paraphrasing.** Rewriting AI text through a second model can defeat
  surface-style detectors. This is a known property of the whole class of tools, not
  a bug in this one.
* **Short inputs.** Prose under 30 words is refused with an explicit message, because
  one or two clauses decide every feature at that length; from 30 to 299 words the
  score is shown with `reliable: false` and a muted "not a document verdict" banner.
  Code needs roughly 40 characters because syntax itself is evidence, and code under
  12 lines carries the same reliability warning. The API returns a 400 with the reason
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

* `RANDOM_STATE = 42`, `TEST_SIZE = 0.20`, `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` with fold 0 held out; prompt/group and Codeforces problem stay on one side only (`group_overlap: 0`). `modern_llm_2026.csv` is excluded from the training pool.
* Data provenance (URLs, row counts, per-source human/AI counts) is written to
  `data/processed/provenance.json` and surfaced in the dashboard.
* Every model artefact is a plain joblib file; `evaluation_report.json` records
  training seconds, per-model metrics, confusion matrices, the decision bands, the
  Unit-3 curves and the per-feature class means.
* `python verify.py` runs the end-to-end check: loads the bundles, analyses the four
  demo submissions, validates the response contract, checks the README drift guard,
  and prints a pass/fail table. Add `--api http://127.0.0.1:8000` to also exercise
  every HTTP route and the live `/analyze` contract. Current counts: **258** offline;
  `--api` adds the live API contract checks.
* The README drift checks read this README back: the shipped relief rate, the rescue and
  demotion counts, the stacked AUC pair, the compression AUC and its length control,
  the strongest forensic reading and its length control, the code-tell verdict and its
  out-of-fold AUC, the formulaic trigger rates and moved counts, the humanizer baseline
  numbers, the adversarial before/after AUCs, the Phase 5 agreement split rates and
  unanimous-vs-split accuracy, the high-band override counts, the Coach held-out audit
  numbers, the margin label and disclaimer tokens, the 21 signal names and the
  change-log heading must still be present.
  A number that changes in the artifacts but not here fails the gate.
* The §10 tables are generated by `python -m tools.render_readme_results` from
  `evaluation_report.json`, `dense_ablation.json`, `tell_measurements.json`,
  `compression_measurements.json`, `forensic_measurements.json`,
  `code_tell_measurements.json`, `formulaic_measurements.json`,
  `holdout_report.json`, `segment_report.json`, `humanizer_measurements.json`,
  `adversarial_measurements.json` and `agreement_measurements.json`. Hand-copied
  metrics drift; these cannot.
* `python -m tools.measure_tells` re-derives every tell AUC and the relief sweep on
  the held-out split. It caches the 2,734 ensemble predictions in the system temp
  directory, so a second run takes ~40 s instead of ~5 min.
* `python -m tools.measure_humanizer` scores the public 2026-09 humanizer benchmark
  through the shipped `Analyzer` path (300 humanized / 120 raw AI / 120 human sample)
  and writes `models/humanizer_measurements.json`; `python -m tools.measure_adversarial`
  attacks 400 group-disjoint test essays with eight RAID-style transforms and scores
  each copy before and after `normalize_for_scoring`, writing
  `models/adversarial_measurements.json`.
* `python -m tools.measure_agreement` scores 600 held-out essays and 400 held-out code
  files with the five shipped models and reads the Coach over 80 held-out essays,
  writing `models/agreement_measurements.json` (split-vote rates, accuracy when
  unanimous vs split, high-band override counts, Coach tell coverage and score
  independence). `python -m tools.render_frontend_calibration` regenerates
  `frontend/calibration.json` from the measurement artifacts so the static deployment's
  Evidence jury shows the measured AUCs without a backend; `tools/check_frontend_offline.py`
  runs `tools/frontend_offline_check.mjs` under Node to compare the browser heuristic,
  Coach mirror, anchor diff and report builders against Python.
* `python -m tools.measure_holdout` re-runs the honest holdout (640 pre-2022 human
  documents from three sources, 56 modern-AI essays from five generators) with
  percentile bootstrap CIs; `python -m tools.measure_segment_report` re-runs the six
  Phase 1 acceptance tests against `models/segment_report.json`.
* `python -m tools.audit_docs [--api http://127.0.0.1:8000]` cross-checks every number
  quoted in this file and in the plain-language guide against the artifacts, and
  verifies the API serves those same numbers. `verify.py` guards the behaviour;
  this guards the prose.
* `data/regression/numbered_ai_essay.txt` is the 213-line essay that scored
  **32.18 %** on the pre-Phase-0 model and printed `LIKELY HUMAN`. On the current
  grouped-split model the raw score is **29.93 %** and the floor takes it to
  **80.00 %** (identical under the pre-Phase-1 `src/predict.py` on the same artifact).
  Two offline checks in `verify.py` pin the fix: the gate must fire, the score must
  clear 0.80, the raw model number must stay under 0.50, and relief must remain
  switched off.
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
python -m tools.measure_holdout
python -m tools.measure_segment_report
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
uncertain band. Measured on the held-out split, the block as a whole adds 0.0011 AUC
to the ensemble in an optimistic held-out fit (0.9620 → 0.9631) — noise, which is why
it is not model input. The relief is capped at 5 points, disabled when a paste artifact
is present, and its measured cost is in §10: 5 of 16 amber human essays rescued,
28 of 233 amber AI essays described as human, recall at 0.80 unchanged (1.63 % →
1.18 % flagged at all).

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
| 2026-12-17 | **Group-disjoint split, bootstrap CIs and honest holdout** — `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` fold 0; prompt group / Codeforces problem preserved through normalisation; `modern_llm_2026.csv` excluded from training and measured as a separate holdout (640 pre-2022 human docs from three sources + 56 modern-AI essays from five generators); every headline rate carries a 95 % percentile bootstrap CI (1,000 resamples, seed 42) | A random row split leaked prompt families into test, and the pre-2022 human documents sat inside training, so neither held-out accuracy nor a pre-LLM false-accusation rate was honest | Essay 16,000 → **13,266 train / 2,734 test** (1,105 human / 1,629 AI), code 7,224 → **5,779 / 1,445**; essay LogReg **91.70 %**, F1 **0.928**, AUC **0.972** [0.966–0.977]; ensemble AUC **0.9620** [0.9557, 0.9680]; band 0.80 FPR **0.18 %** / recall **61.39 %** / precision **99.80 %**; holdout 640 docs **33.9 %** flagged @0.80, 310 ≥300-word units **23.5 %** false-accusation rate, 77 reliable docs **7.8 %**, 56 modern-AI essays recall **100 %**; `models/evaluation_report.json`, `models/holdout_report.json`; all measurement tools re-run on the grouped split |
| 2026-12-17 | **Phase 1 Option A report parity** — prose-only segment units, sentence flag at 0.80, 20 % document rule (`*%` / `inconclusive` below it), 300-word essay / 12-line code reliability floor, 30-word hard refusal; smoothed ±3-sentence dense-head logits shifted so the mean prose logit equals the document logit; mirrored in the offline browser heuristic, UI and `.txt` / `.csv` reports | The report shape now matches the Turnitin-style reference without training a separate segment model, and non-prose units can no longer inflate the prose denominator | `models/segment_report.json` all six acceptance tests pass (417-word AI essay band `ai` 100 %; human holdout unit recorded false positive 93.95 % doc / 100 % report; numbered fixture **29.93 % → 80.00 %**, identical under pre-Phase-1 `predict.py`; 121 words → `reliable: false`; 25 words refused; bullets 10 units → 6 prose / 4 non-prose); `verify.py` **209 / 209** offline; `tools/check_frontend_offline.py` **15 / 15**; `tools/audit_docs.py` **73 assertions, 0 failed** |
| 2026-12-17 | **Phase 4a humanizer baseline** — `tools/measure_humanizer.py` mirrors `research/humanizer-bench.js` on the 2026-09 benchmark (2,572 rows, 1,595 usable; deterministic even sample 300 humanized / 120 raw AI / 120 human), scoring every document through the shipped `Analyzer.analyze(mode="auto")` path with 95 % bootstrap CIs | The paraphrase gap had to be measured before any paraphrase-aware head is proposed; this is the baseline that phase would have to improve | Raw AI flagged at 0.80 **64.17 %** [55.0–72.5] (77/120); humanized **33.00 %** [28.0–38.3] (99/300) — a **31.17-point** drop; benchmark human false-flag rate **15.83 %** [10.0–22.5] (19/120; only 54/120 reliable, so the limitation is stated plainly); per-humanizer table in §10; `models/humanizer_measurements.json` |
| 2026-12-17 | **Phase 2 adversarial input hygiene + attack evaluation** — `src/normalize.py` strips and records zero-width characters, stray bidi controls, soft hyphens, narrow/exotic spaces and Cyrillic/Greek/Latin look-alike letters in Latin tokens before scoring; scoring, gates, segments and reliability read normalized text while SHA-256, provenance, forensics and telemetry read the original submission; mirrored in the offline browser heuristic and `.txt` / `.csv` reports; `tools/measure_adversarial.py` measures 8 seeded attacks on 400 held-out essays (200 human / 200 AI) before and after normalization | Invisible-character and homoglyph attacks were changing the score without changing what a reader sees; hygiene belongs before the featurizer, but it had to be measured without hiding style attacks that normalization cannot touch | Clean AUC **0.9542** [0.9342–0.9716]; target attacks: zero_width **0.8772 → 0.9542** (+7.70 pts), homoglyph **0.9209 → 0.9542** (+3.33), whitespace 0.9552 → 0.9542 (−0.10, overlapping CIs), combined **0.7760 → 0.9542** (+17.82), all **400/400 exact text restored**; style attacks reported unchanged (case_swap 0.9498, synonym_swap 0.9523, misspelling 0.9583, insert_paragraph 0.9647) with no claim to fix them; `models/adversarial_measurements.json`; `verify.py` **221 / 221** offline; `tools/check_frontend_offline.py` **21 / 21**; `tools/audit_docs.py` **93 assertions, 0 failed** |
| 2026-12-17 | **Phase 5 Student Coach, Evidence jury, margin label and cross-model agreement** — `src/coach.py` adds a no-auto-act Coach over flagged prose sentences (named surface tell + 2–3 plain-language hints + optional mechanical edits vetted by `anchor_diff`); `POST /anchor-diff` exposes the factual-anchor check; the Evidence jury tab renders each measured signal family with AUC, direction, count, quote and "what this means" from `frontend/calibration.json` (static) or the API calibration routes (backend); `verdict.confidence` is labelled `confidence_kind: "margin"` (`2·|p−0.5|`, not a calibrated probability) with `verdict.margin`; a split five-model vote forces `MIXED / UNCERTAIN` (UI `Not sure`, `band_override: "model_disagreement"`) without changing `ai_probability`; `.txt` / `.csv` reports and the offline JS mirror carry all three | A student-facing tool must diagnose patterns and offer clarity edits without becoming a score optimiser or a humanizer; the old `2·|p−0.5|` number was being read as confidence, and a unanimous-looking label could hide a split jury | Held-out sample 600 essays / 400 code files: split vote **31.5 %** (189/600) / **67.5 %** (270/400); essay accuracy **94.16 %** unanimous vs **80.42 %** split; high-band override **19 of 188** essay docs / **18 of 41** code files to MIXED with probability unchanged; Coach audit (80 essays, **306 prose sentences** flagged, 256 shown): **37/256 = 14.45 %** named tells, 2–3 hints each, **10 mechanical edit** candidates all anchor-OK, score unchanged on **80/80** docs; `models/agreement_measurements.json`, `frontend/calibration.json`; `verify.py` **258 / 258** offline; `tools/check_frontend_offline.py` **29 / 29**; `tools/audit_docs.py` **102 assertions, 0 failed**; live `/anchor-diff` API route added but the live API suite could not run in this sandbox (FastAPI/uvicorn not installed) |

**How to keep this file honest.** After a code change that alters behaviour, run:

```powershell
python -m tools.render_readme_results      # §10 tables from the artifacts
python -m tools.measure_tells              # tells + relief, only if the detectors changed
python -m tools.measure_compression        # compression readings, only if that code changed
python -m tools.measure_forensics          # punctuation / transport / drift, only if that code changed
python -m tools.measure_code_tells         # code structure, only if that code changed
python -m tools.measure_formulaic          # formulaic gate rates and operating-point cost
python -m tools.measure_holdout            # pre-2022 human + 2026 AI holdout with CIs
python -m tools.measure_segment_report     # Phase 1 report-parity acceptance tests
python -m tools.measure_humanizer          # Phase 4a humanizer benchmark baseline
python -m tools.measure_adversarial        # Phase 2 attack evaluation, before/after normalization
python -m tools.measure_agreement          # Phase 5 agreement split rates + Coach held-out audit
python -m tools.render_frontend_calibration  # Evidence-jury snapshot from the artifacts
python tools/check_frontend_offline.py     # browser offline heuristic ↔ Python parity (needs Node)
python verify.py                           # 258 offline contract + README checks
python verify.py --api http://127.0.0.1:8000   # --api adds the live API checks
```

Then add one row above with the date, what changed, why, and the artifact that proves
it. A change with no row here is a change nobody can audit later.

---

Use responsibly. The tool exists to support academic-integrity review, not to replace it.
