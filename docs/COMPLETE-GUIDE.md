# VeriGuard AI — complete project guide

**For:** viva, submission, and anyone who asks “what did you actually build?”
**Project version:** 2.0.0
**Guide written:** 15 November 2026
**Project path:** `C:\Users\shiva\Desktop\VeriGuard-test1`
**Local URL:** <http://127.0.0.1:8000>
**Repository:** <https://github.com/Shivaay20005/veriguard-ai> (private)

> **The one-sentence version.** VeriGuard AI is a locally hosted detector that estimates
> how AI-like an essay or a code file is, shows the evidence behind the number, and
> refuses to call that number proof.

This file is the long-form companion to `README.md`. The README is the build record:
every measured number, every rejected idea. This guide is the explanation: what each
feature is for, where the data came from, how training works, why there are five
models, what the accuracy claims mean, and how to answer a teacher.

---

## 0. How to use this guide

| You have | Read |
|---|---|
| 5 minutes | §1, §7, §8 |
| 20 minutes | §2, §3, §6 |
| A viva tomorrow | §10, §11, then §13 |
| To defend the data | §4, §5, §6.7 |
| To defend the website | §2 |
| To answer “why not one model?” | §7 |
| To answer “is this better than Turnitin?” | §9 |

Every number in this guide comes from one of these artifacts, not from memory:

- `models/evaluation_report.json` — per-model metrics, confusion matrices, bands,
  Unit-3 curves, training time.
- `data/processed/provenance.json` — row counts, per-source human/AI counts, URLs.
- `models/*_measurements.json` — the ablations for tells, compression, forensics,
  code structure and the formulaic gate.
- `verify.py` — 193 offline contract checks, 247 with the live API.
- `python -m tools.audit_docs` — 74 prose-vs-artifact assertions.

If a number in this guide and a number in an artifact disagree, the artifact wins.
That rule is the whole project in one line.

---

## 1. The project in one page

### 1.1 What it is

A complete machine-learning application:

1. **Input:** an essay, a paragraph, a `.txt` / `.md` / `.pdf` / `.docx` file, or a
   source file (`.py`, `.java`, `.cpp`, `.c`, `.js`, `.ts`, `.csv`, `.json`).
2. **Routing:** the app decides whether it is prose or code. You can override it.
3. **Features:** the text is converted into numbers — 16 writing measurements plus
   TF-IDF word weights for essays; 4 line statistics plus word and character weights
   for code.
4. **Models:** five different scikit-learn classifiers each produce a probability that
   the text is AI-written.
5. **Combination:** their probabilities are averaged with weights equal to each model’s
   held-out F1 score.
6. **Corrections:** two bounded, printed corrections sit on top — a human-side discount
   and a formulaic-structure floor.
7. **Output:** one score, one of three bands, per-model votes, per-sentence or per-line
   highlights, the measured evidence behind the score, a SHA-256 fingerprint, and a
   downloadable `.txt` / `.csv` report.

It runs on one machine, with local models, no third-party AI API, no CDN, no account,
no tracking and no build step.

### 1.2 What it is not

| It is not | Why |
|---|---|
| A plagiarism checker | It never compares the text with web pages or a paper database. It measures writing style. |
| A proof of misconduct | A score is a model output on a specific corpus. The report says so on every page and in every export. |
| A calibrated probability | The number is an ensemble score in `[0, 1]`, not a measured chance that this specific student cheated. |
| A universal detector | It is trained on PERSUADE/DAIGT-style essays and Codeforces-style code. Other genres drift. |
| A paraphrase detector | Rewriting AI text through a second model is a known failure mode for this class of tool. |
| A replacement for a human | The correct use is triage: decide what deserves a conversation, not who is guilty. |

### 1.3 What it measures

It measures **shape**, not meaning:

- how long the sentences are, and how much their lengths vary;
- how diverse the vocabulary is;
- how often particular phrases appear;
- how punctuation falls;
- which words are unusually common or rare in this document compared with the training
  corpus;
- for code, how comments, blank lines, line lengths and indentation behave.

It does **not** read the argument, check facts, detect plagiarism, or understand what
the text is about. That is why the output is a signal and not a finding.

### 1.4 The one-sentence claim

> On this corpus, at this operating point, with this split, the tool makes these
> measured mistakes — and every one of those words is doing work.

If someone asks “is it accurate?”, the honest answer starts with “on what?”. §8 gives
the exact claims the project can and cannot defend.

---

## 2. The website, feature by feature

The site has two pages:

- `frontend/index.html` — the checker and the evidence dashboard.
- `frontend/models.html` — the provenance page: datasets, models, training, limits.

The split is deliberate. A normal user should see a clean checker, not a machine-learning
lecture. The training record is one click away for a teacher, an examiner, or a curious
reader.

### 2.1 Page map

| Area | What lives there | Why it exists |
|---|---|---|
| Masthead | Brand, server status, theme switch, hero | Tell the user what this is, whether the real model is answering, and let them make the page comfortable |
| 01 · Paste your text | Mode switch, dropzone, editor, counters, actions | The input surface; no hidden settings |
| 02 · Result | Score, band, rail, three stats, report download, fingerprint | The answer, plus the honesty around it |
| 03 · Sentences | Per-sentence highlights and margin notes | Show where the style stood out, and what a highlight cannot prove |
| 03 · Model votes | Five model probabilities, feature table, extra signals, compression, common phrases | Make the ensemble inspectable instead of a black box |
| 03 · Accuracy | Accuracy cards, Unit-3 charts, pipeline cards, glossary | Show how the numbers were measured and how the pipeline is built |
| 03 · How it works | Three-step explanation and privacy note | A plain-language version for a first-time user |
| Footer | About, what it cannot do, sources | The limits stay on the page, not in a footnote |
| `models.html` | Data provenance, five models, training steps, held-out results, limits | The full record, separated from the checker |

### 2.2 Masthead

| Feature | What it does | Why it exists | What it does not mean |
|---|---|---|---|
| **Brand link** | Scrolls back to the checker | One predictable way home | — |
| **Status pill** | Pings `GET /health` on load; shows checking / live / offline | The same UI can be backed by the Python ensemble or the browser fallback. The user must know which one answered | “Live” does not mean the score is certain; it means the real ensemble is loaded |
| **Theme switch** | Four buttons in a radiogroup: Paper, Studio, Night, Bloom. Saves to `localStorage`; a tiny pre-paint script applies the saved theme before the first frame | Comfort and accessibility. A dark-room user should not be flashbanged by a white page | A theme changes materials and colours, not the model or the numbers |
| **Hero** | Plain-language heading, one-paragraph explanation, privacy note | A first-time visitor should understand the tool in ten seconds | The privacy note is about this local setup; if you host it, the text goes to the host |

The four themes are **complete material systems**, not a hue slider: paper textures,
borders, shadows, chart colours and typography contrast change together. The layout
stays stable so measurements and comparisons remain in the same place.

The pre-paint script exists for one reason: no flash of the wrong palette. It reads
`localStorage` before CSS paints, falls back to the OS `prefers-color-scheme`, and lets
the user override the OS permanently once they pick a theme.

### 2.3 Intake panel

#### Mode switch — Auto / Essay / Code

- **Auto** sends the text through `src/router.py`: extension hint, syntax-pattern
  evidence and typography statistics are combined into a code score. Above `0.5`, the
  code model is used; otherwise the essay model.
- **Essay** and **Code** force the modality. This matters because the router is a
  heuristic, and a short or unusual text can be misrouted. The user gets the final say.
- The **route chip** appears next to the character counter when Auto chooses a mode.
  It is there so the user can see what happened before reading the result.

Why it exists: a detector that silently sends code to an essay model produces a
confident-looking number with no evidence. Explicit control is cheaper than a support
conversation.

#### Dropzone

- Click, drag and drop, or keyboard `Enter` / `Space`.
- Accepted in the UI: `.txt .md .pdf .docx .py .java .cpp .c .js .ts .csv .json`.
- PDF and DOCX are parsed on the server (`pypdf`; DOCX with the standard library, no
  `python-docx` dependency). In `file://` offline mode they are refused with a clear
  message, because the browser cannot parse them alone.

Why it exists: most real submissions arrive as files, not as pasted text.

#### Editor

- Line-number gutter, monospace-friendly layout.
- `spellcheck="false"`, `autocomplete="off"`, `autocorrect="off"`.
- Placeholder tells the user about `Ctrl + Enter`.
- The server accepts up to **200,000 characters** (`/health` reports `max_text_chars`).

Why spellcheck is off: the browser must not silently change the text being measured.
Why the gutter exists: code reviews and long essays need a reference point.

#### Editor meta

| Counter | What it shows | Why |
|---|---|---|
| Characters | Exact character count | Size and API limit |
| Words | Whitespace-separated word count | The 30-word floor is visible before the request |
| Lines | Line count | Code and formatted prose |
| Route chip | Essay / Code when Auto routes | Transparency |

#### Actions

- **Check for AI** — the primary action. `Ctrl + Enter` does the same.
- **Load an example** — with the backend running, fetches a real corpus row from
  `/samples/*`; offline, uses a small embedded fallback pair and says so.
- **Clear** — resets the editor and the result state.

The examples are demonstrations, not an accuracy estimate. They are median-length
samples, and the AI/human code pair is two solutions to the same Codeforces problem, so
problem difficulty is held constant.

#### Telemetry

A polite `aria-live` line reports what the app is doing: reading the file, routing,
loading the ensemble, scoring, building the report. It exists because a 150 ms request
is fast, but a file upload is not, and silence looks like a hang.

### 2.4 Verdict panel

| Feature | What it does | Why it exists | What it does not mean |
|---|---|---|---|
| **Finding number** | The final adjusted score, e.g. `66.7%` | One plain answer | Not a calibrated probability of misconduct |
| **Verdict badge** | `LIKELY HUMAN`, `MIXED / UNCERTAIN`, `HIGH AI PROBABILITY` | A policy band, easier to act on than a bare number | The band is not a legal finding |
| **Rail** | 0–100 scale with bands at 65 and 80, a fill and a needle | Makes the thresholds visible; the user can see how close the call is | A number at 79.9 is not “almost proof” |
| **Risk level** | The band in one word | Quick scan | — |
| **Sentences that stood out** | Count of highlighted segments | Tells the user how much of the document drove the score | A high count is not a count of “AI sentences” |
| **Checked as** | Essay or Code | Shows which model family answered | — |
| **Download report** | `.txt` forensic report | A reviewer can keep the evidence, not a screenshot | The report carries the same “signal, not proof” line |
| **File details → fingerprint** | SHA-256 of the exact checked text | Reproducibility: the same bytes can be verified later | A hash proves integrity, not authorship |
| **Data .csv** | One-row-per-finding CSV | Spreadsheet review, moderation logs | — |
| **Copy fingerprint** | Copies the hash | Cheap evidence handling | — |
| **Margin note** | “A score is a clue, not proof. Before any decision, look at the draft history and talk to the writer.” | The ethics live next to the number, not in a separate policy page | This is the intended use of the tool |

Both the raw model score (`model_probability`) and the final score (`ai_probability`)
are in the payload and the report. If a correction moved the number, the reader can see
it. A correction the reader cannot see is indistinguishable from a bug.

### 2.5 Sentences tab

- **Legend:** strong AI signal / some signal / nothing notable.
- **Segment summary:** how many segments were read, how many were highlighted.
- **Document view:** the text with coloured sentence spans. Hovering a span shows the
  reason and the measurements that drove that sentence.
- **Margin notes:**
  - *Reading the highlights* — a highlight shows where the writing style stood out, not
    where the argument is weak.
  - *What it cannot say* — whether a person edited AI text, or an AI polished a person’s
    text. Both look mixed. That is a limit of the method, not a bug.

How a sentence gets its colour:

1. The sentence is converted into the same 16 dense features used by the essay model.
2. The **logistic-regression head over the dense block** produces a per-sentence
   probability (not the full five-model ensemble).
3. A buzzword hit can add up to `0.22` to that sentence’s probability.
4. Five words or fewer are held at the document probability and marked
   `too short for stylometric evidence` — a two-word fragment has no reliable rhythm.

So a highlight is **style evidence at sentence level**, not the ensemble’s vote. The UI
says this in the margin note because it is the easiest thing to misread.

### 2.6 Model votes tab

| Block | What it shows | Why it exists | What it does not mean |
|---|---|---|---|
| **Ensemble readout** | The combined score and the five votes behind it | Makes the average inspectable | The average is not a sixth model with its own training |
| **Five model rows** | Each model’s `P(AI)`, its held-out accuracy/F1/AUC, and its vote | A user can see disagreement instead of a single oracle | A model voting “human” is not a human witness |
| **Writing measurements** | Top dense features: this text vs human mean vs AI mean, contribution share, direction | The linear head is explainable; this is its evidence | A single feature is never a verdict |
| **Extra signals** | Punctuation skeleton, transport characters, sentence-to-sentence drift, code structure | These survive a word swap better than vocabulary does | Every one was measured; none is scored |
| **Compression test** | zlib / gzip / entropy readings | A cheap, independent zero-shot reading | It is context only; the best version moved ranking by about 0.003 |
| **Common phrases found** | Wikipedia “signs of AI writing” families, counted and quoted | Readers ask for them; quoting lets them check | People use these phrases too; the source page says so |

The feature table uses the **logistic head’s coefficients** over the scaled dense block.
That is why it is labelled “Effect” and “Direction”, not “vote”. The ensemble’s votes are
above it; the table explains one model’s view of the writing.

### 2.7 Accuracy tab

- **Two accuracy cards:** essay and code. These are the **best single model’s** accuracy,
  clearly labelled as such — 91.3% and 71.6%.
- **Plain terms:** “about 9 in 10 essays and 7 in 10 code files get the right answer.”
- **Held-out note:** the numbers come from documents the models never trained on.
- **How these numbers were measured:** a collapsible panel with three Unit-3 charts:
  1. **Learning curve** — training and validation log-loss per epoch.
  2. **Regularisation sweep** — L1 vs L2 across `C = 0.01 … 100`.
  3. **Tree depth** — training vs test accuracy as the tree grows; the gap is overfitting.
- **Pipeline section:** three cards (Features, Regularisation, Ensemble) plus a
  six-term glossary. The card copy explains the mechanism, not just the result.
- **Link to `models.html`:** the full record.

Why the pipeline section exists: the charts show *that* the model was measured. The
cards explain *what choices produced it* — which is the part a teacher asks about.

### 2.8 How it works tab

Three steps, no jargon:

1. **Paste a text.** It stays on this server.
2. **Five models read the writing style.** Word choice, sentence rhythm, repetition —
   not meaning.
3. **You get one plain score.** Plus the sentences that stood out, and a note on what
   the score cannot prove.

Plus the privacy line: no account, no ads, nothing sent to a third-party AI.

### 2.9 Footer and `models.html`

The footer repeats the two things that must not be buried:

- the page runs on its own models, with self-hosted fonts and no third-party AI;
- a score is a clue, not proof; new models, paraphrasing and short texts can break a
  detector.

`models.html` is the provenance page. It contains:

| Section | Content |
|---|---|
| **Training data** | Four essay sources, one code source, row counts, human/AI split |
| **The five models** | One block per estimator: what it is, what it assumes, its held-out numbers, its weakness |
| **How training works** | Label, clean/de-duplicate/split, measure, select, fit five and combine, conservative call |
| **Held-out results** | Per-model table, band costs, confusion matrices |
| **Limits** | Domain shift, style vs authorship, paraphrase, short text, code ceiling, ethics |

The main page stays clean; the record stays complete. That separation is a product
decision, and it is worth saying in a viva: a normal user should not have to read a
confusion matrix to check a paragraph.

### 2.10 What happens after you press “Check for AI”

1. **Read the input.** Pasted text is used directly; an uploaded file is parsed on the
   server into plain text.
2. **Route.** Auto runs the router; Essay/Code overrides it.
3. **Guard.** Prose under 30 words is refused with a useful message. Anything under 20
   characters is refused. An explicit Code submission can pass a short snippet.
4. **Featurise.** Dense measurements, TF-IDF, scaling, chi-square selection.
5. **Predict.** Each of the five models returns `P(AI)` on the view it was trained on.
6. **Combine.** Weighted average, weights = `max(0.05, held-out F1)`.
7. **Relieve.** If the text is an essay, below the high band, and carries no paste
   artifact, apply the bounded human-side discount.
8. **Floor.** If the structure is formulaic, raise the score to the measured floor. The
   floor only raises; the raw number stays visible.
9. **Explain.** Build per-sentence/per-line segments, dense-feature attributions,
   evidence blocks and the invisible-character inventory.
10. **Fingerprint.** SHA-256 of the exact text.
11. **Return.** JSON payload → UI; the same data feeds the `.txt` and `.csv` reports.

The request is fast because the models are small: about **148 ms median** for a
1,397-character essay and **124 ms** for a 1,218-character Python file, measured warm on
the build machine (README §12). The slow part is training, not inference.

### 2.11 Offline mode

`frontend/index.html` opens directly from `file://`. If the API is unreachable:

- the status pill switches to **offline**;
- a bundled heuristic engine scores the text with the same measured line and stylometric
  statistics, weighted by per-feature ROC-AUC derived from the training corpus;
- the consensus panel says the Python ensemble is offline instead of pretending;
- PDF and DOCX uploads are refused, because the browser cannot parse them alone;
- “Load an example” uses an embedded fallback pair and the toast says so.

The offline essay path works because the stylometric features carry signal on their own:
**2.0% for the human essay, 98.0% for the AI essay** with the API blocked. The offline
code path is close to noise — **63.2% for the human file, 54.7% for the AI file** — and
the UI appends `no TF-IDF offline: formatting read only`. That is the measured cost of
dropping TF-IDF, stated rather than hidden.

Why keep an offline mode at all? Because a demo should survive a dead server, and
because the fallback’s honesty is part of the product: it tells you what it lost.

### 2.12 Design, accessibility and privacy decisions

| Decision | Why |
|---|---|
| Four complete themes | Comfort and accessibility; persisted; OS default; no flash |
| Self-hosted Instrument Serif, Instrument Sans, IBM Plex Mono | No CDN, no third-party request, works offline, consistent rendering |
| No framework, no build step | A reviewer can read the whole frontend; no supply chain; no bundler |
| Skip link, ARIA tablist/radiogroups, keyboard navigation | The checker is usable without a mouse |
| `prefers-reduced-motion` honoured | The score is the product; the count-up animation is decoration |
| Contrast measured on every new style, all four themes | Minimum **5.47:1** on the new pipeline elements |
| No horizontal overflow from 320 px to 1920 px | Mobile and projector layouts both checked |
| No tracking, no ads, no third-party AI | The text stays on the machine in this setup |
| Raw and adjusted scores both shown | A hidden correction is not trustworthy |

The privacy claim has one caveat, and it is worth stating plainly: in this local setup the
text goes to `127.0.0.1`. If the app is deployed to a public server, the text goes to
that server. “Never sent to another AI company” remains true; “never leaves the machine”
is only true locally.

---

## 3. How the model works

### 3.1 The pipeline in one diagram

```
submission
   │
   ├─ parser        .txt .md .pdf .docx .py .java .cpp …
   ├─ router        extension + syntax patterns + typography → essay / code
   │
   ├─ featurizer
   │    ├─ dense     16 essay measurements / 4 code line statistics
   │    ├─ TF-IDF    word n-grams; char n-grams for code
   │    └─ scaler    StandardScaler on the dense block
   │
   ├─ SelectKBest(chi2)   400 essay terms / 1,200 code terms
   │
   ├─ five classifiers
   │    LogisticRegression · DecisionTree · MultinomialNB · GaussianNB · KNN
   │
   ├─ weighted ensemble   weights = held-out F1, floor 0.05
   │
   ├─ human-side relief   bounded, below 0.80, no paste artifacts
   ├─ formulaic floor     only raises, raw score preserved
   │
   └─ explanation layer   segments · attributions · evidence · SHA-256 · report
```

### 3.2 The router

`src/router.py` combines three cheap experts:

1. **Extension hint** — `.py`, `.java`, `.cpp`, etc. lean code.
2. **Syntax patterns** — real code shapes (`def`, `import`, braces, semicolons), not
   plain English words that happen to be keywords.
3. **Typography** — punctuation density, line structure, indentation.

The result is a code score in `[0, 1]`; above `0.5` the code model is used. No parser and
no model is loaded in the router, so it works before training and on any language.

Why not just use the extension? Because pasted text has no extension, and a `.txt` file
can contain code. Why not just use a parser? Because the parser breaks on every language
that is not Python and on syntactically invalid submissions. The router is deliberately
dumb and explainable.

### 3.3 Features — text to numbers

#### Essay: 16 dense measurements

| # | Feature | What it captures |
|---:|---|---|
| 1 | `sentence_count` | Document length in sentences |
| 2 | `avg_sentence_length` | Average words per sentence |
| 3 | `burstiness_std` | Standard deviation of sentence lengths — human writing tends to vary more |
| 4 | `type_token_ratio` | Unique words ÷ total words — lexical diversity |
| 5 | `hapax_legomena_ratio` | Words used exactly once ÷ total words |
| 6 | `avg_word_length` | Mean characters per word |
| 7 | `punctuation_density` | Punctuation marks per word |
| 8 | `ai_buzzword_score` | Weighted count of LLM-favoured phrases |
| 9 | `avg_syllables_per_word` | Orthographic syllable estimate |
| 10 | `polysyllable_ratio` | Share of words with three or more syllables |
| 11 | `flesch_reading_ease` | Published readability formula |
| 12 | `function_word_ratio` | Closed-class words ÷ total words |
| 13 | `pronoun_ratio` | Pronouns ÷ total words |
| 14 | `auxiliary_ratio` | Auxiliaries ÷ total words |
| 15 | `coord_conjunction_ratio` | Coordinating conjunctions ÷ total words |
| 16 | `preposition_ratio` | Prepositions ÷ total words |

The first eight are the original stylometry. The last eight come from the feature families
in Georgiou (2025), **recomputed on 16,000 labelled essays** rather than the paper’s ten.
They are measured, not thresholded: no number is copied from the paper’s effect sizes.

#### Essay: TF-IDF

- Word 1–3 grams, up to **3,000** terms.
- `min_df=2` (drop terms in fewer than two documents), `max_df=0.9` (drop terms in more
  than 90% of documents), `sublinear_tf=True`.
- The vocabulary is fitted on a **3,000-document prefix** of the shuffled training split;
  the matrix is then built from all 12,800 training documents. This is a memory bound:
  scikit-learn allocates one Python entry per n-gram occurrence before `max_features`
  applies, which peaks above 1 GB on full-length essays on an 8 GB machine.
- `SelectKBest(chi2)` keeps the **400** terms that separate the classes best.

TF-IDF in one line: a word counts more when it is common in this document and rare
across the corpus. “The” scores almost nothing; “moreover” scores high.

#### Code: 4 dense measurements

| Feature | What it measures | Why it is here |
|---|---|---|
| `comment_to_code_ratio` | comment-only lines ÷ code lines, capped at 5 | LLM code arrives pre-documented; competitive code usually is not |
| `avg_line_length` | mean characters over non-blank lines | Generated code tends to wrap at a consistent column |
| `blank_line_ratio` | blank lines ÷ all lines | LLMs insert paragraph breaks between blocks |
| `indentation_consistency` | share of indented lines landing on the file’s own inferred indent step | Uniform spacing is a machine habit; the step is inferred so two-space JavaScript is not punished |

#### Code: TF-IDF

- Word tokens 1–2 grams, up to **2,500** terms (`token_pattern=r"\w+|[^\w\s]"`, so
  operators count).
- `char_wb` 2–5 grams, up to **3,000** terms — spacing, quoting and punctuation habits.
- Both use `min_df=2`; the combined matrix is cut to **1,200** terms by chi-square.

#### Scaling

`StandardScaler` is fitted on the training dense block and applied to test/inference.
Without it, a feature measured in hundreds (sentence count) would outvote a ratio
measured between 0 and 1. The scaler is part of the featurizer bundle, so the same
transformation is used at training and inference.

### 3.4 The five models

| Model | View it reads | What it assumes | Strength | Typical failure |
|---|---|---|---|---|
| **Logistic Regression (L2, C=0.5)** | hybrid (scaled dense + TF-IDF) | a linear boundary in the combined space | stable, fast, calibrated-ish scores, interpretable coefficients | misses non-linear interactions; a formal human register can look AI |
| **Decision Tree (depth 14, leaf 6)** | hybrid | a chain of yes/no splits | captures non-linear rules; easy to explain | unstable, overfits, confidently wrong on unusual text |
| **Multinomial NB (α=0.35)** | chi²-selected TF-IDF | word counts are multinomial; features are conditionally independent | very fast, strong on vocabulary | overconfident on sparse words; ignores feature interactions |
| **Gaussian NB (var_smoothing=1e-9)** | scaled dense | each feature is Gaussian within each class | smooth, fast, different bias from multinomial | the Gaussian assumption is false for many stylometric features |
| **KNN (k=9, cosine, distance weights)** | hybrid | similar texts have similar labels | local, non-parametric, captures clusters | sensitive to high dimensionality and distance concentration |

These are not five copies of the same model. They read different representations and
make different assumptions, which is the point: their errors are not identical.

Why these particular views?

- A multinomial model needs counts; a standardised column is not a count → NB reads
  TF-IDF.
- A Gaussian model needs continuous measurements → GNB reads the dense block.
- The linear model, tree and KNN can use the stacked hybrid.

This is also a syllabus argument: four required families (linear, tree, Bayes,
instance-based), with Naive Bayes shown in both Multinomial and Gaussian form because
the assumptions differ and the comparison is instructive.

### 3.5 The weighted ensemble

For models `i` with held-out F1 `F_i` and probability `p_i`:

```
w_i = max(0.05, F_i)
p   = Σ(w_i · p_i) / Σ w_i
```

The `0.05` floor stops a weak model from being silenced entirely; the normalisation keeps
the result in `[0, 1]`.

Shipped essay weights (raw F1): LogReg `0.9101`, NB `0.8727`, KNN `0.8699`,
Tree `0.8594`, GNB `0.7769`. Normalised: about `0.212 / 0.204 / 0.203 / 0.200 / 0.181`.
The UI rounds them to `0.91 / 0.87 / 0.87 / 0.86 / 0.78`.

Shipped code weights: LogReg `0.6502`, NB `0.5422`, Tree `0.5401`, KNN `0.4987`,
GNB `0.3363`. Normalised: about `0.253 / 0.211 / 0.210 / 0.194 / 0.131`.

Why F1 and not accuracy? Because the code classes are imbalanced (4,455 human / 2,769 AI);
accuracy rewards the majority class, while F1 balances precision and recall. For essays
the classes are balanced, but F1 is still the more honest single-number weight because it
penalises a model that misses half the AI text.

Important honesty: the weights are computed from the **same held-out split** that reports
the ensemble’s performance. That makes the ensemble a stacked model whose blender saw the
test labels. Strictly, the split is a validation set for the weights, not a pristine test.
§6.7 and §8 spell out the consequence; the fix is a three-way split or nested
cross-validation, which this build does not implement.

### 3.6 The two bounded corrections

#### Human-side relief

If the text is an essay, the raw score is below `0.80`, and there are **zero paste
artifacts**:

```
boost    = min(1, human_hits_per_100_words / 2.0)
adjusted = max(p · (1 − 0.40 · boost), p − 0.05)
```

- It can only **lower** the score.
- It can lower it by at most **5 probability points**.
- It cannot run on a document already in the high band.
- It cannot run on a document carrying a chat wrapper, `utm_source=`, or an unfilled
  template slot — a wrapper is stronger evidence than any style habit.

Measured cost: at the **0.65 cut-off**, human essays wrongly flagged move from **1.81% to
1.56%**; 4 of 23 amber human essays are rescued; 24 of 183 amber AI essays are described
as human instead of uncertain; recall at 0.80 is unchanged because the gate is structural.
That is a small effect, and it is reported as small.

Why this exists: formal, Latinate human prose kept landing in the amber band. A bounded
tie-breaker was the only defensible fix; a global “human discount” was tested and rejected
because it cost 5.1 points of recall for 0.5 points of false-accusation rate.

#### Formulaic structure floor

Three structural patterns are treated as structure, not style:

| Pattern | Floor | What it catches |
|---|---:|---|
| Chat wrapper in the opening lines of a ≥120-word document | `0.80` | “Certainly! Here is…” |
| Two or more `Part N` / `Section N` headers | `0.75` | Multi-part generated skeleton |
| Consecutive numbered list covering ≥30% of content lines + one repeated two-word sentence frame in ≥30% of sentences | `0.75` | “It teaches… It encourages… It promotes…” |

- It runs **after** relief.
- It can only **raise** the score.
- The raw ensemble probability is untouched and still displayed.
- The reasons are printed in the payload and the report.

Measured trigger rate: **0 of 1,600 human** essays and **16 of 1,600 AI** essays. At 0.80,
false-positive rate is unchanged and recall rises by **0.44 points**; 8 AI documents move,
0 human. The regression fixture — a 213-line numbered essay that scored 32.18% and printed
`LIKELY HUMAN` — now reaches 80.00%.

Why this exists: a repeated “It teaches / It encourages / It promotes” skeleton is a
generator habit that sentence-level stylometry reads as short-sentence learner prose. The
fix had to be structural; a larger human discount would have been the wrong tool.

### 3.7 The three bands

| Score | Label | What it means |
|---:|---|---|
| `< 0.65` | `LIKELY HUMAN` | The evidence does not support a call. **Not** a clearance certificate. |
| `0.65 – 0.80` | `MIXED / UNCERTAIN` | Contested. Some models flagged it, some did not. |
| `≥ 0.80` | `HIGH AI PROBABILITY` | The ensemble agrees with margin. Still a signal, not a finding. |

Why not the natural `0.50` cut-off? Because a false accusation against a human writer
costs more than a missed machine. The band buys precision with recall, and the price is
measured, not asserted: at 0.80 the essay ensemble catches 66.7% of AI text with 99.4%
precision and wrongly flags 0.37% of human essays; at 0.50 it catches 85.4% with 94.3%
precision and wrongly flags 5.19%.

The UI always prints the raw number beside the label. `P = 0.637` is shown as `63.7%`
and labelled `LIKELY HUMAN` — both facts on screen, because hiding the number under the
label would be the dishonest version of this feature.

**Confidence** in the payload is `2 · |p − 0.5|`: the margin above a coin flip, not a
calibrated probability of being right. At `p = 0.499` the dashboard shows `49.9%` with
`0.3%` confidence — the tool saying out loud that it cannot separate the classes for that
text. A calibrated confidence would need Platt scaling or isotonic regression fitted on
held-out data; that is not claimed.

### 3.8 Sentence and line highlights

- Essays: up to 80 sentences. Code: up to 120 line units.
- Each segment is featurised with the dense block and scored by the **logistic head**
  (not the five-model ensemble).
- A buzzword hit adds up to `0.22`.
- Sentences with fewer than 5 words are held at the document probability and marked
  neutral.
- Labels: `ai-high` ≥ 0.65, `ai-medium` ≥ 0.45, otherwise `human-safe`.

The highlight answers “where did the style stand out?”, not “which sentence did the AI
write?”. A human can write one AI-looking sentence; an AI can write one plain sentence.
The document score is the ensemble; the highlight is a local reading.

### 3.9 Evidence that is shown but never scored

| Block | What it measures | Why it is not in the score |
|---|---|---|
| **Compression / entropy** | zlib, gzip, prefix ratio, byte entropy | `zlib_ratio` AUC 0.446; length-controlled 0.320; stacked out-of-fold moves `0.9613 → 0.9636`, a rounding error |
| **Punctuation skeleton** | comma density, mark entropy, 3-mark reuse | comma density AUC 0.756 (0.748 length-controlled); the block adds no out-of-fold gain |
| **Transport characters** | zero-width, bidi, narrow spaces, soft hyphens | presence AUC 0.505; NBSP leans human (0.393); exact inventory, not authorship |
| **Adjacent-sentence drift** | cosine similarity between neighbouring sentences | max cosine AUC 0.341; the block adds no out-of-fold gain |
| **Code structure** | imports, guards, docstrings, type hints, debug residue | strongest reading 0.463; stacked out-of-fold 0.7360 vs ensemble 0.7375 |
| **Wikipedia tells** | AI vocabulary by era, copula avoidance, negative parallelism, `-ing` tails, rule of three, paste artifacts | block adds `0.0003` AUC (`0.9613 → 0.9616`); the TF-IDF vocabulary already carries the signal |
| **Invisible characters** | exact codepoint inventory with offsets and context | presence is not authorship; never scored |

Why show them at all? Because a reader asks “what about em dashes / zero-width spaces /
compression?”. The honest answer is: measured, real but small, displayed, not scored. The
UI prints the measured AUC next to the claim, so the panel cannot quietly become a
propaganda board.

---

## 4. The data

### 4.1 Sources

All training data is real public research data. Nothing is synthesised. The loader
downloads the files once, caches them in `data/raw/`, and never calls the network at
inference time.

| Raw file | Modality | Origin | Usable rows | Human | AI |
|---|---|---|---:|---:|---:|
| `train_essays.csv` | Essay | Kaggle DAIGT `train_essays.csv` (mirrored in `iamjr15/Ensemble-AI-Text-Detection`) | 1,378 | 1,375 | 3 |
| `daigt_external.csv` | Essay | DAIGT v2 `train_v2_drcat_02.csv` — PERSUADE human essays + Llama/Mistral/Falcon generations | 44,863 | 27,370 | 17,493 |
| `daigt_v4_magic.csv` | Essay | DAIGT v4 magic generations (Hugging Face `ramensoft/daigt_v4`) | 8,306 | 0 | 8,306 |
| `modern_llm_2026.csv` | Essay | 2026 benchmark (`textsightai/ai-text-detection-benchmark-2026`) — 2026 generations + public-domain / PMC / pre-2022 Wikipedia human text | 696 | 640 | 56 |
| `aig_codeset.csv` | Code | AIGCodeSet (`basakdemirok/AIGCodeSet`) — AI-written (Gemini/GPT) vs human Codeforces submissions | 7,224 | 4,455 | 2,769 |

Sum of per-file usable rows is 55,243; after exact-duplicate removal across the merged
essay frame, **53,861** essay records remain available. The class cap then selects
**16,000** (8,000 human / 8,000 AI).

URLs live in `src/config.py` (`DATASET_SOURCES`, `BENCH_2026_BASE` / `BENCH_2026_FILES`,
`AIGCODE_FILES`). `data/processed/provenance.json` copies the resolved URLs for the four
cached files; the 2026 benchmark is assembled from `BENCH_2026_BASE` + `BENCH_2026_FILES`,
so both places are part of the source record.

### 4.2 Exact counts

| Modality | Available | Trained | Train | Test | Human | AI |
|---|---:|---:|---:|---:|---:|---:|
| Essay | 53,861 | 16,000 | 12,800 | 3,200 | 8,000 | 8,000 |
| Code | 7,224 | 7,224 | 5,779 | 1,445 | 4,455 | 2,769 |

Why code is not balanced: the AI class caps out at 2,769 rows. Down-sampling the human
class to 2,769 would throw away real data; the imbalance is handled by F1-based model
selection and per-model F1 weights instead.

### 4.3 Cleaning steps

The loader is `src/data_loader.py`. It does the following, in order:

1. **Download atomically.** Temporary `.part` file, three retries, 120 s timeout, skip a
   cached file larger than 1 KB unless `--force`.
2. **Detect columns case-insensitively.** `_pick()` accepts `text` / `essay` / `content`,
   `generated` / `label` / `is_ai`, etc. A schema change fails loudly instead of silently
   reading the wrong column.
3. **Coerce labels.** ints, floats, bools and strings (`"ai"`, `"generated"`, `"human"`,
   `"real"`, …) map to `{0, 1}`; unknown labels are dropped.
4. **Normalise prose.** CRLF → LF; collapse runs of spaces/tabs to one; collapse 3+ blank
   lines to two; strip.
5. **Normalise code differently.** CRLF → LF; strip trailing whitespace; collapse 3+
   blank lines to two; **preserve leading indentation**, because indentation consistency
   is a measured feature.
6. **Filter by length.** Essay ≥ 120 characters; code ≥ 40 characters.
7. **Filter by script.** Essay must have an ASCII letter-plus-space ratio ≥ 0.80. This
   drops non-English and symbol-heavy rows; it is not a language classifier, it is a
   cheap guard.
8. **De-duplicate exact text.** `drop_duplicates(subset=["text"])`. Near-duplicates are
   not removed; that is a known limitation.
9. **Cap and shuffle.** Each class is randomly sampled to at most 8,000 rows with
   `RANDOM_STATE = 42`, then the frame is shuffled with the same seed.
10. **Write processed CSVs and provenance.** `data/processed/essays.csv`,
   `code.csv`, `provenance.json`.

What was **not** done: no synthetic rows, no text augmentation, no manual relabelling, no
machine translation, no LLM-generated training data, no web scraping at runtime.

### 4.4 What the first file teaches (a viva point)

`train_essays.csv` contains **1,375 human essays and 3 AI essays**. A pipeline trained on
that file alone learns a 99.8% “human” prior and detects nothing. That is exactly why the
loader also pulls the larger DAIGT and 2026 corpora, and why the class balance is enforced
**before** splitting. The provenance panel reports the real counts, not a cleaned-up
fiction.

### 4.5 The split

- `train_test_split(..., test_size=0.20, random_state=42, stratify=y)`.
- Essay: 12,800 train / 3,200 test.
- Code: 5,779 train / 1,445 test.
- The featurizer is fitted **only on the training split**; the test split is transformed,
  never fitted.
- There is no separate validation split. The Unit-3 experiments report on the test split;
  the ensemble weights and the policy parameters are chosen from the same split. §6.7
  states the consequence.

### 4.6 Data defects you should know before quoting a number

These are measured in `docs/turnitin-parity-guide.md` §4 and are part of the honest
record. A teacher who finds them after you claim a clean test will trust nothing else.

| Defect | Evidence | Consequence | Fix |
|---|---|---|---|
| **Prompt overlap in the essay split** | `daigt_external.csv` has only 15 distinct `prompt_name` values; the largest prompt has 5,554 rows; the processed CSV drops the prompt key | A random row split puts the same prompt in train and test. The test rows are unseen; the **prompts are not**. Essay numbers are optimistic | Carry the group key through normalisation and use a grouped split |
| **No untouched pre-LLM human set** | The pre-2022 Wikipedia, public-domain literature and PMC human docs are included in `modern_llm_2026.csv`, which is training data | Document-level false-positive rate on pre-2022 human prose cannot be measured today | Exclude those sources from training and evaluate on them |
| **Tiny 2026 generator set** | 56 AI essay rows across five generator families | Per-generator recall is a smoke test, not a recall estimate | Collect a larger modern-generator set |
| **Human class is largely learner writing** | The DAIGT/PERSUADE “human” half is mostly non-native student prose | The model may learn **register**, not authorship; formal human prose can look AI | Add a register-balanced human set |
| **Exact deduplication only** | `drop_duplicates(subset=["text"])` | Near-duplicate paraphrases can straddle the split | Add MinHash / n-gram near-duplicate removal |
| **Single split, no confidence intervals** | One 20% hold-out | A different seed moves the numbers; no CI is claimed | Repeated stratified splits or bootstrap CIs |

### 4.7 Provenance artifacts

`data/processed/provenance.json` records:

- `built_at`, `per_class_cap`;
- total available, balanced rows, human/AI counts for each modality;
- per-source rows used and per-source human/AI counts;
- the resolved raw source URLs for the cached files (the 2026 benchmark resolves from
  `BENCH_2026_BASE` + `BENCH_2026_FILES` in `src/config.py`);
- the note: “All rows are real public research data. No synthetic samples are generated.”

`GET /dataset-stats` serves the same object. The provenance page and the API cannot drift
apart without a visible mismatch.

---

## 5. Training

### 5.1 Command

```powershell
python src/train.py                 # 8,000 rows per class, full pipeline
python src/train.py --quick         # 2,000 rows per class, fast smoke run
python src/train.py --full-data     # every available row per class
python src/train.py --modality code # one modality only
```

`python src/train.py` is self-sufficient: if `data/processed/*.csv` are missing, it calls
the downloader first. Raw downloads are cached in `data/raw/`; `--force-data` rebuilds the
processed frames.

### 5.2 Stage by stage

| Stage | What happens | Where |
|---:|---|---|
| 1 | Download / cache raw corpora | `data_loader.ensure_raw_datasets()` |
| 2 | Normalise, filter, de-duplicate, balance | `data_loader.build_processed()` |
| 3 | Stratified 80/20 split | `train.train_modality()` |
| 4 | Fit dense scaler, TF-IDF vocabulary, chi² selector on **train only** | `EssayFeaturizer.fit()` / `CodeFeaturizer.fit()` |
| 5 | Build the three views: dense, TF-IDF, hybrid | `train.views_from()` |
| 6 | Fit each of the five estimators on the view it declares | `train.train_modality()` |
| 7 | Score on the test split: accuracy, precision, recall, F1, ROC-AUC, log-loss, confusion matrix, operating points | `train.score_model()` |
| 8 | Pick `best_model` by `(F1, ROC-AUC)`; compute ensemble weights from F1 | `train.train_modality()` |
| 9 | Run Unit-3 experiments: gradient descent, L1/L2 sweep, tree-depth curve | `train.gradient_descent_curve()` etc. |
| 10 | Persist featurizer, models, meta and `evaluation_report.json` | `joblib.dump`, `write_text` |

### 5.3 Hyperparameters and why

| Model | Setting | Why this value |
|---|---|---|
| Logistic Regression | `C=0.5`, `solver=lbfgs`, `max_iter=2000`, `class_weight=balanced` | A moderate L2 brake; the sweep shows test accuracy peaking around `C=10`, but `0.5` is deliberately more conservative; balanced weights stop the majority class from dominating |
| Decision Tree | `max_depth=14`, `min_samples_leaf=6`, `class_weight=balanced` | The depth curve peaks near 12; 14 is just past it with a leaf floor to stop one-document leaves; the unbounded tree hits 100% train / 84.4% test on essays — a 15.6-point overfitting gap |
| Multinomial NB | `alpha=0.35` | Smoothing; lower than the default 1.0 because the vocabulary is already chi²-filtered and the corpus is large |
| Gaussian NB | `var_smoothing=1e-9` | A small numerical floor; the Gaussian assumption is the model’s real limitation, not the smoothing |
| KNN | `n_neighbors=9`, `weights=distance`, `metric=cosine`, `algorithm=brute` | Cosine compares direction in TF-IDF space, not raw magnitude; distance weights let the closest neighbours matter more; brute is exact and fast enough at this scale |

None of these is a library default, and the pipeline card says so. They were chosen from
the Unit-3 sweeps and kept conservative; there was no nested hyperparameter search.

### 5.4 Unit 3 — optimisation and regularisation evidence

| Experiment | What it shows | Shipped run |
|---|---|---|
| **Gradient descent** (`SGDClassifier`, log loss, batch 256, lr 0.05, 30 epochs) | Train/validation loss per epoch; when more practice stops helping | Essay final validation accuracy **91.66%**; code **74.19%** |
| **L1 vs L2 sweep** (`C = 0.01 … 100`) | Test accuracy and non-zero coefficients; L1 sparsifies | Essay at `C=1`: L1 **93.13%**, L2 **92.19%**, 212 non-zero L1 coefficients; code: **72.87% / 73.56%** |
| **Tree depth sweep** (`2 … unbounded`) | The overfitting gap | Essay unbounded: **100% train / 84.38% test**, a **15.62-point** gap |

The charts in the Accuracy tab are these experiments, not decoration. The values above
are the endpoints; the shape of the curves is the evidence.

### 5.5 Artifacts written

| Artifact | Contents |
|---|---|
| `models/essay_featurizer.pkl` | Scaler + TF-IDF + chi² selector + selected names |
| `models/essay_models.pkl` | Dict of five fitted classifiers |
| `models/essay_meta.pkl` | Feature contract, class means, top selected terms, row counts |
| `models/code_featurizer.pkl`, `code_models.pkl`, `code_meta.pkl` | Same for code |
| `models/evaluation_report.json` | Everything the dashboard renders: metrics, matrices, bands, Unit-3 curves, class means, training time |
| `models/dense_ablation.json` | Feature-block ablation |
| `models/tell_measurements.json` | 21 tell signals, AUCs, relief calibration |
| `models/compression_measurements.json` | Compression / entropy readings, length control, stack |
| `models/forensic_measurements.json` | Punctuation / transport / drift readings |
| `models/code_tell_measurements.json` | Code-structure readings |
| `models/formulaic_measurements.json` | Gate trigger rates and operating-point cost |

The artifacts are plain joblib / JSON. No database, no hidden service, no pickle protocol
that only one machine can read.

### 5.6 Runtime and cost

- Full training run on the build machine: **405.6 seconds**.
- Fastest model: Gaussian NB / KNN, about `0.01 s` each; slowest: decision tree,
  `3.93 s` on essays.
- Inference (warm, one uvicorn worker, five calls): **148 ms median** for a
  1,397-character essay, **124 ms** for a 1,218-character Python file.
- No GPU. No transformer. The heavy cost is featurisation, not prediction.

### 5.7 Reproducibility

- `RANDOM_STATE = 42`, `TEST_SIZE = 0.20`, stratified split.
- All artifacts are generated from the same code path; the README’s §10 tables are
  generated by `python -m tools.render_readme_results` from the JSON artifacts.
- `python verify.py` re-loads the bundles, analyses the four demo submissions, validates
  the response contract, checks the README drift guard, and prints a pass/fail table:
  **193/193 offline**, **247/247 with the API**.
- `python -m tools.audit_docs` cross-checks the prose numbers against the artifacts:
  **74 assertions, 0 failed**.
- A code change that alters behaviour should be followed by the render/measure/verify
  sequence in README §12.

---

## 6. Results

### 6.1 Per-model results

**Essay — 16 stylometric features + chi²-selected TF-IDF, 3,200 held-out documents**

| Classifier | Representation | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| **LogReg (best F1)** | TF-IDF + scaled stylometry | 91.31% | 94.30% | 87.94% | 0.910 | 0.965 |
| Tree | TF-IDF + scaled stylometry | 86.41% | 89.02% | 83.06% | 0.859 | 0.898 |
| NB | chi²-selected TF-IDF | 88.28% | 95.54% | 80.31% | 0.873 | 0.960 |
| GNB | scaled stylometry | 78.66% | 81.38% | 74.31% | 0.777 | 0.871 |
| KNN | TF-IDF + scaled stylometry | 87.28% | 89.01% | 85.06% | 0.870 | 0.937 |

**Code — 4 line statistics + chi²-selected word/char TF-IDF, 1,445 held-out documents**

| Classifier | Representation | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| **LogReg (best F1)** | TF-IDF + scaled stylometry | 71.56% | 61.51% | 68.95% | 0.650 | 0.776 |
| Tree | TF-IDF + scaled stylometry | 65.12% | 54.61% | 53.43% | 0.540 | 0.678 |
| NB | chi²-selected TF-IDF | 71.49% | 70.52% | 44.04% | 0.542 | 0.766 |
| GNB | scaled stylometry | 63.94% | 57.14% | 23.83% | 0.336 | 0.583 |
| KNN | TF-IDF + scaled stylometry | 60.62% | 48.71% | 51.08% | 0.499 | 0.597 |

`best_model` is chosen by **held-out F1**, not accuracy, because the code classes are
imbalanced and accuracy alone rewards the majority class.

### 6.2 Ensemble operating points

**Essay ensemble**

| Cut-off | Precision | Recall | F1 | Rows flagged | Human rows wrongly flagged |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 94.27% | 85.38% | 0.896 | 45.28% | 5.19% |
| 0.65 | 97.73% | 78.12% | 0.868 | 39.97% | 1.81% |
| **0.80** | **99.44%** | **66.69%** | **0.798** | **33.53%** | **0.37%** |

**Code ensemble**

| Cut-off | Precision | Recall | F1 | Rows flagged | Human rows wrongly flagged |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 62.50% | 55.96% | 0.590 | 34.33% | 20.88% |
| 0.65 | 85.35% | 30.51% | 0.450 | 13.70% | 3.25% |
| **0.80** | **97.73%** | **15.52%** | **0.268** | **6.09%** | **0.22%** |

The band is a policy. Moving from 0.50 to 0.80 cuts false accusations against human
essays from 5.19% to 0.37%, and costs 18.7 points of recall. That is the trade the tool
was built to make. For code, the same policy means the detector is a **screening** signal:
it will not accuse a student wrongly often, and it will miss most machine-written code.

### 6.3 The trade, in one paragraph

A detector can be tuned to catch more AI text or to accuse fewer humans. This project
chose the second. At 0.80, 99.4% of the essays it flags are AI-written, and 0.37% of human
essays are flagged. The price is that 33.3% of AI essays are missed. That is not a bug to
hide; it is the measured cost of a conservative policy, and it is printed next to the
score.

### 6.4 What the ensemble actually buys

At the **same 0.80 line**, on 3,200 held-out essays:

| System | Human essays wrongly flagged | AI essays caught (recall) | Precision |
|---|---:|---:|---:|
| Decision Tree alone | 6.00% | 78.06% | 92.86% |
| LogReg alone (best single) | 0.94% | 70.75% | 98.69% |
| **Five-model weighted average** | **0.37%** | 66.69% | **99.44%** |

The ensemble cuts false accusations by about **2.5×** compared with the best single model
(0.94% → 0.37%) and gives up about **4 points of recall** (70.75% → 66.69%). That is the
benefit: not higher accuracy, fewer false accusations.

The honest counterpoint: the ensemble’s overall accuracy is **not** higher than LogReg’s
91.31%. If your only metric is “how many documents were classified correctly at 0.50”,
one model is enough. The ensemble is a product decision about which mistake is worse.

### 6.5 Ablations — why the extra evidence is not in the model

| Block | Best reading | Stacked out-of-fold AUC | Decision |
|---|---|---|---|
| Dense base (8 features) | — | 0.8905 (5-fold CV) | Baseline |
| + linguistic block (16) | — | 0.9080 | **Kept** — largest gain from hand measurements |
| + tell densities (24) | — | 0.8964 | **Rejected** — inside one SD; the TF-IDF vocabulary already carries it |
| + all (32) | — | 0.9110 | Redundant with the kept block |
| Compression | `zlib_ratio` 0.446 (0.320 length-controlled) | 0.9636 vs 0.9613 | **Displayed, not scored** — rounding error |
| Forensics | comma density 0.756 (0.748 controlled) | 0.9604 vs 0.9613 | **Displayed, not scored** — no gain |
| Code tells | import count 0.463 | 0.7360 vs 0.7375 | **Displayed, not scored** — no gain |
| Wikipedia tells | `human:qualifiers` 0.344 | 0.9616 vs 0.9613 | **Displayed; only human-side relief is allowed to move the score, capped** |
| Formulaic gate | 0/1,600 human, 16/1,600 AI | Not a ranking model | **Kept as a structural floor** — measured trigger rate |

The pattern is the project’s discipline: a signal is measured first, then either kept
because it clears the noise or shown as evidence without being scored. Nothing is added
because it sounds impressive.

### 6.6 Two worked examples

**A human essay in the amber band (464 words, strongest human-side signal, no cherry-picking):**

```
raw ensemble score                     67.74 %
human families found                   qualifiers ×1, wordy ×1
                                       → 0.435 hits per 100 words
boost                                  min(1, 0.435 / 2.0) = 0.217
relative term                          67.74 × (1 − 0.40 × 0.217) = 61.85 %
absolute term                          67.74 − 5.00 = 62.74 %   ← binding
final                                  62.74 % → LIKELY HUMAN
raw still on screen                    67.74 % (model_probability)
```

**The reported 213-line numbered essay:**

```
before  32.18 %  → LIKELY HUMAN
gate    chatbot_preamble, part_headers, numbered_list, repeated_starters
after   80.00 %  → HIGH AI PROBABILITY
raw     still below 0.50 in the payload
```

The second example is why the formulaic floor exists. The essay’s repeated
“It teaches / It encourages / It promotes” skeleton was read by sentence-level stylometry
as short-sentence learner prose. The fix was structural, and it fires on **0 of 1,600**
human held-out essays.

### 6.7 What the numbers do not mean

| Misreading | Correction |
|---|---|
| “91.3% accurate means 91.3% of accused students are guilty” | No. Accuracy is on a balanced research split, not on a real submission population. The base rate of misconduct is unknown and not modelled |
| “0.37% false-positive rate means 0.37% in my class” | No. That rate is on this corpus and this split, with prompt overlap. It is not a guarantee for another genre, language or model |
| “The test set was never seen” | The five classifiers never fitted on it. The ensemble weights, the relief setting, the floor and `best_model` were chosen using its metrics. It is a validation set for those choices, not a pristine test |
| “The score is a calibrated probability” | No. It is a weighted average of model scores. `confidence = 2|p−0.5|` is a margin, not a calibrated probability |
| “A high score proves AI” | No. It is evidence that the style matches the training corpus. The report says so |
| “The ensemble is more accurate” | No. It is more conservative. Its accuracy is not higher than the best single model |

---

## 7. Why five models — the answer a teacher wants

### 7.1 The one-model problem

Every classifier has a bias. A linear model draws one boundary; a tree draws axis-aligned
boxes; Naive Bayes assumes features are independent; KNN trusts the local neighbourhood.
On a hard, noisy boundary like “human vs AI writing”, each of them is confidently wrong in
a different region.

The dataset makes this concrete. On the same held-out essays at the 0.80 line:

- the tree wrongly flags **6.00%** of human essays;
- LogReg wrongly flags **0.94%**;
- the five-model average wrongly flags **0.37%**.

No single model is best at both “catch AI” and “do not accuse humans”. The tree catches
more AI and accuses far more humans. LogReg is the best single compromise. The average is
calmer than either.

### 7.2 Five different inductive biases

| Model | Inductive bias | What it is good at | What it gets wrong |
|---|---|---|---|
| **Logistic Regression** | a global linear boundary in a high-dimensional space | stable, well-calibrated-ish scores; additive evidence | misses interactions; formal human prose can cross the boundary |
| **Decision Tree** | recursive axis-aligned splits | non-linear rules; human-readable paths | high variance; memorises; overconfident on unusual text |
| **Multinomial NB** | conditional independence over word counts | fast, strong vocabulary signal | double-counts correlated words; overconfident |
| **Gaussian NB** | each dense feature is a bell curve per class | smooth, different bias; works on 16 measurements | the Gaussian assumption is false for counts and ratios |
| **KNN** | local similarity in cosine space | captures clusters and exceptions | sensitive to high dimension; a few neighbours can swing the vote |

The five are deliberately not the same model with different seeds. They read three views:
hybrid, TF-IDF and dense. That is why their errors are not perfectly correlated.

### 7.3 The measured payoff

The payoff is not “higher accuracy”. It is **fewer false accusations at the same policy
line**. The table in §6.4 is the whole argument:

- tree: 6.00% human false flags;
- best single: 0.94%;
- ensemble: 0.37%.

The cost is 4 points of recall and a more complex explanation. The project accepts that
cost because the product is a triage tool for teachers, and a false accusation is the
expensive mistake.

### 7.4 Why not simply ship the best model?

Because “best” depends on the metric. LogReg has the best F1 on essays (0.910) and code
(0.650), but at the 0.80 band its human false-positive rate is 0.94%, more than twice the
ensemble’s 0.37%. If the only goal were raw accuracy, LogReg alone would be defensible and
simpler. The ensemble exists because the goal is **precision at a conservative band**, not
accuracy at 0.50.

Shipping five models also makes the disagreement visible. A teacher can see that four
models say “uncertain” and one says “AI”, instead of receiving a single oracle. That is a
product feature, not just a modelling choice.

### 7.5 Why not SVM, MLP, or a transformer?

This build does not ship SVM or MLP. The website does not claim them. An earlier version
had PCA, TruncatedSVD, K-Means, an MLP and an RBF SVM; all were removed for measured
reasons:

| Removed | Why |
|---|---|
| PCA / TruncatedSVD | Nothing needed a projection; the models read the sparse or scaled view directly. A projection only made the pipeline harder to explain |
| K-Means + scatter plot | Described the corpus, not the submission; the one panel that could not change a decision |
| MLP | Fourth-best on this corpus and the slowest thing in the pipeline |
| RBF SVM | The largest cost in the run (~150 s of a 640 s build) for a model that was third on F1 and needed an extra wrapper for calibrated probabilities |
| `ast` parsing | Broke on non-Python languages and invalid code; the features were largely recoverable from line statistics |

Could a transformer do better? Likely on paraphrase robustness and code semantics. It would
also add a GPU dependency, a model download, a much larger artifact, a harder explanation,
and a calibration problem. The project’s constraint is a local, inspectable, dependency-light
build. A transformer is a reasonable next step, not a drop-in upgrade.

### 7.6 When would you revisit the five-model choice?

- If a grouped prompt split shows the ensemble’s FPR advantage disappears.
- If a single model matches the ensemble’s FPR at the same recall on a **clean** split.
- If inference cost matters more than false accusations.
- If a calibrated transformer head beats the ensemble on a shared benchmark.

Until one of those is measured, five models is a defensible choice, not a decoration.

---

## 8. Accuracy claims — what is right, what is wrong, what is unknown

### 8.1 Claim table

| Claim | Status | Evidence |
|---|---|---|
| “The best single essay model reaches 91.31% accuracy on a 3,200-document held-out split” | **Defensible** | `evaluation_report.json` → `essay.models[logreg]` |
| “At the 0.80 band, the essay ensemble catches 66.69% of AI essays with 99.44% precision” | **Defensible** | `essay.decision_policy.ensemble_operating_points` |
| “At the 0.80 band, 0.37% of human essays are wrongly flagged” | **Defensible on this split**, optimistic because of prompt overlap | same artifact; `docs/turnitin-parity-guide.md` §4.2 |
| “The ensemble reduces human false flags versus the best single model” | **Measured on this split** | §6.4 |
| “The ensemble is more accurate than one model” | **Not claimed** | Its accuracy is not higher |
| “The score is a calibrated probability” | **Not claimed** | No Platt/isotonic calibration |
| “It detects AI text in any genre” | **Not claimed** | Domain shift; trained on essays and Codeforces code |
| “It detects paraphrased / humanized AI text” | **Not claimed** | No paraphrase corpus; known failure mode |
| “It matches Turnitin / GPTZero” | **Not measurable** | No shared benchmark, no access to their models |
| “0.5% document-level FPR on pre-2022 human writing” | **Not measurable today** | Those documents are inside training |
| “A high score proves misconduct” | **Never claimed** | The report’s footer says the opposite |
| “The code detector is strong” | **Not claimed** | At 0.80 it catches 15.5% of AI code; screening only |

### 8.2 What would falsify the project

A good claim is one you can imagine losing. These would:

1. A **grouped prompt split** that drops the ensemble’s FPR advantage over LogReg.
2. A **clean pre-2022 human set** on which the false-positive rate is materially higher
   than 0.37%.
3. A **paraphrase/humanizer set** on which recall collapses to near zero.
4. A **different seed / repeated split** on which the band ordering is unstable.
5. A **single model** that matches the ensemble’s FPR at the same recall on a clean split.
6. A **calibration test** showing the score is badly miscalibrated across the range.

None of these has been run to completion. That is the honest state of the evidence:
strong on the measured split, unproven outside it.

### 8.3 How to report a number responsibly

A number without its conditions is a marketing claim. Use this shape:

> “On 3,200 held-out essays from the DAIGT/PERSUADE-style corpus, with a row-level split
> (prompts overlap), the five-model ensemble at the 0.80 band caught 66.7% of AI essays
> with 99.4% precision and wrongly flagged 0.37% of human essays.”

That sentence is longer than “99% accurate”, and it is the only one that survives a
follow-up question.

---

## 9. Why this and not another detector on the internet

### 9.1 Three families of tools

| Family | Examples | How it usually works | What you can verify |
|---|---|---|---|
| **Commercial detectors** | Turnitin, GPTZero, Originality.ai, Copyleaks | Vendor-hosted model, often a classifier plus corpus/reference matching; thresholds and training data are not public | Only the vendor’s published claims and your own trials |
| **Open-source demos** | GitHub/Hugging Face notebooks | Often one model, a small or toy dataset, no held-out report, no calibration | The code, if you read it; rarely a reproducible FPR |
| **This project** | VeriGuard AI | Five classical models, public corpora, published artifacts, local execution, per-sentence evidence | Code, data provenance, metrics, ablations, 193/247 checks |

The comparison is not “who has the biggest model”. It is “what can you verify?”.

### 9.2 What is genuinely different here

1. **Everything runs locally.** No third-party AI API. The text is not sent to OpenAI,
   Anthropic, Google or a detection vendor. In this setup it stays on `127.0.0.1`.
2. **The ensemble is inspectable.** All five probabilities, their weights, their held-out
   metrics and their disagreements are on screen.
3. **The evidence is separated from the vote.** Compression, punctuation, invisible
   characters, code structure and Wikipedia tells are displayed with measured AUCs and
   explicitly **not** fed to the model.
4. **The policy is measured.** The 0.65/0.80 bands, the relief cap and the formulaic floor
   all have a cost table; the cost is printed, not hidden.
5. **The tool refuses.** Prose under 30 words is refused rather than scored. A document
   with a chat wrapper gets no human-side relief. A code file under 40 characters is not
   analysed.
6. **The reports are artifacts.** `.txt` and `.csv` carry the raw score, the adjusted
   score, the reasons and the fingerprint — not just a badge.
7. **The build is reproducible.** Seeded split, pinned scikit-learn, JSON artifacts,
   `verify.py` and `audit_docs.py`.
8. **The frontend is dependency-free.** No framework, no CDN, self-hosted fonts, no
   tracking, no build step.

### 9.3 What is **not** better

Being honest about this is more convincing than a feature list:

- **Raw accuracy vs commercial tools is unknown.** They may use larger models and larger
  corpora. There is no shared benchmark, so “we beat X” would be invented.
- **Paraphrase/humanizer robustness is likely worse.** A classical stylometry model is
  exactly what a rewrite tool is designed to defeat.
- **Code detection is weak.** 15.5% recall at the 0.80 band is a screening signal, not a
  code-integrity system. CodeBERT/GraphCodeBERT or execution traces would be the next
  step.
- **Genre coverage is narrow.** PERSUADE-style essays and Codeforces-style code. Legal
  text, lab reports and enterprise Java will drift.
- **No institutional integration.** No LMS plugin, no roster, no case management. It is a
  checker and a report, not a platform.

### 9.4 Comparison table

| Dimension | VeriGuard AI | Typical commercial detector | Typical open-source demo |
|---|---|---|---|
| Runs locally | **Yes** | No (vendor cloud) | Sometimes |
| Model disclosed | **Five named classical models** | Usually not | Sometimes |
| Per-model votes | **Yes** | Rarely | Rarely |
| Per-sentence evidence | **Yes** | Sometimes | Rarely |
| Published held-out FPR | **Yes, with caveats** | Marketing numbers, methodology not public | Rarely |
| Corpus/reference matching | No | Often | No |
| Code detection | **Yes (weak, honest)** | Some products | Rare |
| Paraphrase robustness | Weak, stated | Likely better, unverified | Varies |
| Cost | **Free / local** | Subscription | Free |
| Audit trail | **Code + artifacts + checks** | Vendor-dependent | Code only |

“Likely better” in the paraphrase row is an expectation, not a measurement. The guide
marks it that way on purpose.

### 9.5 The positioning sentence

> Other tools ask you to trust a score. This one shows you the five votes, the measurements,
> the measured error rates, and the commands that regenerate every number — and then tells
> you not to treat the score as proof.

That is the differentiator. It is not accuracy supremacy; it is auditability and
conservatism.

---

## 10. Teacher questions — 100 answers

The answers are short on purpose. Each one gives the claim, the number, and the limit.

### A. Project basics

**1. What is this project in one line?**
A local AI-text detector for essays and code that combines five classifiers, shows its
evidence, and reports a conservative band instead of a verdict.

**2. What does the model actually do?**
It estimates how closely the **style** of a text matches AI-generated writing in its
training corpus. It does not read meaning, check facts, or compare with the web.

**3. Is it a plagiarism checker?**
No. Plagiarism compares text with sources. This compares writing style with labelled
examples. A plagiarised human essay can score low; an original AI essay can score high.

**4. Does a high score prove the student used AI?**
No. It is a probabilistic signal from a model trained on a specific corpus. The report
says “a score is a clue, not proof” on every page and in every export.

**5. Why did you build it?**
To cover the four syllabus units end to end — binary classification, feature selection,
optimisation/regularisation, and a comparison of classifier families — and to build the
honest version of a detector: measured error rates, visible evidence, explicit refusals.

**6. Which syllabus units does it cover?**
Unit 1: binary classification (`0 = human`, `1 = AI`). Unit 2: `StandardScaler` +
`SelectKBest(chi2)` over sparse TF-IDF. Unit 3: gradient descent, L1/L2 sweep, tree-depth
overfitting curve. Unit 4: Logistic Regression, Decision Tree, Naive Bayes, KNN — with
Naive Bayes shown in Multinomial and Gaussian form.

**7. What is the stack?**
Python 3.10+ (built on 3.14.4), scikit-learn 1.9.1, NumPy, pandas, SciPy, FastAPI,
joblib; hand-written HTML/CSS/JS with no framework and no build step.

**8. Why no deep learning?**
The corpus is moderate, the task is explainability-heavy, and the deployment target is a
local machine with no GPU. A transformer would likely improve paraphrase robustness and
code semantics, but it would add a model download, a GPU dependency and a calibration
problem. That is a deliberate trade, not a claim that classical models are better.

**9. What is the main contribution?**
Not a new algorithm. A complete, reproducible pipeline where every claim has an artifact
and every correction has a measured cost — plus a UI that shows the disagreement instead
of hiding it.

**10. What would you do with one more month?**
A grouped prompt split, a clean pre-2022 human hold-out, a paraphrase corpus, then a
small transformer head for code and paraphrase. In that order: measurement before model.

### B. Data

**11. Where did the training data come from?**
Four public essay sources (Kaggle DAIGT `train_essays.csv`, DAIGT v2 external, DAIGT v4
magic generations, the 2026 benchmark) and one code source (AIGCodeSet). URLs are in
`src/config.py` and `data/processed/provenance.json`.

**12. How many rows?**
53,861 usable essay records → balanced to 16,000 (8,000 / 8,000); 7,224 code records
(4,455 human / 2,769 AI). Split: 12,800 / 3,200 essays, 5,779 / 1,445 code.

**13. Why only 16,000 essays when 53,861 are available?**
The default cap is 8,000 per class: enough to fit the models, small enough to fit in RAM
on an 8 GB machine. `--full-data` uses every available row. The cap is a resource
decision, not a claim that more data would not help.

**14. Why balance the classes?**
The raw corpus is overwhelmingly human. Without balancing, a majority-class classifier
scores above 95% accuracy while detecting almost nothing. Balanced training forces the
model to learn both classes.

**15. What cleaning did you do?**
Line-ending normalisation, whitespace collapse for prose, trailing-whitespace removal for
code (indentation preserved), minimum length, ASCII-ratio filter for essays, exact
de-duplication, label coercion, per-class cap, seeded shuffle. Exact steps in §4.3.

**16. Did you generate synthetic data?**
No. No synthetic rows, no augmentation, no machine translation, no LLM-generated training
text. `provenance.json` says so explicitly.

**17. How did you label the data?**
From the source datasets’ own labels, coerced to `{0, 1}`. No manual relabelling. The
source labels are the weakest link, and they are reported as such.

**18. What is DAIGT / PERSUADE?**
DAIGT is the Kaggle “Detect AI Generated Text” research corpus; its human half is largely
PERSUADE student essays, and its AI half contains generations from several models. It is
real research data, not a toy set.

**19. What is AIGCodeSet?**
A public dataset of AI-written code (Gemini/GPT) versus human Codeforces submissions. The
human class is competitive-programming code: terse, idiomatic, and hard to separate from
machine output.

**20. What is the biggest data weakness?**
Prompt overlap: the essay split is row-level, but the same prompt appears in train and
test (15 prompt names; the largest has 5,554 rows). The test rows are unseen; the prompts
are not. That makes the essay numbers optimistic. The fix is a grouped split.

**21. Is the test set truly unseen?**
The five classifiers never fit on the test rows. But the ensemble weights, the human-relief
setting, the formulaic floor and `best_model` were chosen using the test metrics. So it is
a validation set for those choices, not a pristine test. This is stated in §6.7.

**22. Why does `train_essays.csv` matter in a viva?**
It has only 3 AI essays out of 1,378. Training on it alone produces a 99.8% human prior
and a useless detector. It is the reason the pipeline pulls larger corpora and balances
before splitting.

**23. Can you publish the training data?**
Not all of it. The merge contains third-party files with conflicting or missing
redistribution rights. A smaller, licence-audited release was published separately; the
details are in README §15. A smaller honest release beats a bigger one with a false
licence.

**24. Does it work on Hindi or other languages?**
No. Essay rows are filtered to an ASCII-letter ratio ≥ 0.80, and the features are
English-centric (syllables, function words, Flesch). A non-English text should be refused
or treated as out of scope, not scored.

### C. Features

**25. What is a feature?**
A number computed from the text. “Average sentence length” is a feature; “the argument is
weak” is not.

**26. What are the 16 essay features?**
Sentence count, average sentence length, burstiness, type-token ratio, hapax ratio, average
word length, punctuation density, AI-buzzword score, syllables per word, polysyllable
ratio, Flesch reading ease, function-word ratio, pronoun ratio, auxiliary ratio,
coordinating-conjunction ratio, preposition ratio.

**27. Why these features?**
The first eight are standard stylometry. The last eight come from the feature families
Georgiou (2025) found significant, recomputed on 16,000 essays. The dense-block ablation
shows the linguistic block is the largest gain available from hand measurements
(0.8905 → 0.9080).

**28. What is TF-IDF?**
Term frequency × inverse document frequency. A word scores high when it is frequent in
this document and rare across the corpus. It turns vocabulary into a weighted vector.

**29. Why chi-square?**
`SelectKBest(chi2)` keeps the terms whose distribution differs most between human and AI
documents. It removes rare-word noise, cuts memory, and makes every model faster. Essay:
3,000 → 400 terms. Code: ~5,500 → 1,200.

**30. What is an n-gram?**
A contiguous sequence of `n` tokens. Essays use 1–3 word grams; code uses 1–2 word grams
plus 2–5 character grams inside word boundaries.

**31. What are the 4 code features?**
Comment-to-code ratio, average line length, blank-line ratio, indentation consistency.
The step is inferred from the file, so two-space JavaScript is not punished.

**32. Why no AST parsing?**
It broke on every non-Python language and on invalid code, and its features were largely
recoverable from line statistics. Dropping 21 AST features cost a little F1 and removed a
heavy, fragile dependency. The detector now measures Java and C++ with the same code path.

**33. Why standardise the dense block?**
Without scaling, a count in the hundreds would outvote a ratio between 0 and 1. The scaler
is fitted on train only and shipped inside the featurizer.

**34. Why 400 essay terms and 1,200 code terms?**
Chi-square selection: enough to carry vocabulary, few enough to avoid rare-word noise and
memory blow-up. The numbers came from the pipeline, not from a round-number preference.

**35. What does the model not see?**
Meaning, facts, citations, argument quality, grammar, plagiarism, document metadata, and
the writing process. It sees style only.

**36. Why aren’t the Wikipedia tells features?**
The ablation says the block adds `0.0003` AUC (`0.9613 → 0.9616`), inside the noise. The
TF-IDF vocabulary already carries the signal. They are displayed as counted evidence, not
fed to the model — except the bounded human-side relief.

### D. Models

**37. Why five models?**
Four required families (linear, tree, Bayes, instance-based), with Naive Bayes in
Multinomial and Gaussian form because their assumptions differ. Five models also disagree
in useful ways, and the average is more conservative than any single one.

**38. What does each model assume?**
LogReg: a linear boundary. Tree: axis-aligned recursive splits. Multinomial NB:
conditionally independent word counts. Gaussian NB: each dense feature is Gaussian within
a class. KNN: similar texts have similar labels in cosine space.

**39. Which model is best?**
LogReg, on both modalities: essay accuracy 91.31%, F1 0.910; code accuracy 71.56%, F1
0.650. But “best F1” is not the same as “best at the 0.80 band”; that is why the ensemble
exists.

**40. Why two Naive Bayes models?**
Multinomial NB reads word counts (TF-IDF); Gaussian NB reads continuous measurements
(dense). They make opposite likelihood assumptions, so the comparison is instructive and
their errors differ.

**41. Why KNN with cosine?**
TF-IDF vectors care about direction, not magnitude. Cosine distance compares the mix of
words rather than the document length. `k=9` and distance weights smooth the local vote.

**42. Why tree depth 14 and min leaf 6?**
The depth curve peaks near 12; 14 is just past it. The leaf floor stops a leaf from
containing a single document. The unbounded tree reaches 100% train / 84.4% test — the
overfitting gap the chart shows.

**43. Why LogReg `C=0.5`?**
A moderate L2 brake. The sweep peaks near `C=10`, but the shipped value is deliberately
more conservative. It is not a library default.

**44. Why NB `alpha=0.35`?**
Smoothing. Lower than the default 1.0 because the vocabulary is already chi²-filtered and
the corpus is large.

**45. How are the votes weighted?**
`w_i = max(0.05, F1_i)`, then `p = Σ w_i p_i / Σ w_i`. The floor stops a weak model from
being silenced; the normalisation keeps the score in `[0, 1]`.

**46. Why F1 and not accuracy?**
Code is imbalanced (4,455 human / 2,769 AI); accuracy rewards the majority class. F1
balances precision and recall. For essays the classes are balanced, but F1 is still the
more honest single-number weight.

**47. Do the models read the same features?**
No. LogReg, Tree and KNN read the hybrid view; Multinomial NB reads TF-IDF; Gaussian NB
reads the scaled dense block. That is deliberate: each model reads a representation whose
assumptions it satisfies.

**48. What is the ensemble’s weakness?**
Its errors are correlated when the text is genuinely ambiguous; the weights are fitted on
the same split that reports the score; and the average is not calibrated. It is more
conservative, not magically smarter.

**49. Why not SVM or MLP?**
They were tried and removed. The RBF SVM was the slowest model and third on F1; the MLP was
fourth-best and the slowest thing in the pipeline. Neither earned its dependency. The site
does not claim them.

**50. Could a transformer do better?**
Likely on paraphrase and code semantics. It would also add a GPU dependency, a model
download, a larger artifact, a harder explanation and a calibration problem. It is the
right next experiment, not a free upgrade.

### E. Training and evaluation

**51. How did you train it?**
Download → normalise/filter/dedupe/balance → stratified 80/20 split → fit scaler, TF-IDF
and chi² on train → fit five models → score on test → compute F1 weights → run Unit-3
experiments → write artifacts. §5.2 has the full table.

**52. What split did you use?**
80/20, stratified, `RANDOM_STATE=42`. Essay 12,800/3,200; code 5,779/1,445.

**53. What is a held-out set?**
Documents not used to fit the model. They are used once to estimate performance. In this
build, the same split also supplies the ensemble weights and policy choices, so it is not
a pristine test for those.

**54. What metrics did you report?**
Accuracy, precision, recall, F1, ROC-AUC, log-loss, confusion matrix, and precision/recall
at 0.50, 0.65 and 0.80. Plus the human false-positive rate at each band.

**55. What is accuracy?**
Correct predictions ÷ all predictions. It is easy to read and easy to mislead with when
the classes are imbalanced.

**56. What is precision?**
Of the documents the tool flagged as AI, the share that really are AI. At 0.80, essay
precision is 99.44%.

**57. What is recall?**
Of the AI documents, the share the tool caught. At 0.80, essay recall is 66.69%.

**58. What is F1?**
The harmonic mean of precision and recall. It punishes a model that is good at one and bad
at the other, which is why it is the model-selection metric.

**59. What is ROC-AUC?**
The probability that a randomly chosen AI document scores higher than a randomly chosen
human document. 0.965 for the best essay model, 0.776 for the best code model. It measures
ranking, not calibration.

**60. Why the 65/80 bands?**
A policy choice: a false accusation costs more than a missed flag. The cost is measured:
essay human false positives 5.19% at 0.50 → 0.37% at 0.80, recall 85.38% → 66.69%.

**61. What is the “confidence” number?**
`2 · |p − 0.5|` — the margin above a coin flip. It is not a calibrated probability of
being right. At `p = 0.499`, the confidence is 0.3%.

**62. What are the two corrections?**
Human-side relief (bounded discount, below 0.80, no paste artifacts, max 5 points) and the
formulaic floor (0.80 for a chat wrapper; 0.75 for Part headers or a numbered list plus
repeated starters; only raises). Both are printed in the report.

**63. How do you prevent overfitting?**
Regularisation (`C=0.5`), a depth cap and leaf floor on the tree, smoothing on the Bayes
heads, chi² feature selection, and a held-out split. The Unit-3 charts show the gap
between train and test.

**64. What is regularisation?**
A penalty on model complexity. L2 shrinks coefficients; L1 can drive them to zero. `C` is
the inverse penalty strength: smaller `C` = stronger brake.

**65. What did Unit 3 show?**
Gradient descent converges and then flattens (essay final validation accuracy 91.66%);
test accuracy peaks in the middle of the `C` sweep (essay L1 93.13%, L2 92.19% at `C=1`);
an unbounded tree reaches 100% train / 84.38% test — a 15.62-point overfitting gap.

**66. How long did training take?**
405.6 seconds for the full run on the build machine, including both modalities, the
featurisation and the Unit-3 experiments. Inference is about 148 ms for an essay and
124 ms for code.

**67. Is it reproducible?**
Yes: seeded split, pinned scikit-learn, plain joblib artifacts, JSON report, `verify.py`
and `audit_docs.py`. The caveat is that a different scikit-learn minor version can change
pickle loading and scores, which is why the version is pinned.

**68. How many checks?**
193 offline, 247 with the live API. `python -m tools.audit_docs` adds 74 prose-vs-artifact
assertions.

**69. Why not 99% accuracy?**
Because the data is real and hard. PERSUADE student essays and current LLM output overlap
in style; Codeforces human code is already terse and templated. A 99% number on this task
usually means leakage, a toy split, or a different task.

**70. Is the code model bad?**
It is weak as a detector and honest about it: 71.56% accuracy for the best single model,
15.52% recall at the 0.80 band. It is a screening signal. CodeBERT/GraphCodeBERT or
execution traces would be the next step; four line statistics plus TF-IDF is a thin
representation.

### F. Website and engineering

**71. What are the four tabs?**
Sentences (per-sentence highlights), Model votes (five models + measurements + evidence),
Accuracy (metrics + Unit-3 charts + pipeline), How it works (three-step explanation).

**72. Why show all five models instead of one score?**
Because disagreement is information. A user can see whether the ensemble is unanimous or
split, and a teacher can ask “which model drove this?” instead of trusting an oracle.

**73. Why show the raw score as well as the adjusted one?**
Because a correction the reader cannot see is indistinguishable from a bug. The payload
carries `model_probability`, `pre_override_probability` and `ai_probability`.

**74. Why show evidence that is not scored?**
Because readers ask about compression, em dashes and invisible characters. Each block has a
measured AUC and an explicit “not scored” label. Showing it with the measurement is more
honest than hiding it or pretending it is a feature.

**75. Why four themes?**
Comfort and accessibility. The themes are complete material systems, not a hue slider;
the choice persists and respects the OS preference. The layout stays stable so the numbers
stay comparable.

**76. Why self-hosted fonts and no CDN?**
Privacy, offline capability and consistent rendering. A CDN request is a third-party
request; the project’s claim is no third-party AI, and no third-party asset request is
cleaner.

**77. What happens if the server is down?**
The UI switches to an offline heuristic engine, the status pill says offline, the consensus
panel says the Python ensemble is unavailable, and PDF/DOCX uploads are refused. The
offline code path is close to noise and says so.

**78. How are sentences highlighted?**
The logistic head over the 16 dense features scores each sentence; a buzzword hit can add
up to 0.22; sentences under 5 words are held at the document probability. It is style
evidence, not the ensemble’s vote.

**79. Why refuse text under 30 words?**
Below 30 words, one or two clauses decide every feature and the router is guessing. A
confident-looking number with no evidence is worse than a refusal. An explicit code mode
can still pass a short snippet.

**80. What formats are supported?**
`.txt .md .pdf .docx .py .java .cpp .c .js .ts .csv .json` in the UI; the parser also
handles `.rtf`, `.log` and several other source extensions. PDF uses `pypdf`; DOCX uses the
standard library.

**81. What is the fingerprint?**
SHA-256 of the exact checked text. It proves the bytes you reviewed are the bytes that were
scored. It does not prove authorship.

**82. Is the text private?**
In this local setup, yes: it goes to `127.0.0.1`, not to a third-party AI. If you deploy the
app publicly, the text goes to that server. The “no third-party AI” claim still holds; the
“never leaves the machine” claim is local-only.

**83. Why no React/Vue?**
The UI is small enough to be hand-written, and a reviewer can read it without a build step.
No bundler, no supply chain, no framework upgrade cycle. The trade is more manual DOM code.

**84. What about accessibility?**
Skip link, ARIA tablist/radiogroups, keyboard navigation, focus states, `prefers-reduced-motion`,
contrast measured at ≥5.47:1 on the new styles across four themes, and no horizontal
overflow from 320 to 1920 px.

### G. Honesty, ethics and comparison

**85. What about false positives?**
They are the reason for the 0.80 band. On this split, 0.37% of human essays are flagged at
0.80, versus 5.19% at 0.50. The number is not a guarantee for another population, and the
tool says “clue, not proof”.

**86. What about paraphrasing or humanizers?**
A known failure mode for this class of detector. Rewriting AI text through a second model
changes the surface style the model reads. No paraphrase corpus was built, so the tool does
not claim robustness. The README lists this as a limitation.

**87. What about non-native writers?**
The human half of the corpus is largely non-native learner writing, so the model may learn
register as much as authorship. Formal, Latinate human prose can look AI-shaped. That is a
property of stylometry, not a tuning bug, and it is why the band and the relief exist.

**88. Can it be used to punish a student?**
No. The intended use is triage for human review: look at draft history, talk to the writer,
check the process. The report footer says this explicitly.

**89. How does it compare with Turnitin?**
Different tool, different corpus, no shared benchmark. Turnitin has a much larger corpus
and a closed model; this project has five transparent models and published error rates.
“Matches Turnitin” is not measurable here, so it is not claimed.

**90. How does it compare with GPTZero?**
Same answer: no shared benchmark, no access to their model. The comparison that can be made
is about auditability — this project publishes its code, artifacts and ablations; most
commercial detectors do not.

**91. What is special about this project?**
Auditability, not supremacy: local execution, five visible models, per-sentence evidence,
measured corrections, explicit refusals, and commands that regenerate every number.

**92. What would you improve first?**
A grouped prompt split, then a clean pre-2022 human hold-out, then a paraphrase corpus. The
first two change what the current numbers mean; the third changes what the tool can claim.
Only after those would a transformer head make sense.

**93. What if a human writes like AI?**
The score can be high. That is a false positive caused by register, and it is why the tool
is conservative and why the report recommends human review. No stylometric detector can
fully separate “formal human” from “AI”.

**94. What if an AI writes plainly?**
The score can be low. The model learns the style distribution of its training generators;
a deliberately plain model output can fall below the band. That is a false negative, and it
is a known limit.

**95. What is the biggest threat to validity?**
Prompt overlap in the essay split, followed by domain shift and paraphrase. The first makes
the current numbers optimistic; the second and third make them non-transferable without
new measurement.

**96. Can I fool it?**
Yes: paraphrase, translate, shorten below 30 words, or write in a formal human register.
The tool is a triage signal, not an adversarial defence. Saying this is part of using it
responsibly.

**97. Why not just ask ChatGPT whether it wrote the text?**
A model’s self-report is not a measurement. It can be wrong, inconsistent, or sycophantic,
and there is no held-out error rate. This project’s claim is narrower but measurable.

**98. If I retrain with a different seed, will the numbers change?**
Yes. One 20% split is a sample; a different seed moves the metrics, especially on code.
No confidence interval is claimed. Repeated splits or bootstrap CIs are the fix.

**99. Why does the site say “chance this was AI-written” if it is not calibrated?**
It is plain-language shorthand for the ensemble score. The raw number and the bands are on
screen, and §3.7 explains that the number is not a calibrated probability. A stricter label
would be “ensemble AI score”, which is less readable for a first-time user.

**100. Is the project finished?**
The application is complete and verified. The measurement is not final: a grouped split, a
pre-2022 hold-out and a paraphrase set are the next honest steps. “Finished” in this field
usually means “stopped measuring”.

---

## 11. Viva scripts (Hinglish)

### 11.1 60-second answer

> Sir, VeriGuard AI ek local AI-text detector hai — essay aur code dono ke liye. Text ko
> 16 style measurements aur TF-IDF word weights me convert karta hai. Phir paanch different
> models — Logistic Regression, Naive Bayes, KNN, Decision Tree, Gaussian NB — apna AI
> probability dete hain. Unka F1-weighted average final score banta hai. 3,200 held-out
> essays pe 80% band pe 66.7% AI pakadta hai, 99.4% precision ke saath, aur human essays
> ka sirf 0.37% galat flag karta hai. Score proof nahi hai — evidence hai, isliye teen bands
> aur report me raw number bhi dikhata hai.

### 11.2 3-minute answer

> **Problem:** AI writing aur human writing ka farq style me dikhta hai — sentence rhythm,
> vocabulary, punctuation, repetition. Meaning model nahi padhta, shape padhta hai.
>
> **Data:** Chaar public essay corpora — DAIGT, DAIGT v2, DAIGT v4, 2026 benchmark — aur
> AIGCodeSet for code. Total 53,861 essay rows available, 16,000 balanced rows train hue;
> code ke 7,224 rows. Sab real public research data, koi synthetic row nahi.
>
> **Cleaning:** Line endings normalise, prose me whitespace collapse, code me indentation
> preserve, minimum length, English-ratio filter, exact duplicate removal, per-class cap
> 8,000, seeded shuffle. Split 80/20 stratified, seed 42.
>
> **Features:** Essay me 16 dense measurements plus TF-IDF 3,000 terms, chi-square se 400.
> Code me 4 line statistics plus word/char TF-IDF, chi-square se 1,200. StandardScaler
> dense block pe.
>
> **Models:** Paanch models, alag-alag assumptions — linear, tree, multinomial Bayes,
> Gaussian Bayes, KNN cosine. Har model apna view padhta hai. Votes F1 se weighted hain.
>
> **Result:** Essay me best single LogReg 91.31% accuracy; ensemble 80% band pe 99.44%
> precision, 66.69% recall, 0.37% human false flags. Code weak hai — 71.56% best single,
> 15.52% recall at 0.80 — isliye screening bolta hoon.
>
> **Honesty:** Test rows unseen hain, lekin prompts overlap karte hain; ensemble weights
> usi split se aaye hain. Isliye numbers optimistic hain. Paraphrase aur domain shift
> known failure modes hain. Score proof nahi, clue hai.

### 11.3 10-minute outline

1. **Why** — syllabus + honest detector (1 min).
2. **What it does** — input, route, five votes, score, evidence (1 min).
3. **Data** — sources, cleaning, balance, split (2 min).
4. **Features** — 16 + TF-IDF, 4 + TF-IDF, chi², scaling (2 min).
5. **Models** — five biases, views, F1 weights (2 min).
6. **Results** — 91.31%, 66.69/99.44/0.37, code weakness (1 min).
7. **Honesty** — prompt overlap, selection optimism, paraphrase, short text (1 min).

### 11.4 Demo click path

1. Open `http://127.0.0.1:8000`; point at the **status pill** — “Python ensemble live”.
2. Click **Load an example** → **Check for AI**. Say: “This is the weighted ensemble, not
   a single model.”
3. **Sentences** tab: hover a highlight. Say: “This is the logistic head’s local reading,
   not the ensemble’s vote.”
4. **Model votes** tab: point at the five probabilities and the weights. Say: “The
   disagreement is the point.”
5. Open **Writing measurements**; point at human mean vs AI mean. Say: “This is evidence,
   not a vote.”
6. **Accuracy** tab: 91.3 / 71.6, then the three Unit-3 charts. Say: “These are the
   experiments, not decoration.”
7. Scroll to the **pipeline cards**; explain Features → Regularisation → Ensemble.
8. Open `models.html`; show the data table, the five model blocks, the limits.
9. Download the report; show the raw vs adjusted score and the fingerprint.
10. Close with the limits: prompt overlap, paraphrase, short text, code ceiling.

### 11.5 Lines to avoid — and what to say instead

| Avoid | Say instead |
|---|---|
| “100% accurate” | “91.31% on this held-out split, with a 0.37% human false-flag rate at 0.80” |
| “Proof hai” | “Signal hai; proof nahi. Human review zaroori hai.” |
| “Turnitin se better” | “Different tool, different corpus; direct comparison measure nahi kiya” |
| “AI ne likha hai, pakka” | “High AI probability band; evidence review ke liye” |
| “Humanized text bhi pakad leta hai” | “Paraphrase known failure mode hai; claim nahi karta” |
| “Sab genres pe kaam karta hai” | “Essays aur Codeforces-style code pe trained hai; baaki genres drift karte hain” |
| “Ensemble isliye ki accuracy zyada hai” | “Ensemble accuracy nahi badhata; false accusations kam karta hai” |

---

## 12. Glossary

| Term | Meaning in this project |
|---|---|
| **AI probability** | The weighted average of the five models’ `P(AI)`; not a calibrated probability |
| **Accuracy** | Correct predictions ÷ all predictions |
| **Precision** | Of the flagged documents, the share that really are AI |
| **Recall** | Of the AI documents, the share that were flagged |
| **F1** | Harmonic mean of precision and recall |
| **ROC-AUC** | Probability that a random AI document outranks a random human document |
| **False-positive rate (FPR)** | Share of human documents wrongly flagged |
| **TF-IDF** | Term frequency × inverse document frequency; a weighted word vector |
| **n-gram** | A contiguous sequence of `n` tokens |
| **Chi-square (`chi2`)** | A feature-selection score: how differently a term behaves across classes |
| **StandardScaler** | Makes each dense feature mean 0, variance 1 |
| **Regularisation** | A penalty on model complexity; `C` is the inverse strength |
| **Overfitting** | Near-perfect on training text, worse on new text |
| **Ensemble** | Combining several models’ predictions |
| **Held-out** | Text not used to fit the model |
| **Stratified split** | A split that preserves the class ratio in train and test |
| **Prompt leakage** | The same prompt appearing in train and test because the split is row-level |
| **Calibration** | Making scores match observed frequencies; not implemented here |
| **Router** | The essay-vs-code decision in `src/router.py` |
| **Segment** | A sentence (essay) or line (code) scored for the highlight view |
| **SHA-256** | A cryptographic hash used as a text fingerprint |
| **Human relief** | The bounded discount for human-side style signals |
| **Formulaic floor** | A rule-based minimum for chat-wrapper / multi-part / numbered-list structure |

---

## 13. Commands, files and evidence

### 13.1 Run it

```powershell
cd C:\Users\shiva\Desktop\VeriGuard-test1

# one command: install if needed, train if needed, serve
.\scripts\run.ps1

# or serve directly
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. API docs at <http://127.0.0.1:8000/docs>.

In this session the server is already running, and `/health` returned:

```json
{"status":"ok","app":"VeriGuard AI","version":"2.0.0",
 "models_loaded":["essay","code"],"ready":true,"errors":[],
 "uptime_seconds":1315.6,"modes":["essay","code"],"max_text_chars":200000}
```

### 13.2 Verify it

```powershell
python verify.py                                  # 193 checks
python verify.py --api http://127.0.0.1:8000      # 247 checks
python -m tools.audit_docs                        # 74 assertions
python -m tools.render_readme_results             # regenerate README §10 tables
```

Captured in this session:

```
193 checks — 193 passed — 0 failed
247 checks — 247 passed — 0 failed
74 assertions, 0 failed
```

### 13.3 File map

| Path | What it owns |
|---|---|
| `backend/main.py` | FastAPI service, static frontend mount, upload parsing, report routes |
| `frontend/index.html` | Checker, verdict, tabs, pipeline section |
| `frontend/models.html` | Data provenance, five models, training steps, results, limits |
| `frontend/app.js` | Scan flow, charts, exports, offline heuristic engine |
| `frontend/styles.css` | Four themes, layout, components |
| `src/config.py` | Paths, constants, feature contracts, model registry, thresholds |
| `src/data_loader.py` | Download, normalise, filter, de-duplicate, balance, provenance |
| `src/parser.py` | `.txt/.md/.pdf/.docx` and source-code extraction |
| `src/router.py` | Essay-vs-code routing |
| `src/essay_features.py` | 16 dense features + TF-IDF + chi² |
| `src/code_features.py` | 4 line statistics + word/char TF-IDF + chi² |
| `src/linguistic.py` | Syllables, Flesch, closed-class ratios |
| `src/ai_tells.py` | Wikipedia tell families and human-side signals |
| `src/compression.py` | zlib/gzip/entropy readings |
| `src/forensics.py` | Punctuation, transport characters, drift |
| `src/provenance.py` | Invisible-character inventory |
| `src/code_tells.py` | Import/guard/scaffolding/debug readings |
| `src/formulaic.py` | Chat-wrapper / headers / numbered-list floor |
| `src/train.py` | Units 1–4 training pipeline + artifact export |
| `src/predict.py` | Inference, segments, attribution, reports, CLI |
| `verify.py` | End-to-end contract checks |
| `tools/audit_docs.py` | Prose-vs-artifact number checks |
| `tools/render_readme_results.py` | README §10 tables from artifacts |

### 13.4 Evidence captured in this session

| Claim | Evidence |
|---|---|
| Server is live and both bundles loaded | `/health` → `ready: true`, `models_loaded: ["essay","code"]` |
| Offline checks pass | `verify.py` → 193/193 |
| Live API checks pass | `verify.py --api` → 247/247 |
| Prose numbers match artifacts | `audit_docs` → 74 assertions, 0 failed |
| Latest code commit | `4d17dca fix(frontend): explain how the five models combine, not just that they do` |

---

## 14. Sources and attribution

### Data

- DAIGT / PERSUADE-derived essay corpora — public Kaggle research data, mirrored in
  `iamjr15/Ensemble-AI-Text-Detection`.
- DAIGT v4 magic generations — `ramensoft/daigt_v4` on Hugging Face.
- 2026 benchmark — `textsightai/ai-text-detection-benchmark-2026` on Hugging Face.
- AIGCodeSet — `basakdemirok/AIGCodeSet` on Hugging Face.
- Exact URLs and per-source counts: `src/config.py` and `data/processed/provenance.json`.

### Linguistic grounding

- Georgiou, G. P. (2025). *Differentiating Between Human-Written and AI-Generated Texts
  Using Automatically Extracted Linguistic Features.* **Information**, 16(11), 979.
  <https://doi.org/10.3390/info16110979>
- The paper is an exploratory 5-vs-5 study; this project adopts its **feature families**,
  not its effect sizes or thresholds, and recomputes them on 16,000 essays.

### Descriptive source

- Wikipedia: *Signs of AI writing* (WikiProject AI Cleanup advice page).
  <https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing>
  Used for the phrase families displayed in the Stylometry tab. The page itself says
  these are signs, not proof, and that human writing exhibits them too.

### Stack

- scikit-learn, NumPy, pandas, SciPy, FastAPI, joblib.
- Frontend: hand-written HTML/CSS/JS, self-hosted Instrument Serif, Instrument Sans and
  IBM Plex Mono. No framework, no CDN, no tracking.

### What this guide does not cite

Vendor claims about Turnitin, GPTZero, Originality.ai or Copyleaks are **not** used as
measurements. They are mentioned only as categories. No shared benchmark exists in this
repository, so no superiority claim is made.

---

## Appendix A — numbers at a glance

| Number | Value |
|---|---:|
| Essay records available | 53,861 |
| Essay rows trained | 16,000 (8,000 / 8,000) |
| Essay train / test | 12,800 / 3,200 |
| Code rows | 7,224 (4,455 human / 2,769 AI) |
| Code train / test | 5,779 / 1,445 |
| Essay features | 16 dense + 3,000 TF-IDF → 400 chi² |
| Code features | 4 dense + 2,500 word + 3,000 char TF-IDF → 1,200 chi² |
| Models | 5 (LogReg, Tree, NB, GNB, KNN) |
| Best essay model | LogReg: 91.31% accuracy, F1 0.910, AUC 0.965 |
| Best code model | LogReg: 71.56% accuracy, F1 0.650, AUC 0.776 |
| Essay ensemble @ 0.80 | Precision 99.44%, recall 66.69%, human FPR 0.37% |
| Code ensemble @ 0.80 | Precision 97.73%, recall 15.52%, human FPR 0.22% |
| Essay ensemble @ 0.65 | Precision 97.73%, recall 78.12%, human FPR 1.81% |
| Essay ensemble @ 0.50 | Precision 94.27%, recall 85.38%, human FPR 5.19% |
| Human relief cap | 5 probability points, below 0.80, no artifacts |
| Formulaic floor | 0.80 wrapper; 0.75 headers / numbered list |
| Training time | 405.6 s |
| Inference (warm) | 148 ms essay · 124 ms code |
| Offline checks | 193 |
| Live API checks | 247 |
| Docs audit | 74 assertions |
| Test set size | 3,200 essays · 1,445 code |
| Vocabulary prefix | 3,000 training documents |
| Seed | 42 |
| Split | 80/20 stratified |

---

**Last word.** The tool is useful only if it is used as a triage signal. A score can start
a conversation; it cannot end one. If a reader remembers one line from this guide, it
should be that one.
