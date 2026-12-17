# Turnitin-parity guide

How to take VeriGuard from "five classic estimators over named features" to a
sentence-level detector whose **report shape** and **measurement discipline**
match what Turnitin publishes — and which parts of that goal are physically out
of reach on this corpus, so nobody wastes a month chasing them.

This is a build plan, not a result. Nothing in here is a score until an artifact
in `models/` backs it.

> **Status (2026-12-17):** Phase 0 (group-disjoint split, honest pre-2022 holdout,
> bootstrap CIs) and Phase 1 Option A (report parity: prose-only units, 20% rule,
> `*%`, 300-word reliability floor, ±3-sentence smoothed logits) are implemented and
> measured. Current numbers and acceptance results live in `README.md` §10 and
> `models/evaluation_report.json`, `models/holdout_report.json` and
> `models/segment_report.json`. Sections 3–5 below are kept as the pre-build analysis
> that motivated those changes; where they say "missing" or quote the old random
> split, treat the artifacts as the current state.

---

## 0. The rule this file exists to enforce

Every number in this repo is tagged with where it came from:

| Tag | Meaning |
|---|---|
| **MEASURED** | Produced by a script in this repo, stored in `models/*.json`, re-checked by `tools/audit_docs.py`. Quotable. |
| **VENDOR** | Published by Turnitin about Turnitin. Quotable only with the source attached, never as our result. |
| **ESTIMATE** | Ours, unmeasured. Must never appear in `README.md`, the field guide, or the dashboard. |

The gate is mechanical, not a promise: `tools/audit_docs.py` fails if a number
in the docs stops matching the JSON it came from. Any new claim follows the same
path — measure, write JSON, add an assertion, then write prose. Section 9 has the
exact procedure.

---

## 1. What Turnitin publishes about its detector (VENDOR)

Source: *Turnitin's AI Writing Detection Model Architecture and Testing Protocol*
(white paper, linked in §11).

| Component | What they say |
|---|---|
| Classifier | Two transformer models. **AIW-2** = human vs AI. **AIR-1** = AI-**paraphrased** text ("bypasser" output). |
| Why transformer | Chosen *over* hand-curated measures. They explicitly write that perplexity and burstiness "do not capture many higher order deviations". |
| Windowing | Document split into windows of a few hundred words / 5–10 sentences, **stride of one sentence**, so every sentence is scored in context. |
| Aggregation | One number per window → a sentence's score is the **weighted average of every window containing it**. |
| Flag rule | Sentence flagged when its score crosses a threshold (high band). |
| Document rule | Document is "AI-generated" when **more than 20%** of sentences are flagged. Below that, the report shows `*%` (1–19%) instead of a number. |
| Minimum length | **300 words.** Shorter submissions are not processed. |
| Training data | Two decades of authentic academic writing across geographies and subjects, plus AI text, plus **AI + AI-paraphrased pairs**. |
| Reported metrics | Recall and **false positive rate**, not accuracy ("accuracy" is called out as manipulable). |
| Document-level FPR | 0.5% (AIW-2), measured on **700,000+ papers written before 2019** — i.e. before any LLM existed. |
| Sentence-level FPR | 0.33% (AIW-2). An earlier blog puts it near 4% for sentences in *mixed* documents, 54% of which sit next to real AI text. |
| Known misses | "Miss up to 15% of AI text"; recall drops for newer generators. |
| Scope limits | Prose only. **No code, poetry, scripts, bullet lists, tables, short answers.** |
| 2025 updates | Aug 2025 added bypasser detection into the "AI-generated only" category; Oct 2025 raised recall. |

Read that table twice, because it determines the whole plan: Turnitin is not a
better stylometer. It is a **sentence-level transformer averaged over overlapping
windows, gated by a 20% document rule, validated on pre-LLM human text**.

---

## 2. "Turnitin jaisa" is three separate jobs

They have wildly different costs, and mixing them is how a project stalls.

| Job | What it buys | Cost | Deps |
|---|---|---|---|
| **A. Report shape** | Sentence heatmap, 20% document rule, `*%` band, 300-word floor, prose-only denominator | ~1 day | none — every input already exists |
| **B. Transformer head** | Actual AIW-2-class discrimination; stops depending on TF-IDF n-grams | 3–5 days + GPU | Colab (or a machine with `torch`); `onnxruntime` already installed locally |
| **C. Paraphrase head** | Catches humanizer output (AIR-1 analogue) | 2–3 days + corpus generation | open-weight model to paraphrase, or a humanized corpus |
| **D. Accuracy parity** | Matching their 0.5% document FPR | **not reachable** | see §4 |

Do A now. Do B next. C only if a humanizer is actually in the threat model. D is
a corpus problem, not a code problem — you cannot code your way to 700,000
pre-2019 papers.

---

## 3. What this repo already has (MEASURED)

Map, not guesswork:

| Turnitin component | Existing code | Status |
|---|---|---|
| Sentence-level scoring | `src/predict.py:179` `_segment_scores()` — essays split per sentence (`split_sentences`, `src/essay_features.py:33`), max 80 sentences | exists, **different algorithm** |
| Segment labels | `_segment_label()` → `ai-high` / `ai-medium` / `human-safe` at the 0.65 / 0.80 bands (`src/config.py:52`) | exists |
| Segment summary | `segment_summary` in the `/analyze` payload: `total`, `ai_high`, `ai_medium`, `human_safe`, `flagged_ratio` (`src/predict.py:513`) | exists |
| Code highlighting | `line_units()` windows of 4 context lines, max 120 units, plus docstring `+0.18` / comment `−0.06` nudges | exists |
| Document verdict | 5-model sklearn ensemble, best = LogReg (`models/evaluation_report.json` → `best_model: "logreg"`) | exists |
| Named feature attribution | `dense_features` list, 16 names, shared by train/predict/UI | exists |
| 20% document rule | — | **missing** |
| `*%` inconclusive band | — | **missing** |
| 300-word reliability floor | `MIN_ESSAY_WORDS = 30` (`src/config.py:41`) | **wrong number for a Turnitin-style report** |
| Prose-only denominator | — | **missing** |
| Overlapping-window context | one sentence scored alone, no neighbours | **missing** |
| Calibrated segment model | segment probabilities are post-hoc shifted (see below) | **missing** |

### 3.1 How segments are scored today

`_segment_scores()` does this:

1. Split the document into sentences, take the first 80.
2. Sentences under 5 words are marked `neutral` and held at the document probability.
3. Featurize **each sentence alone** with the 16 dense features, transform with the
   document scaler, score with the LogReg document coefficients, `sigmoid`.
4. Add a buzzword boost, capped at `+0.22`.
5. **Then** shift every non-neutral segment logit by one constant so the mean
   segment logit equals the document logit (`src/predict.py:277`–`295`).

Step 5 is the honest hack that keeps the heatmap from contradicting the verdict.
It is also the reason the segment numbers are **not** sentence probabilities:
they are document probabilities redistributed by relative sentence rank. Turnitin's
sentence scores are absolute, because they come from a model trained on sentence
windows.

### 3.2 The four behavioural differences that matter

| # | Turnitin | This repo | Consequence |
|---|---|---|---|
| 1 | Sliding windows of 5–10 sentences, stride 1 | one sentence, no context | a sentence's score ignores its neighbours — the exact signal a humanizer attacks |
| 2 | Sentence score is absolute | post-hoc shifted to match the doc | `ai_percent` cannot be computed from them without inventing a threshold |
| 3 | One aggregate rule: flagged sentences / total | separate document model | the two can disagree; §5.2 has to pick a source of truth |
| 4 | 300-word floor, prose only | 30-word floor, everything counted | bullets, tables and code fences inflate the denominator |

---

## 4. Corpus reality — read before promising accuracy (MEASURED)

These numbers come from `data/raw` and `data/processed/provenance.json` on this
machine. They decide what is provable.

### 4.1 What is actually in training

`src/data_loader.py:240` `_normalise_essays()` reads exactly four files:

| File | Available rows | Used | Human | AI |
|---|---|---|---|---|
| `train_essays.csv` | 1,378 | 1,378 | 1,375 | 3 |
| `daigt_external.csv` | 44,863 | 44,863 | 27,370 | 17,493 |
| `daigt_v4_magic.csv` | 8,306 | 8,306 | 0 | 8,306 (**llama only**) |
| `modern_llm_2026.csv` | 696 | 696 | 640 | 56 |

Balanced cap is 8,000 per class (`DEFAULT_PER_CLASS_CAP`), so the trained set is
16,000 rows: 12,800 train / 3,200 test (`evaluation_report.json` → `rows`).

### 4.2 Defect 1 — prompt leakage in the split

`src/train.py:266`–`271` is a plain stratified `train_test_split` on rows.
`daigt_external.csv` has only **15 distinct `prompt_name` values**, and **every
one of its 44,868 rows belongs to a prompt with ≥100 rows**; the largest single
prompt ("Distance learning") has **5,554 rows**. With a random row split, the same
prompt appears in train and test, so the model can score essays about the same
prompt it has memorised. The reported test numbers are therefore **optimistic**.

Worse: `data/processed/essays.csv` keeps only `text, label, source, origin, modality`
— **the prompt key is dropped during normalisation**, so a grouped split cannot
even be reconstructed downstream. Fixing this is a data-layer change, not a
modelling change (§5.0).

### 4.3 Defect 2 — the pre-2022 human corpora are already inside training

The three clean human corpora exist as separate files:

| File | Docs | Avg words | Notes |
|---|---|---|---|
| `human_wikipedia_pre2022.jsonl` | 155 | 157.8 | pre-LLM |
| `human_literature_publicdomain.jsonl` | 306 | 250.3 | public domain |
| `human_pmc_ccby_nonanglophone.jsonl` | 183 | 171.8 | has `esl: true` flag |

…but `modern_llm_2026.csv` **already includes them as sources**:
`pd-literature` 306, `human-pmc-esl` 179, `human-wikipedia-pre2022` 155. So all
644 of those documents are consumed by training. There is currently **no held-out
pre-LLM human set**, which means the one number Turnitin actually defends —
document-level FPR on pre-2022 human writing — cannot be measured at all today.

Remedy is cheap and should happen first: **exclude those three sources from
training**, then measure FPR on them. That converts 644 documents from training
filler into the only honest false-positive test in the project. Downside: they
are short (158–250 words average), so they sit below a 300-word document floor —
evaluate them at sentence level, or concatenate documents within the same source
to build ≥300-word units, and say which you did.

### 4.4 Defect 3 — the modern-generator set is tiny

`modern_llm_2026.csv` AI rows by generator: `claude-opus-5` 12, `gpt-4.1` 12,
`gpt-oss-120b` 12, `claude-haiku-4-5` 12, `qwen-3.8-27b` 8. **56 rows total.**
Per-generator recall from this file has a confidence interval roughly the width of
the estimate itself. Report it as a smoke test, never as recall.

### 4.5 What this means

| Claim | Status |
|---|---|
| "Beats a random split on DAIGT-style essays" | measurable today |
| "0.5% document-level FPR" | **not measurable** until §4.3 is fixed |
| "Matches Turnitin accuracy" | **not measurable** — no shared benchmark, no shared corpus, no access to their model |
| "Sentence-level FPR under 1%" | measurable after Phase 1, needs the pre-2022 set |
| "Detects humanizer output" | not measurable until Phase 3 builds a paraphrase corpus |

State it that way in the viva. Nobody can attack a claim you scoped yourself.

---

## 5. Phase 1 — report parity (no new dependencies)

One day of work. Changes the report, not the classifier. This is the phase that
makes the project *look* and *behave* like the thing it is being compared to.

### 5.0 Prerequisite — carry the group key through normalisation

In `src/data_loader.py::_normalise_essays()`, keep `prompt_name` (or `source` when
the prompt is missing) as a `group` column on the output frame, and write it to
`data/processed/essays.csv`. Then:

```python
# src/train.py, replacing the plain split
from sklearn.model_selection import GroupShuffleSplit

groups = df["group"] if "group" in df.columns else df["source"]
gss = GroupShuffleSplit(n_splits=1, test_size=C.TEST_SIZE, random_state=C.RANDOM_STATE)
train_idx, test_idx = next(gss.split(df, df["label"], groups))
```

Acceptance: `python -m src.train` still writes `models/evaluation_report.json`, the
new test AUC is **lower** than the current 0.9649 and that is the correct outcome.
Update the README numbers only after the artifact changes — §9.

### 5.1 Windowed sentence scoring

Replace independent sentence scoring with Turnitin's window scheme. Two options;
pick one and record which.

**Option A (cheap, no retrain):** smooth the existing segment scores.

```python
# src/predict.py, after segments are built, before the logit shift
W = 3  # sentences each side
smoothed = []
for i, seg in enumerate(segments):
    lo, hi = max(0, i - W), min(len(segments), i + W + 1)
    window = [s["ai_probability"] for s in segments[lo:hi] if not s.get("neutral")]
    smoothed.append(sum(window) / len(window) if window else seg["ai_probability"])
```

**Option B (correct, one retrain):** train a segment model on windows.

```python
# src/segment_model.py  — new file
WINDOW, STRIDE, MIN_WORDS = 6, 1, 12

def windows(text):
    sents = split_sentences(text)
    for start in range(0, max(1, len(sents) - WINDOW + 1), STRIDE):
        chunk = sents[start:start + WINDOW]
        if sum(len(s.split()) for s in chunk) >= MIN_WORDS:
            yield start, chunk

# training: one row per window, label = the parent document's label,
# sample_weight = 1 / windows_in_document  (long docs must not dominate)
# model: LogisticRegression on the same 16 dense features + a small TF-IDF
# artifact: models/segment_models.pkl  +  models/segment_report.json
```

Prediction then follows Turnitin exactly: a sentence's score is the mean of the
window scores that contain it. That gives an **absolute** sentence probability,
which is the prerequisite for §5.2.

### 5.2 The 20% document rule and the `*%` band

```python
FLAG_AT = 0.80            # sentence counts as AI
DOC_RULE = 0.20           # >= 20% flagged sentences -> numeric verdict

flagged = [s for s in segments if s["ai_probability"] >= FLAG_AT]
report_percent = round(100 * len(flagged) / max(1, len(segments)), 1)

if report_percent < DOC_RULE * 100:
    verdict["report_percent"] = None      # render as "*%"
    verdict["band"] = "inconclusive"      # 1-19% is not a number, per Turnitin
else:
    verdict["report_percent"] = report_percent
    verdict["band"] = "ai"
```

Keep the existing `verdict.ai_percent` untouched — `verify.py` and the dashboard
depend on it, and the two numbers measure different things (document model vs
sentence aggregate). Label them in the UI: **"document model"** and **"flagged
sentences"**. Two numbers that disagree are fine; two numbers with the same name
are not.

### 5.3 The 300-word reliability floor

Turnitin refuses below 300 words. This repo refuses below 30 (`MIN_ESSAY_WORDS`).
Both behaviours are useful and they are not the same claim:

```python
# src/config.py
MIN_ESSAY_WORDS = 30          # keep: hard refusal, no score at all
RELIABLE_ESSAY_WORDS = 300    # new: score is produced, reliability is False
```

```python
verdict["reliable"] = words >= C.RELIABLE_ESSAY_WORDS
```

UI: below 300 words show the score with a muted banner — *"Under 300 words: the
sentence aggregate is not a document verdict."* Do not hide the number, and do not
call it reliable.

### 5.4 Prose-only denominator

Turnitin excludes code, poetry, lists and tables. Implement the denominator
explicitly instead of counting everything:

```python
# src/segment_model.py
# \x60 is a backtick; the fence marker is matched without writing it literally.
SKIP_LINE = re.compile(r"^\s*(?:[-*+•]\s|\d+[.)]\s|#{1,6}\s|\||>|\x60{3}|<[a-z]+>)", re.I)

def is_prose(sentence: str) -> bool:
    if SKIP_LINE.match(sentence):        # bullet, heading, table row, quote, fence
        return False
    if len(WORD_RE.findall(sentence)) < 5:
        return False                     # fragment: no stylometric evidence
    if sentence.count("`") >= 2 or sentence.count("{") >= 2:
        return False                     # inline code / object literal
    return True
```

Report `prose_sentences` next to `total_sentences`. `report_percent` — the new
sentence aggregate — is `flagged / prose_sentences`, while `ai_percent` keeps
scoring the document model. Never divide by a denominator you did not measure.

### 5.5 API contract (additive only)

`POST /analyze` gains, without touching existing keys:

```jsonc
"verdict": {
  "ai_percent": 92.74,          // unchanged: document model (value from the bundled sample)
  "report_percent": 87.5,       // new: flagged sentences / prose sentences
  "band": "ai",                 // new: "ai" | "inconclusive"
  "reliable": true,             // new: >= 300 words
  "words": 431
},
"segment_summary": {
  "total": 24,
  "prose": 21,                  // new
  "flagged_percent": 87.5       // new
}
```

`verify.py` keeps passing because nothing existing changed. Add new assertions for
the new keys (§9) rather than editing old ones.

### 5.6 Frontend

Three states, matching the segment labels that already exist:

| Label | Colour | Meaning |
|---|---|---|
| `ai-high` | crimson | ≥ 0.80 |
| `ai-medium` | amber | 0.65 – 0.80 |
| `human-safe` | emerald | < 0.65 |

Plus one banner state: `reliable: false` → muted, "under 300 words".

### 5.7 Acceptance tests for Phase 1

Write these as `verify.py` checks, each with a value measured *after* the change,
never before:

1. A 400-word AI essay returns `band == "ai"` and `report_percent >= 20`.
2. A 400-word human essay from `human_wikipedia_pre2022.jsonl` returns `band` and a
   `report_percent` that you record in `models/segment_report.json`.
3. `data/regression/numbered_ai_essay.txt` — current document score is **32.18%**
   before the formulaic floor and **80.00%** after (see `models/formulaic_measurements.json`).
   Phase 1 must not move either number; if it does, the window model leaked into the
   document path and you have a regression, not an improvement.
4. A 120-word submission returns `reliable: false` and still scores (no 400).
5. A 25-word submission still returns the 400 with the "at least 30 words" message.
6. A markdown document with 40% bullets reports a `prose` denominator smaller than
   `total`, and the difference equals the bullet count.

**Done when:** all six pass, `python verify.py` is green, and the JSON artifact
exists. Not before.

---

## 6. Phase 2 — the transformer head (AIW-2 analogue)

3–5 days, GPU required for training only. Inference runs on CPU through
`onnxruntime`, which is **already installed** on this machine
(`AppData\Roaming\Python\Python314\site-packages\onnxruntime`). `torch` and
`transformers` are not, and should not be — keep them in Colab.

### 6.1 Corpus assembly

```python
# colab/build_transformer_data.py
# units: 5-10 sentence windows, stride 1, >= 80 words
# label: parent document label
# group: prompt_name / source  (must survive to the split)
# dedupe: exact sha1(text) + near-dup via 5-gram MinHash
# sample_weight: 1 / windows_in_document
```

Sources, in priority order:

| Source | Role |
|---|---|
| `daigt_external.csv` | main human + AI volume |
| `daigt_v4_magic.csv` | llama generations (8,306) |
| `modern_llm_2026.csv` | modern generators — **hold out 4 of the 8** for the OOD report |
| `train_essays.csv` | small, keep for continuity |
| the three `human_*` jsonl files | **FPR holdout only — never train on them** |

### 6.2 Split discipline

Three sets, no overlap:

```
train      group-split from daigt_* + train_essays   (group = prompt)
val        group-split, used for early stop + threshold
test-ood   4 unseen modern generators (from modern_llm_2026.csv)
fpr-set    the 644 pre-2022 human docs (concatenated to >= 300 words)
```

If a prompt appears in train, it appears in no other set. If a generator is in
`test-ood`, it is in no other set.

### 6.3 Model

```
deberta-v3-small  (or microsoft/deberta-v3-base if VRAM allows)
max_len 512, 5 epochs, lr 2e-5, warmup 10%, bf16, batch 16
loss: BCE with per-window sample_weight
early stop on val AUC, patience 2
```

Do not fine-tune on the FPR set. Do not tune the threshold on `test-ood`.

### 6.4 ONNX export

```python
torch.onnx.export(model, dummy, "aiw.onnx", opset_version=17,
                  input_names=["input_ids", "attention_mask"],
                  dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                                "attention_mask": {0: "batch", 1: "seq"}})
# then: python -m onnxruntime.quantization.preprocess + quantize_dynamic (int8)
```

Target: < 150 MB int8, < 400 ms per window on this CPU. Record the real number in
`models/transformer_report.json`.

### 6.5 Integration

```python
# src/transformer_head.py  — new file
class TransformerHead:
    def __init__(self, path: Path = C.MODELS_DIR / "aiw.onnx"):
        self.session = None
        if path.exists():
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    @property
    def available(self) -> bool: return self.session is not None

    def score_windows(self, text: str) -> list[float]:
        # tokenize windows, batch of 8, sigmoid on logits
        ...
```

`Analyzer.analyze()` uses it only when `available`, and only as an **ensemble
member**:

```python
p = (1 - W) * p_sklearn + W * p_transformer     # W from validation, recorded
```

Rules:

- `W` is chosen on the validation set at a fixed FPR, and written to the artifact.
- The transformer **cannot** be allowed to raise the reported FPR. If the ensemble's
  measured FPR on `fpr-set` is worse than the sklearn-only number, ship sklearn-only
  and say so.
- `/health` gains `"transformer": true|false` so the dashboard cannot imply a model
  that is not loaded.

### 6.6 Phase 2 acceptance

| Check | Gate |
|---|---|
| OOD AUC on 4 unseen generators | recorded, compared against sklearn-only on the same rows |
| Document FPR on `fpr-set` | must be ≤ the sklearn number, else reject the ensemble |
| Latency | p95 per 400-word document, recorded |
| Size | `models/aiw.onnx` bytes, recorded |
| Fallback | delete the `.onnx` file → service still starts, `ready: true`, verdict unchanged |

That last row is the one people forget. A dependency that cannot be removed is a
liability.

---

## 7. Phase 3 — paraphrase / bypasser head (AIR-1 analogue)

Only worth building if someone in the threat model actually runs text through a
humanizer.

### 7.1 Corpus

You need triples: `human → AI → AI-paraphrased`. Build them:

```python
# colab/build_paraphrase_set.py
# 1. take 2,000 human docs (never from the FPR set)
# 2. generate with a strong model (gpt-class)          -> "ai"
# 3. paraphrase that output with an open model at
#    temperature 0.9, three prompts per doc            -> "ai-paraphrased"
# 4. keep only rows where the paraphrase changed >= 25% of 3-grams
```

### 7.2 Model and gating

- 3-class head (`human` / `ai` / `ai-paraphrased`) on the same DeBERTa backbone,
  or a separate binary head.
- **Gated**: run only when the document already scores ≥ 20% AI, exactly as Turnitin
  runs AIR-1 only after AIW-2 has flagged the document. Running it on everything
  doubles cost for no information.
- New segment label `ai-paraphrased` → purple. It must be distinguishable from
  `ai-high` in the legend, because the remedy is different (a humanizer mark is not
  the same accusation as a paste).

### 7.3 Acceptance

| Check | Gate |
|---|---|
| Recall on held-out paraphrases | recorded per paraphraser |
| FPR on `fpr-set` | must not move |
| Gate behaviour | docs below 20% never invoke the head (assert call count) |

---

## 8. Measurement protocol — the part that makes numbers defensible

Turnitin does not report accuracy. Neither should this project. The report is:

### 8.1 The table to fill

```jsonc
{
  "split": { "train": 12800, "val": 0, "test_grouped": 0,
             "test_ood_generators": 0, "fpr_human_docs": 644 },
  "document": {
    "threshold": 0.80,
    "precision": null, "recall": null,
    "fpr": null, "fpr_ci95": [null, null]
  },
  "sentence": {
    "threshold": 0.80,
    "fpr": null,
    "recall_by_generator": { "gpt-4.1": null, "claude-opus-5": null }
  },
  "by_generator_recall_ci95": {},
  "measured_at": null
}
```

Never fill a field by hand. The script writes it; the docs read it.

### 8.2 Operating-point selection

1. Fix FPR on `fpr-set` at ≤ 1% (document level).
2. Among thresholds satisfying that, pick the one with the best recall on `val`.
3. Report the threshold, the FPR it produced, and the recall it produced — all three,
   always. A threshold without its FPR is marketing.

### 8.3 Confidence intervals

Bootstrap the FPR and recall with 1,000 resamples and report the 95% interval. With
644 human documents, a measured 0.5% FPR has an interval that includes ~1.6%. Say
so; it is the difference between a measurement and a slogan.

### 8.4 What to compare against Turnitin

Only this: **"they report 0.5% document FPR on pre-2019 human writing; we report X%
on 644 pre-2022 documents, n=644, CI [a, b]."** Two different corpora, both stated.
Never "we are as accurate as Turnitin".

---

## 9. Wiring a new number into the docs (the mechanism)

The repo already does this; copy the pattern. Adding a claim is a four-step commit:

1. **Measure.** Script writes `models/<name>_measurements.json`. Include the split,
   the operating point, and the timestamp.
2. **Assert.** Add a `check(...)` in `tools/audit_docs.py` that compares the prose
   string against the JSON value:

   ```python
   check(f"guide quotes segment FPR {seg['fpr']:.3f}", f"{seg['fpr']:.3f}" in GUIDE)
   ```

3. **Run the gate.** `python -m tools.audit_docs` — it must print `N assertions, 0 failed`.
   The count changes when you add checks; update the quoted count wherever it appears
   (`README.md` §12, `docs/how-ai-text-detection-works.txt`, `SUBMISSION.md`).
4. **Then prose.** Edit the README/guide. `python verify.py` re-runs everything.

Two rules that keep this honest:

- The change log (`README.md` §15 onward) is **excluded** from the stale-token scan
  on purpose — a log keeps the numbers that were true when written. Live sections
  must never drift.
- If a number is not in a JSON artifact, it does not go in the docs. No exceptions,
  including "roughly", "about" and "around".

---

## 10. Command sheet

```powershell
cd veriguard-ai

# rebuild processed data after changing the loader (carries the group key)
python -m src.data_loader --force

# retrain both modalities, rewrites models/evaluation_report.json
python -m src.train

# full offline verification (193 checks)
python verify.py

# doc-drift gate (74 assertions today)
python -m tools.audit_docs
python -m tools.audit_docs --api http://127.0.0.1:8000   # adds the live-API checks

# serve
scripts\run.cmd
```

Colab path (transformer training): `colab/train_colab.ipynb` — it expects the
`dist/veriguard-colab.zip` produced by `python -m tools.pack_for_colab`, and it
already points at `VeriGuard-test1`, not the frozen archive.

---

## 11. Sources

Vendor material (read it yourself before quoting):

- Turnitin, *AI writing detection model* — <https://guides.turnitin.com/hc/en-us/articles/28294949544717-AI-writing-detection-model>
- Turnitin, *AI Writing Detection Model Architecture and Testing Protocol* (PDF) — <https://www.buffalo.edu/content/www/lms/guides-instructors/integrations/turnitin/_jcr_content/root/maincontent/par/download/file.res/Turnitin%E2%80%99s%20AI%20Writing%20Detection%20Model%20Architecture%20and%20Testing%20Protocol.pdf>
- Turnitin, *Understanding AI writing detection: false positive rates* — <https://www.turnitin.com/blog/understanding-the-false-positive-rate-for-sentences-of-our-ai-writing-detection-capability>
- Turnitin, *Using the AI Writing Report* — <https://guides.turnitin.com/hc/en-us/articles/22774058814093-Using-the-AI-Writing-Report>
- Independent evaluation (2026), *Distinguishing Between AI-Generated and Human-Written Academic Text Using Turnitin*, Open Information Science — <https://doi.org/10.1515/opis-2025-0056>

Repo material (MEASURED, re-checkable):

- `models/evaluation_report.json` — 5 estimators, 3,200-row test split, bands at 0.65/0.80
- `models/formulaic_measurements.json` — 32.18% → 80.00% regression fixture
- `models/forensic_measurements.json`, `models/code_tell_measurements.json`,
  `models/compression_measurements.json` — the named-signal readings
- `data/processed/provenance.json` — exactly which rows came from which file
- `src/predict.py:179` — the current segment algorithm
- `src/train.py:266` — the random split this guide argues against
