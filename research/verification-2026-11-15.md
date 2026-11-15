# Five 2026 "new method" claims, checked against the source

Checked 2026-11-15. Every row below was opened at the URL, not taken from a summary.
Verdicts are per claim, not per vibe: a repository can exist and still not say what the
claim says it says.

## Source ledger

| # | Source | Exists | Evidence | Verdict |
|---|---|---|---|---|
| 1 | `google-deepmind/detectorscope` | **yes** | GitHub API: created 2026-10-24, 482 stars, Apache-2.0, EMNLP 2026, arXiv 2610.30006, `pip install detectorscope`, weights on HF (`liamdugan/detector-scope`, branches `ft-model-sae` / `ft-sae` / `base-sae`) | **Real, claim mostly right** |
| 2 | `wasitaigenerated/ai-text-detection-benchmark` | **yes** | created 2026-11-02, 0 stars; contents are the **September 2026** edition: 2,572 texts, six humanizers, scored by Pangram / GPTZero / ZeroGPT / tropa-2 / tropa-3 | **Real, but not November and not Turnitin** |
| 2b | Turnitin "October 2026 update" | **yes, different date** | Turnitin release notes: bypasser detection shipped **2025-08-27**; paraphrased category removed 2026-08-04; English accuracy update **2026-10-14**; no humanizer named | Real capability, wrong launch date |
| 2c | `best-ai-humanizer-2026` | **no** | GitHub API → **404** | Fabricated link |
| 3 | `cpeoples/ai-watermark-detector` | **yes** | 10 stars, Rust CLI, six text schemes (kgw, synthid, exp, unigram, sweet, exp-edit) + C2PA | **Real, but the feature it implies is impossible** |
| 3b | `dapurv5/alignmark` | **yes** | ICLR Watermarking 2025 / TMLR 2026 — "Watermarking Degrades Alignment", not a detector | Real, unrelated to detection |
| 4 | `SES-Lab-OTH/deberta-conpara` | **yes** | 1 star, AACL-IJCNLP 2026, arXiv 2610.00883, HF checkpoint + demo | **Real, claim inverted** |
| 5 | `aboutcode-org/ai-gen-code-search` | **yes** | 43 stars, **last push 2025-05-30**, not 2026 | Real, different problem |
| 5b | `presidio-oss/cor-matrix` | **yes** | 0 stars, last push 2025-10-03 — retention tracking, not detection | Real, different problem |

## What each one actually says

### 1. DetectorScope — additive attribution, real and already half-shipped here

The README states the design plainly: "every prediction is a sum of named, validated
features". SAEs are fine-tuned on Gemma-2-2b and the result matches the underlying neural
detector even at thresholds of 0.7 and above.

VeriGuard already does the additive part on its own substrate. `src/predict.py`:
`_dense_attribution()` returns `contribution = coef × scaled_value`, a `share` that sums
to 1, and a direction per feature — an exact linear decomposition of the logistic head
over 16 stylometric features. That is the same *idea*; it is not the same *mechanism*
(SAE features over hidden states of a 2B transformer).

Cost of the real thing: `transformers` + ~5 GB of weights + a 2B-parameter forward pass
per document. That is not an add-on to a sklearn service; it is a different service.

### 2. The humanizer benchmark — real data, wrong dates, testable today

The repository is a data set, not a method: same texts scored by several commercial
detectors on one day, every text and verdict published, CC-BY-4.0 texts, MIT code.

It does **not** test Turnitin. It does **not** claim a "humanizer signature detector".
It publishes scores, which means it can be used to test *our* detector — that is the
useful part, and it needs no new algorithm.

### 3. Watermarks — the repository itself says why this cannot be a feature

From `cpeoples/ai-watermark-detector`:

> To measure that bias you must reproduce the exact same keyed nudge - which requires the
> key. **Without the key there is literally nothing to detect**; watermarked text is
> mathematically identical to unwatermarked text.

And its own CLI table: `score` → *"Needs a key? **Yes** (the vendor's, or your own)"*.

So "detect Gemini / Claude watermarks in a pasted essay" is not a hard feature, it is an
impossible one: the detector would need Google's or Anthropic's secret. What *is*
verifiable without a secret is C2PA on files (public-key signatures) — a different
product surface, and a different input type.

### 4. DeBERTa-ConPara — the paper reports this as a negative result

From `SES-Lab-OTH/deberta-conpara`:

> Two negative results are included deliberately, because they cost real compute and the
> field should not repeat them: **paraphrase augmentation with supervised contrastive
> learning (ConPara) does not help**, and the 30-feature fusion branch is inert in
> distribution and harmful outside it, including a 49.8-point loss on RAID.

The repository is a real attack-aware detector. The specific mechanism named in the claim
is the branch the authors publish as a warning.

### 5. LSH chunking — real technique, different question

`aboutcode-org/ai-gen-code-search` builds content-defined chunking + locality-sensitive
hashing to match AI-generated code fragments against **FOSS source**, because AI code
inherits the licence and vulnerabilities it was trained on. `cor-matrix` tracks how much
AI-generated code survives in a codebase over time.

Neither answers "did this student paste 20 lines from ChatGPT". That question needs a
reference index of ChatGPT outputs, which nobody publishes. LSH answers "does this
fragment resemble something in corpus X" — and VeriGuard has no corpus X.

## The one claim worth measuring: does a humanizer beat us?

The benchmark publishes its own detector scores, so the effect can be reproduced from the
data alone. Text-available rows only, 2026-09 edition:

| Arm | n | tropa-3 | tropa-2 | ZeroGPT |
|---|---:|---:|---:|---:|
| raw AI | 780 | 97.8 | 98.9 | 37.4 |
| humanized AI | 421 | **78.7** | **88.3** | **16.5** |
| human | 394 | 6.2 | 25.0 | 8.1 |

Humanizer cost, in points of score: **−19.1** (tropa-3), **−10.6** (tropa-2),
**−20.9** (ZeroGPT). The often-quoted "15 %" is the right order of magnitude.

Per humanizer, tropa-3 mean:

| Humanizer | n | tropa-3 |
|---|---:|---:|
| stealthgpt | 100 | 96.3 |
| writehuman | 60 | 88.4 |
| rephrasy | 60 | 84.0 |
| cleverhumanizer | 80 | 71.1 |
| walterwrites | 60 | 61.9 |
| undetectedgpt | 60 | 61.8 |
| undetectableai | 1 | 58.0 |

The effect is not uniform: one tool leaves commercial detectors almost untouched (+1.5
points of evasion), another removes 36 points. Any single "humanizer risk" number would
average those into a lie.

Second observation from the same rows: humanizers lengthen text. Median words 244 (raw AI)
→ 291 (humanized), p75 356 → 510, while human p75 is 522. Humanizers make AI text look
human-sized as well as human-worded.

## Queued: VeriGuard on the same documents

`research/humanizer-bench.js` runs inside the dashboard page and posts each sampled
document to the shipped `/analyze`, so the number that comes back is the number a user
sees. Deterministic sample: 300 of 421 humanized, 120 raw AI, 120 human. It is blocked on
a live server; nothing has been scored yet and no number is claimed.
