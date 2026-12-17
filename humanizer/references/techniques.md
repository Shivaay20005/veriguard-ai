# Humanization methodologies — quick reference

Condensed from `lynote-ai/humanize-text` (MIT) `docs/techniques.md` and
`docs/pipeline.md`, with notes from `lynote-ai/ai-text-detector`, `epoko77-ai/im-not-ai`
and `ilyautov/humanizer-ru`. The package implements each one:

| Method | Source idea | Implemented as |
|---|---|---|
| 1. Translation chain | lynote Method 1 | `TranslationChain` (default `zh → ja → fi → en`) |
| 2. Multi-turn LLM rewrite | lynote Method 2 | `LLMRewriter` (temperature 1.0–1.3, `max_rounds` 2–3) |
| 3. Detection-guided loop | lynote Method 3 | `humanize()` — rewrite → detect → keep only if score drops |
| 4. Mixed engine | lynote Method 4 | `MixedRewriter` (chain then rules, or LLM then rules) |
| 0. Offline rule pass | harshaneel/ste80 rules | `RuleRewriter` / `humanize_locally()` |

## Why any of it works

AI text carries statistical uniformity: predictable token choices, even sentence
length, repeated n-grams, stock vocabulary and assistant-style scaffolding. Each
method attacks a different layer of that uniformity. None is guaranteed to fool
a modern commercial detector, and this package makes no such claim.

## Method 1 — Multi-language translation chain

```
English → Chinese → Japanese → Finnish → English
```

Each hop restructures syntax: Chinese drops articles and reorders to SVO, Japanese
is SOV with particles, Finnish is agglutinative with 15 cases. The result is English
with disrupted n-gram patterns. Costs: terminology drift grows with every hop;
idioms get mangled; long academic text can turn inconsistent after 2–3 hops.

Tiers described in the source: standard 3-hop (EN→ZH→JA→EN), advanced 4-hop with
mixed engines, focus 5-hop with post-editing.

Implementation note: `TranslationChain` takes any translator object with a
`translate(text, source, target)` method and a chain of language codes.

## Method 2 — Multi-turn LLM rewriting

Rounds, each with a job:

1. **Structural variation** — sentence length diversity (burstiness): short sentences
   next to long ones; paragraph-level restructuring.
2. **Vocabulary and style** — replace formal / stock words with natural choices;
   add a colloquial turn where the register allows it.
3. **Refinement (optional)** — check against the original for meaning drift; fix
   transitions.

Parameters from the source: temperature 1.1–1.3, top-p 0.9, 2–3 rounds. Past two
passes meaning drift accumulates, so verify substance (this package's `fact_guard`
does it mechanically).

## Method 3 — Detection-guided feedback loop

```
input → rewrite → detect → locate flagged sentences → targeted rewrite → re-detect
                         └────── up to 2 feedback rounds ──────┘
```

Signals the source used: Binoculars-style perplexity ratio, a fine-tuned RoBERTa
classifier, statistical features (sentence-length variance, type-token ratio, n-gram
diversity) and diversity metrics (unique token ratio, hapax legomena, Yule's K).
Post-processing there used 30+ vocabulary replacements and sentence-rhythm disruption
(split/merge runs of similar-length sentences).

`humanize()` is this loop without hard-coding a model: pass a `detector` callback
(lower is better). If the candidate scores worse it is discarded; a rewrite that
drops a number, URL, citation or acronym is discarded by `fact_guard` first.
Without a detector the scanner score is used. Stop early with `target_score`.

## Method 4 — Mixed engine

Run two or more different engines on the same text and merge by sentence or clause,
or simply chain them. Different translation / rewriting systems have different
biases, so the combined output is not the fingerprint of any single engine. Costs:
API spend multiplies, sentence seams may read oddly, and only short-to-medium text
benefits.

`MixedRewriter([TranslationChain(...), LLMRewriter(...), RuleRewriter()])` runs them
in order; each step's output feeds the next.

## Standard pipeline (lynote v1.5)

```
input
 1. LLM rewrite (temp ~1.3)        — restructure, humanize
 2. LLM rewrite in another language — second structural pass
 3. translate                       — hop through another language
 4. translate back                  — target language
```

The package's CLI exposes the practical version of this: `--mode mixed` runs
`TranslationChain` then `RuleRewriter`; `--mode llm` runs the LLM rewrite with the
loop; add `--detector veriguard` to gate candidates on VeriGuard's own score.

## What the other two repos add

- **epoko77-ai/im-not-ai** — verifies every rewrite with a change-rate gate and a
  modality-preservation check (numbers, units, names stay), and chunks long text
  so each chunk is rewritten and reassembled. `fact_guard` + the round history in
  `pipeline.py` cover the same idea in a smaller form.
- **ilyautov/humanizer-ru** — splits quality into separate metric families:
  burstiness, lexical, editorial, structure, repeats and facts. `metrics.py`
  follows that decomposition (burstiness, type-token ratio, punctuation profile,
  repeated openers).

## Detection counterpart (VeriGuard's own)

`lynote-ai/ai-text-detector` scores at document and sentence level and classifies
each as Human, AI or Mixed, with calibration. VeriGuard already does the same over
essays and code; `veriguard_detector()` returns its `verdict.ai_probability` as the
loop signal, so a rewrite only replaces the draft when that number goes down.
