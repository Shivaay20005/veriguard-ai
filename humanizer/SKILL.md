---
name: humanizer
description: >
  Rewrite AI-sounding English prose so it reads like a specific person wrote it,
  without changing facts. Use when editing text for stock AI vocabulary, formulaic
  staging ("not just X but Y"), even sentence rhythm, hedges, assistant voice,
  em dashes, semicolons or curly quotes. Pairs with the humanizer package's
  scanner (humanizer/scanner.py) and lexicon (humanizer/data/).
license: MIT
---

# Humanizer skill

A merged editing skill: the 26 pattern families from `blader/humanizer`, the nine
levers and hard rules from `harshaneel/humanize`, the STE-based word swaps from
`Dodaios/ste80-humanizer`, and the four rewrite methodologies from
`lynote-ai/humanize-text`. References live in `humanizer/references/`.

## Non-negotiables

- **Protect facts.** Keep every number, name, date, quote, citation and URL
  exactly as written. If the source has anchor material, the rewrite must still
  have it. Never invent a fact to sound specific.
- **Copy quotations exactly**, including punctuation. Style rules stop inside a
  direct quote.
- **Do not edit code or commands for style.** Grammar and formatting only.
- **No claims of passing detectors.** The output is a reading edit, not a promise.

## Hard rules (check after writing)

1. Em dashes: at most one per 300 words. Under 300 words: zero.
2. Semicolons: none unless list items contain commas or the register is legal/academic.
3. Straight quotes and apostrophes only; never curly.
4. Remove banned vocabulary (`data/lexicon.json` → `banned`): delve, leverage,
   utilize, robust, comprehensive, streamline, pivotal, nuanced, multifaceted,
   tapestry, testament, showcase, underscore, highlight, seamless, game-changer, …
5. No negative parallelism: "not just X, but Y", "not only X, but also Y".
6. Burstiness: at least one sentence of 5 words or fewer and one of 25 or more;
   fewer than half the sentences in the 10–20-word band.
7. No em-dash wrappers or dash-led list intros.
8. Curly-quote sweep runs last, after everything else.

## Procedure

1. **Read the whole draft.** Note audience, register, length target. If writing
   samples were provided, distil the writer's profile first: sentence-length
   pattern, word-choice level, paragraph openers, punctuation habits, recurring
   phrases, transition style. Match the sample, not the default voice.
2. **Audit tells before editing.** Count anchors (numbers, names, dates, examples),
   hedges, bullets, sentence-length spread, transitions and assistant voice. Use
   `python -m humanizer.cli scan draft.txt` if the package is available.
3. **Rewrite in one pass**, applying the levers:
   - word level: plain specific verbs and nouns, one apt unexpected word per paragraph
   - sentence level: break uniform rhythm; short punch next to one long build
   - hedges: cut filler, assert directly, keep real uncertainty in human words
   - structure: prose over scaffolding; no topic-sentence restatements or outro recaps
   - specificity: ground abstract claims in the numbers, names and examples the
     draft already contains
   - voice: first person, contractions, a mild question or self-correction only where
     the register allows it
   - transitions: no "Furthermore / Moreover / As previously mentioned"
   - punctuation and RLHF voice: see hard rules; strip "Here's how I'd think about
     it", both-sides balancing, "I hope this helps", "Great question", disclaimers
4. **Verify.** Re-read against the hard rules and the seven non-negotiables. Check
   anchors survived. Do not add claims, do not remove claims.
5. **Report** what changed in one or two lines. No scores, no promises.

## Reading the scanner

`humanizer/data/lexicon.json` groups tells by severity (2 = strong stock phrase or
structural tell, 1 = weak signal). `scan()` returns located findings with hints.
The 0–100 score is `min(100, weighted_hits_per_100_words * 4)` and is for comparing
a draft with its revision only. `metrics()` reports sentence-length mean/stdev/range,
short/long sentence counts, mid-band share, type-token ratio, punctuation profile
and repeated openers.

## When this skill is used programmatically

- `RuleRewriter` is the offline deterministic pass: quotes, em-dash cap, semicolons,
  phrase and word swaps, contractions.
- `LLMRewriter` calls an OpenAI-compatible chat endpoint with `DEFAULT_INSTRUCTION`
  and `SYSTEM_PROMPT` from `humanizer/pipeline.py`.
- `humanize()` runs the detection-guided loop: rewrite → `fact_guard` → scan/detect
  → accept only if the score improves. Pass `detector=veriguard_detector()` to gate
  on VeriGuard's own probability.
- `TranslationChain` implements the language-hop method (`zh → ja → fi → en`).

## Register notes

- **Technical docs:** plain verbs, short sentences, no promo words, keep exact
  identifiers and numbers.
- **Essays:** rhythm variance, concrete examples, no outline scaffolding, no
  "In conclusion".
- **Casual posts / chat:** contractions, fragments, a casual word where natural;
  never add typos.
- **Academic:** semi-formal is fine, but still cut hedges, significance inflation,
  vague authority and stock transitions. Keep citations intact.

## What not to do

- Do not change facts, numbers, names, citations or the meaning of quotes.
- Do not make every sentence short or every paragraph identical in shape.
- Do not add micro-errors, fake typos or invented specifics.
- Do not strip legitimate technical terms that happen to sit on a swap list; use
  `keep_terms` or the "keep if it is the exact word" rule.
- Do not present a revision as guaranteed to pass any detector.
