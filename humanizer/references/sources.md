# Sources and what was merged

Every source repository is MIT licensed. All seven were read at the commits
below on 2026-12-17. Only data, structure and technique descriptions were
merged; no code file was copied without adaptation, and the MIT notices are in
`../THIRD_PARTY_NOTICES.md`.

| Source | Licence | Stars | Commit | What it contributed |
|---|---|---:|---|---|
| [Dodaios/ste80-humanizer](https://github.com/Dodaios/ste80-humanizer) | MIT | 1420 | `dc9475752279` | `data/swaps.json` word and phrase swaps; STE-style plain language rules; tell families in `ai-tells.md` |
| [harshaneel/humanize](https://github.com/harshaneel/humanize) | MIT | 676 | `9c3dec34dc8e` | Hard rules (em dash cap, semicolons, straight quotes), the nine levers in `levers.md`, banned vocabulary groups in `data/lexicon.json`, the nine-signal model in `ai-tells.md` |
| [blader/humanizer](https://github.com/blader/humanizer) | MIT | 81 711 | `a7d8ee075f06` | The 26 pattern families (A–F) used as the backbone of `ai-tells.md` and of the regex tells in `data/lexicon.json` |
| [lynote-ai/humanize-text](https://github.com/lynote-ai/humanize-text) | MIT | 3 425 | `3a8a155d60c2` | The four methodologies and the standard pipeline in `techniques.md`; the detector-guided loop design in `pipeline.py`; the translation-chain idea |
| [lynote-ai/ai-text-detector](https://github.com/lynote-ai/ai-text-detector) | MIT | 701 | `756b179cd392` | Document vs sentence level detection, Human/AI/Mixed classification and calibration vocabulary used in `techniques.md` |
| [epoko77-ai/im-not-ai](https://github.com/epoko77-ai/im-not-ai) | MIT | 7 109 | `2b38e63cbb48` | Change-rate and modality-preservation gates, chunked rewrite/verify architecture noted in `techniques.md`; Korean tell taxonomy listed as a language-specific resource |
| [ilyautov/humanizer-ru](https://github.com/ilyautov/humanizer-ru) | MIT | 686 | `193f4b845e58` | Burstiness / lexical / structure / repeats metric families reflected in `metrics.py`; the fact-check-before-and-after habit behind `fact_guard()` in `pipeline.py`; Russian tell catalogue listed as a language-specific resource |

## What is *not* here

- No trained detector weights. `humanizer` does not ship a model; pass a detector
  callback (for example `veriguard_detector()`) to score candidates.
- No language-specific lexicons for Korean (`im-not-ai`) or Russian
  (`humanizer-ru`) were copied. Those projects are excellent for their languages;
  this package is English-first and points to them instead.
- No API keys, no hosted-service calls. Network use only happens when you pick a
  network rewriter (`LLMRewriter`, `TranslationChain`).

## How the pieces map

| File | Data or idea from |
|---|---|
| `data/lexicon.json` banned groups | harshaneel/humanize banned list, blader/humanizer families, ste80 word swaps |
| `data/lexicon.json` patterns | blader/humanizer families A–C, harshaneel levers 2–9, ste80 tells |
| `data/lexicon.json` contractions | harshaneel Lever 6, common English usage |
| `data/swaps.json` | ste80 word-swaps table (112 word and phrase swaps) |
| `references/levers.md` | harshaneel/humanize |
| `references/techniques.md` | lynote-ai/humanize-text, lynote-ai/ai-text-detector, epoko77-ai/im-not-ai, ilyautov/humanizer-ru |
| `references/ai-tells.md` | blader/humanizer, harshaneel/humanize, ste80 |
| `references/word-swaps.md` | Dodaios/ste80-humanizer (verbatim table copy, attribution added) |
| `metrics.py` | harshaneel Lever 2 burstiness, humanizer-ru metric families |
| `pipeline.py` | lynote Methods 1–4, humanizer-ru fact checks |
