# Humanizer Lab

A detection-guided rewriting toolkit for AI-sounding English prose, compiled from
seven MIT-licensed open-source projects into one small, dependency-free package
inside VeriGuard AI.

It does three things:

1. **Scan** a text for stock AI vocabulary, formulaic staging, punctuation tells,
   assistant voice and rhythm problems — with locations and hints.
2. **Rewrite** it, either with a deterministic offline pass, an OpenAI-compatible
   LLM, a translation chain, or a mix — and accept a candidate only if a fact-anchor
   guard passes and the score goes down.
3. **Measure** burstiness, lexical diversity, punctuation and repeated openers
   before and after, so the change is visible instead of claimed.

> Nothing here guarantees a score on Turnitin, GPTZero or any other detector. The
> scanner is a pattern index, the score is a heuristic, and the rewrite is an editing
> aid. It preserves facts; it is not a promise of passing anything.

**Scope note.** This is a separate Humanizer Lab module. It does not change
VeriGuard's detector scores, the `Analyze` endpoint or the Student Coach, whose
README stance (a clarity-only Coach, not a humanizer or evasion tool) stands
unchanged. Use this package as a standalone editing experiment.

## Layout

```
humanizer/
├── README.md                  ← you are here
├── SKILL.md                   ← agent skill (humanize + hard rules + protocol)
├── data/
│   ├── lexicon.json           ← banned vocabulary groups, 20 regex tells, contractions
│   └── swaps.json             ← 112 STE-based word and phrase swaps
├── references/
│   ├── levers.md              ← nine levers + hard rules (harshaneel/humanize)
│   ├── techniques.md          ← four methodologies + standard pipeline (lynote)
│   ├── ai-tells.md            ← consolidated tell families (blader + harshaneel + ste80)
│   ├── word-swaps.md          ← verbatim ste80 word-swap table
│   └── sources.md             ← every source repo, commit, licence and what was used
├── lexicon.py                 ← loaders + compiled patterns
├── scanner.py                 ← scan() with overlapping-match collapse
├── metrics.py                 ← burstiness, type-token ratio, punctuation, openers
├── transforms.py              ← deterministic edits: quotes, em dash, semicolons, swaps, contractions
├── pipeline.py                ← fact_guard, RuleRewriter, LLMRewriter, TranslationChain, MixedRewriter, humanize()
├── cli.py                     ← python -m humanizer.cli scan|check|rewrite|info
├── tests/test_humanizer.py    ← 13 stdlib unittest cases
└── THIRD_PARTY_NOTICES.md     ← MIT notices for all seven sources
```

## Quick start

Everything is standard library Python 3.9+. No install step from the repo root:

```bash
python -m humanizer.cli info
python -m humanizer.cli scan   essay.txt
python -m humanizer.cli check  essay.txt
python -m humanizer.cli rewrite essay.txt --mode rules --out revised.txt
```

LLM mode (any OpenAI-compatible endpoint: OpenAI, DeepSeek, OpenRouter, Ollama):

```bash
export HUMANIZER_API_BASE=https://api.openai.com/v1
export HUMANIZER_API_KEY=sk-...
export HUMANIZER_MODEL=gpt-4o-mini

python -m humanizer.cli rewrite essay.txt --mode llm --rounds 2
```

Gate candidates on VeriGuard's own detector (needs the repo's model dependencies):

```bash
python -m humanizer.cli rewrite essay.txt --mode llm --detector veriguard --target 0.4
```

Python API:

```python
from humanizer import scan, humanize, RuleRewriter
from humanizer.pipeline import LLMRewriter, veriguard_detector

before = scan(text)
print(before["total"], before["score"], before["counts"])

# deterministic, offline
result = humanize(text, rewriter=RuleRewriter())

# LLM rewrite guarded by VeriGuard's own probability
result = humanize(
    text,
    rewriter=LLMRewriter(model="gpt-4o-mini"),
    detector=veriguard_detector(),
    max_rounds=2,
    target_score=0.4,
)
print(result["text"])
print(result["before"]["detector"], "->", result["after"]["detector"])
```

## How the loop works

```
                    ┌────────────── rewriter ──────────────┐
text ─┬─► RuleRewriter (offline)                            │
      ├─► LLMRewriter (OpenAI-compatible /chat/completions) │
      ├─► TranslationChain (zh → ja → fi → en)              │
      └─► MixedRewriter (chain → rules → LLM …)             │
                    └──────────────────┬───────────────────┘
                                       ▼
                              candidate text
                                       │
                       ┌───────────────┴───────────────┐
                       │        fact_guard(orig, cand) │  numbers, URLs, citations,
                       │   anchors missing? → reject   │  ALL-CAPS tokens
                       └───────────────┬───────────────┘
                                       ▼
                     scan(candidate) + detector(candidate)
                                       │
            better than current?  (detector lower, else scan score ≤)
                       │ yes                     │ no
                       ▼                         ▼
                  accept draft              keep current draft
```

- `max_rounds` default 2; `target_score` stops early once the detector is at or
  below that value; without a detector the scanner score is the comparison key.
- Every round is recorded in `result["history"]` (accepted, rejected, why).
- A rejected candidate never replaces the current draft.

## The scanner score

`score = min(100, weighted_findings_per_100_words × 4)`, where a severity-1 tell
counts 1 and a severity-2 tell counts 2. Overlapping matches are collapsed to the
first, longest one, so one phrase is not double-counted. This is a comparison aid.

`metrics()` returns word count, burstiness (`mean`, `stdev`, `cv`, `shortest`,
`longest`, `range`, short/long sentence counts, mid-band share), type-token ratio,
punctuation profile (em dash, en dash, semicolon, curly quotes, hyphen pairs) and
repeated two-word openers.

## What each source contributed

| Source | Contribution |
|---|---|
| `Dodaios/ste80-humanizer` | `data/swaps.json`, `references/word-swaps.md`, STE tell families |
| `harshaneel/humanize` | hard rules, nine levers, banned vocabulary groups, reverse instruction: "keep if it is the exact word" |
| `blader/humanizer` | 26 pattern families A–F, regex tells |
| `lynote-ai/humanize-text` | four methodologies, standard pipeline, detection-guided loop design |
| `lynote-ai/ai-text-detector` | document vs sentence level, Human/AI/Mixed vocabulary |
| `epoko77-ai/im-not-ai` | change-rate gate, modality preservation, chunked rewrite-and-verify |
| `ilyautov/humanizer-ru` | burstiness / lexical / structure / repeats metric split, fact check before-and-after |

Full commits, stars and licence notes: `references/sources.md`. MIT notices:
`THIRD_PARTY_NOTICES.md`.

## Testing

```bash
python -m unittest discover -s humanizer/tests -v
# or
python -m pytest humanizer/tests -q
```

Stdlib only: lexicon loading, scanner findings, overlap collapse, metrics shapes,
transform pass, fact guard, detector loop acceptance and rejection.

## Limitations

- **English-first.** The Korean (`im-not-ai`) and Russian (`humanizer-ru`) tell
  catalogues are pointed at, not copied.
- **The deterministic pass is conservative.** It normalises punctuation, removes
  filler and swaps stock words; it does not restructure paragraphs or add voice.
  That is what the LLM rewriter is for.
- **`fact_guard` is mechanical.** It catches dropped numbers, URLs, citations and
  acronyms; it cannot judge whether the meaning changed.
- **No shipped model.** A detector must be passed in (`veriguard_detector()` or any
  callable returning a probability). Without one, the scan score is the only signal.
- **No guarantee.** A revision that reads better is the goal; detector scores are
  noisy and move in both directions.
