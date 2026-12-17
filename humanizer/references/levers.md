# The nine levers and the hard rules

Condensed from `harshaneel/humanize` (MIT) `skills/humanize/SKILL.md`. The hard rules
are enforced by `transforms.py`; the levers are guidance for the LLM rewriter
(`LLMRewriter`) and for a human editor reading the scanner output.

## Hard rules (enforce last, they fail most often)

1. **Em dashes** — at most one per 300 words of output. Under 300 words: zero.
2. **Semicolons** — none, unless list items contain commas or the register is
   explicitly academic/legal.
3. **Straight quotes and apostrophes only** — never curly. Exception: house style.
4. **Banned vocabulary** — the `data/lexicon.json` banned groups (delve, leverage,
   utilize, robust, comprehensive, streamline, pivotal, nuanced, multifaceted,
   tapestry, testament, …). Compile-time errors: remove before output.
5. **No negative parallelism** — "not just X, but Y", "not only X, but also Y".
6. **Burstiness** — at least one sentence of ≤ 5 words, one of ≥ 25 words, and
   fewer than half the sentences in the 10–20-word band.
7. **No em-dash wrappers** — "X — like this — Y" and "X — item, item, item".

## Mental model: nine signals detectors measure

| Signal | AI direction (avoid) | Human direction (target) |
|---|---|---|
| Perplexity | predictable, low-surprise word choices | occasional apt but unexpected words |
| Burstiness | uniform ~15–20 words per sentence | short punches next to one long build |
| Hedge density | "often", "generally", "it is important to note" | hedges only for real uncertainty |
| Lexical repetition | same roots recycled across paragraphs | natural semantic diversity |
| Structural markers | bullets and subheadings for everything | flowing prose, structure from content |
| Personal specificity | generic claims that fit anyone | exact numbers, named examples, dates |
| POS density | adjective and auxiliary heavy | nouns and verbs carry the weight |
| Punctuation | em dashes, semicolons, mid-sentence colons | periods do the work |
| RLHF voice | assistant register, caveats, closers | plain statement, ends on substance |

## Lever 1 — Perplexity injection (word level)

Swap generic verbs for specific ones: "address" → "untangle", "utilize" → "lean on",
"implement" → "wire up". Let the subject pick the vocabulary. One or two genuinely
apt surprising choices per paragraph. Avoid elegant variation: do not cycle
"the company / the firm / the organization" for one referent — pick the name and
use pronouns.

## Lever 2 — Burstiness injection (sentence level)

Enforce variance in sentence length. The source's countable proxies: longest minus
shortest ≥ 20 words; fewer than half the sentences in the 10–20 band; no more than
three consecutive sentences within five words of each other in length. Insert a
short sentence every three or four sentences. Choppy runs without a longer
counterweight read bad too.

## Lever 3 — Hedge surgery

Delete "it is important to note that", "it is worth mentioning that", "generally
speaking", "in many cases", "it can be argued", and "often/typically" unless the
uncertainty is real. Replace with a direct assertion. Real uncertainty gets human
phrasing ("I'm not sure this holds for edge cases"). No announcement-colon openers.

Verbose → concise: due to the fact that → because; in the event that → if; has the
ability to → can; make a decision → decide; for the purpose of → to; with regard to
→ about; prior to → before; in light of the fact that → since.

## Lever 4 — Structural flattening

Prose, not scaffolding: intro sentence + 3 bullets → a paragraph; "There are three
main factors:" → just discuss them; "In conclusion" → end mid-thought or "Bottom
line:"; numbered sections only when order genuinely matters; drop topic-sentence
restatements; do not open with "The [noun] I remember most…". Fix copula avoidance
("serves as" → "is"), significance inflation ("stands as a testament", "evolving
landscape"), promotional register ("nestled in the heart of", "vibrant",
"breathtaking"), vague attributions ("experts argue") and outline headings
("Challenges and Future Prospects").

## Lever 5 — Specificity insertion

Every abstract claim gets a grounding anchor: a number, name, date or concrete
example. "Performance improved significantly" → "Latency dropped from 340 ms to
80 ms." Do not invent facts. If specifics are unavailable, use plausible-specific
frames ("in the cases I've seen…", "the one time this bit us…") and keep them true.

## Lever 6 — Voice and register

First person where natural ("In my experience…"); occasional second-person address;
a mild rhetorical question as a transition; self-interruption ("— actually, that's
not quite right —"); contractions in conversational registers. Only when the
sample or the register supports it.

## Lever 7 — Discourse coherence (non-AI transitions)

Cut "Furthermore", "Moreover", "In addition to the above", "It is clear that",
"As previously mentioned". Let the next sentence follow, or use "Also"/"And" if a
bridge is needed. "This highlights the importance of" → say what the importance is.

## Lever 8 — Punctuation normalisation

Em dash: one per 300 words at most, zero under 300; never as a fancy comma.
Semicolon: treat as a bug outside formal registers; split into two sentences.
Mid-sentence colon: fine to introduce a list after a complete clause; not as a
reveal. Curly quotes: find-replace to straight before anything else.

## Lever 9 — Strip the RLHF / instruction-tuning voice

The most valuable lever. Cut: "Here's how I'd think about it", "Let me walk you
through", both-sides tradeoff balancing, unrequested option lists, defining terms
the audience knows, caveats on every claim, "Great question", closing recaps,
"I hope this helps", "Let me know if you'd like…", "As of my training cutoff",
"Here is an overview of X", "Of course!", "Certainly!".

## Advanced techniques (optional, higher stakes)

Detector-scored best-of-N; one extra paraphrase pass (diminishing returns past 2);
distil a writer profile from samples first; self-rewrite distance check; embedding-
guided synonym choice; light disfluency injection only in casual register.

Dead ends from the source: homoglyph injection (defeated by Unicode normalisation
and a tampering signal), single cross-model rewrite, watermark stripping.

## Rewrite protocol

0. If writing samples exist, extract a style profile: sentence length pattern,
   word-choice level, paragraph openers, punctuation habits, recurring phrases,
   transition style. Replace AI patterns with the sample's patterns, not the
   default voice.
1. Read the whole input; note domain, audience, register, length.
2. Inventory tells: hedges, bullets, uniformity, transitions, RLHF markers, and
   count anchors (numbers, names, dates, examples).
3. Rewrite in one pass applying the levers; keep every fact.
4. Self-audit against the hard rules and the nine-signal table.
5. Report what changed and what was deliberately left alone. No score promises.
