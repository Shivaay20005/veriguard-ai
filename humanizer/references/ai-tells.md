# AI tell families — consolidated taxonomy

Merged from `blader/humanizer` (families A–F), `harshaneel/humanize` (signal
table + banned vocabulary) and `Dodaios/ste80-humanizer` (`references/ai-tells.md`).
The scanner patterns in `data/lexicon.json` map to the ids in brackets.

## A. Staging instead of stating (blader A)

- **1. Not X but Y** — "not just X, but Y", "not merely…" [`not_just_but`]
- **2. One-line closers / dramatic fragments** — a verdict-sentence after a paragraph
- **3. Sayings that sound deep** — aphorisms, "at the end of the day" [`staged_opener`]
- **4. Staged run-up before the point** — "In today's world…", "When it comes to…" [`staged_opener`, `formulaic_openers`]
- **5. Arguing with no one** — "Why does this matter? Because…" [`rhetorical_opener`]
- **More than just** — "more than just a tool" [`more_than_just`]
- **Not only… but also** [`not_only_but_also`]
- **Whether X or Y** binary framing [`binary_framing`]

## B. Rhythm by rule (blader B)

- **6. Forced triads** — three adverbs or three items for rhythm [`forced_triad`]
- **7. Repeated sentence openings** — measured by `metrics.repeated_openers`
- **8. Dashes as universal connector** — em dashes [`em_dash`], en dashes
- **9. Stacked qualifiers** — several adverbs piled on one verb
- **10. Hyphenated pairs everywhere** [`hyphen_stack`]
- **11. Passive voice / missing subjects** — measured indirectly; no regex
- Semicolons joining clauses [`semicolon`]

## C. Inflation and borrowed authority (blader C)

- **12. Overused AI words** — banned groups in `data/lexicon.json`:
  core AI vocabulary, promotional, quantifier inflation
- **13. Inflated significance** — "stands as a testament", "pivotal moment",
  "evolving landscape", "sets the stage for" [`significance_inflation`]
- **14. Vague authority** — "experts say", "studies suggest" [`vague_authority`,
  `it_is_known`]
- **15. Shallow -ing phrases** — trailing ", highlighting/underscoring/showcasing…"
  [`ing_tail`]
- **16. Sales language** — "unlock", "game-changer", "seamless", "cutting-edge"
  (promotional banned group)
- **17. Borrowed authority** — "the real question is", "what really matters"
  (authority trope banned group)
- **18. Avoiding is / are / has** — "serves as", "stands as", "represents"
  [`copula_avoidance`]

## D. Formatting by rule (blader D)

- **19. Bold as decoration** — bold labels on every bullet item
- **20. Decorative headings** — a heading for every short paragraph
- **21. Curly quotation marks** [`curly_quotes`]

## E. Leftovers from the chat and the draft (blader E)

- **22. Chatbot residue** — "Sure!", "Here is an overview", "I hope this helps"
  [`chatbot_residue`, `sycophancy_opener`, `sycophancy`, `closers`]
- **23. Knowledge-limit disclaimers** — "as of my training cutoff"
  [`chatbot_residue`, `disclaimers`]
- **24. Heading repeated in the first sentence**
- **25. Writing about the document instead of its subject**
- **Scaffolding** — "let's dive in", "without further ado" [`scaffolding`]
- **Filler weasels** — "it is important to note", "please note that"
  [`filler_weasel`, `hedge_clusters`]

## F. Writing for the wrong reader (blader F)

- **26. Re-explaining what the reader knows** — no reliable regex; read for it.

## G. STE80 additions (Dodaios/ste80-humanizer)

- Heavy verbs and nominalisations: utilize, leverage, conduct, facilitate, implement,
  accomplish, commence, terminate → plain verbs (see `word-swaps.md`)
- Formal connectors: however, therefore, furthermore, moreover → but, so, also
- Multi-word prepositions: prior to, in order to, due to, with regard to, at this
  point in time → before, to, because of, about, now
- Phrasal verb padding: find out, look into, put together, come up with
- Modal inflation: shall, would → keep the strength, use the plain modal
- Promotional abstractions: streamline, empower, harness, foster, navigate,
  game-changer, seamless, unlock, elevate, supercharge

## H. Language-specific tells (not merged into the English lexicon)

- **Korean** (`epoko77-ai/im-not-ai`): translationese, mechanical parallelism,
  awkward AI vocabulary, 80+ tells, change-rate gate, modality preservation. See
  that repo's `skills/humanize-korean/references/ai-tell-taxonomy.md`.
- **Russian** (`ilyautov/humanizer-ru`): 67 tells, 21 hard bans, bureaucratic
  phrasing, punctuation habits. See `skills/humanizer-ru/references/catalog.md`.

## Severity used by the scanner

| Severity | Meaning | Examples |
|---|---|---|
| 2 | strong stock phrase or structural tell | not_just_but, significance inflation, AI vocab, chatbot residue |
| 1 | weak signal, can be legitimate | semicolons, em dash, transitions, binary framing |

Scan score is `min(100, weighted_hits_per_100_words * 4)`. Compare a draft with its
revision; do not read it as a probability.
