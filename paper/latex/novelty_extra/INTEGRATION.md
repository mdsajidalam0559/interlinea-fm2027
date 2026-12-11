# Integration plan: formal blocks and figures

Nothing in `paper/main.tex` or `paper/sections/` was edited. The body is currently exactly six pages
(the conclusion ends page 6), so every addition below is paired with a cut. Column estimates assume
the ACL two-column layout (one column is about 9.2 in of text).

Preamble: add `\usepackage{amsmath,amssymb}` to `main.tex` (neither is loaded now). `graphicx` is
already there. Figure paths in `figures_snippets.tex` are relative to `paper/`.

`formalism.tex` and all four figures were test-compiled with `acl.sty` (no overfull boxes).

## 1. Formal blocks (`formalism.tex`)

Typeset in full the file takes about 1.1 columns. It is written as seven independent `\paragraph`
blocks so that the body can take the short version and the appendix the rest.

| Block | Put it in | Replaces | Net cost |
|---|---|---|---|
| Notation | section 2.1, first paragraph, after "predict the gloss line ... translation" | nothing | +9 lines |
| Metric, Eq. 1 | section 2.1 | the paragraph "Systems are ranked by morpheme error rate ... clamped at 1. The per-sentence values are averaged ..." (keep its last sentence, "Hence a 40-sentence language counts as much ...") | +4 lines |
| Word lexicon and gate, Eq. 2 and 3 | section 3.2 | the whole paragraph after the first sentence | +11 lines |
| Transfer, Eq. 4 | section 3.3 | "If a draft segment is known in the same slot ... the lexicon's gloss is substituted." Keep the example sentence (*arrive* for *come*) and the `?` / `XX` sentence | +3 lines |
| Tag mapping, Eq. 5 | section 3.4 | "and substitutions are learned by aligning ... (AV to AF)". Keep the examples | +7 lines |
| One rule per track, Eq. 6 | section 3.6, second paragraph | "Languages with at least 100 reference sentences use the gate c=1, s=0.9 and transfer; languages with fewer switch the gate off, add tag mapping, and are finally glossed by the LLM." | +3 lines |
| Evaluation protocol, Eq. 7 | section 2.2, paragraph "Evaluation protocol" | its first two sentences. Keep "LOO within one story is optimistic ..." | +5 lines |

Total about +42 lines, 0.4 column.

**Short version if space is tight (about 0.25 column):** body gets Notation (cut to its first two
sentences), Eq. 1, Eq. 3 with the definitions of c and s inline, Eq. 6 and Eq. 7. Eq. 2, 4 and 5 go
to a new appendix section "Formal definitions" placed before the "Settings" appendix, and sections
3.3 and 3.4 keep their prose with a pointer.

Text corrections that the formalisation makes necessary (they are true of the code now):

1. Section 2.2: the Core scores of **all ten** languages are leave-one-sentence-out with the other
   development sentences among the references (Eq. 7). The sentence "For the existing languages and
   Japhug we report MER on the official development set" should become: "For every language the
   lexicons hold the training rows and the *other* development sentences; for Amis, Even, Mukri
   Kurdish and Tsou the latter are the only same-source references."
2. Section 3.4: "Tags outside the reference inventory are upper-cased if that puts them in the
   inventory" is narrower than the code, which also upper-cases any capitalised tag of at most four
   letters (`Gen` to `GEN`) regardless of the inventory. And the learned substitution applies to any
   draft morpheme that was aligned with a tag, not only to tags.
3. Section 3.2: when a word is known but untrusted and the draft's gloss is *not* among the attested
   glosses, the lexicon's top gloss is used (second case of Eq. 3). The current text does not say so.
4. Section 3.6 and Figure 1 caption: "where the LLM's output replaces the composed one" is exact only
   word by word; a word for which the LLM returns no row takes the draft's gloss.
5. Section 3.6: the 100-sentence rule needs a definition that places Gitksan (31 same-source training
   sentences + 42 dev) on the intended side; see ASSESSMENT.md, section 0.

## 2. Figures

### Figure A, `fig_main_results.pdf` (`figure*`, 6.3 in x 2.05 in)

- **Where:** section 4, top of the page that now carries Table 1; reference it in the first sentence
  of "Core system".
- **Replaces:** nine of the fourteen rows of Table 1. Keep in the body: PolyGloss off the shelf; Word
  lexicon + draft; Core; Core + LLM, generic cards; Main (test). Move to a new appendix table
  "Ablations and controls": Lookup; learned tag rename; reference lexicon only; settings from other
  half; uniform preset; LLM full cards; few-shot LoRA; fine-tuned draft; Main (dev). This shortens
  the `table*` by about 1.1 in, which pays for roughly half of the figure. The other half comes from
  the "Core system" paragraph: delete the sentence listing p-values per language (the figure shows
  the intervals; the appendix table has the p-values).
- **Net cost:** about +0.25 column.
- **Caption:** see `figures_snippets.tex`, Figure A. It states dev, leave-one-sentence-out, n per
  language, the interval method and that no interval is drawn for n = 2.

### Figure C, `fig_llm_cards.pdf` (single column, 3.03 in x 2.3 in)

- **Where:** section 4, paragraph "LLM".
- **Replaces:** the first three sentences of that paragraph (the four full-card numbers and "would
  bring the new_set average to .349") and the two `\tbd` table rows "Core + LLM, generic cards" and
  "Few-shot LoRA". Rewrite the paragraph's opening as: "Figure C separates what the LLM contributes
  from what its card leaked. With a card written from all development sentences the LLM is clearly
  better than the Core system; with a generic card or none it is not (paired bootstrap: Amis +.106,
  p = .10; Tsou -.037, p = .10), and the two leak-free variants do not differ from each other."
  The paired numbers are in `fig_llm_cards_paired.csv`.
- **Also cut:** in section 3.5 "Cards and what they have seen", the sentence "an ablation with generic
  cards that use no development sentence is running".
- **Net cost:** about +0.3 column.
- **Caption:** Figure C in the snippet file.

### Figure B, `fig_error_decomposition.pdf` (single column, 3.03 in x 2.1 in)

- **Where:** section 5, paragraph "What is the draft's error on a surprise language?".
- **Replaces:** the in-text percentages. Suggested shortened paragraph: "Figure B labels every gold
  morpheme the draft misses. Consistent tag renaming is a real but minority share on Amis and Tsou
  (28% and 19%, an oracle upper bound) and absent on Japhug, whose convention the draft knows.
  Structural errors, different morpheme or word counts, are larger (37% and 41%). An oracle renaming
  therefore stops at .530 and .766, where the reference lexicon, which supplies whole-word analyses,
  reaches .361 and .395." That removes about nine lines. `error_table.tex` stays in the appendix as
  the exact record.
- **Net cost:** about +0.25 column.
- **If the budget does not close:** this is the figure to place in the appendix "Significance, Error Decomposition
  and Learning Curves" instead, next to the table; the paragraph then keeps its numbers.
- **Caption:** Figure B in the snippet file.

### Figure D, `fig_pitfalls.pdf` (single column, 3.03 in x 2.0 in), optional

- **Where:** the appendix "Audit Counts", above the audit table (no body cost). Reference it from the
  first paragraph of section 6: "(Figure D and the audit table)".
- **In the body only if** P4 moves to the appendix and the P1 paragraph drops its four percentages
  (they are in the figure); that frees about 0.2 column of the 0.3 the figure needs.
- **Note:** one constant is typed into the script (534 of 588 Ainu test ids), because no file in
  `results/` holds it; it is documented at the top of `fig_pitfalls.py`. Adding it to
  `results/ainu_accounting.json` via `make_results.py` would remove the exception.
- **Caption:** Figure D in the snippet file.

## 3. Page budget

| Change | Columns |
|---|---|
| Formal blocks, full version | +0.40 |
| Figure A, after slimming Table 1 | +0.25 |
| Figure C, after cutting LLM numbers | +0.30 |
| Figure B, after cutting percentages | +0.25 |
| **Added** | **+1.20** |
| Table 2 (data sizes): drop the Test column note and the dagger footnote into the caption of Figure A's n labels; set in `\footnotesize` | -0.05 |
| Section 3.5: the five-item prompt list as one sentence, details to the appendix "LLM Prompts" (already there) | -0.15 |
| Section 4 "Surprise languages" paragraph: delete (its numbers are rows of the appendix ablation table and are restated in section 5) | -0.15 |
| Section 4 "Submissions": two sentences | -0.08 |
| Section 5 "Caveats for the test set" and "Languages with training data": merge into four sentences; `\tbd` lines disappear when filled | -0.12 |
| Section 6: P4 to the audit appendix (keep one sentence in section 2.1 next to Eq. 1, which already mentions it) | -0.10 |
| Section 6: P3 shortened to the hypothesis, the Japhug measurement and the probe result | -0.10 |
| Related work: drop the last paragraph into the first sentence of section 6 | -0.08 |
| Pipeline figure: `minimum height=0.6cm`, `node distance=0.22cm` | -0.05 |
| Short version of the formal blocks instead of the full one | -0.15 |
| Figure B to the appendix (fallback) | -0.25 |
| **Available cuts** | **-1.28** |

So the full plan fits with the short formal version and all three figures in the body, or with the
full formal version and Figure B in the appendix.

## 4. Sentences that must change regardless of layout

These follow from ASSESSMENT.md, section 0, and are independent of the figures.

- Abstract, contribution 2, Figure 1 caption, section 3.6, conclusion: the LLM does not improve all
  four low-resource languages on leak-free evidence.
- Section 4 "Core system": add the train-only-references numbers (existing .139; Gitksan .231,
  Ainu .090) or at least the sentence that the Gitksan and Ainu gains come from the other
  development sentences.
- Section 4 "Core system": the Nyangbo gain is -.106 on the 122 development sentences that are
  duplicated in the training rows and -.028 on the other 103 (`robustness_checks.json`, R3).
- Section 2.2 or Limitations: blocked two-fold for Amis .492 and Tsou .566 as the expected range for
  unseen stories.
- Section 3.6: "which may reflect P3" as the reason for the Ainu exception contradicts P2 (Ainu dev
  is held out from PolyGloss). Give no reason, or report the uniform preset as the main number.

## 5. Regenerating

```bash
cd . && . .venv/bin/activate
python fm27/figures/fig_main_results.py          # seconds
python fm27/figures/fig_error_decomposition.py   # seconds
python fm27/figures/fig_llm_cards.py             # seconds; also writes fig_llm_cards_paired.csv
python fm27/figures/fig_pitfalls.py              # seconds
python fm27/figures/robustness_checks.py         # R1, R2: about 4 min, one process, under 400 MB
python fm27/figures/robustness_checks.py dup     # R3: seconds
```

Run one at a time. Inputs are `results/*.json`, `paper/analysis_extra/*.csv|jsonl`,
`paper/audit_extra/overlap_matrix.json`, `preds/*.jsonl`, and `data/dev.jsonl` gold where
per-sentence intervals are needed (the per-file means are asserted against the stored results).
