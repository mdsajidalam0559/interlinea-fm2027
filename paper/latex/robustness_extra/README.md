# Controlled robustness experiments

Four checks proposed in `paper/novelty_extra/ASSESSMENT.md`. All numbers are **development MER** (official
scorer, per-sentence, as in `paper/analysis_extra/`). CPU only, one process at a time, below 500 MB. Code in
`fm27/robustness/`, outputs here. No existing file was changed. *Core* = `morph_compose` preset `best`;
*draft* = PolyGloss zero-shot top beam (`preds/pg_zs_dev.jsonl`). Bootstraps: paired over sentences, 10,000
resamples, two-sided p with add-one smoothing, delta = second system minus first (same statistics as
`fm27/analysis/significance.py`).

Claim under test: *when the draft model does not know the annotators' conventions, a handful of same-annotator
sentences fixes most errors, and the gain comes mostly from structure (segmentation, lexical choice), not just tag
names; when it knows them, a small lexicon hurts.*

| # | Check | Verdict |
|---|---|---|
| 1 | Synthetic convention shift (Lezgi, Natugu) | **Supports** "helps from the first sentence if unseen, hurts if known". **Refutes** "the early gain is mostly structure": the early gain is naming; a structural shift is not repaired by a handful of sentences |
| 2 | Same- vs other-annotator references (Tsou, Amis) | **Supports** "annotator, not language exposure", strongly |
| 3 | Nyangbo without duplicated sentences | **Weakens**: gain shrinks from -.070 to -.028 and is borderline (p = .045 / .058) |
| 4 | Train-only references | Track average **survives** (-.034, p < .001); Gitksan and Ainu gains **do not** (p = .50, .81) |

Reproduce (run one at a time):

```bash
cd . && . .venv/bin/activate
python fm27/robustness/exp34_significance.py           # ~1 min  -> exp34_sentence_mer.csv, exp3_nyangbo.csv, exp4_train_only.csv, exp34_table.{md,tex}
python fm27/robustness/exp2_annotator.py               # ~1 min  -> exp2_raw_<lang>.csv, exp2_annotator.csv, exp2_tests.csv, exp2_table.{md,tex}
python fm27/robustness/exp2_why.py                     # seconds -> exp2_why.{csv,md}
python fm27/robustness/exp1_shift.py run --protocol pool   # ~5 min  -> exp1_raw_pool_<lang>.csv   (resumable)
python fm27/robustness/exp1_shift.py run --protocol loo    # ~45 min -> exp1_raw_loo_<lang>.csv    (resumable)
python fm27/robustness/exp1_shift.py plot              # ~1.5 min -> exp1_shift.csv, exp1_table.{md,tex}, exp1_shift.{pdf,png}, exp1_snippet.tex
```

---

## 1. Synthetic convention shift (Lezgi, Natugu)

Files: `exp1_shift.csv` (every protocol / condition / system / k: mean, sd, seeds), `exp1_table.md` (all tables),
`exp1_table.tex` (compact), `exp1_shift.pdf` / `.png` (3.0 in x 1.95 in, vector, fonts >= 7 pt, Okabe-Ito colours
plus distinct markers and line styles), `exp1_snippet.tex`, `exp1_raw_{loo,pool}_{lez,ntu}.csv` (per sentence).

**Design.** The draft is left untouched: it glosses in the original convention, which it knows. The references
and the evaluation gold are rewritten into a synthetic convention (`fm27/robustness/shift.py`), consistently:

- **name** (naming-only): every *tag atom* (a dot-separated piece of a morpheme gloss written in capitals:
  `ERG`, `3MINII`, `PDIR`, `HITHER`; not the English words I and A) is renamed by one fixed random bijection onto
  fresh three-letter codes that do not occur in the corpus (96 atoms for Lezgi, 92 for Natugu; seed 0).
  `want-ERG-PL-ERG-GEN` becomes `want-ROC-VCA-ROC-TZM`. Number and order of morphemes are unchanged.
- **seg** (structure-only): suffix fusion. Inside a word, every run of two or more adjacent tag-only morphemes
  after the first lexical morpheme, joined by `-`, becomes one portmanteau morpheme, glosses joined by `.`, and
  the morphs of the segmentation line are concatenated: `къан-ди-ар-ди-н / want-ERG-PL-ERG-GEN` becomes
  `къан-диардин / want-ERG.PL.ERG.GEN`. Removes 8.7% of gold morphemes in Lezgi, 9.2% in Natugu (dev).
- **name+seg**: both.

Protocol `loo` (main; the protocol of the Amis/Tsou curve): each dev sentence is glossed from k references.
The first n-1 are the other dev sentences in random order, further ones are random same-source training
sentences; nested prefixes; 10 seeds; identical reference sentences across conditions. Reason for this choice:
the tag mapping of the unseen-convention configuration is fit on (draft, reference) pairs, and drafts exist
only for dev sentences (GPU was busy; no draft for training rows). So for k > n-1 (50 for Lezgi, 98 for Natugu)
the lexicons keep growing but the tag mapping does not. Protocol `pool` (check; the published protocol: k random
training sentences, whole dev set, 5 seeds, no learned tag mapping possible) reproduces the published unshifted
curve exactly (Lezgi .297 at k=5, .202 at all; Natugu .108, .059) and gives the same picture
(`exp1_table.md`).

Systems. *Unshifted* column: Core as submitted for these languages (gated lexicon, share >= .9, transfer, no tag
mapping). *Shifted* columns: Core as submitted for Amis/Tsou (gate off, transfer, tag mapping fit on the
references), which is what the paper's rule prescribes for an unseen convention. Both configurations were run in
every condition (`exp1_table.md`): the gate changes at most .010, the learned tag mapping is worth up to .075
(Natugu, name, k=20: .140 vs .215 without it).

| k | Lezgi unshifted | name | seg | name+seg | Natugu unshifted | name | seg | name+seg |
|---|---|---|---|---|---|---|---|---|
| draft alone | .272 | .550 | .468 | .616 | .082 | .597 | .282 | .663 |
| draft + oracle rename | .272 | **.272** | .468 | .468 | .082 | **.082** | .282 | .282 |
| 0 | .270 | .549 | .468 | .615 | .086 | .604 | .291 | .670 |
| 1 | .280 ± .006 | .499 ± .010 | .470 ± .005 | .594 ± .010 | .107 ± .004 | .476 ± .010 | .305 ± .003 | .575 ± .012 |
| 2 | .286 ± .007 | .471 ± .011 | .472 ± .004 | .582 ± .010 | .114 ± .003 | .399 ± .012 | .311 ± .003 | .522 ± .008 |
| 5 | .288 ± .005 | .405 ± .015 | .472 ± .008 | .551 ± .012 | .113 ± .005 | .268 ± .013 | .311 ± .004 | .439 ± .011 |
| 10 | .284 ± .008 | .349 ± .010 | .471 ± .008 | .519 ± .010 | .105 ± .003 | .186 ± .007 | .307 ± .004 | .385 ± .009 |
| 20 | .278 ± .004 | .318 ± .007 | .468 ± .007 | .495 ± .006 | .101 ± .003 | .140 ± .004 | .304 ± .003 | .344 ± .004 |
| 50 | .266 | .301 | .460 | .467 | .093 ± .002 | .113 ± .003 | .293 ± .003 | .308 ± .003 |
| 100 | .254 ± .005 | .293 ± .004 | .438 ± .007 | .450 ± .007 | .084 | .101 | .282 | .291 |
| 200 | .238 ± .010 | .277 ± .008 | .411 ± .009 | .424 ± .009 | .076 ± .002 | .088 ± .003 | .262 ± .005 | .268 ± .005 |
| all (644 / 886) | .204 | .237 | .349 | .358 | .057 | .064 | .210 | .210 |

Mean ± sd over 10 seeds (no sd where the reference set is fixed). k = 0 differs from the draft only through the
pipeline's own normalisation. Oracle rename = the true bijection applied to the draft.

Penalty of each shift relative to the unshifted system at the same k, and how much of it k sentences remove:

| | Lezgi name | Lezgi seg | Natugu name | Natugu seg |
|---|---|---|---|---|
| penalty at k=0 | .279 | .198 | .518 | .205 |
| penalty at k=5 (removed) | .117 (58%) | .184 (7%) | .155 (70%) | .198 (3%) |
| penalty at k=10 (removed) | .065 (77%) | .187 (6%) | .081 (84%) | .202 (1%) |
| penalty at k=50 (removed) | .035 (87%) | .194 (2%) | .020 (96%) | .200 (2%) |
| penalty with all references (removed) | .033 (88%) | .145 (27%) | .007 (99%) | .153 (25%) |

Takeaways

- **The crossover is reproduced under control.** Same languages, same sentences, same draft: with the original
  convention the first references hurt (Lezgi .270 to .288 at k=5, Natugu .086 to .113) and only pay off after 50
  and 200 sentences; as soon as the tags are renamed, the very first sentence helps (Lezgi .549 to .499, Natugu
  .604 to .476) and ten sentences remove 77% and 84% of the damage. So "helps immediately if the convention is
  unseen, hurts if it is known" is a property of the convention mismatch, not of Amis/Tsou being tiny or unseen
  languages.
- **But the early gain is naming, not structure.** Naming is fully recoverable in principle (oracle rename gives
  back .272 / .082 with zero references) and nearly so in practice. A structural change is not: after fusion the
  curve has exactly the shape of the unshifted one, shifted up by .20; 5 to 50 sentences remove 1 to 7% of the
  penalty and every available sentence (644 / 886) removes only a quarter. The system can only repair structure
  for word forms it has seen whole in the references. This contradicts the claim as worded ("the gain comes
  mostly from structure"). The reading that fits all the evidence: on Amis and Tsou the structural errors are
  repaired because the references are the same story and 63 to 69% of the word tokens recur in them (section 2),
  not because a handful of sentences teaches a segmentation convention.
- **Wording for the paper**: "a handful of same-annotator sentences fixes tag naming anywhere (10 sentences: about
  80% of it) and fixes structure only for word forms that recur in those sentences; a systematic segmentation
  difference needs hundreds of sentences and is mostly still there with all of them."

LaTeX: `exp1_table.tex`, `exp1_snippet.tex`.

---

## 2. Same- vs other-annotator references at matched k (Tsou, Amis)

Files: `exp2_annotator.csv`, `exp2_tests.csv` (paired bootstraps), `exp2_raw_<lang>.csv`, `exp2_table.{md,tex}`,
`exp2_why.{csv,md}`.

Design. Each dev sentence is glossed by Core from k references and nothing else: k of the other dev sentences
(*same*, leave-one-out) or k random training rows of the language (*other*: GlossLM/ODIN/IMTVault examples,
177 for Tsou, 18 for Amis). Fresh draw per sentence, 20 seeds. No draft exists for the other-annotator rows, so
they cannot train the tag mapping; *same, no map* is the matched control (tag inventory only). Unlike the
published curve the other-annotator rows are not kept in the background of the *same* runs, hence .389 instead
of .395 at k=17. Coverage = share of dev word tokens found in the reference word lexicon; precision = share of
those whose most frequent reference gloss equals the gold word gloss.

**Tsou** (18 dev sentences of 14.8 words; other-annotator rows of 7.0 words). Raw draft .967; draft through the
pipeline with no references .858.

| k | other | same, no map | same | lexicon only: other / same | coverage other / same | precision other / same | same(no map) - other [95% CI] |
|---|---|---|---|---|---|---|---|
| 1 | .895 ± .011 | .754 ± .017 | .747 ± .016 | .995 / .843 | .05 / .19 | .10 / .88 | -.141 [-.164, -.117] |
| 2 | .910 ± .011 | .674 ± .026 | .668 ± .026 | .990 / .744 | .08 / .32 | .13 / .88 | -.236 [-.282, -.194] |
| 5 | .930 ± .011 | .547 ± .026 | .539 ± .025 | .981 / .582 | .17 / .50 | .12 / .90 | -.383 [-.438, -.328] |
| 10 | .934 ± .012 | .463 ± .019 | .453 ± .018 | .969 / .468 | .28 / .62 | .14 / .89 | -.471 [-.532, -.409] |
| 17 | .927 ± .010 | .397 | .389 | .950 / .387 | .34 / .69 | .17 / .89 | -.530 [-.591, -.462] |
| all other (177) | .915 | | | .921 / - | .64 / - | .15 / - | |

**Amis** (10 dev sentences of 8.1 words; other-annotator rows of 5.1 words). Raw draft .786; no references .690.

| k | other | same, no map | same | lexicon only: other / same | coverage other / same | precision other / same | same(no map) - other [95% CI] |
|---|---|---|---|---|---|---|---|
| 1 | .718 ± .019 | .610 ± .032 | .613 ± .034 | 1.000 / .855 | .03 / .20 | .00 / .93 | -.108 [-.149, -.066] |
| 2 | .748 ± .018 | .562 ± .026 | .566 ± .026 | 1.000 / .748 | .07 / .35 | .00 / .95 | -.186 [-.238, -.129] |
| 5 | .774 ± .015 | .425 ± .028 | .427 ± .026 | 1.000 / .573 | .12 / .56 | .00 / .96 | -.349 [-.437, -.249] |
| 9 | .797 ± .008 | .361 | .361 | 1.000 / .489 | .16 / .63 | .00 / .98 | -.436 [-.549, -.310] |
| all other (18) | .806 | | | 1.000 / - | .19 / - | .00 / - | |

All same-vs-other differences: p < .001 (18 of 18 Tsou sentences better at every k; 9 of 10 Amis, one tie).
Learned tag mapping (same vs same, no map): Tsou -.007 to -.010 (p = .003 at k=1, .41 at k=17), Amis +.003 (n.s.).

Why the other-annotator hits fail (`exp2_why.md`; top reference gloss of each covered word token against gold):

| | covered | exact | format only | tags differ | lexical gloss differs | morpheme count differs |
|---|---|---|---|---|---|---|
| Tsou, all 177 other | 138 of 215 (64%) | 21 (15%) | 24 (17%) | 23 (17%) | 59 (43%) | 11 (8%) |
| Tsou, same (LOO) | 148 of 215 (69%) | 131 (89%) | 0 | 7 (5%) | 6 (4%) | 4 (3%) |
| Amis, all 18 other | 15 of 81 (19%) | 0 | 12 (80%) | 1 (7%) | 2 (13%) | 0 |
| Amis, same (LOO) | 51 of 81 (63%) | 50 (98%) | 0 | 1 (2%) | 0 | 0 |

Takeaways

- **Other-annotator sentences of the same language do not help at any size; they hurt.** With no references the
  pipeline gives .858 on Tsou; adding 1 to 17 other-annotator sentences gives .895 to .934, all 177 give .915. The
  same number of same-annotator sentences gives .747 to .389. On Amis: .690 without, .718 to .806 with others,
  .613 to .361 with the same annotator.
- **It is not exposure.** At matched k the other-annotator rows cover fewer word tokens (they are half as long
  and not from the story), so matched k alone would not separate the two. Matched coverage does: all 177
  other-annotator Tsou rows cover 64% of the dev tokens, the same as 10 to 17 same-annotator sentences (62 to
  69%), and score .915 against .453 to .389, because only 15% of their hits carry the gold gloss against 89%.
  The failures are mostly a different lexical gloss for the same word (43%), then tag names (17%), formatting
  (17%) and morpheme count (8%). This supports "annotator, not language" and "not just tag names".
- **Caveats.** The same-annotator sentences are also the same story, so "same annotator" and "same text" are not
  separated here (the blocked split-half in ASSESSMENT.md prices adjacency at .05 to .07). The learned tag mapping
  contributes at most .01: on these two languages nearly all of the gain is the word lexicon. Amis has 15
  covered tokens in the other-annotator condition; its breakdown is an anecdote.

LaTeX: `exp2_table.tex`.

---

## 3. Nyangbo de-duplication

Files: `exp3_nyangbo.csv`, `exp34_sentence_mer.csv` (per sentence: draft, Core LOO, Core train-only, in_train flag),
`exp34_table.{md,tex}`. A dev sentence is *in train* if its transcription, lower-cased and reduced to letters and
digits, also occurs among the training rows of the language.

| subset | n | draft | Core references | Core | delta [95% CI] | p | better / worse |
|---|---|---|---|---|---|---|---|
| all | 225 | .184 | LOO dev (paper) | .114 | -.070 [-.093, -.048] | <.001 | 79 / 17 |
| all | 225 | .184 | train only | .113 | -.071 [-.093, -.049] | <.001 | 78 / 16 |
| **novel** | 103 | .168 | LOO dev (paper) | .140 | -.028 [-.061, -.001] | **.045** | 30 / 11 |
| **novel** | 103 | .168 | train only | .140 | -.028 [-.060, +.001] | **.058** | 29 / 11 |
| in train | 122 | .198 | LOO dev (paper) | .092 | -.106 [-.138, -.075] | <.001 | 49 / 6 |
| in train | 122 | .198 | train only | .090 | -.108 [-.139, -.078] | <.001 | 49 / 5 |
| Lezgi, novel | 50 | .278 | train only | .211 | -.066 [-.106, -.034] | <.001 | 23 / 3 |
| Natugu, novel | 97 | .083 | train only | .057 | -.027 [-.039, -.015] | <.001 | 35 / 4 |

Takeaways

- **Significance barely survives.** On the 103 novel Nyangbo sentences Core is better than the draft by .028
  (17% relative), with a 95% interval that touches zero: p = .045 with the paper's leave-one-out references,
  p = .058 with train-only references. Core wins on 30 sentences and loses on 11 (sign test p = .004), so the
  direction is not in doubt; the size is.
- The paper should report Nyangbo as "-.028 on sentences not in the training set (borderline), -.106 on the 54%
  that are", not as -.070. Lezgi and Natugu are unaffected (1 and 2 duplicated dev sentences).

---

## 4. Train-only references

Files: `exp4_train_only.csv`, `exp34_table.{md,tex}`. Core with no dev sentence in any lexicon
(`LangState(..., use_dev=False)`) against the draft. Track average: every language resampled separately, track =
unweighted mean of the language MERs.

| | n | draft | Core, train-only | delta [95% CI] | p | better / worse | Core, LOO dev (paper) | p (paper) |
|---|---|---|---|---|---|---|---|---|
| Gitksan | 42 | .239 | .231 | -.008 [-.031, +.018] | .500 | 16 / 6 | .122 | <.001 |
| Ainu | 214 | .088 | .090 | +.002 [-.012, +.015] | .814 | 13 / 18 | .075 | .038 |
| Lezgi | 51 | .272 | .207 | -.065 [-.104, -.033] | <.001 | 23 / 3 | .207 | <.001 |
| Natugu | 99 | .082 | .056 | -.026 [-.038, -.015] | <.001 | 35 / 4 | .054 | <.001 |
| Nyangbo | 225 | .184 | .113 | -.071 [-.093, -.049] | <.001 | 78 / 16 | .114 | <.001 |
| **existing_set average** | 631 | .173 | .139 | **-.034 [-.044, -.024]** | **<.001** | 165 / 47 | .115 (-.059) | <.001 |
| Japhug | 720 | .139 | .133 | -.006 [-.012, -.001] | .034 | 142 / 107 | .131 | .005 |

Takeaways

- **The track-level result holds without any dev sentence as reference**: .173 to .139, -.034 [-.044, -.024],
  p < .001. It is 58% of the gain the paper reports (-.059), and it rests on three languages (Lezgi, Natugu,
  Nyangbo), each p < .001 and each unchanged by the removal.
- **Gitksan and Ainu show no gain from the training data**: -.008 (p = .50) and +.002 (p = .81). Their reported
  gains (.239 to .122, .088 to .075) come entirely from the other dev sentences. For Gitksan this is the central
  claim again (31 same-source training sentences do nothing, 41 neighbouring dev sentences halve the error); it
  should be told that way. Japhug keeps a small significant gain (-.006, p = .034).

LaTeX: `exp34_table.tex` (train-only rows plus the Nyangbo novel / in-train split).

---

## Limits

- Experiment 1 uses one random bijection and one fusion rule on two languages. The fusion rule is an invented
  convention; real annotators differ in less regular ways. Under fusion the draft's segmentation stays in the old
  convention, so the transfer rule (surface morph lookup) cannot fire on fused morphs by construction: the result
  says what this system can do with a structural mismatch, not what any system could.
- In experiment 1, protocol `loo`, the first n-1 references are dev sentences of the same texts as the evaluated
  one. Protocol `pool` (training sentences only, no learned tag mapping) shows the same pattern, e.g. Natugu name
  .600, .291 at k=5, .246 at k=10; seg .286, .298, .300.
- Experiment 2 has 18 and 10 evaluation sentences from one story each.
- No p-value here is corrected for multiple comparisons.
