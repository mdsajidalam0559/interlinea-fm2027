# Novelty, robustness and publishability assessment

Scope: `paper/main.tex` + sections as of 2026-11-23, the code in `fm27/`, `results/*.json`,
`paper/analysis_extra/`, `paper/audit_extra/`. Citation keys are those of `paper/refs.bib`.
All numbers are development MER. Four things in this file are **new measurements made for this
assessment** (CPU, scripts in `fm27/figures/`); they are marked NEW and stored in
`robustness_checks.json` and `fig_llm_cards_paired.csv`.

## 0. Four findings that change what the paper can say

These came out of reading the code against the text and of two cheap runs. Fix them before anything else.

1. **The leak-free LLM does not beat the Core system.** NEW paired bootstrap (10,000 resamples) of
   LLM-with-generic-card minus Core: Amis +.106 [-.017, +.257], p = .10 (2 sentences better, 4 worse);
   Tsou -.037 [-.082, +.007], p = .10 (8 better, 3 worse). No card vs Core: Amis +.105 (p = .05),
   Tsou -.054 (p = .07). Only the full card, which contains the held-out sentence's content, is
   significantly better (Amis -.114, p = .015; Tsou -.096, p < .001). The abstract, contribution 2,
   Figure 1's caption, section 3.6 and the conclusion all still say the LLM "improves all four" and
   "replaces the composed output". On leak-free evidence the LLM is worse on Amis, indistinguishable on
   Tsou and Even, and better on Mukri Kurdish by one of two sentences.
2. **A generic card adds nothing over no card** (Amis .467 vs .466, Tsou .358 vs .341, Even .624 vs
   .665, Mukri .517 vs .642). The whole card effect in the earlier numbers was leakage. This agrees with
   `aycock2025llmsreallylearntranslate` (gains come from the parallel examples, not the explanations)
   and should be reported as such: it is a clean negative result with a leak control, and it is more
   interesting than the positive one it replaces.
3. **The Core numbers of the `existing_set` languages are leave-one-out too, and for Gitksan and Ainu
   the whole gain comes from the other development sentences.** `morph_compose.LangState` puts
   train + all other dev sentences into the lexicons for every language. The paper says "For the
   existing languages and Japhug we report MER on the official development set", which a reader will
   take as train-only references. NEW, Core with train-only references (dev removed entirely):

   | | PolyGloss | Core, LOO dev refs (paper) | Core, train-only refs |
   |---|---|---|---|
   | Gitksan | .239 | .122 | **.231** |
   | Ainu | .088 | .075 | **.090** |
   | Lezgi | .272 | .207 | .207 |
   | Natugu | .082 | .054 | .056 |
   | Nyangbo | .184 | .114 | .113 |
   | `existing_set` average | .173 | .115 | **.139** |
   | Japhug | .139 | .131 | .133 |

   The protocol is defensible (the test system does add dev to the references) but it must be stated,
   and the Gitksan result must be described as "the 41 other development sentences halve the error",
   not as an effect of the 112 training sentences. On Ainu the system with train-only
   references is no better than the draft.
4. **Leave-one-out inside one story overstates the surprise-language result by about a third.** NEW
   blocked two-fold (gloss each half of the story from the other half): Amis .492 (LOO .361), Tsou .566
   (LOO .395). Part of this is fewer references (5 and 9 instead of 9 and 17); the learning curve gives
   .440 for Amis at 5 random references and about .50 for Tsou at 9, so adjacency inside the story is
   worth a further .05 to .07. The honest expectation for test is around .5 to .6, still far below
   the draft (.79, .97).

5. **Four fifths of the Nyangbo gain sits on sentences that are duplicated in the training set.** NEW,
   development sentences whose normalised transcription also occurs in the training rows versus the
   rest: Nyangbo duplicated (n = 122) .198 to .092, novel (n = 103) .168 to .140. The gain on novel
   sentences (-.028) is a quarter of the gain on duplicated ones (-.106). Lezgi and Natugu have one and
   two duplicated dev sentences, so their gains are clean (Lezgi novel .278 to .211, Natugu .083 to
   .055). A by-product worth one sentence in the paper: even with an identical sentence in the
   references the Core system scores .092 on Nyangbo, which is a direct estimate of annotator
   inconsistency and a floor for any exact-match system.

One definitional gap: the rule "fewer than 100 reference sentences" does not classify Gitksan cleanly.
Gitksan has 31 same-source training sentences (plus 81 GlossLM rows of other provenance) and 42
development sentences, so under the paper's own definition of reference sentences it is below 100,
yet it is treated as a 100+ language. Either define the count as "glossed sentences of the language in
a convention the draft model was trained on" or say that Gitksan is assigned by hand.

## 1. Novelty

Blunt summary: the system is a competent assembly of known parts; the method is not the contribution.
The contribution is three empirical findings (when same-annotator evidence helps and when it hurts;
what the draft's errors on an unseen convention consist of; that card gains were leakage) and a data
audit. Write the paper around those.

### C1. Training-free adaptation layer (gated word lexicon, morpheme transfer, tag mapping)

- **Closest prior work.** Dictionary post-correction of a neural glosser for Gitksan
  (`he-etal-2023-sigmorefun`); the mutable, inference-time-extensible morpheme lexicon of CWoMP
  (`alper2026cwompmorphemerepresentationlearning`: Lezgi .26 to .19 with a train lexicon, .14 extended);
  per-word gloss distributions from training data as evidence (`elsner-liu-2025-prompt`);
  post-correction restricted to lexical glosses (`yang-etal-2024-multiple`); the lookup baselines of
  every shared task since `moeller-hulden-2018-automatic`. Adaptation to an annotator's convention is
  named as the open problem by `rice-etal-2025-interdisciplinary` and by PolyGloss itself
  (`ginn-etal-2026-massively`, which proposes LoRA for it).
- **Genuinely new.** (i) The combination applied as post-editing of a released multilingual glosser
  with no gradient step. (ii) The transfer rule's condition "replace only if the draft's gloss was
  *never* seen for this segment in this slot", which is what makes it safe (Eq. 4 in
  `formalism.tex`). (iii) Evidence that a gate matters in one direction only: with a known convention
  an ungated small lexicon makes things worse (Nyangbo .185 to .252 at five sentences).
- **Incremental.** The lexicon itself, the share threshold, the learned tag substitution table (a
  most-frequent-alignment table), the per-track rule. A reviewer will call these heuristics, correctly.
- **Defensible claim.** "A training-free post-editing layer that moves a released glosser towards the
  annotator of the test set; it lowers development MER on eight of ten languages." Do not write "we
  propose a method for convention adaptation". Do not call the system training-free without the
  qualifier that it consumes glossed reference sentences at inference time, including the development
  set at test time.

### C2. Open-weight LLM for the four low-resource surprise languages

- **Closest prior work.** In-context glossing with retrieved examples (`ginn-etal-2024-teach`);
  word-by-word prompting with concordances and gloss distributions (`elsner-liu-2025-prompt`); an LLM
  correcting a small supervised model's draft, which is exactly this configuration
  (`liang-etal-2026-hybrid`, also `yang-etal-2024-multiple`, `shandilya-palmer-2025-boosting`);
  grammar-book and dictionary prompting (`tanzer2024benchmarklearningtranslatenew`,
  `aycock2025llmsreallylearntranslate`, `almendra-etal-2026-resources`).
- **Genuinely new.** Nothing in the method. What is new is the control: the same prompts with no card,
  a generic card and a card written from the evaluated sentences, which shows the card effect to be
  leakage, and the finding that the LLM loses to the lexicon layer on all six languages with real
  training data on identical 40-sentence subsets.
- **Defensible claim.** "An open-weight LLM given all reference sentences in its prompt is not reliably
  better than the lexicon layer even below 20 reference sentences, and a language card helps only when
  it has seen the sentence." Present it as a negative result. If the LLM stays in the main `new_set`
  submission, justify it by something other than development MER (see robustness check 1).

### C3. How much annotation is needed, and what the draft gets wrong

- **Closest prior work.** Roughly logarithmic gains with in-context examples (`ginn-etal-2024-teach`);
  LoRA adaptation to Vamale from 50 to 380 sentences (`ginn-etal-2026-massively`, figure only); a small
  in-domain corpus beating a dictionary (`almendra-etal-2026-resources`); gains flattening after 10 to
  15 retrieved examples (`liang-etal-2026-hybrid`); the user-study observation that conventions limit
  usefulness (`rice-etal-2025-interdisciplinary`).
- **Genuinely new.** (i) The crossover: same-annotator sentences help from the first one when the
  draft model has not seen the convention and hurt below 100 to 2,000 sentences when it has. I found
  no prior paper that reports the harmful regime. (ii) The decomposition showing that tag naming is
  16 to 28% of the draft's errors on Amis and Tsou and that segmentation and word-count mismatches
  are larger, with an oracle-rename ceiling (.530, .766) well above what the lexicon reaches. This
  corrects the intuitive reading of Rice et al. ("it is the labels").
- **Weak point.** "Unseen convention" is confounded with "language barely seen by the draft" and with
  lexical repetition inside one story; "known convention" is confounded with the draft possibly having
  trained on the development set (P3). Two languages and 28 sentences carry the unseen-convention
  arm. The existing data already contain one useful control that the paper does not use: at k = 0 the
  Tsou lexicon holds 177 *other-annotator* Tsou sentences and moves MER only from .967 to .915, while
  17 same-annotator sentences reach .395. That contrast is the cleanest evidence for "annotator, not
  language" and belongs in the text.
- **Defensible claim.** "In this task, ..." with the two-language caveat; the rule of thumb in the
  conclusion ("a handful if unseen, a few hundred if seen") should be worded as an observation on two
  and four languages respectively, not as guidance.

### C4. Pitfalls in the permitted data

- **Closest prior work.** General contamination and overlap studies (`dodge-etal-2021-documenting`,
  `magar-schwartz-2022-data`, `sainz-etal-2023-nlp`, `lewis-etal-2021-question`,
  `elangovan-etal-2021-memorization`); PolyGloss mentions contamination risk for closed LLMs. No
  overlap audit of GlossLM or PolyGloss corpora against shared-task splits was found.
- **Genuinely new.** The audit itself, and one fact with reach beyond this task: SIGMORPHON 2023
  repeats sentences across its own splits (50.2% of Nyangbo and 37.9% of Lezgi test transcriptions
  occur in the official training split). That affects how every published Nyangbo and Lezgi number
  since 2023 should be read and is the most citable sentence in the paper. The scorer behaviour (P4)
  is a real bug report.
- **Incremental or weak.** P1 is documented upstream (id prefixes, a split release exists); say
  "easy to miss", which the paper does. P3 is a hypothesis from reading code. As long as the probe is
  pending it must not appear in the abstract or conclusion, and "may reflect P3" as the explanation of
  the Ainu exception contradicts P2 (Ainu dev is the one set known to be held out from PolyGloss).
- **Defensible claim.** "An audit of the permitted corpora against the shared-task splits, with
  filters." Keep the tone of a service to the organisers; `note_to_organisers.md` is the right
  companion.

## 2. Robustness

### Solid

| Conclusion | Why it holds |
|---|---|
| Core beats the draft on Lezgi, Natugu, Nyangbo, Japhug | paired bootstrap p <= .004; unchanged with train-only references (NEW); settings chosen on the other half give the same scores within .003 |
| Core beats the draft on Amis and Tsou by a large margin | -.42 and -.57 under LOO; still -.29 and -.40 under blocked two-fold (NEW) |
| Tag naming is a minority of the draft's errors on Amis and Tsou | oracle rename is an upper bound and still leaves .530 / .766 |
| A full card inflates LOO | card ablation; v2 cards with verbatim dev analyses reach .100 on Mukri |
| LLM loses where training data exist | six languages, identical 40-sentence subsets, margins up to 3x |
| Audit counts P1, P2, P4 | exact string and id matching, scripts in `fm27/audit/` |

### Fragile

| Conclusion | Problem |
|---|---|
| "LLM improves all four surprise languages" | false on leak-free evidence (finding 1) |
| `existing_set` .173 to .115 | .139 with train-only references; Gitksan and Ainu gains are in-text LOO effects (finding 3) |
| Ainu gain (p = .038) and the Ainu exception | exception chosen on the evaluated sentences; no gain without dev references; .101 under the uniform preset. Report the uniform preset (.120) as the headline and the exception as a contrastive run |
| `new_set` .651 to .450 | carried by 28 sentences from two stories; Even and Mukri contribute zero information but two fifths of the average; blocked evaluation gives about .50 and .57 for the two informative languages |
| Bootstrap intervals for Amis and Tsou | sentences of one story are not independent; intervals condition on the story and are too narrow |
| Nyangbo gain | 122 of 225 dev transcriptions occur in the training rows; the gain is -.106 on those and -.028 on the other 103 (finding 5). 48% of the Nyangbo *test* inputs are duplicated too, so the test score will show the same mixture |
| The 100-sentence threshold | no language has between 18 and about 590 same-source references, so any threshold in that range gives the same development scores; the learning curves put the crossover at 100 to 2,000 depending on language. The data support "has the draft model seen this convention", not a count |
| "Known convention hurts below a few hundred" | the draft may have trained on these dev sets (P3), which makes the draft look better and the lexicon look worse than on test |
| Japhug .139 to .131 | 692 of 720 dev sentences are in GlossLM; the 28 unseen ones (.275 to .200) are the meaningful number, with n = 28 |
| Few-shot LoRA comparison | fold 0 of a two-fold CV, one seed |
| Everything involving the LLM | one greedy run of a quantised model; no variance estimate |
| Test-time behaviour | lexicon coverage of test tokens is 44% (Amis), 53% (Tsou), 7% (Even), 5% (Mukri); LOO coverage inside the story is far higher |

### Cheap checks still worth running

Checks 0a, 0b and 0c are done (results above). The rest are ordered by value per hour.

| # | Check | Cost | Expected outcome | What it would prove |
|---|---|---|---|---|
| 0a | Core with train-only references (done, `robustness_checks.json`) | CPU 3 min | as in finding 3 | which gains come from in-text neighbours |
| 0b | Blocked two-fold for Amis and Tsou (done) | CPU 1 min | as in finding 4 | size of the within-story optimism |
| 1 | **LLM under the blocked protocol and on a coverage-matched subset**: rerun the 28 sentence-mode prompts (generic card) with references from the other half of the story only; compare with Core blocked (.492, .566) | two T4s, under 30 min | LLM degrades less than Core because it also reads the translation and the draft; Amis about .50, Tsou about .45 | the only evidence that could justify the LLM in the main `new_set` run; if it does not win here, submit Core as main |
| 0c | Duplicate-stratified scores (done, `robustness_checks.py dup`) | CPU seconds | as in finding 5 | whether the lexicon generalises or memorises; ties the audit to the system section |
| 2 | **Paired bootstrap on the novel sentences only** for Nyangbo (n = 103) and Japhug unseen (n = 28), Core versus draft, from `sentence_mer.csv` | CPU seconds | Nyangbo novel -.028 is borderline; Japhug unseen -.075 significant | whether the claim "significant on all eight usable languages" survives de-duplication |
| 3 | **Same-annotator versus other-annotator references at matched k** (Tsou: k of the 177 GlossLM sentences at weight 1 versus k of the 17 dev sentences; Amis likewise with 18) | CPU 10 min | other-annotator curve stays near the draft (.92 at 177 already), same-annotator curve falls | separates convention from language exposure; the paper's title claim rests on this |
| 4 | **Synthetic convention shift on a known-convention language**: apply a random bijection to the tag inventory of Lezgi and Natugu gold (naming-only shift), optionally also a segmentation change (merge the two most frequent suffix pairs), rerun the learning curve with tag mapping on | CPU 30 to 60 min | naming-only shift is repaired by the mapping within 5 to 10 sentences; the segmentation shift is not, and needs the lexicon | a controlled version of the error-decomposition claim on languages with enough data for tight intervals; this is the experiment that would lift the analysis from two anecdotal languages to a result |
| 5 | **Recipe sweep along the learning curve**: for Lezgi, Natugu, Nyangbo at k = 20, 50, 100, 200, 500 run both recipes of Eq. 6 (gate on / gate off) and c_min = 1, 2, 3 | CPU 30 min (`lc_gate_check.py` covers part) | gated recipe wins at every k; count-aware gate removes most of the small-k penalty | whether the rule should be stated on r or on convention exposure; fixes the threshold criticism |
| 6 | **P3 probe**: draft model on SIGMORPHON dev versus test of Arapaho, Tsez, Uspanteko (500 sentences each) | one T4, about 1 h | dev clearly below test if dev was in pre-training. A free indication exists already: against PolyGloss's published test MER our dev scores are far lower for the four SIGMORPHON languages (Gitksan .239 vs .597, Lezgi .272 vs .357, Natugu .082 vs .142, Nyangbo .184 vs .222) and almost equal for Ainu (.088 vs .095), the one language whose dev set is known to be held out | turns P3 from hypothesis into finding, or removes it |
| 7 | Leave-one-language-out choice of the shared settings (c_min, s_min, transfer share on nine languages, score the tenth) | CPU 1 to 2 h on a 3x3x2 grid | same settings selected in every fold | answers "tuned on dev" more convincingly than the two-fold split |
| 8 | Japhug restricted to the 28 unseen sentences as the reported number, with interval; Core with the uniform preset as headline | none (numbers exist) | .275 to .200 | honest Japhug and Ainu rows |
| 9 | Finish few-shot LoRA fold 1 and report both folds with the blocked Core number at the same reference count | local GPU, running | LoRA stays behind Core | the "training-free beats few-shot fine-tuning below 20 sentences" claim, which is a selling point |

## 3. Publishability

**(a) Shared-task system paper: accept, likely in the upper half once the open items are closed.**
Strengths that task organisers reward: both tracks, a clear description, significance tests, a
learning curve, an error decomposition, and an audit that is useful to every other participant.
Conditions: fill the `\tbd` items (test scores, team name, licences); rewrite the LLM claims per
finding 1; state the LOO protocol for all languages (finding 3); report the uniform preset as the
headline; resolve or demote P3. A system paper is not rejected for modest novelty, but it is marked
down for claims the numbers do not carry, and at the moment the abstract makes one.

**(b) Main-venue or Findings extension: not in the current form; plausible with about two more
experiments.** The method would be judged as heuristics and the central analysis rests on two
languages and 28 sentences from one story each. What a Findings-level version needs:

1. The unseen-convention arm on more data: the test sets of Amis, Tsou, Even, Mukri once gold is
   released, plus the synthetic convention shift (check 4) on Lezgi, Natugu, Nyangbo, Japhug.
2. The convention-versus-language control (check 3) and a comparison with LoRA adaptation at equal k,
   since PolyGloss proposes LoRA for exactly this problem.
3. P3 settled, and the SIGMORPHON internal-duplication finding developed into a short re-evaluation
   of published systems on de-duplicated test sets.
4. One stronger learned baseline in the adaptation role (CWoMP's extensible lexicon is the obvious
   one).

With these it becomes "what a pretrained glosser needs from a new annotator", which is a real paper.
Without them it is a good shared-task paper.

**What would make it a highlighted-paper candidate at the workshop.**

1. Prediction then confirmation: state before test gold is released what test MER the blocked and
   coverage-matched protocols predict (about .5 to .6 for Amis and Tsou), then report how close it
   was. A small-data paper that predicts its own generalisation gap is rare.
2. The synthetic-shift experiment as the centrepiece figure next to the real learning curve.
3. The audit confirmed by the organisers and by the probe, with the filters released as a script.
4. The card-leak control as a methodological warning for LLM-with-grammar-card work generally: three
   bars per language make the point (`fig_llm_cards`).
5. Formal statement of the decision rule and protocol, so the system is reproducible from the paper.

## 4. Why prose-only is a weakness here, and where formalism and figures pay

The paper is prose-only because it was written as a narrative of decisions, with the numbers placed
in sentences. That costs it in three specific ways.

1. **The method is a set of threshold rules, and prose leaves them ambiguous.** Section 3.2 says a word
   "overrides the draft with its most frequent gloss if that gloss was seen at least c times with a
   share of at least s. When the share is below 0.9, the draft's gloss is kept if it is one of the
   glosses the lexicon has." A reader cannot tell what happens when the share is below 0.9 and the
   draft's gloss is not attested (the lexicon wins anyway), whether counts are weighted (they are, .2
   for other-source rows), or what "same slot" means in transfer. The code answers each in one line;
   a four-case equation does the same on paper (`formalism.tex`, Eq. 3 to 6). Writing it out also
   exposed two places where the text and the code differ: the tag normaliser upper-cases any
   capitalised tag of up to four letters whether or not that lands in the inventory, and the mapping
   rewrites any draft morpheme aligned with a tag, not only tags.
2. **The evaluation protocol is the paper's main validity question and it is described in two
   sentences.** Which sets enter which table for which language is exactly what Eq. 7 states, and
   stating it would have prevented finding 3. For a paper whose fourth contribution is about leaks,
   an explicit protocol is part of the argument.
3. **The results are comparisons across ten languages of very different size, and a 14-row table
   hides both the pattern and the uncertainty.** Table 1 prints .629 for Even next to .131 for Japhug
   with the same weight; nothing shows that one is two sentences and the other 720. A bar chart with
   intervals and n under each language (`fig_main_results`) shows at a glance that the track average
   is driven by Amis and Tsou, that their intervals are wide, and that Even and Mukri carry no
   information. The card ablation is a three-way contrast whose whole point is that one bar is not
   comparable; hatching it says so without a footnote (`fig_llm_cards`). The error decomposition is
   compositional data, currently an appendix table plus eight percentages in running text; a stacked
   bar is its natural form and frees those lines (`fig_error_decomposition`).

Where not to add formalism: the LLM prompt, the audit, the card construction. They are procedures and
lists; prose and a table are right for them. Do not add notation that is used once.

| Element | Where it earns its space | What it replaces |
|---|---|---|
| Eq. 1 (MER) | section 2.1 | the prose definition; makes the clamp and the two averaging steps explicit, which P4 and the "40 sentences count as much as 588" remark both depend on |
| Eq. 2, 3 (lexicon, composition) | section 3.2 | ambiguous prose; defines c and s, which the settings table and the gate ablation use |
| Eq. 4 (transfer) | section 3.3 | "known in the same slot with a dominant gloss" |
| Eq. 5 (mapping) | section 3.4 | "aligned in at least 60% of cases" |
| Eq. 6 (rule) | section 3.6 | the settings sentence; makes "one rule per track" checkable |
| Eq. 7 (protocol) | section 2.2 | the evaluation paragraph |
| `fig_main_results` | section 4, top of page | most of Table 1 (ablation rows move to the appendix) |
| `fig_llm_cards` | section 4, LLM paragraph | two `\tbd` rows and five in-text numbers |
| `fig_error_decomposition` | section 5 | eight in-text percentages; the appendix table stays as the exact record |
| `fig_pitfalls` | appendix "Audit Counts", or section 6 if space allows | nothing; supports P1 to P3 visually |
