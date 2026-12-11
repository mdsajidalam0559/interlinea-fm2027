# Same-source precedence in Core's word lexicon (written 4 Dec 2026, before the candidate was run)

Origin (stated so the chronology is clear): after the third review, a diagnosis of the cached blocked split-half
predictions showed that, on Tsou, where Core and the LLM disagree on a word attested in the reference half, the LLM
is right 10 times and Core once. In every such case checked, Core's gloss was not the references' gloss: the word
lexicon adds the other-source training rows at weight 0.2, and many of them outvote a few same-source references
(Tsou `mo`: references `AUX.AF` x2 = 2.0, other-source `AV-Rea` x16 x 0.2 = 3.2). The hybrid then keeps Core's gloss
because the word is attested in the references, which contradicts the hybrid's own premise. The candidate below was
defined from this diagnosis on the same development sentences it is evaluated on.

Candidate (`src_prec`): for the four languages whose training rows all come from other sources and are already
down-weighted (Amis, Tsou, Even, Mukri Kurdish), the word lexicon consults the reference sentences first: if a word
form occurs in them, only the reference counts are used; the other-source rows count only for word forms absent from
the references. Leave-one-out removes the held-out sentence from the reference counts as before. Nothing else
changes (gate, morpheme lexicon, transfer, tag mapping, LLM outputs, hybrid rule). Ainu and the `existing_set` are
not affected; neither is Japhug.

Evaluation (`fm27/tuning/precedence.py`), on the same split halves and the same cached LLM outputs as
`results/hybrid_splithalf.json` (minc 1): hybrid MER with the candidate Core against the current hybrid, Amis and
Tsou, random and blocked. Also reported: Core alone (split halves, and leave-one-out for all four languages), and the
number of test words whose gloss changes in the `new_set` main run.

Adopt for the `new_set` main run only if BOTH hold:
1. the candidate hybrid is not worse than the current hybrid in any of the four cells (Amis/Tsou x random/blocked);
2. it is better on the mean of the four cells.

If adopted, the new main run is `v8_main` (`existing_set` identical to `v7_main`), `v7_main` becomes a contrastive
run, and the paper reports the chronology above. Otherwise the main runs stay as they are and the result is reported
in the appendix. Expected size of the test effect, stated in advance: smaller than on the halves, because at test time
all reference sentences (twice as many) count, so fewer words are outvoted.

## Outcome (4 Dec 2026)

`results/precedence.json` (`fm27/tuning/precedence.py`; the regenerated current split-half Core equals the stored
one on every row). Hybrid MER, minc 1:

| | current | with precedence |
|---|---|---|
| Amis random / blocked | 0.423 / 0.443 | 0.423 / 0.443 (identical) |
| Tsou random / blocked | 0.440 / 0.499 | 0.402 / 0.452 |

Core alone, Tsou halves: 0.493 / 0.566 -> 0.447 / 0.500; leave-one-out: Tsou 0.395 -> 0.387, the other three
unchanged. Both conditions hold.

Effect on the test submission: none. With all development sentences as references, no attested word form of the
four languages changes its top gloss, and Core's test output with precedence is identical to the submitted one in
all 510 sentences (`preds/v8_core_test_srcprec.jsonl`; the hybrid test output `preds/hybrid_test_srcprec.jsonl` is
byte-identical to `preds/hybrid_test.jsonl`). `v8_main` would be identical to `v7_main`, so no new run is built and
the submissions are unchanged. The defect handicapped the split-half evaluation (5–9 references per half), not the
submitted system. The paper reports the corrected split-half numbers in the appendix; the test predictions in
`TEST_PREDICTIONS.md` stay as written.

Note (5 Dec 2026): the name `v8_main` above was never used for this candidate (it changed no test output). The
`v8_main` that exists is the later main run from `fm27/tuning/EVIDENCE_RULE.md` (candidate analyses of unattested
words); `preds/v8_core_test_srcprec.jsonl` belongs to this file, not to that run.
