# Selecting among Core-corrected beams (written 5 Dec 2026, before any candidate was scored)

Why: second review of bundle 4, part B ("what to do to win"). Applying Core to each of the draft's four beams and
choosing the best corrected beam with the gold would lower `existing_set` development MER from 0.117 to about 0.091
(reviewer's oracle diagnostic); an agreement-only selector made it worse (0.124). The review proposes a small shared
selector over the *corrected* candidates, adopted only if it transfers across languages.

## Candidates

For every development sentence of the five `existing_set` languages (git, ain, lez, ntu, nyb): Core, preset `v7`
(the main configuration), leave-one-sentence-out exactly as in the main development evaluation
(`morph_compose.LangState`, `hold`/`release`), applied to each of the four PolyGloss beams of `preds/pg_zs_dev.jsonl`
(the beam's gloss line and segmentation as the draft; nothing else changed). Candidate 1 is the current system
(sanity check: identical to `preds/v7_dev.jsonl` on every row). A candidate keeps its beam's segmentation.

## Features (all observable at prediction time; reference statistics exclude the held-out sentence)

Per candidate, each as the difference from candidate 1 of the same sentence:
1. beam rank (indicators for ranks 2, 3, 4);
2. draft score of the beam minus that of beam 1;
3. correction extent: share of words where Core's output differs from the beam's own word gloss;
4. reference support: share of words whose output gloss is one of the reference lexicon's glosses for the word;
5. reference conflict: share of words with a lexicon entry whose output differs from the entry's top gloss;
6. whole-line fallback: 1 if Core kept the beam's line whole (not word-aligned), else 0;
7. morpheme-count deviation: |morphemes of the candidate − median over the four candidates| / words;
8. consensus: share of the candidate's words equal to the same position in at least two of the other three
   candidates (0 for positions that do not align).

## Model and selection (no tuning)

Ridge regression (numpy closed form, standardised features, intercept, lambda = 1.0) predicting
d = MER(candidate) − MER(candidate 1) for candidates 2–4 (per-sentence MER, official scorer), with sample weights
that give each training language the same total weight. For a sentence, the candidate with the lowest predicted d
replaces candidate 1 only if that predicted d < 0. Ties: candidate 1, then lower rank.

## Evaluation

Leave-one-language-out: for each of the five languages, train on the other four, apply to it. Score: the official
per-language MER (mean of per-sentence MER); macro = mean over the five languages (the track's ranking).

## Adoption (all must hold)

(a) macro MER of the selector ≤ macro MER of `v7` − 0.005;
(b) no language worse than `v7` by more than 0.003;
(c) without Ainu (macro over git, lez, ntu, nyb), the selector is not worse than `v7`;
(d) at test, the share of sentences whose candidate changes is at most twice the leave-one-language-out share on
    development, for every language (a guard against a shifted score distribution; dev sentences behave like
    training data for the draft model).

If (a)–(c) hold: the selector is trained on all five languages' development candidates and applied to the test set
(Core `v7`, references = training rows + all development sentences, four beams of `preds/pg_zs_b4_test.jsonl`).
If (d) then holds, `v9_main` = `existing_set` from the selector, `new_set` identical to `v8_main`; it becomes the
main run in both tracks and `v8_main` a contrastive run. Otherwise the main run stays `v8_main` and the result is
reported in the appendix. Test scores are never used.

Caveats stated in advance: development MER of PolyGloss-based systems may be optimistic (dev data behave like
training data for the draft model), so beam scores on dev may be better calibrated than on test; condition (d) only
partly guards against this. Japhug and the four low-resource languages are not touched.

## Outcome (5 Dec 2026; `results/beamsel.json`, `fm27/tuning/beamsel.py`)

Candidate 1 reproduces `preds/v7_dev.jsonl` on every row; the gold-chosen best corrected beam reproduces the
reviewer's oracle (macro 0.0905).

| MER (leave-one-language-out) | git | ain | lez | ntu | nyb | macro |
|---|---|---|---|---|---|---|
| `v7` (candidate 1) | 0.122 | 0.075 | 0.220 | 0.054 | 0.114 | 0.117 |
| selector | 0.125 | 0.083 | 0.218 | 0.056 | 0.122 | 0.121 |
| oracle (gold choice) | 0.112 | 0.031 | 0.193 | 0.039 | 0.079 | 0.091 |
| beam changed / gloss output changed / sentence MER lower / higher | 2 / 2 / 0 / 1 | 23 / 22 / 6 / 9 | 7 / 4 / 1 / 2 | 5 / 5 / 1 / 3 | 38 / 24 / 7 / 12 | 75 / 57 / 15 / 27 |

(a), (b) and (c) all fail: the selector is worse than `v7` on four of five languages and raises sentence MER on more
sentences than it lowers it (27 against 15). **Not adopted**; the main run stays `v8_main`, and the test-time step was not run. Reading: the better
corrected beams exist, but the observable signals do not identify them across languages; the largest weight is on
the draft's own score, which already ranks beam 1 first.

Wording corrected after the second review of bundle 5: different beams can give the same gloss after Core, so the
selector changed the beam on 75 sentences but the gloss output on 57; "corrected / damaged" meant sentence MER lower /
higher. Numbers and decision unchanged (rerun: identical macro scores and coefficients).

