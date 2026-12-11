# Test-set predictions (written 3 Dec 2026, before any test score or test gold was seen)

All submitted runs are final (commit aa9c314). The predictions below are what the development evidence says the
test scores should show. They are checked by `python fm27/test_scores.py` once the organisers release test scores
or test gold; the paper reports every one of them, whichever way it comes out.

Runs (all in `submissions/`): `v7_main` (main), `v6_main_core` (Core under the one rule), `v7_main_core` (Core only),
`v6_contrastive_llm` (Core + whole-sentence LLM for ami/tsu/eve/ckb), `v7_contrastive_think` (hybrid with the LLM in
thinking mode).

| id | prediction (lower MER) | languages | development evidence |
|---|---|---|---|
| P1 | `v7_main` < `v6_main_core` | Ainu (the only language where they differ) | leave-one-out 0.075 vs 0.104; cross-fitted gain -0.028; paired bootstrap p = .0002 (`results/tuning_selection.json`) |
| P2 | `v7_main` (hybrid) < `v7_main_core` (Core only) | Amis, Tsou | blocked split halves: Amis 0.443 vs 0.492, Tsou 0.499 vs 0.566 (`results/hybrid_splithalf.json`) |
| P3a | `v7_main` (hybrid) < `v6_contrastive_llm` (LLM alone) | Amis | blocked halves 0.443 vs 0.475 |
| P3b | `v6_contrastive_llm` (LLM alone) < `v7_main` (hybrid) | Tsou | blocked halves 0.446 vs 0.499 |
| P4 | `v7_main` < `v7_contrastive_think` | Amis, Tsou | blocked halves: Amis 0.443 vs 0.484, Tsou 0.499 vs 0.536 (`results/hybrid_splithalf_think.json`); the random halves point the other way (0.423 vs 0.393, 0.440 vs 0.428) |

No prediction for Even and Mukri Kurdish (2 development sentences each) or for the levels of MER: the development
scores (`v7_main`: 0.117 `existing_set`, 0.449 `new_set`) are leave-one-out on other sentences and other stories,
so the test can differ in either direction.

Test: the test-set difference in the predicted direction. With per-sentence gold, a paired bootstrap over test
sentences (10,000 resamples, per-sentence MER, whose mean is the official MER) gives a two-sided p; a prediction counts as confirmed when the
difference has the predicted sign, and as significantly confirmed when also p < .05.

## Clarifications added 4 Dec 2026 (third review, A10 and A11; the predictions above are unchanged)

- The development scores quoted in the last paragraph (0.117, 0.449) are Core-only leave-one-out MER. The `new_set`
  main run is the hybrid, which can only be scored on held-out halves (`results/hybrid_splithalf.json`).
- "Before any test gold was seen" refers to scores and the shared-task test gold. `fm27/build_data.py` reads the
  public SIGMORPHON 2023 test files (glosses and segmentations) of Gitksan, Lezgi, Natugu and Nyangbo, only to drop
  training rows that copy them; no score was computed from them.
- On 4 Dec the segmentation column of `v7_main` and `v7_contrastive_think` (`new_set`) was filled with the draft's
  segmentation for the 510 hybrid rows (previously blank); the glosses are unchanged.

## Main-run change, 4 Dec 2026 (predictions above unchanged)

By the rule in `fm27/tuning/EVIDENCE_RULE.md` (fixed and amended before its GPU run), the `new_set` main run became
`v8_main`: `v7_main` with the LLM prompts of the four low-resource languages extended by candidate analyses of
unattested words (225 of 510 test prompts regenerated). `v8_main`'s `existing_set` file is byte-identical to
`v7_main`'s. P1 to P4 refer to `v7_main` as written and are checked on it: `v7_main` is uploaded as a contrastive
`new_set` run. One added prediction, from the episodes (`results/episodes.json`):

| id | prediction (lower MER) | languages | development evidence |
|---|---|---|---|
| P5 | `v8_main` < `v7_main` | Amis | two-reference episodes: hybrid 0.486 vs 0.512 (Tsou unchanged on the episodes; no prediction for Tsou, Even, Mukri Kurdish) |

## Main-run change, 6 Dec 2026 (predictions above unchanged; none added)

By the rule in `fm27/tuning/REPAIR_RULE.md` (fixed before its GPU run), the main run became `v9_main`: `v8_main` with
format repair of malformed LLM outputs. Its `existing_set` file is byte-identical to `v8_main`'s; its `new_set` file
differs in 2 rows (`amis_sent_test_164`, `tsou_sent_test_101`). P5 refers to `v8_main` as written and is checked on
it: `v8_main` is uploaded as a contrastive `new_set` run. No prediction is registered for `v9_main` against `v8_main`
(two rows differ).
