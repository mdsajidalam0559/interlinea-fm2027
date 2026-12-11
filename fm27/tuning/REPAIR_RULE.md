# Format repair (R) and correction of unsupported words (C) (written 6 Dec 2026, before any run)

Why: review of bundle 6, "what to improve the leaderboard score". (1) The LLM parser drops valid answers written with
literal `<TAB>` or Unicode spaces as separators (development: 3 outputs); (2) three v8 test outputs are malformed
(`amis_sent_test_027`: a missing row and a row mixing two words; `amis_sent_test_164`: explanations inside gloss cells;
`tsou_sent_test_101`: `...` as glosses) and pass into the hybrid; (3) Even and Mukri Kurdish depend almost entirely on
the LLM (reference-lexicon coverage of test tokens 7.1% and 5.3%), so a second, evidence-grounded pass over unsupported
words might help. Only (1) and (2) address observed failures; (3) is a bet and may make answers worse.

Code: `fm27/llm_repair.py`, `fm27/tuning/repair_correct.py` (both committed with this rule). Model, decoding and
prompts as in `v8_main` (Qwen3-32B-AWQ, greedy, non-thinking; the C1 sentence prompt).

## R: recovery, validation, one corrective retry, fixed fallback

- Recovery: literal `<TAB>`, `<tab>`, `\t` and Unicode space characters are read as column separators.
- Valid output: exactly one row per word, in order; the first column equals the word ignoring case and punctuation; the
  gloss cell is non-empty, has no whitespace and contains a letter or digit.
- An invalid output gets one retry: the same conversation plus a corrective user turn listing the problems
  (`llm_repair.retry_message`). A valid retry replaces the output.
- Still invalid: predetermined fallback (`llm_repair.fallback`): llm_gloss's own positional/key parse of the recovered
  text, with every missing or unusable cell replaced by the draft's gloss of that word (draft word-aligned), else `???`.
- No gloss is written by hand.
- Scan before the rule (validity only, no scores): invalid outputs are 1 of 112 halves targets, 1 of 172 episode
  targets and 3 of 510 test outputs (the three above).

## C: correction of unsupported words (on top of R)

For every target whose R-hybrid is word-aligned and has at least one word not attested in the references: the same C1
prompt (card, references, other-source examples, lexicon evidence, dictionary entries, candidate analyses, draft) with
the final instruction replaced by the current hybrid analysis, each word marked FIXED (attested in the references: Core's
gloss, copied unchanged) or CHECK (keep or revise), and the same output format. Valid output (as above): CHECK words take
the new gloss, FIXED words keep the current one. Invalid output: the R answer is kept (no retry).

## Evaluation (development only; test gold is never read)

Hybrid MER (official scorer, per sentence, averaged) of `v8` (stored outputs), `R` and `RC` on six cells: original
split halves, Amis and Tsou x random / blocked (C1 outputs, `preds/halves_llm_C1.jsonl`, Core from
`preds/splithalf_core.jsonl`); two-reference episodes, Amis and Tsou (`preds/episodes_llm_C1.jsonl`, Core per episode
`preds/episodes_core_v7.jsonl`, which reproduces `results/episodes.json`). Objective per language = mean of random and
blocked halves.

## Adoption

- R is adopted if R is not worse than v8 in any of the six cells.
- C is adopted (only together with R) if all hold, comparing RC with R:
  1. neither the Amis nor the Tsou objective is worse;
  2. the mean of the two objectives improves by at least 0.005;
  3. neither blocked-halves cell is worse by more than 0.005;
  4. neither episode cell (Amis, Tsou) is worse by more than 0.005.
- Outcome: if C is adopted, `v9_main` (new_set) = Core + hybrid from the RC test outputs; else if R is adopted,
  `v9_main` = Core + hybrid from the R test outputs; else `v8_main` stays main. `v9_main`'s `existing_set` is
  byte-identical to `v8_main`'s. `v9_main` becomes the main run in both tracks; `v8_main` becomes a contrastive run.
  The decision is never revisited from leaderboard scores.

The test-side retry and correction outputs are generated in the same GPU session (test inputs only, no labels) and used
only as the rule decides. Caveats in advance: the development evidence is from two stories; nothing here validates
changes on Even or Mukri Kurdish, which carry 40% of the track score.

## Outcome (6 Dec 2026; `results/repair_correct.json`; GPU run on Kaggle, outputs `preds/repair_retries.jsonl`, `preds/correct_outputs.jsonl`)

Hybrid MER, v8 / R / RC:

| Cell | v8 | R | RC |
|---|---|---|---|
| halves Amis random | .3626 | .3601 | .3392 |
| halves Amis blocked | .4315 | .4315 | .4381 |
| halves Tsou random | .4389 | .4340 | .4327 |
| halves Tsou blocked | .5027 | .5027 | .5113 |
| episodes Amis | .4860 | .4860 | .4900 |
| episodes Tsou | .6688 | .6658 | .6645 |

Objectives: Amis .3971 / .3958 / .3887; Tsou .4708 / .4683 / .4720.

- R is not worse than v8 in any cell: **R adopted**.
- C fails conditions 1 (Tsou objective worse), 2 (mean gain .0011 < .005) and 3 (Tsou blocked +.0086 > .005); condition 4 holds: **C not adopted**.
- `v9_main` = Core + hybrid (`fm27/hybrid.py`) on `preds/llm_test_v9R.jsonl`. Test LLM lines changed by R: Amis 2, Tsou 1 (the three malformed outputs; 2 valid after the retry, 1 fallback). After the hybrid, `new_set` differs from `v8_main` in 2 rows (`amis_sent_test_164`, `tsou_sent_test_101`; for `amis_sent_test_027` the hybrid line is the same under v8 and R), `existing_set` is byte-identical.
- `v9_main` is the main run in both tracks; `v8_main` is a contrastive run in `new_set` (in `existing_set` it is byte-identical to `v9_main` and not uploaded twice).
- Rerun check: an identical second session (another account, same kernel) reproduced `repair_retries.jsonl` byte for
  byte, so `v9_main` is reproduced exactly. `correct_outputs.jsonl` matched on all 249 development items and differed on
  16 of 498 test items (batched GPU decoding is not bit-exact); C used the development items only and was not adopted.
