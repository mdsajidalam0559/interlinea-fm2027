# Candidate analyses on the original split halves (written 5 Dec 2026, before any run)

Why: second review of bundle 4 (A2, part B). The candidate analyses of unattested words (`EVIDENCE_RULE.md`) were
adopted for `v8_main` on two-reference Amis episodes; the gain is fragile (one sentence gives 62% of it, the episode
with the first two sentences as references gets worse, sentence-bootstrap interval [-0.057, +0.001];
`results/episode_sensitivity.json`) and no Tsou episode prompt received analyses. The review asks for one paired
C0/C1 comparison on the original split halves (a larger reference budget), with identical inference settings.

## Run

`fm27/tuning/halves_hints.py llm` on Kaggle (Qwen3-32B-AWQ, vLLM, 2x T4, thinking off, greedy; the settings of the
submitted runs): for every split of `fm27/splithalf.py` (three random seeds and the blocked split, two folds each)
for Amis and Tsou, the current prompt (C0: generic + automatic card from half A, half-A references, lexicon,
dictionary, draft) and the same prompt with candidate analyses built from half A and the other-source rows (C1).
Both conditions in one vLLM session; C1 prompts identical to C0 (no analysis fires; dry run: 69 of 112) reuse that
session's C0 output. Dry run: C1 differs in 39 Amis and 4 Tsou prompts.

## Evaluation

`halves_hints.py eval`: hybrid (current routing, Core's gloss for attested words; `reliability.route` with theta0)
from the stored split-half Core outputs (`preds/splithalf_core.jsonl`) and each condition's LLM outputs. Score: mean
per-sentence MER per cell (language x {random, mean over seeds; blocked}); a language's objective is the mean of
its two cells.

## Decision

`v8_main` stays the main run only if the C1 hybrid is not worse than the C0 hybrid on the Amis objective AND on the
Tsou objective. Otherwise the `new_set` main run reverts to `v7_main` (the hybrid without candidate analyses; its
`existing_set` file is identical) and `v8_main` becomes a contrastive run. LLM-alone scores are reported, not
decisive. Test scores are never used.

Caveats stated in advance: within-story evidence (the same 28 sentences); a larger reference budget than at
Even and Mukri Kurdish test time, so it cannot validate them; vLLM outputs are not bit-reproducible (C0 is
compared with the stored split-half run line by line and reported).

## Outcome (5 Dec 2026; `results/halves_hints.json`; kernel log in `kaggle/out/llm-halves/`)

C1 differed from C0 in 39 Amis and 4 Tsou prompts, as in the dry run. The C0 lines equal the stored split-half run
in 39 of 40 Amis and 70 of 72 Tsou targets.

| MER, random / blocked | Core | LLM C0 | LLM C1 | hybrid C0 | hybrid C1 |
|---|---|---|---|---|---|
| Amis | 0.427 / 0.492 | 0.455 / 0.475 | 0.411 / 0.463 | 0.423 / 0.443 | **0.363 / 0.432** |
| Tsou | 0.493 / 0.566 | 0.427 / 0.450 | 0.426 / 0.450 | 0.440 / 0.503 | 0.439 / 0.503 |

Objectives (hybrid C0 -> C1): Amis 0.433 -> 0.397, Tsou 0.4715 -> 0.4708. Neither is worse: **`v8_main` stays the
main run.** The gain is again concentrated: of the 40 Amis targets 14 improve, 9 worsen and 17 are unchanged, and
two sentences (amis_sent_009, amis_sent_004) give 84% of the net gain. Within-story evidence; it says nothing about
Even or Mukri Kurdish.

Uncertainty (added after the second review of bundle 5; not part of the decision rule): the 40 Amis targets are 40
target evaluations covering ten distinct sentences. Averaging each sentence's paired hybrid differences within the
random and within the blocked condition, weighting the two equally, and bootstrapping the ten sentences gives an Amis
objective difference of -0.036, 95% interval [-0.081, +0.005]. The result supports keeping v8 under the stated rule;
it does not establish a reliable gain on new stories. The paired C0 is a re-run, not the earlier run of Table 2 (109
of 112 lines identical), hence Tsou blocked 0.503 here against 0.499 there.
