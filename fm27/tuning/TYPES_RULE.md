# Adoption rule for concordance word-type glossing (written 3 Dec 2026, before any result with the clean cards)

Background: concordance-based word-type glossing (`fm27/llm_types.py`) was only ever measured with the hand-written
cards and leave-one-out on the whole development set (`results/ablations.json`: lexicon + types + draft, Amis 0.315,
Tsou 0.374). It never went through the split-half protocol with the clean generic cards, the protocol every main-run
decision for Amis and Tsou has used.

Candidate: the new_set hybrid (Core's gloss for word forms attested in the references) where every unattested word
form takes the LLM's word-type analysis instead of the sentence-mode LLM gloss. One prompt per (reference set, word
type): the generic card plus the automatic card from the reference sentences, all reference sentences, analyses of
formally similar reference words, dictionary evidence, the PolyGloss draft glosses of the form, and up to 6
sentences (transcription and translation, no glosses) that contain the form, drawn from all development and test
inputs. Qwen3-32B-AWQ, thinking off, greedy. Spaces inside a type gloss become `.`; an empty or unparseable type
output falls back to the sentence-mode gloss.

This uses unlabelled test inputs beyond the sentence being glossed (allowed by the task rules: non-glossed public
data). If adopted, the paper states it for the main run.

Evaluation: `python fm27/splithalf.py types_eval` on the same splits, Core and sentence-mode LLM outputs as
`results/hybrid_splithalf.json` (minc 1).

Adopt the candidate for the new_set main run (ami, tsu, eve, ckb, as the hybrid was) only if BOTH hold:
1. it has a lower MER than the current hybrid on the blocked halves of both Amis and Tsou; and
2. it has a lower MER averaged over the random halves of the two languages.

Otherwise the main run keeps the current hybrid, and the type-mode test run is at most a contrastive run.

## Outcome (3 Dec 2026)

`results/hybrid_splithalf_types.json` (Kaggle kernel `kaggle/kernels/llm-types-sh/run.py`, 470 split-half and 1,400 test type
prompts), hybrid MER, minc 1:

| | current hybrid | with word-type glosses |
|---|---|---|
| Amis random / blocked | 0.423 / 0.443 | 0.402 / 0.511 |
| Tsou random / blocked | 0.440 / 0.499 | 0.510 / 0.548 |

Both conditions fail (blocked halves worse in both languages; random average 0.432 -> 0.456). Check of one
implementation detail, after the result: 60 of 470 outputs wrote the literal string `<TAB>` instead of a tab;
splitting on it gives Amis 0.374 / 0.463, Tsou 0.495 / 0.537, which still fails both conditions. The main run keeps
the current hybrid. The test outputs (`preds/types_test_generic_auto.jsonl`) are not submitted: the development
evidence says they would be worse, and the new_set already has four contrastive runs.
