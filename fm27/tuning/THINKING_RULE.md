# Adoption rule for the thinking-mode LLM (written 2 Dec 2026, before any thinking-mode result was seen)

Candidate: the new_set hybrid (Core's gloss for word forms attested in the references, else the LLM's) with the LLM
run in Qwen3 thinking mode (temperature 0.6, top-p 0.95, top-k 20, seed 0; generic + automatic card), instead of the
current non-thinking greedy LLM (`preds/splithalf_llm_generic_auto.jsonl`, `preds/llm_test_clean2_b4.jsonl`).

Evaluation: `python fm27/hybrid_splithalf.py preds/splithalf_llm_generic_auto_think.jsonl results/hybrid_splithalf_think.json`
against `results/hybrid_splithalf.json` (same splits, same Core, same hybrid rule).

Adopt the thinking-mode LLM for the new_set main run only if BOTH hold:
1. the thinking hybrid has a lower MER than the current hybrid on the blocked halves of both Amis and Tsou; and
2. it has a lower MER averaged over the random halves of the two languages.

Otherwise the main run keeps the current hybrid, and the thinking-mode run is at most a contrastive submission.

## Outcome (2 Dec 2026)

`results/hybrid_splithalf_think.json` against `results/hybrid_splithalf.json` (hybrid MER, minc 1):

| | current | thinking |
|---|---|---|
| Amis random / blocked | 0.423 / 0.443 | 0.393 / 0.484 |
| Tsou random / blocked | 0.440 / 0.499 | 0.428 / 0.536 |

Condition 1 fails (thinking is worse on the blocked halves of both languages); condition 2 holds (random average
0.432 -> 0.410). The main run keeps the current hybrid; the thinking-mode test run is at most a contrastive run.
All 128 thinking outputs finished their reasoning (none cut off).
