# Reliability-gated routing in the hybrid (written 5 Dec 2026, before any run of the candidate)

Why: second note, point 1. The hybrid gives Core's gloss precedence for every word form that occurs in the references,
even once and even when the references disagree about it. The note asks for a small shared decision rule using the
reference count, competing glosses, agreement between independent sources and compatibility with the context, with
its parameters estimated on separate folds. `PRECEDENCE_RULE.md` covered one part (competing sources inside Core's
lexicon) and changed no test output.

## Candidate

Unchanged: Core, the LLM outputs, and the whole-sentence fallback (if Core's line, the LLM's line and the
transcription are not word-aligned, the LLM line is kept). For each word w of an aligned sentence, with references R
(the reference half on split halves, the two references on episodes, all development sentences at test):

- n = occurrences of w (lexicon key) in R; G = glosses of w in R with counts; s = top count / n;
- c, l, d = the glosses of w from Core, the LLM and the draft (PolyGloss beam 1, the draft Core corrects).

Routing with parameters θ = (n_min, s_min, req_ref, ctx, draft_agree):

    if n == 0:                                   LLM   (unchanged)
    elif c == l:                                 c
    elif ctx and s < 1 and l in G:               l     (ambiguous in the references; the LLM picked one of their glosses)
    elif reliable or (draft_agree and c == d):   c     (reliable = n >= n_min and s >= s_min and (c in G or not req_ref))
    else:                                        l

Grid: n_min in {1, 2, 3}; s_min in {0, 0.5, 0.75, 1}; req_ref, ctx, draft_agree in {False, True}: 96 settings.
θ0 = (1, 0, False, False, False) is the current hybrid (verified to reproduce `results/hybrid_splithalf.json`).

## Evaluation and selection

Data: the Amis and Tsou split halves (`fm27/splithalf.py`), with the stored split-half Core
(`preds/splithalf_core.jsonl`) and LLM (`preds/splithalf_llm_generic_auto.jsonl`) outputs. Score: mean per-sentence
MER. Four cells: language × {random halves (mean over seeds), blocked halves}. A language's objective is the mean of
its two cells. Ties are broken in favour of θ0, then by grid order (listed values, first value first).

1. Cross-language check: θ_A minimises the Amis objective and is scored on Tsou; θ_T minimises Tsou's and is scored
   on Amis.
2. Pooled choice: θ* minimises the mean of the four cells.

Adopt θ* for the `new_set` main run only if ALL hold:
(a) neither held-out score is worse than θ0's on that language, and at least one is better;
(b) θ* is not worse than θ0 in any of the four cells, and better on their mean;
(c) on the two-reference episodes (`fm27/episodes.py`; LLM outputs of condition C1, the prompts of the current main
    run), the hybrid with θ* is not worse than with θ0 on Amis and on Tsou.

Otherwise the main run stays `v8_main` and the result is reported in the appendix.

If adopted: `v9_main` = `v8_main` with θ* routing at test (references = all development sentences of the language;
Core `preds/v7_main_core_core_test.jsonl`; LLM `preds/llm_test_c1_b4.jsonl`; draft `preds/pg_zs_b4_test.jsonl`);
its `existing_set` file must equal `v8_main`'s; `v8_main` becomes a contrastive run. Test scores are never used.

Caveats stated in advance: these are the same 28 development sentences on which the hybrid, the precedence rule and
the evidence rule were examined; only step 1 is held out, and only across languages. Even and Mukri Kurdish cannot be
evaluated (two sentences each); the rule is applied to them unchanged. No GPU is needed.

## Outcome (5 Dec 2026; `results/reliability.json`, `fm27/tuning/reliability.py`)

θ0 reproduces `results/hybrid_splithalf.json` on the halves and the `v8_main` hybrid on test, line for line.

| setting | Amis random / blocked | Tsou random / blocked | episodes (C1) Amis / Tsou |
|---|---|---|---|
| θ0 (current) | 0.423 / 0.443 | 0.440 / 0.499 | 0.486 / 0.669 |
| θ_A = ctx (chosen on Amis) | 0.414 / 0.443 | 0.440 / **0.503** | |
| θ_T = req_ref (chosen on Tsou) | 0.423 / 0.443 | 0.399 / 0.442 | |
| θ* = req_ref + ctx (pooled) | 0.414 / 0.443 | 0.399 / 0.446 | 0.486 / 0.580 |

(a) fails: the setting chosen on Amis is worse than θ0 on Tsou (objective 0.4715 against 0.4695), and the setting
chosen on Tsou equals θ0 on Amis. (b) and (c) hold. **Not adopted**; the main run stays `v8_main`. Reading: the two
languages prefer different parts of the rule (Amis: let the LLM choose among the references' competing glosses; Tsou:
keep Core's gloss only if the references give it), so no part chosen on one language is supported by the other.
θ* would have changed 13 of 510 test sentences (Tsou 11, Even 2; 15 words). No setting is better than θ0 in all four
cells; 20 of 96 are nowhere worse.
