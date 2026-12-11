# Evidence for unseen word forms, tested on two-reference episodes (written 4 Dec 2026, before any run)

Why: the third review's second note (points 3 and 6). Even and Mukri Kurdish weigh 40% of the `new_set` average,
have two development sentences each, and almost all their test words are unattested in the references (reference
lexicon coverage about 7% and 5%), so their glosses come from the LLM's handling of unseen forms. The note asks for
better evidence for unseen forms, selected on episodes from languages with more data rather than tuned on the four
Even/Mukri sentences.

Episodes (`fm27/episodes.py`): Amis and Tsou, 7 episodes each: references = 2 development sentences (6 random pairs,
seeds 0-5, and the first two sentences of the story), targets = all other development sentences of the language.
Everything reference-dependent (automatic card, reference lexicon, Core, hybrid routing, hints) is built from the 2
references only. Even and Mukri Kurdish: 2 one-reference episodes each (reported, too small for the decision).

Conditions (Qwen3-32B-AWQ, thinking off, greedy; prompts otherwise as the submitted LLM run):
- C0: the current prompt (generic + automatic card, references, 3 GlossLM sentences, attested analyses, dictionary
  entries, translation, draft);
- C1: C0 plus "analyses of unattested words" (`fm27/morph_hints.py`): affixes attested in segmented glossed rows
  (references first, other-source rows marked as such) matched against the word, shown only when the remaining stem
  is attested in the references or the public dictionary. Same procedure for every language; nothing hand-written;
  the hint block was fixed (including the stem requirement) before any episode was run;
- C2: C0 without dictionary entries (diagnostic only: how much dictionary evidence matters).

Decision. Adopt C1 for the `new_set` main run (LLM test run regenerated with C1 for ami, tsu, eve, ckb; hybrid
routing unchanged) only if BOTH hold:
1. the hybrid with C1 has a lower MER than the hybrid with C0 on both Amis and Tsou (mean over the 7 episodes);
2. the LLM alone with C1 has a lower MER than with C0 on the mean of the two languages.
Otherwise the main run is unchanged, and C1 is reported (and, if its test run exists, at most a contrastive run).

The same Kaggle session also produces the C1 test outputs, so that an adopted C1 can be submitted without a second
GPU session; they are not looked at before the decision, and test scores are never used.
Budget cap: one Kaggle session of 2x T4 (about 1,030 prompts).

## Amendment (4 Dec 2026, before any GPU run or result)

A dry run of the prompts showed that the hints fire only in Amis episodes (41 of 56 target prompts) and in none of the
Tsou ones: Tsou's other-source rows carry no segmentation, and two references give too few affixes. C1 prompts for
Tsou are therefore identical to C0, and condition 1 as written ("lower on both Amis and Tsou") could not be met by
construction. On the test set the hints would change 225 of 510 prompts (Amis 144, Tsou 19, Even 33, Mukri 29).

Amended decision (the only language where the episodes exercise C1 is Amis):
1. the hybrid with C1 has a lower MER than with C0 on the Amis episodes; and
2. the LLM alone with C1 has a lower MER than with C0 on the Amis episodes.
Where a C1 prompt equals the C0 prompt, the C0 output is reused (no second generation), so Tsou is unchanged by
construction. Caveat stated in advance: this is a weak basis (10 distinct Amis sentences, one language), and the
Even and Mukri hints cannot be validated at all; if adopted, the paper says so.
For the test set, only the 225 prompts that change are generated; the other 285 keep the submitted outputs.

## Outcome (4 Dec 2026, Kaggle 2x T4, kernel `kaggle/kernels/llm-evidence`; `results/episodes.json`)

Mean per-sentence MER over the episodes (Amis: 7 episodes, 56 target sentences; Tsou: 7, 112):

| | Core | LLM C0 | LLM C1 | LLM C2 | hybrid C0 | hybrid C1 | hybrid C2 |
|---|---|---|---|---|---|---|---|
| Amis | 0.553 | 0.549 | **0.519** | 0.606 | 0.512 | **0.486** | 0.566 |
| Tsou | 0.800 | 0.586 | 0.586 | 0.602 | 0.669 | 0.669 | 0.688 |
| Even (2 one-reference episodes) | 0.629 | 0.659 | 0.659 | 0.588 | 0.624 | 0.624 | 0.588 |
| Mukri Kurdish (2) | 0.733 | 0.658 | 0.658 | 0.825 | 0.658 | 0.658 | 0.825 |

Both amended conditions hold on Amis (hybrid 0.512 -> 0.486; LLM 0.549 -> 0.519): **C1 adopted** for the `new_set`
main run (`v8_main`). 42 episode prompts changed under C1 (41 Amis, and 1 Mukri Kurdish one-reference prompt not
mentioned in the amendment's dry-run note; its output equals C0's), and 37 Amis outputs differ from C0. As stated in
advance, the basis is weak (10 distinct Amis sentences, one language) and the Even and Mukri hints are not validated.
C2 (no dictionary entries) is worse on Amis, Tsou and Mukri Kurdish and better on Even (two sentences).
Test: 225 prompts regenerated with C1 (ami 144, tsu 19, eve 33, ckb 29), merged over `preds/llm_test_clean2_b4.jsonl`
-> `preds/llm_test_c1_b4.jsonl` -> `preds/hybrid_test_c1.jsonl` -> `submissions/v8_main` (`fm27/apply_evidence.sh`);
its `existing_set` file is byte-identical to `v7_main`'s. `v7_main` is kept as a contrastive run so that the test
predictions fixed for it stay checkable and the test effect of C1 can be measured.
