# Isolated re-check of the Ainu setting (written 4 Dec 2026, before the check was run)

Why: the third review (finding A1) pointed out that the cross-fitted check of `fm27/tuning/select.py` splits a fixed
matrix of leave-one-out scores. Each of those scores was computed with all other development sentences as
references, so the half used for selection was glossed with labels of the held-out half, and the held-out half was
glossed with labels of the selection half and of itself. It checks the stability of the choice, not selection on
one half followed by prediction on the other. The paired bootstrap (p = .0002) also tests the setting chosen on the
whole development set, after the choice.

Check (`fm27/tuning/isolated.py`): Ainu only (the only language whose setting changed), the same 89 settings
(`grid.py`: GRID + GRID2), the same uniform setting, the same 42 splits as `select.py` (seeds 0–19, both
directions, and the blocked first/second half, both directions). For each split (A, B):
1. score every setting on A by leave-one-out, with references = training rows + A (B is not used);
2. choose the setting with the lowest MER on A (ties go to the uniform setting);
3. gloss every sentence of B with references = training rows + A, once with the chosen setting and once with the
   uniform setting.
Isolated gain = mean over splits of (MER of the chosen setting on B − MER of the uniform setting on B).

Decision, before upload:
- isolated gain < 0: Ainu keeps the v7 setting; the `existing_set` main run stays `v7_main`;
- otherwise: the `existing_set` main run becomes `v6_main_core` (uniform Ainu), and `v7_main` is a contrastive run.

Reported either way in the paper (Appendix "Selection of the Final Settings"), together with: how often the v7 Ainu
setting is the one chosen, the blocked-split gain on its own, and the earlier check described as what it is.
The `new_set` main run is not affected.

## Outcome (4 Dec 2026)

`results/tuning_isolated.json`: isolated gain -0.0206 MER (blocked split -0.0388); 41 of 42 splits below 0 (the
other +0.0002). Chosen on a half: `draft_only` 28 times, the v7 setting (`s0.9_keep_toff_draft`) 10, two other
transfer-off settings 4, the uniform setting never. Decision: Ainu keeps the v7 setting; the `existing_set` main
run stays `v7_main`. Every setting chosen on a half has transfer off, so the evidence supports the departure from
the one rule (transfer off) rather than the exact v7 setting; the paper says so.
