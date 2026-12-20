# Codabench upload files (built by fm27/make_codabench.sh; each ZIP holds only predictions.csv)

| ZIP | sha256 | CSV | how the run was built (see docs/REPRODUCE.md) |
|---|---|---|---|
| `existing_set/1_v9_main.zip` | `0139a95c687891ba…` | `submissions/v9_main/existing_set_test.csv` | preset v7 (byte-identical to `v8_main` and `v7_main`) |
| `existing_set/2_v6_main_core.zip` | `bdd9a671dcebe747…` | `submissions/v6_main_core/existing_set_test.csv` | preset uniform |
| `new_set/1_v9_main.zip` | `5a3d90b03cd76977…` | `submissions/v9_main/new_set_test.csv` | preset v7, hybrid (Core + preds/llm_test_v9R.jsonl: `v8_main`'s LLM outputs with format repair, fm27/tuning/REPAIR_RULE.md) for ami/tsu/eve/ckb |
| `new_set/2_v8_main.zip` | `03915684119c422e…` | `submissions/v8_main/new_set_test.csv` | the main run before format repair: preset v7, hybrid (Core + preds/llm_test_c1_b4.jsonl: candidate analyses of unattested words, fm27/tuning/EVIDENCE_RULE.md) for ami/tsu/eve/ckb |
| `new_set/3_v7_main_core.zip` | `ad9d8105954bf219…` | `submissions/v7_main_core/new_set_test.csv` | preset v7 |
| `new_set/4_v6_contrastive_llm.zip` | `9acfd61679ab9aa6…` | `submissions/v6_contrastive_llm/new_set_test.csv` | preset uniform, LLM sentences (preds/llm_test_clean2_b4.jsonl) for ami/tsu/eve/ckb |
| `new_set/5_v7_contrastive_think.zip` | `354728940febb4cc…` | `submissions/v7_contrastive_think/new_set_test.csv` | preset v7, hybrid with preds/llm_test_think_b4.jsonl for ami/tsu/eve/ckb. **Prepared but not uploaded to Codabench.** |
| `new_set/6_v7_main.zip` | `9da7719b01c4f576…` | `submissions/v7_main/new_set_test.csv` | preset v7, hybrid (Core + preds/llm_test_clean2_b4.jsonl); the earlier main run, kept so that the test predictions P1-P4 and the effect of the hints are checkable |

Draft for every run: preds/pg_zs_b4_test.jsonl (PolyGloss interleaved, beam 4). Main run in both tracks: v9_main (`fm27/tuning/repair_correct.py eval`, then fm27/hybrid.py and fm27/build_submission.sh); v8_main was rebuilt by fm27/apply_evidence.sh.

## Inputs of the LLM branch (sha256, first 16 hex digits)

| File | sha256 |
|---|---|
| `fm27/cards_generic/ami.md` | `df639aeccf0cbe4e` |
| `fm27/cards_generic/ckb.md` | `42e573087c25d095` |
| `fm27/cards_generic/eve.md` | `f2cc1e36ec77d8c6` |
| `fm27/cards_generic/jya.md` | `388ee499df43a439` |
| `fm27/cards_generic/tsu.md` | `3539d280159301e3` |
| `preds/llm_test_clean2_b4.jsonl` | `7dfb9b8c84f04886` |
| `preds/llm_test_think_b4.jsonl` | `a5ceeaa2ee25c59c` |
| `preds/pg_zs_b4_test.jsonl` | `9fae5a7b08b18ab9` |
| `preds/pg_zs_dev.jsonl` | `a0b5dffeb36070e8` |
| `preds/hybrid_test.jsonl` | `87af49fa2b69c008` |
| `preds/hybrid_test_think.jsonl` | `5e360c4210d831cc` |
| `preds/llm_test_hints_b4.jsonl` | `71fef9bd468f406c` |
| `preds/llm_test_c1_b4.jsonl` | `b5424cd51d6f316f` |
| `preds/hybrid_test_c1.jsonl` | `59471caf8e139c22` |
| `preds/repair_retries.jsonl` | `a9d78a13dcd142f4` |
| `preds/llm_test_v9R.jsonl` | `939cf0d984c4480f` |
| `preds/hybrid_test_v9.jsonl` | `e4c033f55383d836` |
| `data/train.jsonl` | `ea340e4cac1b1f05` |
| `data/dev.jsonl` | `d6f96000e39a5b45` |
| `data/test.jsonl` | `8dc4d71e167c975d` |

Automatic card parts are rebuilt from the reference sentences by `fm27/splithalf.py:auto_card` (no stored file).

## Optional surprise track (added 9 Dec)

| ZIP | sha256 | CSV | how the run was built |
|---|---|---|---|
| `surprise/1_surprise_v9_main.zip` | `5e543ee12e0aa2d9…` | `submissions/surprise_v9_main/surprise_test.csv` | new_set main system unchanged (Core low-resource settings + LLM C1 + repair R + hybrid), `surprise/run_surprise.py` (v2 run, `surprise/results_v2/`), `surprise/make_surprise_submission.py surprise/results_v2`; Sakha rows then Shughni rows |

## Official test scores

The organisers' per-language test scores for every uploaded run are in `results/test_scores_official.json` (from https://github.com/field-matters/ST2027, `results/`).
