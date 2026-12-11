# GPU jobs

Each folder holds the `run.py` executed as a Kaggle notebook (2x T4). Paths under `/kaggle/working` are Kaggle's
working directory; the repository is copied to `/kaggle/working/fm`. Outputs were downloaded into `preds/`.

| Job | Script(s) | Output in `preds/` | Used by |
|---|---|---|---|
| `pg-zeroshot` | `polygloss_infer.py`, `evaluate.py` | `pg_zs_dev.jsonl` | dev draft (all runs) |
| `pg-test-beam4` | `polygloss_infer.py` | `pg_zs_b4_test.jsonl` (merged from per-language parts) | test draft (all submitted runs) |
| `llm-clean2` | `llm_gloss.py` | `llm_test_clean2_b4.jsonl` | `v6_contrastive_llm`, `v7_main` |
| `llm-evidence` | `llm_gloss.py` (+ candidate analyses) | `llm_test_hints_b4.jsonl` → `llm_test_c1_b4.jsonl` (`fm27/apply_evidence.sh`) | `v8_main` |
| `llm-repair` | `llm_gloss.py`, `tuning/repair_correct.py` | `repair_retries.jsonl` | `v9_main` (main run) |
| `llm-think-test` | `llm_gloss.py` (thinking mode) | `llm_test_think_b4.jsonl` | `v7_contrastive_think` |
| `llm-dev`, `llm-ablate`, `llm-halves`, `llm-splithalf`, `llm-types-sh`, `llm-think-sh` | `llm_gloss.py`, `splithalf.py` | dev / split-half outputs | rule selection and ablations |
| `llm-test`, `llm-test-main`, `llm-test-b4`, `llm-final` | `llm_gloss.py` | earlier test runs | superseded, kept for the record |
| `pg-ft`, `pg-ft-final` | `finetune_polygloss.py` | `results/finetune_eval.json` | fine-tuning ablation only |

The surprise track ran on a Vultr A16 server instead; its driver is `surprise/run_surprise.py`.
