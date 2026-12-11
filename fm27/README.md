# `fm27/`: code map

All scripts run from the repository root (`python fm27/<script>.py ...`) and print their usage with `--help`
or in their module docstring. Rules in `tuning/*.md` were written before the run they govern.

## Submitted pipeline

| Step | Script | Role |
|---|---|---|
| Data | `build_data.py` | Unified `data/{train,dev,test}.jsonl` from the original sources; dev/test sentences filtered out of training |
| Draft | `polygloss_infer.py` | PolyGloss ByT5 (interleaved checkpoint), beam search, n-best; parses glosses and segmentation |
| Core | `morph_compose.py` | Training-free correction layer (preset `v7`), built on `lexicon.py`, `morph_lexicon.py`, `convention.py`, `rerank.py`, `compose.py` |
| LLM branch | `llm_gloss.py` | Qwen3-32B-AWQ via vLLM, language card (`cards_generic/`) + evidence; `morph_hints.py`, `episodes.py`, `dictionary.py` build the evidence |
| Format repair | `llm_repair.py` | One corrective retry, then a fixed draft fallback (`tuning/REPAIR_RULE.md`) |
| Hybrid | `hybrid.py` | Core's gloss for attested word forms, the LLM's for the rest |
| Output | `hygiene.py`, `make_submission.py`, `build_submission.sh`, `make_codabench.sh` | Validated CSVs and Codabench ZIPs |
| Scoring | `evaluate.py`, `test_scores.py` | Official `glossing` scorer, per language and track |

## Selection, analyses and audits

| Folder / script | Contents |
|---|---|
| `tuning/` | Pre-registered rules (`*_RULE.md`, `TEST_PREDICTIONS.md`) and the scripts that apply them |
| `splithalf.py`, `hybrid_splithalf.py` | Split-half protocol used to fix the hybrid rule without test data |
| `analysis/` | Error decomposition, component effects, significance, beam oracle, learning curve |
| `audit/` | Data-overlap and memorisation audits (PolyGloss corpus, fieldwork sources, new_set) |
| `robustness/`, `linguist/` | Appendix robustness and linguistic-analysis experiments |
| `resources/` | Dictionary lexicon building, coverage and leak checks |
| `figures/` | Paper figures |
| `make_results.py` | Recomputes paper numbers not produced elsewhere into `results/*.json` |

## Not used by any submitted run (kept because the paper reports them)

| Script / folder | Paper use |
|---|---|
| `finetune_polygloss.py`, `fewshot_cv.py` | Fine-tuning and few-shot LoRA ablations (Appendix) |
| `cards/`, `cards_v1/`, `cards_v2/` | Earlier hand-written language cards (card ablation, contrastive runs) |
| `final.py`, `configs/` | Earlier config-driven pipeline (v1) |
| `baseline_lookup.py` | Lookup baseline |
| `consistency.py`, `llm_types.py`, `synthetic_validate.py` | Negative or exploratory results reported in the Appendix |
| `ainu_split_check.py` | Ainu split audit |
| `run_detached.sh` | Helper for long local runs |
