# Reproducing the results

All commands run from the repository root (Python >= 3.10). Build `data/` first ([`data/README.md`](../data/README.md)).

## Environment

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

`torch` and `transformers` are imported by the CPU steps but only run on the GPU steps.

## CPU: development scores, split halves, submissions

```bash
python fm27/morph_compose.py --split dev --draft preds/pg_zs_dev.jsonl --preset v7 --out /tmp/core_dev.jsonl
#   per-language dev table; averages 0.117 (existing_set) and 0.449 (new_set); --preset uniform: 0.123
python fm27/splithalf.py eval          # Core vs LLM on held-out story halves -> results/splithalf.json
python fm27/hybrid_splithalf.py        # hybrid on the halves -> results/hybrid_splithalf.json
python fm27/evaluate.py /tmp/core_dev.jsonl

# main submission v9_main, rebuilt from the stored GPU outputs
export FM27_DEV_DRAFT=preds/pg_zs_dev.jsonl FM27_TEMPLATES=external/ST2027/data/phase_3
python fm27/tuning/repair_correct.py eval     # -> preds/llm_test_v9R.jsonl
python fm27/hybrid.py --core preds/v7_main_core_core_test.jsonl --llm preds/llm_test_v9R.jsonl --out /tmp/hybrid_test_v9.jsonl
bash fm27/build_submission.sh v9_main_rebuilt preds/pg_zs_b4_test.jsonl /tmp/hybrid_test_v9.jsonl v7 ami,tsu,eve,ckb
diff -r submissions/v9_main submissions/v9_main_rebuilt     # byte-identical

python fm27/make_results.py            # regenerates the summary files in results/ (about 10 minutes)
```

The analysis scripts read the per-sentence records from `paper/*_extra/`; create the links first:
`for d in paper/latex/*_extra; do ln -s latex/$(basename $d) paper/; done`

## GPU steps

- PolyGloss drafts: `fm27/polygloss_infer.py` (`kaggle_kernels/pg-test-beam4/run.py`).
- LLM runs: `fm27/llm_gloss.py` with `--backend vllm --model Qwen/Qwen3-32B-AWQ --tp 2` (`kaggle_kernels/*/run.py`;
  the final test runs are `llm-clean2`, `llm-evidence` and `llm-repair`).
- Surprise track: first `python surprise/build_surprise_data.py <ST2027>/data/surprise` (builds `surprise/data/*.jsonl`
  from the organisers' CSVs), then `python surprise/run_surprise.py draft|core|llm|hybrid` inside a work copy whose
  `data/dev.jsonl` and `data/test.jsonl` are `surprise/data/*.jsonl` (see the docstring); then
  `python surprise/make_surprise_submission.py surprise/results_v2` and `python surprise/card_audit.py`.

Quantised LLM inference is not bit-reproducible; the stored outputs in `preds/` and `surprise/results_v2/` are the
ones submitted.
