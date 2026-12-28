# Interlinea at the Field Matters 2027 Shared Task

Code, language cards, predictions and results for **"Interlinea at the Field Matters 2027 Shared Task: Training-Free
Annotator Adaptation of a Pretrained Multilingual Glosser"** (Md Sajid Alam, Tamim Ahmad, Nematullah Warsi).
The paper is in [`paper/main.pdf`](paper/main.pdf).

Tracks: `existing_set` (Gitksan, Hokkaido Ainu, Lezgi, Natügu, Nyangbo), `new_set` (Amis, Even, Japhug, Mukri
Kurdish, Tsou) and the optional surprise track (Sakha, Shughni).

## System

```
PolyGloss ByT5 draft (off the shelf, beam 4)  ->  Core  ->  [languages without a same-source training split] word-level hybrid with an LLM
```

- **Draft:** the released PolyGloss interleaved checkpoint (`lecslab/polygloss-byt5-interleaved-2025-12-28`, ~580M
  parameters), used without fine-tuning, with the prompt template of its training code.
- **Core** (`fm27/morph_compose.py`, preset `v7`): a training-free correction layer built from same-source reference
  sentences: a gated word lexicon, morpheme-level gloss transfer and a learned tag mapping, configured by one rule
  that depends only on whether a language has a same-source training split.
- **LLM branch** (`fm27/llm_gloss.py`): Qwen3-32B-AWQ via vLLM (greedy, thinking mode off), prompted with a language
  card (generic part in `fm27/cards_generic/` + an automatic part built from the references), all reference
  sentences, lexicon and dictionary evidence, candidate analyses of unattested words, the translation and the draft.
  Malformed outputs get one corrective retry and otherwise a fixed draft fallback (`fm27/llm_repair.py`).
- **Hybrid** (`fm27/hybrid.py`): Core's gloss for word forms attested in the references, the LLM's for the rest.

No model is trained or fine-tuned. The main submission in both tracks is `v9_main`.

**Official test MER (main run):** existing_set 0.210 (5th of 12 teams; organisers' baseline 0.288), new_set 0.478
(8th of 13; baseline 0.683), surprise 0.771. Per-run, per-language scores: [`results/test_scores_official.json`](results/test_scores_official.json).

## Repository layout

| Path | Contents |
|---|---|
| `fm27/` | All code: data building, PolyGloss inference, Core, LLM branch, hybrid, evaluation, submission building (code map: [`fm27/README.md`](fm27/README.md)) |
| `fm27/tuning/` | Selection and adoption rules, each written before its run, and the registered test predictions |
| `fm27/analysis/`, `fm27/audit/`, `fm27/linguist/`, `fm27/robustness/` | Scripts behind the paper's analyses and data audits |
| `fm27/cards_generic/` | Generic language cards used by the submitted runs (`cards*/` other than this: earlier, hand-written cards, used by no submitted run) |
| `kaggle_kernels/` | GPU jobs as run on Kaggle (2x T4); which job produced which file: [`kaggle_kernels/README.md`](kaggle_kernels/README.md) |
| `preds/` | Prediction files: drafts, Core, LLM runs, hybrids (dev and test) |
| `results/` | Summary JSON files behind every number in the paper |
| `submissions/` | Submitted CSVs per run and the Codabench upload ZIPs (`submissions/codabench/MANIFEST.md`) |
| `surprise/` | Optional surprise track: data builder, driver, card audit, outputs (`results_v2/` = submitted run; `results/` = superseded first run) |
| `paper/` | `main.pdf`, LaTeX sources and per-sentence analysis records (`paper/latex/*_extra/`) |
| `docs/` | System summary and reproduction guide |
| `tests/` | `check_release.py`: verifies every upload ZIP against the manifest (CPU, seconds) |
| `data/` | Empty: see [`data/README.md`](data/README.md) |

## Quick start (CPU)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# build data/{train,dev,test}.jsonl first (data/README.md), then:
python fm27/morph_compose.py --split dev --draft preds/pg_zs_dev.jsonl --preset v7 --out /tmp/core_dev.jsonl
# expected averages: 0.117 (existing_set) and 0.449 (new_set)
```

Check the release files: `python tests/check_release.py`. Full instructions: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Data and licences

Glossed data come only from the shared-task release, GlossLM and the SIGMORPHON 2023 shared task. They are **not
redistributed here**: several licences are non-commercial or forbid derivatives. `fm27/build_data.py` rebuilds the
unified files from the original sources, with all dev/test sentences filtered out of training. Public dictionaries
used as LLM evidence are also not redistributed. Licences of all sources are listed in the paper's Appendix A.

## Licence

Code and documentation: MIT ([`LICENSE`](LICENSE)). Data and dictionaries keep their original licences (see above).

## Citation

```bibtex
@inproceedings{interlinea-2027-fieldmatters,
  title     = {Interlinea at the {F}ield {M}atters 2027 Shared Task: Training-Free Annotator Adaptation of a Pretrained Multilingual Glosser},
  author    = {Alam, Md Sajid and Ahmad, Tamim and Warsi, Nematullah},
  booktitle = {Proceedings of the Field Matters Workshop},
  year      = {2027}
}
```
