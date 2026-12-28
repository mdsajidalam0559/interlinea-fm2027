# Data

This folder is empty on purpose: the glossed corpora are not redistributed (several licences are non-commercial or
forbid derivatives). Build `data/{train,dev,test}.jsonl` from the original sources:

1. Shared-task release: `git clone https://github.com/field-matters/ST2027 external/ST2027`
2. GlossLM corpus: `lecslab/glosslm-corpus` on Hugging Face (downloaded by the build script)
3. SIGMORPHON 2023 shared-task data (raw files, as used by the PolyGloss code) under `external/`
4. Run `python fm27/build_data.py`

The build removes every training row whose id, transcription, gloss line or segmentation matches a dev/test
sentence, and for new_set languages also rows sharing a word 5-gram or a 20-character substring with a test input.
Expected sizes: train 7,600 rows, dev 1,383, test 1,806 (test rows carry inputs only).

The surprise-track data (Sakha, Shughni) are not redistributed either: `surprise/build_surprise_data.py` rebuilds
`surprise/data/*.jsonl` from the organisers' CSVs (`data/surprise/` of https://github.com/field-matters/ST2027).
