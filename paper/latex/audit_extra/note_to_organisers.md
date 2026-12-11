# Note to organisers (draft)

While preparing training data we noticed that the GlossLM corpus linked in the task README
(`lecslab/glosslm-corpus`, a single `train` file) contains every SIGMORPHON 2023 dev and test sentence for
Gitksan, Lezgi, Natugu and Nyangbo, with gold segmentation and glosses. All ST2027 dev/test inputs for these
languages are among them. The rows are marked only by their `id` prefix (`st_dev_`, `st_test_`). We suggest
advising participants to drop these rows, or to use `lecslab/glosslm-corpus-split`. Because the 2023 data
repeats sentences across splits, 48% of Nyangbo test inputs also occur in `st_train_` rows. Separately, the
stand-alone NINJAL Ainu release places 534 of 588 Ainu test ids in its train split. We are happy to share our
scripts.
