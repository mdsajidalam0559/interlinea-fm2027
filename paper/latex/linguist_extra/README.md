# Linguist-facing analyses (DIRECTION.md R3, R4, R5)

All numbers are on **dev**, official `glossing` scorer for every MER (per-sentence normalised morpheme Levenshtein,
clamped at 1, mean over sentences). CPU only, one process, < 1 GB; the GlossLM parquet is never loaded; test labels
are never read; no existing file was edited. Code: `fm27/linguist/`. Outputs: this directory.

Systems: **draft** = PolyGloss zero-shot top beam (`preds/pg_zs_dev.jsonl`); **Core** = `morph_compose` preset
`uniform` (the main system). Sanity check: my leave-one-out run reproduces `preds/uniform_dev.jsonl` exactly
(1383/1383 gloss lines identical, `log_exp1.txt`).
Groups: **known convention** = Gitksan, Ainu, Lezgi, Natugu, Nyangbo, Japhug; **unseen convention** = Amis (10
sentences), Tsou (18). Even and Mukri Kurdish (2 dev sentences each) are in the raw CSVs of experiment 1 only; Core
changes nothing on them and they enter no claim.

Reproduce (run one at a time):

```bash
cd . && . .venv/bin/activate
python fm27/linguist/exp1_sequential.py run       # ~3 min  -> exp1_raw.csv, exp1_preds_<cond>.jsonl
python fm27/linguist/exp1_sequential.py report    # -> exp1_summary.csv, exp1_bins.csv, exp1_seq_vs_loo.csv, exp1_table.tex
python fm27/linguist/exp1_sequential.py plot      # -> fig_sequential.{pdf,png}
python fm27/linguist/exp2_stem_gram.py            # ~1 min (spaCy en_core_web_sm) -> exp2_stem_gram.csv, exp2_translation.csv, exp2_pairs.csv, exp2_table.tex
python fm27/linguist/exp3_confidence.py features  # ~40 s   -> exp3_words.csv, exp3_coverage.csv
python fm27/linguist/exp3_confidence.py analyse   # ~8 min (bootstrap) -> exp3_metrics.csv, exp3_curves.csv, exp3_table.tex
python fm27/linguist/exp3_confidence.py plot      # -> fig_risk_coverage.{pdf,png}
python fm27/linguist/exp4_sentence_qe.py          # seconds -> exp4_sentence_qe.csv, exp4_table.tex
```

Figures are drawn at print size with `fm27/figures/acl_style.py` (3.03 in wide, Times, nothing below 7 pt, vector PDF
with TrueType fonts + PNG; every line differs in dash pattern or marker as well as colour).

---

## 1. Sequential (in-order) simulation and corrections saved

**Protocol.** Dev sentences in file order (story order for Amis/Tsou). Sentence *i* is glossed by Core with word
lexicon, morph lexicon and (Amis/Tsou) tag mapping built from sentences 1..*i*−1 only, then its gold gloss is added —
what a linguist correcting the output sentence by sentence would have. Even the `?`-copy switch is re-decided from
the prefix. *Own only* = no other references; *own + train* = plus the language's training rows as in the submitted
system (other-annotator rows at weight 0.2 for Amis/Tsou; same- and other-source rows elsewhere). LOO = usual
leave-one-sentence-out, same code. Per-language `uniform` settings are kept as shipped (so Gitksan etc. keep the
gated lexicon and no tag mapping even when they start from zero references).

**Effort proxy.** *Edits* = unnormalised, unclamped morpheme-gloss Levenshtein distance to gold (the scorer's
distance before normalisation). Writing from scratch = gold morpheme count. *Saved* = 1 − edits/gold. It counts gloss
tokens only: it ignores segmentation work, reading time and the cost of spotting an error, so it is an upper bound
on real time saved.

| | n | gold morphs | MER draft | MER Core seq | MER Core LOO | seq − LOO [95% CI] | edits draft | edits Core seq | saved vs scratch (draft / Core) | Core vs draft edits |
|---|---|---|---|---|---|---|---|---|---|---|
| **own sentences only** | | | | | | | | | | |
| Amis | 10 | 106 | .786 | **.458** | .361 | +.096 [+.015, +.206] | 88 | 50 | 17% / 53% | −43% |
| Tsou | 18 | 299 | .967 | **.485** | .389 | +.097 [+.041, +.157] | 301 | 144 | −1% / 52% | −52% |
| Gitksan | 42 | 604 | .239 | .175 | .128 | +.046 [+.024, +.071] | 152 | 111 | 75% / 82% | −27% |
| Lezgi | 51 | 586 | .272 | .273 | .266 | +.007 [−.007, +.023] | 154 | 155 | 74% / 74% | +1% |
| Natugu | 99 | 1901 | .082 | .096 | .084 | +.012 [+.006, +.019] | 153 | 185 | 92% / 90% | +21% |
| Nyangbo | 225 | 1533 | .184 | .217 | .201 | +.016 [+.004, +.028] | 264 | 323 | 83% / 79% | +22% |
| Ainu | 214 | 1321 | .088 | .146 | .139 | +.007 [−.007, +.021] | 120 | 215 | 91% / 84% | +79% |
| Japhug | 720 | 9429 | .139 | .160 | .150 | +.010 [+.006, +.015] | 1249 | 1407 | 87% / 85% | +13% |
| **own + training rows (submitted configuration)** | | | | | | | | | | |
| Amis | 10 | 106 | .786 | **.472** | .361 | +.111 [+.020, +.236] | 88 | 52 | 17% / 51% | −41% |
| Tsou | 18 | 299 | .967 | **.525** | .395 | +.131 [+.063, +.201] | 301 | 157 | −1% / 47% | −48% |
| Gitksan | 42 | 604 | .239 | .168 | .122 | +.046 [+.025, +.071] | 152 | 106 | 75% / 82% | −30% |
| Lezgi | 51 | 586 | .272 | .207 | .207 | .000 | 154 | 121 | 74% / 79% | −21% |
| Natugu | 99 | 1901 | .082 | .055 | .054 | +.001 [.000, +.003] | 153 | 101 | 92% / 95% | −34% |
| Nyangbo | 225 | 1533 | .184 | .114 | .114 | .000 [−.001, +.001] | 264 | 160 | 83% / 90% | −39% |
| Ainu | 214 | 1321 | .088 | .107 | .101 | +.006 [+.001, +.013] | 120 | 165 | 91% / 88% | +38% |
| Japhug | 720 | 9429 | .139 | .132 | .131 | +.001 [.000, +.003] | 1249 | 1169 | 87% / 88% | −6% |

CIs: paired bootstrap over sentences (10,000 resamples). Core − draft on sequential MER: Amis −.314 [−.418, −.203],
Tsou −.442 [−.548, −.329] (own + train); Core is better than the draft on 9/10 Amis and 17/18 Tsou sentences, worse
on 0 and 1. All rows: `exp1_summary.csv`, `exp1_seq_vs_loo.csv`.

MER by position in the story (`exp1_bins.csv`, own + train; draft → Core):

| previous sentences | Amis | Tsou |
|---|---|---|
| 0 | .923 → .846 (n=1) | .714 → .786 (n=1) |
| 1–4 | .769 → .432 (n=4) | .949 → .679 (n=4) |
| 5–9 | .772 → .429 (n=5) | .987 → .495 (n=5) |
| 10–17 | | .996 → .435 (n=8) |

Edits in the same bins (own + train), share of from-scratch effort saved by Core: Amis 15% / 53% / 58%;
Tsou 21% / 29% / 46% / 59%.

Known-convention languages starting from **zero** own references (`seq_notrain`): Core costs *more* edits than the
raw draft for Ainu (+95 edits over 214 sentences), Japhug (+158 / 720), Nyangbo (+59 / 225), Natugu (+32 / 99), is
neutral for Lezgi (+1 / 51) and helps only Gitksan (−41 / 42, from about the 20th sentence on). The cumulative
curves never return above zero within the dev set (bottom panel of the figure).

![fig_sequential](fig_sequential.png)

`fig_sequential.pdf` (3.03 × 3.35 in). Top: sentence MER against the number of previously glossed sentences of the
story (own + train); bold = running mean of Core; dotted = LOO mean. Bottom: cumulative morpheme edits saved by
post-editing Core instead of the raw draft when the only references are the linguist's own sentences.

```latex
% Generated by fm27/linguist/exp1_sequential.py report.  booktabs.
\begin{tabular}{@{}lrrcccrrr@{}}
\toprule
 & & & \multicolumn{3}{c}{MER} & \multicolumn{3}{c}{morpheme edits} \\
\cmidrule(lr){4-6}\cmidrule(l){7-9}
Language & $n$ & gold & draft & seq. & LOO & draft & Core & saved \\
\midrule
\multicolumn{9}{@{}l}{\emph{own sentences only}} \\
Amis & 10 & 106 & .786 & .458 & .361 & 88 & 50 & 53\% \\
Tsou & 18 & 299 & .967 & .485 & .389 & 301 & 144 & 52\% \\
Gitksan & 42 & 604 & .239 & .175 & .128 & 152 & 111 & 82\% \\
Ainu & 214 & 1321 & .088 & .146 & .139 & 120 & 215 & 84\% \\
Lezgi & 51 & 586 & .272 & .273 & .266 & 154 & 155 & 74\% \\
Natugu & 99 & 1901 & .082 & .096 & .084 & 153 & 185 & 90\% \\
Nyangbo & 225 & 1533 & .184 & .217 & .201 & 264 & 323 & 79\% \\
Japhug & 720 & 9429 & .139 & .160 & .150 & 1249 & 1407 & 85\% \\
\midrule
\multicolumn{9}{@{}l}{\emph{own sentences + training rows}} \\
Amis & 10 & 106 & .786 & .472 & .361 & 88 & 52 & 51\% \\
Tsou & 18 & 299 & .967 & .525 & .395 & 301 & 157 & 47\% \\
Gitksan & 42 & 604 & .239 & .168 & .122 & 152 & 106 & 82\% \\
Ainu & 214 & 1321 & .088 & .107 & .101 & 120 & 165 & 88\% \\
Lezgi & 51 & 586 & .272 & .207 & .207 & 154 & 121 & 79\% \\
Natugu & 99 & 1901 & .082 & .055 & .054 & 153 & 101 & 95\% \\
Nyangbo & 225 & 1533 & .184 & .114 & .114 & 264 & 160 & 90\% \\
Japhug & 720 & 9429 & .139 & .132 & .131 & 1249 & 1169 & 88\% \\
\bottomrule
\end{tabular}
```

**Takeaways for field linguists.**
- For a language whose glossing convention the pretrained model has never seen, the raw draft is no better than a
  blank line (Tsou: 301 edits to fix vs 299 morphemes to type). Feeding back your own corrected sentences, in the
  order you work, roughly halves the typing over the first 10–18 sentences (Amis 51–53%, Tsou 47–52% of morpheme
  glosses need no change), and the benefit grows along the story (Tsou: 29% saved for sentences 2–5, 59% for
  sentences 11–18).
- The honest in-order numbers are clearly worse than leave-one-out: Amis .46–.47 vs .36, Tsou .49–.53 vs .39
  (+.10 to +.13 MER, intervals exclude 0). LOO lets every sentence see the *later* sentences of the same story;
  report the sequential figure as the headline. One story per language, one order: these are observations on 28
  sentences, not estimates for other texts.
- Where the model already knows the convention (draft MER .08–.27), a lexicon made only from your first few dozen
  to few hundred sentences does not help and usually adds corrections (up to +79% edits for Ainu); with the full
  same-annotator training set it saves a further 6–39% of the remaining edits except for Ainu (+38%). Other-annotator
  rows for Amis/Tsou do not help in the sequential setting (.472 vs .458, .525 vs .485).

---

## 2. Stem vs gram accuracy and the translation ceiling

Classes are the scorer's (gram = `str.isupper()`, else stem; note that Lezgi's lower-case `1sg.abs`-type glosses
therefore count as stems). **Aligned** accuracy = gold morphemes matched in the Levenshtein alignment that defines
MER / gold morphemes (coverage 100%). **Strict** = position by position inside words with equal morpheme count in
sentences with equal word count (coverage given). The scorer's own positional stem/gram P/R/F1 are in
`exp2_stem_gram.csv` as well (they collapse after any insertion, e.g. Tsou stem F1 .198).

| | stems / grams | draft stem | Core stem | draft gram | Core gram | strict Core stem (cov.) | strict Core gram (cov.) | stem share of Core errors |
|---|---|---|---|---|---|---|---|---|
| Amis, LOO | 49 / 57 | .286 | .694 | .105 | .649 | .786 (.86) | .766 (.82) | 43% |
| Amis, sequential | | | .551 | | .509 | .650 (.82) | .622 (.79) | 44% |
| Tsou, LOO | 117 / 182 | .137 | .487 | .005 | .764 | .525 (.68) | .822 (.74) | 58% |
| Tsou, sequential | | | .427 | | .593 | .432 (.69) | .615 (.71) | 48% |
| Gitksan | 207 / 397 | .691 | .855 | .816 | .892 | .904 (.90) | .923 (.91) | 41% |
| Ainu | 822 / 499 | .897 | .864 | .958 | .946 | .895 (.79) | .969 (.76) | 81% |
| Lezgi | 359 / 227 | .749 | .836 | .802 | .797 | .864 (.94) | .830 (.93) | 56% |
| Natugu | 887 / 1014 | .905 | .947 | .956 | .965 | .965 (.96) | .980 (.94) | 57% |
| Nyangbo | 832 / 701 | .809 | .911 | .870 | .887 | .923 (.97) | .900 (.98) | 48% |
| Japhug | 3953 / 5476 | .809 | .828 | .933 | .931 | .846 (.96) | .939 (.96) | 64% |

(Core = LOO = submitted dev predictions unless marked; sequential = `seq_train` of experiment 1; all four systems in
the CSV.)

**Translation ceiling** (`exp2_translation.csv`; sentences with an English translation, so no Nyangbo). A gold stem
gloss "is in the translation" if every content part of it (lower-cased, split on `. _ / :` and brackets, all-caps
parts dropped, lemmatised with spaCy `en_core_web_sm`) matches a lemma or word form of the translation. This is an
**upper bound** for any translation-to-stem rule: it ignores which word the lemma belongs to. *Same lexeme* = the
predicted stem already contains the gold lexeme and only the fused material differs (`pick.AF` vs `pick.AV`,
`very.AF` vs `very`, `child` vs `child.pl`); those errors are not lexical and a translation cannot fix them.

| Core | wrong stems | gold in transl. | of which same lexeme | other-lexeme wrong stems: gold in transl. | wrong *predicted* stem in transl. (stem-for-stem errors) | gold only / pred only / both / neither | stem acc. → ceiling (all) → ceiling (other lexeme only) |
|---|---|---|---|---|---|---|---|
| Amis, LOO | 14 | 36% | 2 | 3/12 = 25% | 7/10 = 70% | 1 / 5 / 2 / 2 | .708 → .812 → .771 |
| Amis, seq. | 21 | 38% | 3 | 6/18 = 33% | 9/16 = 56% | 3 / 7 / 2 / 4 | .562 → .729 → .688 |
| Tsou, LOO | 60 | 67% | 21 | 21/39 = 54% | 30/46 = 65% | 8 / 7 / 23 / 8 | .487 → .829 → .667 |
| Tsou, seq. | 67 | 66% | 22 | 24/45 = 53% | 36/58 = 62% | 10 / 9 / 27 / 12 | .427 → .803 → .632 |
| Gitksan | 30 | 37% | 2 | 9/28 = 32% | 10/16 = 62% | 2 / 7 / 3 / 4 | .855 → .908 → .899 |
| Ainu | 112 | 39% | 20 | 36/92 = 39% | 18/82 = 22% | 22 / 8 / 10 / 42 | .864 → .917 → .908 |
| Lezgi | 55 | 44% | 15 | 13/40 = 32% | 27/43 = 63% | 3 / 11 / 16 / 13 | .842 → .911 → .880 |
| Natugu | 47 | 47% | 4 | 19/43 = 44% | 14/32 = 44% | 11 / 9 / 5 / 7 | .947 → .972 → .968 |
| Japhug | 672 | 45% | 154 | 190/518 = 37% | 232/527 = 44% | 136 / 95 / 137 / 159 | .825 → .904 → .875 |

(Stem accuracies in the last column are over stems with a lexical part in sentences with a translation, hence
slightly different from the table above. For comparison, the gold gloss of Core's *correct* stems is in the
translation 37–63% of the time, and for the raw draft's correct stems 39–93%.) The lenient "any content part"
variant is in the CSV; `exp2_pairs.csv` lists every Amis/Tsou stem-for-stem error with both tests.

```latex
% Generated by fm27/linguist/exp2_stem_gram.py.  booktabs.  Accuracy in %, aligned definition (coverage 100%).
% 'in transl.' = share of Core's wrong stems whose gold gloss (all content parts, lemmatised) occurs in the
% English translation; 'pred' = the same test for the wrong stem that Core predicted (stem-for-stem errors).
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{2}{c}{stem acc.} & \multicolumn{2}{c}{gram acc.} & \multicolumn{2}{c}{wrong stems: in transl.} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
Language & draft & Core & draft & Core & gold & pred \\
\midrule
Amis & 29 & 69 & 11 & 65 & 36 & 70 \\
Tsou & 14 & 49 & 1 & 76 & 67 & 65 \\
\midrule
Gitksan & 69 & 86 & 82 & 89 & 37 & 62 \\
Ainu & 90 & 86 & 96 & 95 & 39 & 22 \\
Lezgi & 75 & 84 & 80 & 80 & 44 & 63 \\
Natugu & 91 & 95 & 96 & 97 & 47 & 44 \\
Nyangbo & 81 & 91 & 87 & 89 & -- & -- \\
Japhug & 81 & 83 & 93 & 93 & 45 & 44 \\
\bottomrule
\end{tabular}
```

**Takeaways for field linguists.**
- On an unseen convention the draft gets almost no grammatical glosses right (Amis 11%, Tsou 1%) and few stems
  (29%, 14%). Your own sentences repair the grammatical tags first (Tsou 76% LOO, 59% in order) and stems less
  (49% / 43%): after the layer, the remaining work is mostly choosing lexical glosses, and for known-convention
  languages stems are 41–81% of what is left.
- The free translation contains the right stem gloss for 36–67% of the stems Core gets wrong, but that overstates
  what it can give: on Tsou a third of the "wrong" stems already have the right lexeme and differ only in a fused
  voice tag, and the wrong stem Core proposed is *also* in the translation about as often (44–70%; Ainu 22%).
  Cases where only the gold stem is in the translation are 8–10 of 46–58 stem-for-stem errors on Tsou and 1–3 on
  Amis.
- So a translation is useful evidence for the linguist, but "pick the stem from the translation" is not a safe
  automatic rule: without word alignment it would trade one English word of the sentence for another. Upper bound
  on stem accuracy if every recoverable other-lexeme stem were fixed: Tsou .49 → .67, Japhug .83 → .88.

---

## 3. Confidence flagging (risk–coverage)

Unit = a word of the Core output; correct = whole word gloss equals gold. Scored only where Core returns one gloss
per word and gold has the same word count: Amis 100% of gold words, Tsou 81% (3 of 18 sentences dropped), Gitksan
100%, Lezgi 98%, Natugu 100%, Nyangbo 99%, Japhug 99%, **Ainu 57%** (gold splits clitics differently from the
transcription; treat the Ainu row with care) — `exp3_coverage.csv`. Signals, all available without gold:
`lex` = share × (1 − 1/(1+count)) of the word's top gloss in the same-annotator lexicon; `agree` = Core gloss equals
draft gloss; `nbest` = share of the other 3 beams with the same gloss at that position; `pscore` = exp(draft
sequence score). **Rule** = mean of the four (0 for `???`), fixed before looking at results, nothing fitted.
**Logistic, in-language CV** = 5-fold cross-validation across sentences. **Logistic, other languages** = fitted on
the other known-convention languages only. Group numbers are macro averages over languages; brackets are 95%
bootstrap intervals over sentences. P@c = share of correct words among the c% most confident; "accept all" = word
accuracy. Known convention is reported under LOO (= submitted predictions; in-order is within .01), unseen
convention under the in-order protocol of experiment 1, with LOO for comparison.

| group, protocol | confidence | accept all | P@50 | P@70 | P@90 | AUROC |
|---|---|---|---|---|---|---|
| known (6), LOO | rule | .850 | .984 [.976, .991] | .938 [.927, .952] | .883 [.869, .896] | .856 [.841, .871] |
| | logistic, in-language CV | | .981 | .956 | .896 | .884 [.870, .899] |
| | logistic, other languages | | .987 | .953 | .892 | .872 [.857, .887] |
| | lexicon only | | .973 | .940 | .886 | .841 |
| | beam agreement only | | .915 | .910 | .871 | .703 |
| | draft score only | | .894 | .877 | .858 | .630 |
| | Core = draft only | | .880 | .880 | .874 | .621 |
| unseen (Amis, Tsou), in order | rule | .516 | .577 [.458, .700] | .584 [.479, .692] | .525 [.432, .619] | .626 [.560, .690] |
| | logistic, in-language CV | | .764 [.603, .885] | .657 [.518, .765] | .551 | .832 [.765, .893] |
| | logistic, other languages | | .605 [.477, .708] | .550 | .530 | .662 [.602, .713] |
| | lexicon only | | .826 [.635, .944] | .651 [.524, .778] | .551 | .866 [.797, .916] |
| | beam agreement only | | .536 | .533 | .518 | .524 [.458, .591] |
| | draft score only | | .546 | .496 | .502 | .509 [.412, .631] |
| | Core = draft only | | .475 | .489 | .509 | .449 [.379, .513] |
| unseen, LOO | rule | .673 | .697 | .741 | .671 | .629 [.566, .691] |
| | logistic, in-language CV | | .947 | .852 | .719 | .875 [.837, .923] |
| | lexicon only | | .945 | .878 | .725 | .899 [.863, .935] |
| | draft score only | | .734 | .686 | .671 | .559 [.478, .632] |

Per language, rule, LOO (n words; accept all → P@50 / P@70 / P@90; AUROC): Gitksan 388; .832 → 1.000 / .919 / .860;
.850. Ainu 566; .906 → .997 / .990 / .947; .898. Lezgi 356; .736 → .957 / .839 / .769; .827. Natugu 1088; .930 →
.993 / .990 / .959; .877. Nyangbo 953; .858 → .983 / .937 / .878; .818. Japhug 5744; .836 → .977 / .951 / .887;
.868. In order, unseen: Amis 81 words, .543 → rule .525 / .614 / .534 (AUROC .562), lexicon only .875 / .675 /
.577 (.878); Tsou 215 words, .488 → rule .630 / .553 / .516 (.690), lexicon only .778 / .627 / .525 (.853).
Review view (known convention, rule, LOO): checking the least-confident 30% of words catches 76% of all word errors,
the least-confident 50% catches 95%. Everything: `exp3_metrics.csv`, curves in `exp3_curves.csv`.

![fig_risk_coverage](fig_risk_coverage.png)

`fig_risk_coverage.pdf` (3.03 × 2.1 in): error rate among accepted words against the share of words accepted
without review; known convention LOO, unseen convention in order; macro average over languages.

```latex
% Generated by fm27/linguist/exp3_confidence.py analyse.  booktabs.  Word-level; macro average over languages.
% acc = share of correct words when everything is accepted; P@c = share correct among the c% most confident words.
\begin{tabular}{@{}llccccc@{}}
\toprule
Convention & confidence & acc. & P@50 & P@70 & P@90 & AUROC \\
\midrule
known (6 lang.) & rule (4 signals) & 85 & 98 & 94 & 88 & .856 \\
 & logistic, in-language CV &  & 98 & 96 & 90 & .884 \\
 & logistic, other languages &  & 99 & 95 & 89 & .872 \\
 & lexicon only &  & 97 & 94 & 89 & .841 \\
 & Core = draft only &  & 88 & 88 & 87 & .621 \\
 & beam agreement only &  & 92 & 91 & 87 & .703 \\
 & draft score only &  & 89 & 88 & 86 & .630 \\
\midrule
unseen (Amis, Tsou) & rule (4 signals) & 52 & 58 & 58 & 52 & .626 \\
 & logistic, in-language CV &  & 76 & 66 & 55 & .832 \\
 & logistic, other languages &  & 60 & 55 & 53 & .662 \\
 & lexicon only &  & 83 & 65 & 55 & .866 \\
 & Core = draft only &  & 47 & 49 & 51 & .449 \\
 & beam agreement only &  & 54 & 53 & 52 & .524 \\
 & draft score only &  & 55 & 50 & 50 & .509 \\
\bottomrule
\end{tabular}
```

**Takeaways for field linguists.**
- With a known convention the system knows where it is wrong: the half of the words it is most sure of are 98%
  correct (85% overall), 70% of the words are 94% correct, and re-checking the least-confident third finds three
  quarters of the errors. A confidence rule fitted on other languages works as well as one fitted in the language.
- With an unseen convention the model's **own** confidence is useless: draft score AUROC .51 and beam agreement .52
  (intervals include .5), and agreement between Core and the draft is slightly *anti*-informative (.45; .39 under
  LOO) because the draft is fluent in the wrong convention. The pre-specified four-signal rule (AUROC .63, P@50
  .58 vs .52 accept-all) and a confidence model transferred from the known-convention languages (.66) therefore
  fail too.
- What does work there is the evidence from your own sentences: ranking by lexicon support alone gives AUROC .87
  and 83% precision on the most confident half (95% under LOO), but nothing beyond that half — at 70% coverage
  precision is .65 and at 90% it is back to chance level (.55 vs .52). In practice: trust words you have glossed
  the same way before, check every other word. Caveat: "lexicon only" was singled out after seeing the results, on
  28 sentences (296 scored words) of two stories; the in-language logistic model, which is cross-validated, finds
  the same thing (.83).

---

## 4. Sentence-level quality estimation

Signals: top-beam sequence `score`, beam `agree`ment (mean share of top-beam word glosses reproduced by beams 2–4),
`margin` to the second beam, and length (words). ρ = Spearman with sentence MER (negative = more confident, fewer
errors); AUC = AUROC for exact match. All rows (also Core in-order, margin): `exp4_sentence_qe.csv`.

| | n | draft exact | ρ(score, draft MER) | ρ(agree, draft MER) | ρ(length, draft MER) | AUC score → draft exact | AUC length → draft exact | ρ(score, Core MER, LOO) | AUC score → Core exact |
|---|---|---|---|---|---|---|---|---|---|
| Gitksan | 42 | 5 | −.819 | −.196 | +.245 | .984 | .786 | −.413 | .737 |
| Ainu | 214 | 131 | −.586 | −.012 | +.060 | .833 | .596 | −.420 | .723 |
| Lezgi | 51 | 8 | −.727 | −.200 | +.058 | .884 | .730 | −.521 | .767 |
| Natugu | 99 | 31 | −.582 | +.011 | +.036 | .819 | .679 | −.406 | .716 |
| Nyangbo | 225 | 82 | −.674 | −.146 | −.031 | .873 | .637 | −.295 | .667 |
| Japhug | 720 | 196 | −.550 | −.084 | −.045 | .802 | .648 | −.472 | .755 |
| known, pooled | 1351 | 453 | −.622 | −.061 | +.025 | .819 | .670 | −.407 | .704 |
| Amis | 10 | 0 | −.523 (p=.12) | −.207 | +.225 | – | – | −.377 (p=.28) | – |
| Tsou | 18 | 0 | +.116 (p=.65) | −.061 | −.139 | – | – | −.143 (p=.57) | – |
| unseen, pooled | 28 | 0 | −.048 (p=.81) | +.127 | +.330 | – | – | −.244 (p=.21) | – |

("AUC length" uses shorter = more likely exact. All known-convention ρ(score, ·) have p < .01.)

```latex
% Generated by fm27/linguist/exp4_sentence_qe.py.  booktabs.  rho = Spearman(signal, sentence MER);
% AUC = AUROC of the signal for exact match (-- : no or only exact matches).  Draft = PolyGloss top beam.
\begin{tabular}{@{}lrrcccccc@{}}
\toprule
 & & & \multicolumn{3}{c}{$\rho$ with draft MER} & \multicolumn{2}{c}{AUC, draft exact} & $\rho$, Core MER \\
\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(l){9-9}
Language & $n$ & exact & score & agree & length & score & agree & score \\
\midrule
Amis & 10 & 0 & $-$.523 & $-$.207 & .225 & -- & -- & $-$.377 \\
Tsou & 18 & 0 & .116 & $-$.061 & $-$.139 & -- & -- & $-$.143 \\
\midrule
Gitksan & 42 & 5 & $-$.819 & $-$.196 & .245 & .984 & .673 & $-$.413 \\
Ainu & 214 & 131 & $-$.586 & $-$.012 & .060 & .833 & .454 & $-$.420 \\
Lezgi & 51 & 8 & $-$.727 & $-$.200 & .058 & .884 & .461 & $-$.521 \\
Natugu & 99 & 31 & $-$.582 & .011 & .036 & .819 & .376 & $-$.406 \\
Nyangbo & 225 & 82 & $-$.674 & $-$.146 & $-$.031 & .873 & .449 & $-$.295 \\
Japhug & 720 & 196 & $-$.550 & $-$.084 & $-$.045 & .802 & .370 & $-$.472 \\
\bottomrule
\end{tabular}
```

**Takeaways for field linguists.**
- For conventions the model knows, its sentence score is a usable triage signal: ρ = −.55 to −.82 with the draft's
  sentence error and AUROC .80–.98 for "this sentence needs no correction" (length alone: .60–.79). It still
  predicts the error of the corrected Core output, but more weakly (ρ −.30 to −.52, AUROC .67–.77), because the
  lexicon changes which sentences are wrong.
- Agreement among the four beams carries almost no sentence-level information (|ρ| ≤ .20): the beams differ in one
  or two words whether or not the sentence is right. Use the score, not beam agreement.
- For an unseen convention the score says nothing about quality (pooled ρ = −.05, n = 28; no draft sentence is
  exactly right), in line with experiment 3: the model is equally confident in its own convention everywhere.

---

## Caveats

- Amis and Tsou are 10 and 18 sentences of one story each; every unseen-convention number is an observation on
  those 28 sentences. Unseen convention is confounded with unseen language, text and speaker.
- "Edits" is a proxy for effort, not a timing study; no linguist was involved.
- LOO and sequential runs use the dev gold of *other* sentences as references, as the submitted system does.
- The in-order simulation assumes the linguist's corrections are the gold glosses (perfect, consistent
  post-editing) and uses the single order of the files; Japhug dev order is example order in the grammar data, not a
  running text.
- The translation ceiling is an upper bound (no alignment) and depends on a small English lemmatiser; stems glossed
  with a synonym of the translation word count as not recoverable.
- Experiment 3 scores 57% of Ainu words only (word-count mismatch between transcription and gold gloss line).
