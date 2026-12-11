# Extra analyses for the Analysis section

All numbers are **dev MER** (official `glossing` scorer: per-sentence normalised morpheme Levenshtein, clamped
at 1, averaged over sentences; track = unweighted mean over languages). CPU only. Code is in `fm27/analysis/`,
outputs here. Nothing that is predicted contributes to its own lexicon, morph lexicon or mapping, except where a
column is explicitly called *oracle*.

Systems: **PG** = PolyGloss zero-shot, top beam (`preds/pg_zs_dev.jsonl`); **Lex+PG** = `fm27/compose.py` with one
global gate (`--min_count 1 --min_share 0.6`); **Full** = `fm27/morph_compose.py --preset best` (leave-one-sentence-out).

Reproduce (run one at a time; each is a single process, about 300 MB):

```bash
cd . && . .venv/bin/activate && cd fm27/analysis
python make_preds.py              # ~90 s  -> preds_{pg,compose,best}_dev.jsonl, sentence_mer.csv
python significance.py            # ~90 s first time (also writes preds_base_dev.jsonl), then seconds
python learning_curve.py run      # ~25 min, resumable -> lc_raw_<lang>.csv
python learning_curve.py plot     # -> learning_curve.csv, learning_curve.pdf, learning_curve_single.pdf, snippet
python lc_gate_check.py           # ~3 min -> lc_gate_check.csv
python error_decomposition.py     # seconds -> error_decomposition.csv, error_table.tex, oracle_renames.csv
python examples.py                # seconds -> examples.tex
```

Caveats that apply throughout

- **Dev sizes of the surprise languages are tiny**: Amis 10, Tsou 18, Even 2, Mukri Kurdish 2 sentences. Even and
  Mukri results are anecdotes, not estimates.
- **Japhug seen/unseen split.** `jya_seen_ids.json` = dev sentences whose transcription (lower-cased, letters and
  digits only) occurs among the GlossLM Japhug rows: **692 seen / 28 unseen**. PLAN.md quotes 687/33 with MER
  .135/.222; I could not find the code for that split and could not reproduce it (exact string match gives 184,
  punctuation-insensitive 691-692). On my split PG scores **.134 seen / .275 unseen**. The paper should use one
  definition consistently; the qualitative conclusion is the same, the unseen number is worse than .222.
- **Ainu**: on closer inspection, the ST2027 Ainu dev/test are PolyGloss's own held-out splits, so
  Ainu dev is not memorised. Nothing here assumes otherwise.
- Eight Japhug dev transcriptions also occur in the same-source Japhug training rows (short repeated sentences);
  they are left in, as in the submitted system.

---

## 1. Annotation learning curve

Files: `learning_curve.csv` (mean, sd, seeds, per language / eval set / system / k), `lc_raw_<lang>.csv`
(per-sentence), `learning_curve.pdf` (3.0 in x 4.3 in, 8 small panels, vector, Times-like fonts),
`learning_curve_single.pdf` (3.0 in x 2.1 in alternative: one panel, MER relative to zero-shot),
`learning_curve_snippet.tex` (`\includegraphics` + caption), `lc_gate_check.csv`.

Protocol

- *Train-pool languages* (git, ain, lez, ntu, nyb, jya): references = k random sentences from the training rows of
  the **same source as dev** (nested prefixes of one permutation per seed, 3 seeds); the whole dev set is the fixed
  evaluation set and never enters the lexicon. No other training rows are used, so k=0 is the draft alone.
  "all" = the whole same-source pool (git 31, lez 594, ntu 788, nyb 1410, jya 2859, ain 6669).
- *Amis, Tsou* (no same-annotator training data): each dev sentence is glossed from k of the *other* dev
  sentences, fresh draw per sentence, **20 seeds** (3 would be too noisy at n=10/18; sd is over seeds). As in the
  submitted system the other-annotator training rows stay in the lexicon at weight 0.2, and the convention mapping
  is fit on the k sentences only. That is why k=0 differs slightly from PG.
- hybrid = `morph_compose` preset `best` with the PG draft; lexicon only = same, no draft.
- The curve's last point is not the Full system for git/ain/lez/ntu/jya: Full also uses the other training sources
  and the leave-one-out dev sentences.

Hybrid (lexicon + specialist), mean ± sd:

| k | Amis | Tsou |
|---|---|---|
| PG zero-shot | .786 | .967 |
| 0 | .746 | .915 |
| 1 | .650 ± .041 | .854 ± .018 |
| 2 | .596 ± .041 | .805 ± .026 |
| 3 | .521 ± .034 | .745 ± .024 |
| 5 | .440 ± .036 | .646 ± .027 |
| 7 | .387 ± .024 | .562 ± .027 |
| 10 | - | .476 ± .017 |
| 13 | - | .429 ± .014 |
| n-1 (9 / 17) | .361 | .395 |
| lexicon only, n-1 | .489 | .386 |

| k | Lezgi | Natugu | Nyangbo | Japhug all | Japhug unseen (28) | Ainu | Gitksan |
|---|---|---|---|---|---|---|---|
| PG zero-shot | .272 | .082 | .184 | .139 | .275 | .088 | .239 |
| 0 | .270 | .086 | .185 | .139 | .275 | .088 | .239 |
| 5 | .297 ± .012 | .107 ± .002 | .252 ± .021 | .218 ± .020 | .349 ± .006 | .094 ± .002 | .276 ± .031 |
| 10 | .295 ± .015 | .101 ± .005 | .251 ± .013 | .223 ± .016 | .352 ± .011 | .094 ± .002 | .240 ± .002 |
| 20 | .285 ± .021 | .098 ± .003 | .236 ± .012 | .218 ± .012 | .346 ± .011 | .097 ± .003 | .239 ± .003 |
| 50 | .275 ± .017 | .092 ± .002 | .230 ± .005 | .190 ± .008 | .314 ± .017 | .107 ± .005 | |
| 100 | .256 ± .001 | .085 ± .003 | .211 ± .010 | .176 ± .004 | .291 ± .012 | .103 ± .006 | |
| 200 | .241 ± .006 | .079 ± .001 | .193 ± .004 | .162 ± .004 | .284 ± .005 | .106 ± .007 | |
| 500 | .208 ± .005 | .069 ± .003 | .160 ± .006 | .153 ± .002 | .271 ± .018 | .109 ± .007 | |
| 1000 | | | .128 ± .003 | .143 ± .002 | .260 ± .017 | .120 ± .024 | |
| 2000 | | | | .134 ± .002 | .223 ± .010 | .102 ± .004 | |
| 5000 | | | | | | .094 ± .006 | |
| all | .202 | .059 | .114 | .129 | .205 | .090 | .234 |
| lexicon only, all | .350 | .223 | .188 | .248 | .283 | .283 | .628 |
| Full system | .207 | .054 | .114 | .131 | .200 | .075 | .122 |

Stricter gate (`lc_gate_check.csv`; lexicon and transfer need >= 3 observations instead of 1), hybrid MER,
c=1 -> c=3: Nyangbo k=5 .253 -> .188, k=50 .230 -> .206, k=500 .160 -> .167; Lezgi k=5 .297 -> .280,
k=500 .208 -> .212; Natugu k=5 .107 -> .090, k=500 .069 -> .071.

Takeaways

- **Unseen convention: every sentence pays, from the first one.** On Amis and Tsou MER falls monotonically, by
  roughly 3-5 points per added sentence: 5 same-annotator sentences take Amis from .786 to .440 and Tsou from .967
  to .646; 9 and 17 sentences reach .361 and .395. Neither curve has flattened at the end of the available data.
  On Tsou the lexicon alone is as good as the hybrid (.386 vs .395): the specialist contributes nothing there. On
  Amis the specialist is worth 13 points on top of the lexicon (.489 -> .361).
- **Known convention: a small lexicon hurts, and the break-even is at 100 to 2,000 sentences.** Where the
  specialist was trained on the same convention, adding 5-50 reference sentences makes the hybrid *worse* than the
  draft alone (Nyangbo .185 -> .252 at k=5, Japhug .139 -> .218, Lezgi .270 -> .297): a word seen once or twice
  overrides a context-sensitive draft. The hybrid falls below zero-shot at about 100 sentences for Lezgi, 200 for
  Natugu, 200-500 for Nyangbo, 500-1,000 for unseen Japhug (28 sentences, noisy) and 2,000 for Japhug overall, and never for Ainu with
  same-source training data alone (.090 at 6,669 sentences against .088). Requiring three observations removes
  most of the small-k penalty (Nyangbo k=5 .253 -> .188) at a small cost for large k, but does not turn it into a
  gain.
- **Answer to "how many sentences does a field linguist need?"** If the specialist has never seen the
  annotator's convention: a handful, and the first ones are the most valuable use of annotation time. If it has:
  a few hundred before a lexicon adds anything, and the gate should be count-aware below that. The lexicon alone
  never beats the specialist on a known convention, even with every training sentence.

## 2. Error decomposition of the specialist

Files: `error_decomposition.csv`, `error_table.tex` (booktabs, `table*`), `oracle_renames.csv` (every rename rule).

Method. Each gold morpheme (official tokenisation) the draft misses gets one label. A morpheme is split into a
lexical part and a tag part (`<AF>walk` -> walk + `<AF>`; `see.LF` -> see + LF). *Tag naming* (a): lexical part
right and a consistent rename of the draft's tag, fit on the gold of the same set (oracle, upper bound), gives the
gold tag; in parentheses the strict count (rename is pure formatting such as case or 3S -> 3SG, or attested at
least twice). *Tag wrong* (b): any other tag error. *Stem near / other* (c): wrong lexical gloss with / without
string overlap with the gold (case, shared token, common stem, prefix, difflib ratio >= .75; WordNet is not
available offline). *Segmentation* (d): word aligned but a different number of morphemes, gold morpheme not matched
by an in-word LCS. *Word alignment* (e): sentence has a different number of words, gold morpheme not matched by a
sentence LCS. Coverage: share of gold morphemes that could be compared position by position.

| set | sent. | gold morphs | comparable | errors | (a) naming (strict) | (b) tag wrong | (c) stem near | (c) stem other | (d) segm. | (e) word align. |
|---|---|---|---|---|---|---|---|---|---|---|
| Amis | 10 | 106 | 67% | 87 | 28% (16%) | 10% | 3% | 22% | 24% | 13% |
| Tsou | 18 | 299 | 59% | 281 | 19% (16%) | 23% | 3% | 13% | 12% | 29% |
| Even | 2 | 27 | 70% | 15 | 40% (0%) | 7% | 7% | 20% | 27% | 0% |
| Mukri Kurdish | 2 | 22 | 32% | 17 | 6% (0%) | 18% | 6% | 12% | 59% | 0% |
| Japhug unseen | 28 | 409 | 85% | 92 | 0% (0%) | 33% | 9% | 28% | 23% | 8% |
| Japhug seen | 692 | 9020 | 96% | 1032 | 1% (0%) | 25% | 15% | 44% | 13% | 2% |

Sentences with matching word counts: Amis 90%, Tsou 78%, Even 100%, Mukri 100%, Japhug unseen 89%, seen 99.6%.

| set | PG zero-shot | + oracle rename | + strict oracle rename | + LOO rename | Full system | MER removed by oracle / LOO |
|---|---|---|---|---|---|---|
| Amis | .786 | .530 | .645 | .705 | .361 | 33% / 10% |
| Tsou | .967 | .766 | .818 | .820 | .395 | 21% / 15% |
| Even | .629 | .409 | .629 | .629 | .629 | 35% / 0% |
| Mukri Kurdish | .733 | .733 | .733 | .733 | .733 | 0% / 0% |
| Japhug unseen | .275 | .275 | .275 | .277 | .200 | 0% / -1% |
| Japhug seen | .134 | .133 | .134 | .135 | .128 | 1% / -1% |

Most frequent renames (draft -> gold, count): Amis `Gen`->`GEN` 3, `PV`->`PF` 3, `Lnk`->`LNK` 2, `AV`->`AF` 1;
Tsou `Obl`->`OBL` 18, `Nom`->`NOM` 7, `AV`->`AF` 4, `R.AF`->`AUX.AF` 4, `R.NAF`->`AUX.NAF` 3. The six Even
"renames" are all singletons (`PTCP.PST`->`ACC`, `AOR`->`NFUT`, ...) and several are plainly not naming
differences, so the Even oracle figure is an artefact of fitting on two sentences.

Takeaways

- **Naming is a real but minority share.** On Amis and Tsou a consistent tag rename accounts for 28% and 19% of
  the specialist's morpheme errors (16% under the strict count) and an oracle rename removes 33% and 21% of MER
  (.786 -> .530, .967 -> .766). A rename learned honestly from the other sentences recovers 10% and 15%. The
  draft's claim "the specialist's errors are largely naming errors" is too strong as a count: on Amis roughly a
  quarter of the errors are naming, a quarter segmentation, a quarter wrong stems.
- **The remainder is structure, and that is what the lexicon fixes.** Segmentation and word-alignment mismatches
  are 37% of Amis errors and 41% of Tsou errors (Tsou drafts have the wrong number of words in 22% of sentences),
  and in Tsou 39 of 66 wrong tags are grammatical words the specialist glosses lexically. Even the oracle rename
  leaves MER at .53/.77, whereas the Full system reaches .36/.40: the same-annotator lexicon supplies whole-word
  analyses, not just labels.
- **On Japhug, whose convention the specialist knows, naming explains nothing** (0-1% of errors, oracle rename
  changes MER by at most .001). Unseen sentences have twice the MER of seen ones (.275 vs .134) and a larger share
  of segmentation and tag errors, which is the profile to expect on the Japhug test set.
- Even and Mukri (2 sentences each): Mukri errors are dominated by segmentation (10 of 17), and no rename helps.

## 3. Significance

Files: `significance.csv` (three comparisons, per language and per track: n, both MERs, delta, 95% CI, p, number
of sentences better / worse), `significance_table.tex` (booktabs, `table*`, first two comparisons).

Paired sentence-level bootstrap, 10,000 resamples, seed 2027; delta = Full minus the other system; percentile CI;
two-sided p = 2 min(P(d*<=0), P(d*>=0)) with add-one smoothing (smallest attainable value .0002, printed "<.001").
Track rows resample within each language and average the language MERs.

| | n | PG | Full | delta [95% CI] | p | Lex+PG | Full | delta [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|
| git | 42 | .239 | .122 | -.117 [-.156, -.081] | <.001 | .154 | .122 | -.032 [-.055, -.014] | <.001 |
| ain | 214 | .088 | .075 | -.013 [-.027, -.001] | .038 | .091 | .075 | -.016 [-.025, -.008] | <.001 |
| lez | 51 | .272 | .207 | -.065 [-.104, -.033] | <.001 | .239 | .207 | -.032 [-.051, -.016] | <.001 |
| ntu | 99 | .082 | .054 | -.027 [-.039, -.017] | <.001 | .069 | .054 | -.015 [-.021, -.008] | <.001 |
| nyb | 225 | .184 | .114 | -.070 [-.093, -.048] | <.001 | .125 | .114 | -.011 [-.024, +.000] | .054 |
| **existing** | 631 | .173 | .115 | -.059 [-.071, -.047] | <.001 | .136 | .115 | -.021 [-.028, -.015] | <.001 |
| ami | 10 | .786 | .361 | -.424 [-.551, -.297] | <.001 | .386 | .361 | -.025 [-.052, +.000] | .052 |
| eve | 2 | .629 | .629 | identical | - | .629 | .629 | identical | - |
| jya | 720 | .139 | .131 | -.009 [-.014, -.003] | .004 | .144 | .131 | -.013 [-.017, -.008] | <.001 |
| ckb | 2 | .733 | .733 | identical | - | .733 | .733 | identical | - |
| tsu | 18 | .967 | .395 | -.573 [-.638, -.499] | <.001 | .488 | .395 | -.094 [-.142, -.049] | <.001 |
| **new** | 752 | .651 | .450 | -.201 [-.230, -.172] | <.001 | .476 | .450 | -.026 [-.038, -.016] | <.001 |

Third comparison in the CSV, compose with its best per-language gate (`morph_compose --preset baseline`) -> Full:
existing .128 -> .115, delta -.013 [-.019, -.008], p<.001; new .458 -> .450, delta -.009 [-.015, -.003], p<.001;
per language git -.031 (p<.001), lez -.015 (p<.001), ntu -.010 (p<.001), nyb -.011 (p=.054), jya -.005 (p=.041),
ami -.025 (p=.052), tsu -.012 (p=.073), ain identical.

Takeaways

- **Full vs the zero-shot specialist is significant on both tracks and on all eight languages with usable dev
  sets** (existing -.059 [-.071, -.047], new -.201 [-.230, -.172]). Ainu (-.013, p=.038) and Japhug (-.009,
  p=.004) are the small ones; on Japhug 146 sentences improve and 98 get worse.
- **The morph-transfer and ambiguity rules add a small, significant gain over the word-lexicon composition at
  track level** (existing -.021, new -.026; against the per-language-tuned gate -.013 and -.009), but per language
  Nyangbo, Amis and Tsou-vs-tuned-gate are borderline (p about .05-.07), so the paper should claim the track-level
  gain, not a per-language one.
- **Even and Mukri Kurdish: no claim is possible.** All three systems give identical output on the two dev
  sentences. The new-track average is carried by Amis and Tsou (28 sentences); the intervals above condition on
  that and do not cover the uncertainty of having so few sentences from one story each.

## 4. Qualitative examples

File: `examples.tex` (`table`, single column; needs `booktabs`, `xcolor`, `tipa` for the IPA letters in the Even
and Tsou transcriptions, and the paper's `\gtag` macro). Gold vs PG vs Full, wrong morphemes in red.

| | sentence | PG MER | Full MER |
|---|---|---|---|
| Amis `amis_sent_002` | ta, dakawen nira a, minukay. | .43 | .14 |
| Tsou `tsou_sent_004` | 'a mohcu la, asuhcu sasmoyʉskʉ. | .83 | .67 |
| Even `even_sent_004` | noŋan ikew ikeneddeken bi turkuwettem ukleʃŋe | .64 | .64 |
| Mukri `mukri_sent_001` | dełēn melāēk le dēēkī köredēēkī | .67 | .67 |

Takeaway: the Amis example shows the mechanism in one line (`PV` -> `PF`, `TA,` -> `then` come from the lexicon;
`3SG.NOM` for `3SG.GEN` survives). Tsou shows the limit: the lexicon restores `HAB`, but `AUX.AF-PFV` and the
fused `.AF` on stems stay wrong. Even and Mukri show what one reference sentence buys: nothing, and in the Even
sentence the lexicon turns a wrong `3SG` into a differently wrong `he-POSS.3SG`. Red marks compare morphemes by
position, so a morpheme the system omits is not marked.
