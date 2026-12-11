# paper/figures_pro — camera-ready figures

All figures share one style: `fm27/figures/acl_style.py` (matplotlib) and `fmstyle.tex` (TikZ) use the same
palette and type sizes. Charts are drawn at print size (3.03 in = one ACL column, 6.30 in = text width), so
`width=\columnwidth` / `width=\textwidth` does not rescale them and the font sizes below are the printed ones.
Paths in the snippets are relative to `paper/` (where `main.tex` lives). Nothing in `main.tex` or
`sections/` was edited.

## Files

| file | what | built by |
|---|---|---|
| `fmstyle.tex` | colours, TikZ styles, macros (`\pipelineLLMstatus`, `\pipestar`, `\pipenum`) | hand-written |
| `pipeline.tex` | system overview, single column (7.7 cm x 8.6 cm) | hand-written |
| `pipeline_wide.tex` | system overview, double column (16 cm x 5.9 cm) | hand-written |
| `pipeline_standalone.{tex,pdf,png}`, `pipeline_wide_standalone.{tex,pdf,png}` | stand-alone builds for preview | `cd paper/figures_pro && pdflatex pipeline_standalone.tex` |
| `learning_curve_pro.{pdf,png}` | body learning curve, one panel (replaces `figs/learning_curve_main.pdf`) | `fm27/figures/fig_learning_curve_pro.py` |
| `learning_curve_split_pro.{pdf,png}` | alternative body learning curve, two panels | same script |
| `learning_curve_panels_pro.{pdf,png}` | appendix learning curve, one panel per language | same script |
| `fig_main_results_pro.{pdf,png}` | main results, both tracks (text width) | `fm27/figures/fig_main_results_pro.py` |
| `fig_llm_cards_pro.{pdf,png}`, `fig_llm_cards_paired.csv` | LLM language-card ablation | `fm27/figures/fig_llm_cards_pro.py` |
| `fig_error_decomposition_pro.{pdf,png}` | error decomposition of the draft | `fm27/figures/fig_error_decomposition_pro.py` |
| `fig_pitfalls_pro.{pdf,png}` | data pitfalls P1-P3 | `fm27/figures/fig_pitfalls_pro.py` |

Rebuild everything (one process at a time):

```bash
for f in learning_curve main_results llm_cards error_decomposition pitfalls; do
  .venv/bin/python fm27/figures/fig_${f}_pro.py; done
cd paper/figures_pro && pdflatex pipeline_standalone.tex && pdflatex pipeline_wide_standalone.tex
```

The `*_pro.py` scripts read exactly the files of the original scripts, with one deliberate change:
`fig_main_results_pro.py` takes Core from `preds/uniform_dev.jsonl` (uniform preset, the main system) instead of
the `mer_best` column of `sentence_mer.csv`, and asserts the per-language means and both track averages against
`results/presets_dev.json["uniform"]`. The original scripts and `paper/novelty_extra/` are untouched.

## How to include

### Preamble (once)

```latex
\usepackage{tikz}                 % already in main.tex
\input{figures_pro/fmstyle}       % colours, TikZ libraries and styles, \pipenum
```

`pipeline*.tex` load `fmstyle.tex` themselves if the preamble line is missing, but the TikZ libraries are
better loaded in the preamble.

### Figure 1: pipeline (single column)

```latex
\begin{figure}[t]
\centering
\renewcommand{\pipelineLLMstatus}{contrastive run (\S\ref{sec:results})}  % or: main system for these languages
\input{figures_pro/pipeline}
\caption{System overview. The PolyGloss draft is corrected word by word by the training-free Core, which is
built from the reference sentences: a word takes its gloss from the gated word lexicon~\pipenum{1} if it has a
trusted entry; otherwise the draft is kept, with morpheme glosses replaced for known
segments~\pipenum{2} and, where marked, tags mapped to the reference inventory~\pipenum{3}. Dashed: the LLM
branch, which is prompted with a language card, the reference sentences, per-word lexicon evidence, dictionary
entries, the translation and the draft. Bottom: three Amis words of a development sentence.
$^\ast$Only for languages without a same-source training split (Amis, Tsou, Even, Mukri Kurdish); for them the
lexicon gate is off.}
\label{fig:pipeline}
\end{figure}
```

Double column: `\begin{figure*}[t]\centering\input{figures_pro/pipeline_wide}...\end{figure*}`, same caption.

Things that are meant to be edited:

* `\pipelineLLMstatus` — the italic line in the LLM box, default "contrastive / main (see §X)". Redefine it
  before the `\input` once the decision is taken. In `pipeline.tex` a one-line status makes the box one line
  shorter; nothing else moves.
* `\pipestar` — the marker for "only without a same-source training split".
* `\pipenum{1}` — circled component number for captions and running text (robust, so it works in `\caption`).
  Inside a TikZ node use a node with style `fmbadge` instead.
* The worked example is real: development sentence `amis_sent_001`, draft from `preds/pg_zs_dev.jsonl`, Core
  from `paper/analysis_extra/preds_best_dev.jsonl`; both Core glosses equal the gold. *nuya* is in the
  leave-one-out lexicon (attested as `that.GEN` in `amis_sent_006`), *sao'puen* is not attested elsewhere, so
  `PV` → `PF` comes from the tag mapping. To drop the strip, delete the block "worked example" (the footnote
  line is the last node of that block; keep it).

What the diagram fixes with respect to REVIEW2 issue 56: the word lexicon is inside Core, where composition
happens (a); tag mapping, transfer and lexicon are separate numbered boxes fed by the reference store (b); the
LLM's sources (cards, dictionaries, references and lexicon evidence, draft) are drawn (c); no arrow crosses
another (d); the LLM branch is dashed (g). Not drawn: consistency voting (e) and the translation as an LLM
input (mentioned in the caption).

### Figure 2: learning curve (single column)

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures_pro/learning_curve_pro.pdf}
\caption{Development MER of Core relative to the off-the-shelf draft (dotted line at 1), as a function of the
number $k$ of same-source reference sentences (symmetric-log axis; $k{=}0$ is Core without any same-source
sentence). Solid: languages without a same-source training split, where each development sentence is glossed
from $k$ of the other development sentences (mean of 20 draws); dashed: $k$ sentences drawn from the
same-source training split, whole development set evaluated (mean of 3 draws). Bands: $\pm 1$ s.d.\ over
draws. At $k{=}0$ Amis and Tsou are below 1 because other-source rows and the rule-based part of the tag
mapping already apply.}
\label{fig:lc}
\end{figure}
```

Same data, curves and axes as `figs/learning_curve_main.pdf`; differences: four hues plus grey instead of
eight (each line keeps its own marker; solid/dashed has the same meaning), 7 pt minimum type, y label not
clipped. Options: `--japhug jya_unseen` plots the 28 Japhug sentences not found in GlossLM instead of all 720
(REVIEW2 issue 15: plot the curve the text quotes); `--no-gitksan` drops Gitksan.

`learning_curve_split_pro.pdf` is an alternative for the same slot (3.03 in x 4.15 in): panel (a) shows Amis
and Tsou in absolute MER with one dashed draft line per language and direct labels, panel (b) the six
languages with a training split relative to the draft. Use it if the text keeps quoting absolute numbers for
Amis and Tsou.

### Appendix: learning curve per language (single column)

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures_pro/learning_curve_panels_pro.pdf}
\caption{Development MER against the number $k$ of same-source reference sentences, per language (mean
$\pm 1$ s.d.\ over draws). Solid: Core (lexicon and draft); dashed with squares: the lexicon alone; dashed
horizontal line: the off-the-shelf draft of that language. In the Tsou panel the two curves coincide. Japhug
is split into development sentences found in GlossLM and the rest.}
\label{fig:learning-curve}
\end{figure}
```

### Main results (double column)

```latex
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{figures_pro/fig_main_results_pro.pdf}
\caption{Development MER per language and track (lower is better). Teal: PolyGloss off the shelf; blue: Core
with one setting per track; hatched orange: the LLM branch with generic language cards, which use no
development sentence (only for the four languages without a same-source training split; the track average
takes the Core value for Japhug). Core and LLM scores are leave-one-sentence-out. On Ainu, Core is worse than
the draft (.101 against .088). $^\circ$The development sentences are the only same-source references. Error
bars: 95\% bootstrap intervals over sentences (10{,}000 resamples; track averages resample within each
language); none is drawn for Even and Mukri Kurdish, which rest on two sentences each.}
\label{fig:main-results}
\end{figure*}
```

Values drawn (Core, uniform preset): git .122, ain .101, lez .207, ntu .054, nyb .114, average .120; ami
.361, tsu .395, eve .629, ckb .733, jya .131, average .450. The Ainu-exempted preset (.075, average .115) is
not drawn.

### LLM card ablation (single column)

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures_pro/fig_llm_cards_pro.pdf}
\caption{Language-card ablation for the LLM branch, development MER, leave-one-sentence-out. Hatched: cards
written from \emph{all} development sentences, including the one being glossed, hence optimistic; the no-card
and generic-card bars are leak-free. Error bars: 95\% bootstrap intervals over sentences for Amis and Tsou.
Against Core the leak-free LLM is not significantly different on either language (paired bootstrap, generic
card: Amis $+0.106$, $p=.10$; Tsou $-0.037$, $p=.10$).}
\label{fig:llm-cards}
\end{figure}
```

Core here is read from `results/presets_dev.json["best"]` and `preds_best_dev.jsonl` as in the original script;
for these four languages it is identical to the uniform preset. The paired statistics are in
`fig_llm_cards_paired.csv`.

### Error decomposition (single column)

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures_pro/fig_error_decomposition_pro.pdf}
\caption{What the off-the-shelf draft gets wrong on the \newset{} development sets: share of missed gold
morphemes per category (number of errors at the right; $n$ = sentences). \emph{Consistent rename} is an oracle
upper bound fitted on the evaluated sentences. Hatched categories are structural (different morpheme or word
counts). Japhug is split into development sentences found in GlossLM (seen) and the rest. Rows with $n{=}2$
are anecdotal.}
\label{fig:error-decomposition}
\end{figure}
```

In this figure hue encodes the error family (blue: tags, orange: stems, hatched grey: structure), not the
system component; say so in the caption if it appears next to the main-results figure.

### Data pitfalls (single column)

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figures_pro/fig_pitfalls_pro.pdf}
\caption{Held-out sentences that a participant meets, with gold glosses, in the permitted data. P1: share of
shared-task test inputs in the unsplit GlossLM corpus file, and the share still present after dropping rows
whose identifier marks them as development or test. P2: shared-task Ainu test identifiers placed in the
\emph{training} split of the stand-alone NINJAL release (534 of 588). P3: Japhug development transcriptions
found in GlossLM (692 of 720), which carry no marker.}
\label{fig:pitfalls}
\end{figure}
```

## Style guide

### Palette

Colour encodes the system component, in charts, in the diagram and (if tables are tinted) in tables.

| role | main | light / tint | TikZ name | `acl_style` name | L* (main) |
|---|---|---|---|---|---|
| Draft (PolyGloss off the shelf) | `#74C6B4` fill, `#1E8573` line | `#DDF1EC` | `fmDraft`, `fmDraftD`, `fmDraftT` | `DRAFT`, `DRAFT_D`, `DRAFT_T` | 74 / 50 |
| Core (training-free correction) | `#1B4F8F` | `#9DBFE6`, `#DCE8F6` | `fmCore`, `fmCoreL`, `fmCoreT` | `CORE`, `CORE_L`, `CORE_T` | 34 |
| LLM branch | `#D9622B` | `#F3B796`, `#FBE6DA` | `fmLLM`, `fmLLML`, `fmLLMT` | `LLM`, `LLM_L`, `LLM_T` | 56 |
| data stores, structure, reference lines | `#6B6B6B` | `#B5B5B5`, `#D9D9D9`, `#EFEFEF` | `fmGreyD`, `fmGrey`, `fmGreyT` | `GREY_D`, `GREY`, `GREY_L`, `GREY_T` | 45 |
| text, axes, outlines | `#222222` | | `fmInk` | `INK` | 13 |
| grid | `#DDDDDD` | | | `GRID` | |

* The three hues differ in lightness (74 / 34 / 56), so they separate in greyscale; they are a
  teal / blue / orange triple that stays apart under red-green colour-blindness.
* Never rely on hue alone: "optimistic" or secondary bars are hatched (`////`), the LLM branch is dashed in
  the diagram, and every curve has its own marker and line style.
* Where hue has to encode something else (languages in the learning curve, error families in the error
  decomposition), use at most the four hues blue, orange, dark teal and ink (plus grey), and say in the caption
  what hue means.
* `python fm27/figures/acl_style.py` prints the lightness of every palette entry; `acl_style.lightness(hex)`
  checks a new colour.

### Type

| element | size | where |
|---|---|---|
| axis labels, legends, panel titles | 8 pt | `acl_style.FS` |
| tick labels | 7.5 pt | `acl_style.FS_TICK` |
| value labels, notes, dense legends | 7 pt (minimum) | `acl_style.FS_MIN` |
| diagram: box titles | `\footnotesize\bfseries` (9 pt) | `\fmtitlefont` |
| diagram: everything else | `\scriptsize` (8 pt) | `fmbase` |

Charts use a Times-compatible serif (Times New Roman, else Nimbus Roman / TeX Gyre Termes) with STIX maths,
matching `\usepackage{times}`; the diagrams are typeset by LaTeX in the document font. PDFs embed TrueType
fonts (`pdf.fonttype = 42`). Numbers in figures follow the tables: no leading zero (`.36`), comma as thousands
separator (`1,000`).

### Lines and shapes

* Charts: data lines 1.1 pt, reference lines 0.8 pt dashed, axes 0.6 pt, light horizontal grid only, no top or
  right spine, bars with a 0.4 pt ink outline, legends above the axes (never on the data).
* Diagram: rounded boxes (2.5 pt radius, 0.6 pt outline; Core frame 0.9 pt), tinted fill with the outline in
  the component colour; data stores are grey documents (`fmdoc`) and cylinders (`fmdb`); arrows have 4.6 pt
  Latex heads, ink for the main flow, grey from data stores, dashed orange for the LLM branch; component
  numbers are white-on-blue discs (`fmbadge`).
* Terms used in all figures: "draft" (not "zero-shot", "specialist" or "PG"), "Core", "LLM branch",
  "reference sentences", "same-source training split", "development MER".

### Tables

For consistency with the figures: booktabs rules only, no vertical rules; if a row or column is tinted, use
the tints above (`\cellcolor{fmCoreT}` for Core, `fmLLMT` for LLM rows, `fmGreyT` for reference rows); mark
optimistic (leaky) numbers with the same word as the hatched bars ("optimistic"), not with colour alone.
