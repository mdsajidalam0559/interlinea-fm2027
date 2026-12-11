"""Experiment 1: synthetic convention shift (controlled version of the paper's central claim) on Lezgi and Natugu.

  python fm27/robustness/exp1_shift.py run  [--langs lez,ntu] [--protocol loo|pool]   (resumable per block)
  python fm27/robustness/exp1_shift.py plot      -> exp1_shift.csv, exp1_table.md, exp1_table.tex, exp1_shift.pdf/.png

The draft (PolyGloss zero-shot) is never changed: it keeps glossing in the original convention, which it knows.
The references and the evaluation gold are rewritten into a synthetic convention (shift.py):
  orig      unshifted
  name      every tag atom renamed by a random bijection onto fresh codes        (naming-only shift)
  seg       suffix fusion: runs of tag-only suffixes become one portmanteau      (structure-only shift)
  name+seg  both

Protocol `loo` (main; the protocol of the Amis/Tsou learning curve): every development sentence is glossed from k
reference sentences; the first n-1 references are the *other development sentences* in random order (they have a
draft, so the tag mapping can be fit exactly as for Amis/Tsou), further references are random same-source training
sentences (lexicons only: no draft exists for training rows).  Nested prefixes of one order per (sentence, seed);
the order depends on (seed, sentence) only, so all conditions see the same reference sentences.
Protocol `pool` (check; the protocol of the published curve for these languages): k random same-source training
sentences (nested prefixes of the permutation used by fm27/analysis/learning_curve.py), whole dev set evaluated; no
tag mapping can be fit (no drafts for training rows).  `orig`/`known` reproduces the published curve exactly.

Systems (morph_compose.predict_row; one reference state serves all):
  known         preset best for lez/ntu: gated word lexicon (share >= .9), transfer, no tag mapping   [paper's rule
                for a convention the draft knows]
  unseen        gate off (min_count=0, min_share=0), transfer, tag mapping fit on (draft, reference) pairs
                [paper's rule for < 100 reference sentences; = the Amis/Tsou configuration]
  unseen_nomap  as unseen but the mapping uses the reference tag inventory only (no learned substitutions)
  known_or / unseen_or   the same two with the true bijection applied to the draft first (oracle rename)
  lexonly       unseen configuration without any draft
  draft / draft_or       the draft alone / with oracle rename (k = -1)
"""
import argparse
import csv
import random
import sys
from collections import Counter, defaultdict

from rcommon import DRAFT, NAMES, OUT, ROOT, f3, load, mc, np, predict, sent_mer
import shift
from convention import Convention
from lexicon import Lexicon, gloss_words, trans_words
from morph_lexicon import MorphLexicon

CONDS = ["orig", "name", "seg", "name+seg"]
KS = [0, 1, 2, 5, 10, 20, 50, 100, 200]
SEEDS = {"loo": 10, "pool": 5}
BIJ_SEED = 0
EMPTY = {"glosses": ""}
UNSEEN = dict(min_count=0, min_share=0)


class RefState:
    """A morph_compose.LangState whose references are added incrementally."""

    def __init__(self, lang, draft, cfg):
        self.st = mc.LangState(lang, [], [], draft, cfg, use_dev=False)
        self.st.lex, self.st.mlex = Lexicon(), MorphLexicon(cfg["unk_base"], cfg["unk_char"])
        self.refs, self.yes, self.no = [], 0, 0

    def add(self, rows):
        rows = [mc.clean_row(r) for r in rows]
        self.st.lex.add(rows, 1.0)
        self.st.mlex.add(rows, 1.0)
        self.st._inv = None
        for r in rows:                              # LangState's punct_copy="auto" rule, kept up to date
            q = mc.qmark_tokens(trans_words(r["transcription"]))
            if q:
                if len(mc.qmark_tokens(gloss_words(r["glosses"]))) == len(q):
                    self.yes += 1
                else:
                    self.no += 1
        self.st.punct_copy = self.yes > self.no
        self.refs += rows

    def conv(self, draft, subs=True):
        c = Convention().fit_inventory(self.refs)
        if subs:
            c.fit_subs([(self.st.lang, draft[o["id"]]["glosses"], o["glosses"]) for o in self.refs if o["id"] in draft])
        return c


def systems(rs, row, draft, draft_or, cfg_k, cfg_u, with_map=True):
    """-> {system: prediction} for one evaluation row under the current references."""
    st, out = rs.st, {}
    d, do = draft.get(row["id"], EMPTY), draft_or.get(row["id"], EMPTY)
    st.static_conv = mc._Identity()
    out["known"] = predict(st, row, d, cfg_k)
    out["known_or"] = predict(st, row, do, cfg_k) if draft_or is not draft else out["known"]
    st.static_conv = rs.conv(draft, subs=False)
    out["unseen_nomap"] = predict(st, row, d, cfg_u)
    out["lexonly"] = predict(st, row, EMPTY, cfg_u)
    if with_map:
        st.static_conv = rs.conv(draft)
        out["unseen"] = predict(st, row, d, cfg_u)
        if draft_or is not draft:
            st.static_conv = rs.conv(draft_or)
            out["unseen_or"] = predict(st, row, do, cfg_u)
        else:
            out["unseen_or"] = out["unseen"]
    return out


def run_lang(lang, protocol):
    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(DRAFT)
    dev_l = [r for r in dev if r["lang"] == lang]
    pool = [t for t in train if t["lang"] == lang and t["source"] == dev_l[0]["source"]]
    del train, dev
    bij = shift.make_bijection(pool + dev_l, BIJ_SEED)
    draft_ren = {r["id"]: dict(glosses=shift.rename_gloss(draft[r["id"]]["glosses"], bij),
                               segmentation=draft[r["id"]]["segmentation"]) for r in dev_l}
    cfg_k, cfg_u = mc.lang_cfg(lang, "best"), mc.lang_cfg(lang, "best", UNSEEN)
    path = OUT / f"exp1_raw_{protocol}_{lang}.csv"
    n, kall = len(dev_l), (len(dev_l) - 1 if protocol == "loo" else 0) + len(pool)
    done, keep = set(), []
    if path.exists():
        old = [r for r in list(csv.reader(open(path)))[1:] if len(r) == 7]
        cnt = Counter((r[1], int(r[4])) for r in old if r[2] == "known" and int(r[3]) == max(KS))
        done = {b for b, c in cnt.items() if c == n}
        keep = [r for r in old if (r[1], int(r[4])) in done]
    out = open(path, "w", newline="")
    w = csv.writer(out)
    w.writerow(["lang", "cond", "system", "k", "seed", "id", "mer"])
    w.writerows(keep)
    out.flush()
    for cond in CONDS:
        P, D = shift.apply_shift(pool, cond, bij), shift.apply_shift(dev_l, cond, bij)
        dor = draft_ren if "name" in cond else draft
        for seed in range(SEEDS[protocol]):
            if (cond, seed) in done:
                continue
            buf = []
            ks = KS + ([kall] if seed == 0 else [])
            if seed == 0:
                for r in D:
                    buf.append([lang, cond, "draft", -1, 0, r["id"], sent_mer(draft[r["id"]]["glosses"], r["glosses"])])
                    buf.append([lang, cond, "draft_or", -1, 0, r["id"], sent_mer(dor[r["id"]]["glosses"], r["glosses"])])
            if protocol == "pool":
                perm = P[:]
                random.Random(1000 * seed + 7).shuffle(perm)       # = learning_curve.py
                rs, have = RefState(lang, draft, cfg_k), 0
                for k in ks:
                    rs.add(perm[have:k])
                    have = k
                    for r in D:
                        for s, g in systems(rs, r, draft, dor, cfg_k, cfg_u, with_map=False).items():
                            buf.append([lang, cond, s, k, seed, r["id"], sent_mer(g, r["glosses"])])
            else:
                for i, r in enumerate(D):
                    rng = random.Random(100003 * seed + i)
                    a, b = D[:i] + D[i + 1:], P[:]
                    rng.shuffle(a)
                    rng.shuffle(b)
                    order = a + b
                    rs, have = RefState(lang, draft, cfg_k), 0
                    for k in ks:
                        rs.add(order[have:k])
                        have = k
                        for s, g in systems(rs, r, draft, dor, cfg_k, cfg_u).items():
                            buf.append([lang, cond, s, k, seed, r["id"], sent_mer(g, r["glosses"])])
            w.writerows([x[:6] + [f"{x[6]:.6f}"] for x in buf])
            out.flush()
            print(lang, protocol, cond, "seed", seed, "done", flush=True)
    out.close()


# ------------------------------------------------------------------------------------------------ aggregate / plot
def aggregate():
    rows = []
    for protocol in ("loo", "pool"):
        for lang in ("lez", "ntu"):
            p = OUT / f"exp1_raw_{protocol}_{lang}.csv"
            if not p.exists():
                continue
            acc = defaultdict(list)
            for r in csv.DictReader(open(p)):
                acc[(r["cond"], r["system"], int(r["k"]), int(r["seed"]))].append(float(r["mer"]))
            per = defaultdict(list)
            for (c, s, k, seed), v in acc.items():
                per[(c, s, k)].append(sum(v) / len(v))
            kmax = max(k for _, _, k in per)
            for (c, s, k), v in sorted(per.items()):
                rows.append(dict(protocol=protocol, lang=lang, cond=c, system=s, k=k, k_is_all=int(k == kmax),
                                 mer_mean=float(np.mean(v)), mer_sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                 n_seeds=len(v)))
    with open(OUT / "exp1_shift.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def get(rows, protocol, lang, cond, system):
    return sorted((r["k"], r["mer_mean"], r["mer_sd"]) for r in rows
                  if (r["protocol"], r["lang"], r["cond"], r["system"]) == (protocol, lang, cond, system))


def tables(rows):
    md = []
    for protocol in ("loo", "pool"):
        for lang in ("lez", "ntu"):
            if not get(rows, protocol, lang, "orig", "known"):
                continue
            syss = ["known", "unseen", "unseen_nomap", "known_or", "unseen_or", "lexonly"] if protocol == "loo" else \
                   ["known", "unseen_nomap", "known_or", "lexonly"]
            md.append(f"\n**{NAMES[lang]}, protocol `{protocol}`** (mean ± sd over seeds)\n")
            for cond in CONDS:
                d = dict((s, {k: (m, sd) for k, m, sd in get(rows, protocol, lang, cond, s)}) for s in syss + ["draft", "draft_or"])
                md.append(f"\n`{cond}`: draft {f3(d['draft'][-1][0])}, draft + oracle rename {f3(d['draft_or'][-1][0])}\n")
                md.append("| k | " + " | ".join(syss) + " |")
                md.append("|---|" + "---|" * len(syss))
                for k in sorted(d["known"]):
                    lab = "all (%d)" % k if k > max(KS) else str(k)
                    cells = []
                    for s in syss:
                        m, sd = d[s][k]
                        cells.append(f3(m) + (f" ± {f3(sd)}" if sd >= 0.0005 else ""))
                    md.append(f"| {lab} | " + " | ".join(cells) + " |")
    (OUT / "exp1_table.md").write_text("\n".join(md) + "\n")
    # compact LaTeX: matched systems, protocol loo
    L = ["% requires booktabs.  Generated by fm27/robustness/exp1_shift.py plot",
         "\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.2pt}",
         "\\begin{tabular}{@{}l rrrr rrrr@{}}", "\\toprule",
         " & \\multicolumn{4}{c}{Lezgi} & \\multicolumn{4}{c}{Natugu} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
         "$k$ & orig. & name & seg. & both & orig. & name & seg. & both \\\\", "\\midrule"]

    def sysfor(c):
        return "known" if c == "orig" else "unseen"
    line = lambda lab, f: L.append(lab + " & " + " & ".join(f(l, c) for l in ("lez", "ntu") for c in CONDS) + " \\\\")
    line("draft", lambda l, c: f3(get(rows, "loo", l, c, "draft")[0][1]))
    line("+ oracle rename", lambda l, c: f3(get(rows, "loo", l, c, "draft_or")[0][1]))
    L.append("\\midrule")
    ks = [k for k, _, _ in get(rows, "loo", "lez", "orig", "known")]
    for k in ks:
        def cell(l, c, k=k):
            d = {kk: m for kk, m, _ in get(rows, "loo", l, c, sysfor(c))}
            kk = k if k <= max(KS) else max(d)
            m, base = d[kk], get(rows, "loo", l, c, "draft")[0][1]
            return ("\\textbf{%s}" if k > 0 and m < base - 5e-4 else "%s") % f3(m)
        line("all" if k > max(KS) else str(k), cell)
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Synthetic convention shift: development MER of the hybrid with $k$ reference sentences when the "
          "references and the gold are rewritten into a convention the draft model does not know (name: every tag "
          "renamed by a random bijection; seg.: runs of grammatical suffixes fused into one morpheme; both). The draft "
          "is unchanged. Bold: better than the draft alone. Unshifted column: gated lexicon; shifted columns: ungated "
          "lexicon with tag mapping, as for Amis and Tsou. Mean over 10 random reference draws.}",
          "\\label{tab:synthetic-shift}", "\\end{table}"]
    (OUT / "exp1_table.tex").write_text("\n".join(L) + "\n")


def penalty(rows):
    """Share of the shift penalty removed: 1 - (S_shift(k) - S_orig(k)) / (S_shift(0) - S_orig(0)), same system S."""
    out = []
    for lang in ("lez", "ntu"):
        for sysn in ("unseen", "known"):
            o = {k: m for k, m, _ in get(rows, "loo", lang, "orig", sysn)}
            for cond in CONDS[1:]:
                s = {k: m for k, m, _ in get(rows, "loo", lang, cond, sysn)}
                p0 = s[0] - o[0]
                for k in sorted(s):
                    out.append(dict(lang=lang, system=sysn, cond=cond, k=k, penalty_k0=round(p0, 4),
                                    removed=round(1 - (s[k] - o[k]) / p0, 4)))
    with open(OUT / "exp1_penalty.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return out


def plot():
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    rows = aggregate()
    tables(rows)
    penalty(rows)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                         "font.size": 7, "mathtext.fontset": "stix", "axes.linewidth": 0.5, "pdf.fonttype": 42,
                         "axes.spines.top": True, "axes.spines.right": True, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2})
    # Okabe-Ito colours ordered by luminance, plus distinct markers and line styles (greyscale-safe)
    style = {"orig": ("#000000", "o", "-", "unshifted"), "name": ("#0072B2", "s", "-", "tags renamed"),
             "seg": ("#D55E00", "^", (0, (4, 1.5)), "suffixes fused"), "name+seg": ("#E69F00", "D", (0, (1, 1)), "both")}
    # Factorial (review F05): each configuration under every shift, each compared with its own unshifted curve.
    # Top row: no gate + tag mapping (Core's setting without a same-source split, as for Amis/Tsou);
    # bottom row: gated lexicon, no mapping (Core's setting with a same-source split).
    fig, axes2 = plt.subplots(2, 2, figsize=(3.0, 3.35), sharey=True, sharex=True)
    for (ax, lang, sysn) in [(axes2[i, j], l, s) for i, s in enumerate(("unseen", "known"))
                             for j, l in enumerate(("lez", "ntu"))]:
        for cond in CONDS:
            c, m, ls, lab = style[cond]
            v = get(rows, "loo", lang, cond, sysn)
            k, y, sd = [x[0] for x in v], np.array([x[1] for x in v]), np.array([x[2] for x in v])
            base = get(rows, "loo", lang, cond, "draft")[0][1]
            ax.fill_between(k, y - sd, y + sd, color=c, alpha=0.18, lw=0)
            ax.plot(k, y, color=c, lw=1.0, marker=m, ms=2.6, mew=0, ls=ls, zorder=3, label=lab)
            ax.plot([-0.3, -0.05], [base, base], color=c, lw=1.6, solid_capstyle="butt", zorder=4, clip_on=False)
        ax.set_xscale("symlog", linthresh=1, linscale=0.4)
        kmax = max(x[0] for x in get(rows, "loo", lang, "orig", "known"))
        ax.set_xlim(-0.3, kmax * 1.3)
        ax.set_xticks([0, 1, 10, 100, kmax])
        ax.set_xticklabels(["0", "1", "10", "100", "all"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(0, 0.72)
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        if sysn == "unseen":
            ax.set_title(NAMES[lang], fontsize=7.5, pad=2)
        ax.grid(axis="y", lw=0.3, color="#dddddd", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7, pad=1.5)
        if sysn == "known":
            ax.set_xlabel("reference sentences $k$", fontsize=7.5, labelpad=1.5)
    axes2[0, 0].set_ylabel("no gate, tag mapping\ndev MER", fontsize=7.5, labelpad=2)
    axes2[1, 0].set_ylabel("gated, no mapping\ndev MER", fontsize=7.5, labelpad=2)
    h, l = axes2[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=7, handlelength=1.5, columnspacing=0.8,
               handletextpad=0.35, bbox_to_anchor=(0.53, 1.01), borderaxespad=0.1)
    fig.subplots_adjust(left=0.16, right=0.985, top=0.885, bottom=0.105, wspace=0.1, hspace=0.12)
    fig.savefig(OUT / "exp1_shift.pdf")
    fig.savefig(OUT / "exp1_shift.png", dpi=300)
    (OUT / "exp1_snippet.tex").write_text(
        "% requires graphicx.  Generated by fm27/robustness/exp1_shift.py plot\n"
        "\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\columnwidth]{robustness_extra/exp1_shift.pdf}\n"
        "\\caption{Synthetic convention shift. Development MER of the hybrid against the number $k$ of reference "
        "sentences when references and gold follow the original convention (black) or a synthetic one that the "
        "draft model has never seen: every tag renamed, runs of grammatical suffixes fused into one morpheme, or "
        "both. Thick ticks at the left edge: the unchanged draft alone. Mean $\\pm$ s.d.\\ over 10 random draws.}\n"
        "\\label{fig:synthetic-shift}\n\\end{figure}\n")
    print((OUT / "exp1_table.md").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "plot"])
    ap.add_argument("--langs", default="lez,ntu")
    ap.add_argument("--protocol", default="loo", choices=["loo", "pool"])
    a = ap.parse_args()
    if a.cmd == "run":
        for lang in a.langs.split(","):
            run_lang(lang, a.protocol)
    else:
        plot()
