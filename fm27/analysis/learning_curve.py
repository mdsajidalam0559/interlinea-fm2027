"""Annotation learning curve: how many same-annotator sentences does the hybrid need?

  python fm27/analysis/learning_curve.py run [--langs ...] [--jobs 1]   (resumable)     # -> paper/analysis_extra/lc_raw_<lang>.csv
  python fm27/analysis/learning_curve.py plot                              # -> learning_curve.csv / .pdf / _single.pdf

Train-pool languages (git, ain, lez, ntu, nyb, jya): the references are k sentences drawn at random (nested prefixes of
one permutation per seed) from the *same-source* training rows (the source of the dev set); evaluation = the whole dev
set, which never enters the lexicon.  No other training rows are used, so k=0 is the specialist draft alone.
LOO languages (ami, tsu; eve, ckb for completeness): no same-annotator training data exists, so every dev sentence is
predicted from k of the *other* dev sentences (fresh draw per sentence and seed); as in the submitted system the
other-annotator training rows stay in the lexicon at weight 0.2, and the convention mapping is fit on those k only.
Systems: hybrid = morph_compose preset "best" with the PolyGloss draft; lexonly = same without any draft.
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from common import NAMES, OUT, ROOT, japhug_seen_ids, load, sent_mer
import morph_compose as mc

DRAFT = str(ROOT / "preds/pg_zs_dev.jsonl")
POOL_LANGS = ["git", "ain", "lez", "ntu", "nyb", "jya"]
LOO_LANGS = ["ami", "tsu", "eve", "ckb"]
KS = [0, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
SEEDS_POOL, SEEDS_LOO = 3, 20


def predict(st, row, src, cfg):
    g = mc.predict_row(st, row, src, cfg)
    return g if mc.gloss_words(g) else "???"


def run_lang(lang):
    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(DRAFT)
    dev_l = [r for r in dev if r["lang"] == lang]
    cfg = mc.lang_cfg(lang, "best")
    path = OUT / f"lc_raw_{lang}.csv"
    done, keep = set(), []
    if path.exists():       # resume: keep every complete (k, seed) block, redo the rest
        from collections import Counter
        old = list(csv.reader(open(path)))[1:]
        cnt = Counter((int(r[2]), int(r[3])) for r in old if len(r) == 6)
        done = {ks_ for ks_, c in cnt.items() if c == 2 * len(dev_l)}
        if lang not in POOL_LANGS:
            done = set()    # LOO languages share one RNG stream per seed: recompute (cheap)
        keep = [r for r in old if len(r) == 6 and (int(r[2]), int(r[3])) in done]
    out = open(path, "w", newline="")
    w = csv.writer(out)
    w.writerow(["lang", "system", "k", "seed", "id", "mer"])
    w.writerows(keep)
    out.flush()
    empty = {"glosses": ""}
    if lang in POOL_LANGS:
        src_name = dev_l[0]["source"]
        pool = [t for t in train if t["lang"] == lang and t["source"] == src_name]
        ks = [k for k in KS if k < len(pool)] + [len(pool)]
        for seed in range(SEEDS_POOL):
            perm = pool[:]
            random.Random(1000 * seed + 7).shuffle(perm)
            for k in ks:
                if (seed and k in (0, len(pool))) or (k, seed) in done:
                    continue        # deterministic points: one run; finished blocks: resume
                st = mc.LangState(lang, perm[:k], [], draft, cfg, use_dev=False)
                for r in dev_l:
                    w.writerow([lang, "hybrid", k, seed, r["id"],
                                f'{sent_mer(predict(st, r, draft.get(r["id"], empty), cfg), r["glosses"]):.6f}'])
                    w.writerow([lang, "lexonly", k, seed, r["id"],
                                f'{sent_mer(predict(st, r, empty, cfg), r["glosses"]):.6f}'])
                out.flush()
                print(lang, "seed", seed, "k", k, "done", flush=True)
    else:
        n = len(dev_l)
        ks = sorted({k for k in [0, 1, 2, 3, 5, 7, 10, 13] if k < n - 1} | {n - 1})
        for seed in range(SEEDS_LOO):
            rng = random.Random(1000 * seed + 11)
            for k in ks:
                if seed and k in (0, n - 1):
                    continue
                for i, r in enumerate(dev_l):
                    others = dev_l[:i] + dev_l[i + 1:]
                    refs = rng.sample(others, k)
                    st = mc.LangState(lang, train, refs, draft, cfg)
                    w.writerow([lang, "hybrid", k, seed, r["id"],
                                f'{sent_mer(predict(st, r, draft.get(r["id"], empty), cfg), r["glosses"]):.6f}'])
                    w.writerow([lang, "lexonly", k, seed, r["id"],
                                f'{sent_mer(predict(st, r, empty, cfg), r["glosses"]):.6f}'])
                out.flush()
            print(lang, "seed", seed, "done", flush=True)
    out.close()
    return lang


def aggregate():
    import numpy as np
    dev = load(ROOT / "data/dev.jsonl")
    seen = japhug_seen_ids(dev)
    ref = {r["id"]: r for r in csv.DictReader(open(OUT / "sentence_mer.csv"))}
    rows = []
    for lang in POOL_LANGS + LOO_LANGS:
        p = OUT / f"lc_raw_{lang}.csv"
        if not p.exists():
            continue
        raw = list(csv.DictReader(open(p)))
        subsets = {lang: None}
        if lang == "jya":
            subsets = {"jya": None, "jya_seen": seen, "jya_unseen": {r["id"] for r in dev if r["lang"] == "jya"} - seen}
        for name, ids in subsets.items():
            acc = defaultdict(list)
            for r in raw:
                if ids is None or r["id"] in ids:
                    acc[(r["system"], int(r["k"]), int(r["seed"]))].append(float(r["mer"]))
            per = defaultdict(list)
            for (s, k, seed), v in acc.items():
                per[(s, k)].append(sum(v) / len(v))
                n_eval = len(v)
            kmax = max(k for _, k in per)
            for (s, k), v in sorted(per.items()):
                rows.append(dict(lang=lang, eval_set=name, system=s, k=k, k_is_all=int(k == kmax),
                                 mer_mean=np.mean(v), mer_sd=np.std(v, ddof=1) if len(v) > 1 else 0.0,
                                 n_seeds=len(v), n_eval=n_eval,
                                 protocol="train_pool" if lang in POOL_LANGS else "dev_loo"))
            ids_ = [r["id"] for r in dev if r["lang"] == lang and (ids is None or r["id"] in ids)]
            for s, col in (("pg_zero_shot", "mer_pg"), ("full_system", "mer_best")):
                rows.append(dict(lang=lang, eval_set=name, system=s, k=-1, k_is_all=0,
                                 mer_mean=np.mean([float(ref[i][col]) for i in ids_]), mer_sd=0.0, n_seeds=1,
                                 n_eval=len(ids_), protocol="reference"))
    with open(OUT / "learning_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def plot():
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt
    rows = aggregate()
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                         "font.size": 7, "mathtext.fontset": "stix", "axes.linewidth": 0.5, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "xtick.major.size": 2, "ytick.major.size": 2})
    C_H, C_L, C_Z = "#2a78d6", "#eb6834", "#555555"
    panels = [("ami", "Amis (LOO, $n{=}10$)"), ("tsu", "Tsou (LOO, $n{=}18$)"),
              ("jya_unseen", "Japhug, unseen by PG"), ("jya_seen", "Japhug, seen by PG"),
              ("lez", "Lezgi"), ("nyb", "Nyangbo"), ("ntu", "Natugu"), ("ain", "Ainu")]

    def series(es, s):
        v = sorted((r["k"], r["mer_mean"], r["mer_sd"]) for r in rows if r["eval_set"] == es and r["system"] == s)
        return [x[0] for x in v], [x[1] for x in v], [x[2] for x in v]

    def one(r, es, s):
        return next(x["mer_mean"] for x in rows if x["eval_set"] == es and x["system"] == s)

    fig, axes = plt.subplots(4, 2, figsize=(3.0, 4.3))
    for ax, (es, title) in zip(axes.flat, panels):
        zs = one(rows, es, "pg_zero_shot")
        ax.axhline(zs, color=C_Z, lw=0.7, ls=(0, (3, 2)), zorder=1)
        for s, c, m in (("lexonly", C_L, "s"), ("hybrid", C_H, "o")):
            k, y, sd = series(es, s)
            ax.fill_between(k, [a - b for a, b in zip(y, sd)], [a + b for a, b in zip(y, sd)], color=c, alpha=0.2, lw=0)
            ax.plot(k, y, color=c, lw=1.0, marker=m, ms=2.2, mew=0, zorder=3)
        loo = es in ("ami", "tsu")
        ax.set_xscale("symlog", linthresh=1 if loo else 5, linscale=0.35)
        kmax = max(series(es, "hybrid")[0])
        ax.set_xlim(-0.15 if loo else -0.8, kmax * 1.25)
        ticks = ([0, 1, 2, 5, 9] if es == "ami" else [0, 1, 2, 5, 10, 17]) if loo else [0, 10, 100, 1000]
        ax.set_xticks([t for t in ticks if t <= kmax])
        ax.set_xticklabels([str(t) if t < 1000 else f"{t // 1000}k" for t in ticks if t <= kmax])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        top = 1.0 if max(series(es, "lexonly")[1]) > 0.62 else 0.6
        ax.set_ylim(0, top * 1.04)
        ax.set_yticks([0, 0.5, 1.0] if top == 1.0 else [0, 0.2, 0.4, 0.6])
        ax.set_title(title, fontsize=7, pad=2)
        ax.grid(axis="y", lw=0.3, color="#dddddd", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=6.5, pad=1.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("dev MER", fontsize=7, labelpad=2)
    for ax in axes[-1, :]:
        ax.set_xlabel("same-annotator sentences $k$", fontsize=7, labelpad=1.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C_H, lw=1, marker="o", ms=2.5, label="lexicon + specialist"),
         Line2D([], [], color=C_L, lw=1, marker="s", ms=2.5, label="lexicon only"),
         Line2D([], [], color=C_Z, lw=0.7, ls=(0, (3, 2)), label="specialist zero-shot")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=6.5, handlelength=1.6,
               columnspacing=0.9, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.925, bottom=0.075, hspace=0.62, wspace=0.3)
    fig.savefig(OUT / "learning_curve.pdf")
    fig.savefig(OUT / "learning_curve.png", dpi=300)

    # compact alternative: one panel, hybrid only, MER relative to the specialist's zero-shot MER
    fig, ax = plt.subplots(figsize=(3.0, 2.1))
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
    for (es, lab), c in zip([("ami", "Amis"), ("tsu", "Tsou"), ("jya_unseen", "Japhug (unseen)"), ("lez", "Lezgi"),
                             ("nyb", "Nyangbo"), ("ntu", "Natugu"), ("ain", "Ainu")], cols):
        k, y, sd = series(es, "hybrid")
        zs = one(rows, es, "pg_zero_shot")
        ax.plot(k, [a / zs for a in y], color=c, lw=1.0, marker="o", ms=2.2, mew=0, label=lab)
    ax.axhline(1.0, color=C_Z, lw=0.7, ls=(0, (3, 2)))
    ax.set_xscale("symlog", linthresh=1, linscale=0.35)
    ax.set_xlim(-0.15, 9000)
    ax.set_xticks([0, 1, 10, 100, 1000])
    ax.set_xticklabels(["0", "1", "10", "100", "1k"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(0.1, 1.42)
    ax.set_xlabel("same-annotator sentences $k$")
    ax.set_ylabel("MER / zero-shot MER")
    ax.grid(axis="y", lw=0.3, color="#dddddd")
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="lower left", handlelength=1.4, columnspacing=0.8, labelspacing=0.25)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.97, bottom=0.17)
    fig.savefig(OUT / "learning_curve_single.pdf")
    fig.savefig(OUT / "learning_curve_single.png", dpi=300)
    (OUT / "learning_curve_snippet.tex").write_text(
        "% requires graphicx.  Generated by fm27/analysis/learning_curve.py plot\n"
        "\\begin{figure}[t]\n\\centering\n\\includegraphics[width=\\columnwidth]{analysis_extra/learning_curve.pdf}\n"
        "\\caption{Development MER as a function of the number $k$ of same-annotator sentences in the reference "
        "lexicon (mean $\\pm$ s.d. over random draws; log-scaled $x$ axis). Dashed: specialist zero-shot. For Amis "
        "and Tsou each development sentence is glossed from $k$ of the other development sentences; elsewhere the "
        "$k$ sentences are drawn from the same-source training data and the whole development set is evaluated. "
        "`Seen' Japhug sentences occur in the specialist's training corpus; the others, and all other panels, are held out from it.}\n"
        "\\label{fig:learning-curve}\n\\end{figure}\n")
    for r in rows:
        if r["system"] in ("hybrid", "pg_zero_shot", "full_system", "lexonly"):
            print(f'{r["eval_set"]:11s} {r["system"]:13s} k={r["k"]:5d} {r["mer_mean"]:.3f} ±{r["mer_sd"]:.3f} (seeds {r["n_seeds"]}, n={r["n_eval"]})')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "plot"])
    ap.add_argument("--langs", default=",".join(POOL_LANGS + LOO_LANGS))
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "run":
        if a.jobs <= 1:
            for l in a.langs.split(","):
                print("finished", run_lang(l), flush=True)
        else:
            with ProcessPoolExecutor(a.jobs) as ex:
                for l in ex.map(run_lang, a.langs.split(",")):
                    print("finished", l, flush=True)
    else:
        plot()
