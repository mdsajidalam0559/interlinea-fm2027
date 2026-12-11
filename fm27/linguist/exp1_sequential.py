"""Experiment 1: sequential (in-order) simulation of the linguist workflow, with 'corrections saved'.

  python fm27/linguist/exp1_sequential.py run [--langs ami,tsu,...]   # -> exp1_raw.csv, exp1_preds_<cond>.jsonl
  python fm27/linguist/exp1_sequential.py report                      # -> exp1_summary.csv, exp1_bins.csv, exp1_table.tex
  python fm27/linguist/exp1_sequential.py plot                        # -> fig_sequential.{pdf,png}

Protocol.  For each language the dev sentences are taken in file order (= story order for Amis and Tsou).  Sentence i
is glossed by the Core layer (morph_compose preset 'uniform', PolyGloss draft) whose word lexicon, morph lexicon and
(surprise languages) tag mapping contain ONLY dev sentences 1..i-1 (the linguist's own corrected glosses so far), then
the gold gloss of sentence i is added.  Even the '?'-copy switch (punct_copy=auto) is re-decided from the prefix.
Two reference conditions:  seq_notrain = prefix only;  seq_train = prefix + all training rows of the language exactly
as in the submitted system (other-annotator rows at weight 0.2 for ami/tsu/eve/ckb; same- and other-source rows at
weight 1 elsewhere).  For comparison the usual leave-one-sentence-out (LOO) protocol is run with the same code
(loo_train must reproduce preds/uniform_dev.jsonl; loo_notrain = dev-only references).

Effort proxy.  edits(x) = unnormalised morpheme-level Levenshtein distance between a gloss line and gold (the official
scorer's distance before dividing by the gold length and clamping).  Writing from scratch costs the gold morpheme
count.  saved_vs_scratch = 1 - edits(Core)/gold;  saved_vs_draft = 1 - edits(Core)/edits(draft).
"""
import argparse
import json
import sys

from lcommon import (DRAFT, KNOWN, NAMES, OUT, PRESET, ROOT, TINY, UNSEEN, boot_ci, edits, f3, load, mc, morphs, np,
                     read_csv, s3, sent_mer, write_csv)

CONDS = ["seq_notrain", "seq_train", "loo_notrain", "loo_train"]
FIELDS = ["lang", "cond", "i", "id", "n_gold", "mer_draft", "mer_core", "edits_draft", "edits_core", "pred"]


class SeqState(mc.LangState):
    """LangState whose same-annotator references grow one sentence at a time."""

    def __init__(self, lang, train, draft, cfg):
        super().__init__(lang, train, [], draft, cfg, use_dev=True)     # dev_l = []
        self._auto = cfg["punct_copy"] == "auto"
        self._yes = self._no = 0
        cl = mc.clean_row if cfg["drop_noise"] else (lambda r: r)
        for r in (cl(t) for t in train if t["lang"] == lang):
            self._count(r)
        self._decide()

    def _count(self, r):
        q = mc.qmark_tokens(mc.trans_words(r["transcription"]))
        if q:
            if len(mc.qmark_tokens(mc.gloss_words(r["glosses"]))) == len(q):
                self._yes += 1
            else:
                self._no += 1

    def _decide(self):
        if self._auto:
            self.punct_copy = self._yes > self._no

    def advance(self, row):
        r = mc.clean_row(row) if self.cfg["drop_noise"] else row
        self.dev_l.append(r)
        self.lex.add([r], 1.0)
        self.mlex.add([r], 1.0)
        self._inv = None
        self._count(r)
        self._decide()


def predict(st, row, src, cfg):
    g = mc.predict_row(st, row, src, cfg)
    return g if mc.gloss_words(g) else "???"


def run(langs):
    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(DRAFT)
    empty = {"glosses": ""}
    path = OUT / "exp1_raw.csv"
    old = [r for r in read_csv(path) if r["lang"] not in langs] if path.exists() else []
    rows = [dict(r) for r in old]
    preds = {c: [] for c in CONDS}
    for c in CONDS:
        p = OUT / f"exp1_preds_{c}.jsonl"
        if p.exists():
            preds[c] = [x for x in load(p) if x["lang"] not in langs]
    for lang in langs:
        cfg = mc.lang_cfg(lang, PRESET)
        dev_l = [r for r in dev if r["lang"] == lang]
        tr_l = [t for t in train if t["lang"] == lang]

        def rec(cond, i, r, g):
            d = draft.get(r["id"], empty)["glosses"]
            rows.append(dict(lang=lang, cond=cond, i=i, id=r["id"], n_gold=len(morphs(r["glosses"])),
                             mer_draft=sent_mer(d, r["glosses"]), mer_core=sent_mer(g, r["glosses"]),
                             edits_draft=edits(d, r["glosses"]), edits_core=edits(g, r["glosses"]), pred=g))
            preds[cond].append({"id": r["id"], "lang": lang, "glosses": g})

        for cond, tr in (("seq_notrain", []), ("seq_train", tr_l)):
            st = SeqState(lang, tr, draft, cfg)
            for i, r in enumerate(dev_l):
                rec(cond, i, r, predict(st, r, draft.get(r["id"], empty), cfg))
                st.advance(r)
        for cond, tr in (("loo_notrain", []), ("loo_train", tr_l)):
            st = mc.LangState(lang, tr, dev_l, draft, cfg)
            for i, r in enumerate(dev_l):
                st.hold(r)
                rec(cond, i, r, predict(st, r, draft.get(r["id"], empty), cfg))
                st.release()
        write_csv(path, rows, FIELDS)                       # after every language
        for c in CONDS:
            with open(OUT / f"exp1_preds_{c}.jsonl", "w", encoding="utf-8") as f:
                for x in preds[c]:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(lang, "done", flush=True)
    # sanity: loo_train must equal the shipped uniform dev predictions
    uni = {x["id"]: x["glosses"] for x in load(ROOT / "preds/uniform_dev.jsonl")}
    mine = {x["id"]: x["glosses"] for x in preds["loo_train"]}
    diff = [i for i in mine if uni.get(i) != mine[i]]
    print(f"check loo_train vs preds/uniform_dev.jsonl: {len(mine) - len(diff)}/{len(mine)} identical")


def bins_for(n):
    if n <= 20:
        return [(0, 0), (1, 4), (5, 9), (10, 17)]
    return [(0, 0), (1, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, 199), (200, 499), (500, 10 ** 6)]


def report():
    raw = read_csv(OUT / "exp1_raw.csv")
    for r in raw:
        for k in ("i", "n_gold", "edits_draft", "edits_core"):
            r[k] = int(r[k])
        for k in ("mer_draft", "mer_core"):
            r[k] = float(r[k])
    rng = np.random.default_rng(0)
    by = {}
    for r in raw:
        by.setdefault((r["lang"], r["cond"]), []).append(r)
    summ, binrows = [], []
    for lang in UNSEEN + TINY + KNOWN:
        for cond in CONDS:
            v = sorted(by.get((lang, cond), []), key=lambda r: r["i"])
            if not v:
                continue
            md, mcr = np.array([r["mer_draft"] for r in v]), np.array([r["mer_core"] for r in v])
            gold, ed, ec = (sum(r[k] for r in v) for k in ("n_gold", "edits_draft", "edits_core"))
            lo, hi = boot_ci(mcr - md, rng) if len(v) > 2 else (float("nan"), float("nan"))
            # sentence index from which the cumulative Core edit count stays below the cumulative draft edit count
            cum = np.cumsum([r["edits_core"] - r["edits_draft"] for r in v])
            be = next((k for k in range(len(cum)) if (cum[k:] < 0).all()), -1)
            summ.append(dict(lang=lang, cond=cond, n=len(v), gold_morphs=gold, mer_draft=float(md.mean()),
                             mer_core=float(mcr.mean()), d_mer=float((mcr - md).mean()), d_lo=lo, d_hi=hi,
                             edits_draft=ed, edits_core=ec, saved_vs_scratch_draft=1 - ed / gold,
                             saved_vs_scratch_core=1 - ec / gold, saved_vs_draft=1 - ec / ed if ed else float("nan"),
                             sent_core_better=int((mcr < md).sum()), sent_core_worse=int((mcr > md).sum()),
                             breakeven_i=be))
            if cond.startswith("seq"):
                for a, b in bins_for(len(v)):
                    w = [r for r in v if a <= r["i"] <= b]
                    if not w:
                        continue
                    g2, e1, e2 = (sum(r[k] for r in w) for k in ("n_gold", "edits_draft", "edits_core"))
                    binrows.append(dict(lang=lang, cond=cond, prev_lo=a, prev_hi=min(b, len(v) - 1), n=len(w),
                                        mer_draft=float(np.mean([r["mer_draft"] for r in w])),
                                        mer_core=float(np.mean([r["mer_core"] for r in w])),
                                        gold_morphs=g2, edits_draft=e1, edits_core=e2,
                                        saved_vs_scratch_core=1 - e2 / g2, saved_vs_draft=1 - e2 / e1 if e1 else float("nan")))
    write_csv(OUT / "exp1_summary.csv", summ)
    write_csv(OUT / "exp1_bins.csv", binrows)
    # paired sequential-vs-LOO difference (same sentences)
    cmp_rows = []
    for lang in UNSEEN + TINY + KNOWN:
        for tr in ("notrain", "train"):
            a = {r["id"]: r["mer_core"] for r in by.get((lang, "seq_" + tr), [])}
            b = {r["id"]: r["mer_core"] for r in by.get((lang, "loo_" + tr), [])}
            if not a:
                continue
            d = np.array([a[i] - b[i] for i in a])
            lo, hi = boot_ci(d, rng) if len(d) > 2 else (float("nan"), float("nan"))
            cmp_rows.append(dict(lang=lang, refs=tr, n=len(d), mer_seq=float(np.mean(list(a.values()))),
                                 mer_loo=float(np.mean(list(b.values()))), seq_minus_loo=float(d.mean()), lo=lo, hi=hi))
    write_csv(OUT / "exp1_seq_vs_loo.csv", cmp_rows)

    S = {(r["lang"], r["cond"]): r for r in summ}
    L = ["% Generated by fm27/linguist/exp1_sequential.py report.  booktabs.",
         "\\begin{tabular}{@{}lrrcccrrr@{}}", "\\toprule",
         " & & & \\multicolumn{3}{c}{MER} & \\multicolumn{3}{c}{morpheme edits} \\\\",
         "\\cmidrule(lr){4-6}\\cmidrule(l){7-9}",
         "Language & $n$ & gold & draft & seq. & LOO & draft & Core & saved \\\\", "\\midrule"]
    for block, cond, loo in (("own sentences only", "seq_notrain", "loo_notrain"),
                             ("own sentences + training rows", "seq_train", "loo_train")):
        L.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{block}}}}} \\\\")
        for lang in UNSEEN + KNOWN:
            s, l = S[(lang, cond)], S[(lang, loo)]
            L.append(f'{NAMES[lang]} & {s["n"]} & {s["gold_morphs"]} & {f3(s["mer_draft"])} & {f3(s["mer_core"])} & '
                     f'{f3(l["mer_core"])} & {s["edits_draft"]} & {s["edits_core"]} & '
                     f'{100 * s["saved_vs_scratch_core"]:.0f}\\% \\\\')
        L.append("\\midrule" if cond == "seq_notrain" else "\\bottomrule")
    L.append("\\end{tabular}")
    (OUT / "exp1_table.tex").write_text("\n".join(L) + "\n")
    for r in summ:
        print(f'{r["lang"]:4s} {r["cond"]:12s} n={r["n"]:4d} gold={r["gold_morphs"]:5d} MER draft {r["mer_draft"]:.3f} core {r["mer_core"]:.3f} '
              f'd={r["d_mer"]:+.3f} [{r["d_lo"]:+.3f},{r["d_hi"]:+.3f}]  edits draft {r["edits_draft"]:5d} core {r["edits_core"]:5d} '
              f'saved/scratch draft {r["saved_vs_scratch_draft"]:+.3f} core {r["saved_vs_scratch_core"]:+.3f} saved/draft {r["saved_vs_draft"]:+.3f} '
              f'better/worse {r["sent_core_better"]}/{r["sent_core_worse"]} breakeven {r["breakeven_i"]}')
    for r in cmp_rows:
        print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "plot"])
    ap.add_argument("--langs", default="ami,tsu,eve,ckb,git,lez,ntu,nyb,ain,jya")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.langs.split(","))
    elif a.cmd == "report":
        report()
    else:
        import exp1_plot
        exp1_plot.main()
