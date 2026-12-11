"""Experiment 3: word-level confidence flagging (risk-coverage) from signals the pipeline produces for free.

  python fm27/linguist/exp3_confidence.py features    # -> exp3_words.csv   (one row per scored word; ~3 min)
  python fm27/linguist/exp3_confidence.py analyse     # -> exp3_metrics.csv, exp3_curves.csv, exp3_table.tex
  python fm27/linguist/exp3_confidence.py plot        # -> fig_risk_coverage.{pdf,png}

Unit = one word of the Core output (preset 'uniform', submitted references).  A word is CORRECT if its whole gloss
string equals the gold word gloss.  Words are scored only in sentences where Core returns one gloss per word and the
gold line has the same number of words (coverage is reported); gold punctuation tokens that the official scorer
ignores are dropped.  Two protocols: 'loo' (leave-one-sentence-out = preds/uniform_dev.jsonl) and 'seq' (in-order
simulation of exp1, seq_train).  Nothing about sentence i is in the lexicon when its signals are computed.

Signals (all available at prediction time, no gold):
  lex      share * (1 - 1/(1+count)) of the top gloss of the word in the same-annotator word lexicon (0 if no entry)
  agree    1 if Core's gloss equals the (convention-mapped) draft gloss of that word
  nbest    share of the other 3 beams with the same gloss at that word position (0 if beams disagree in length)
  pscore   exp(top-beam sequence score) of the draft sentence (sentence-level, same for all its words)
  rule     (lex + agree + nbest + pscore) / 4, and 0 for '???'         <- fixed a priori, nothing fitted
  logit_cv        logistic regression on the raw features, 5-fold cross-validation across SENTENCES inside the language
  logit_transfer  logistic regression fitted on the OTHER languages of the known-convention group only
                  (leave-one-language-out there; for Amis/Tsou: fitted on all six known-convention languages)
"""
import sys

from lcommon import (DRAFT, KNOWN, NAMES, OUT, PRESET, ROOT, UNSEEN, f3, load, mc, np, read_csv, style, write_csv)
import regex

PUNCT = regex.compile(r"\p{P}+")
SRCS = ["lex", "lex_amb", "draft", "transfer", "morph", "morph_unk", "punct", "unk"]
FEATS = ["lex_hit", "lex_logcount", "lex_share", "lex_ncand", "agree", "has_draft", "nbest", "nbest_ok", "pscore",
         "margin", "sent_len", "word_len"] + ["src_" + s for s in SRCS]
SCORES = ["rule", "lex", "agree", "nbest", "pscore", "logit_cv", "logit_transfer"]
COVS = [0.5, 0.7, 0.9]


def scorer_ignores(w):
    return PUNCT.fullmatch(w) is not None and not any(s in w for s in ("??", "'", "-"))


# ------------------------------------------------------------------------------------------------ features
def features():
    from exp1_sequential import SeqState, predict  # noqa: F401
    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    draft = mc.read_preds(DRAFT)
    empty = {"glosses": ""}
    rows, cover = [], []
    for lang in UNSEEN + KNOWN:
        cfg = mc.lang_cfg(lang, PRESET)
        dev_l = [r for r in dev if r["lang"] == lang]
        tr_l = [t for t in train if t["lang"] == lang]
        for proto in ("loo", "seq"):
            st = mc.LangState(lang, tr_l, dev_l, draft, cfg) if proto == "loo" else SeqState(lang, tr_l, draft, cfg)
            n_sent = n_ok = n_words_all = 0
            for si, r in enumerate(dev_l):
                if proto == "loo":
                    st.hold(r)
                tr = []
                src = draft.get(r["id"], empty)
                g = mc.predict_row(st, r, src, cfg, trace=tr)
                if proto == "loo":
                    st.release()
                else:
                    st.advance(r)
                gold = mc.gloss_words((mc.clean_row(r) if cfg["drop_noise"] else r)["glosses"])
                n_sent += 1
                n_words_all += sum(not scorer_ignores(w) for w in gold)
                if not tr or tr[0].get("src") == "keep_line" or len(tr) != len(gold):
                    continue
                n_ok += 1
                nb = src.get("nbest") or []
                top = mc.gloss_words(nb[0]["glosses"]) if nb else []
                others = [mc.gloss_words(c["glosses"]) for c in nb[1:]]
                pscore = float(np.exp(nb[0]["score"])) if nb else 0.0
                margin = float(nb[0]["score"] - nb[1]["score"]) if len(nb) > 1 else 0.0
                nb_ok = bool(nb) and len(top) == len(tr)
                for j, (t, gw) in enumerate(zip(tr, gold)):
                    if scorer_ignores(gw):
                        continue
                    hit = t.get("lex") or []
                    tot = sum(n for _, n in hit)
                    cnt = hit[0][1] if hit else 0.0
                    share = cnt / tot if hit else 0.0
                    nbest = (sum(len(o) == len(top) and o[j] == top[j] for o in others) / max(1, len(others))) if nb_ok else 0.0
                    agree = int(t["draft"] is not None and t["pred"] == t["draft"])
                    lexs = share * (1 - 1 / (1 + cnt)) if hit else 0.0
                    row = dict(lang=lang, proto=proto, sent=si, id=r["id"], j=j, word=t["word"], pred=t["pred"], gold=gw,
                               correct=int(t["pred"] == gw), src=t["src"],
                               lex_hit=int(bool(hit)), lex_logcount=float(np.log1p(cnt)), lex_share=share,
                               lex_ncand=len(hit), agree=agree, has_draft=int(t["draft"] is not None), nbest=nbest,
                               nbest_ok=int(nb_ok), pscore=pscore, margin=margin, sent_len=len(tr),
                               word_len=len(t["word"]), lex=lexs)
                    row["rule"] = 0.0 if t["pred"] == "???" else (lexs + agree + nbest + pscore) / 4
                    for s in SRCS:
                        row["src_" + s] = int(t["src"] == s)
                    rows.append(row)
            n_scored = sum(1 for x in rows if x["lang"] == lang and x["proto"] == proto)
            cover.append(dict(lang=lang, proto=proto, sentences=n_sent, sentences_scored=n_ok, gold_words=n_words_all,
                              words_scored=n_scored, word_coverage=n_scored / n_words_all,
                              word_acc=float(np.mean([x["correct"] for x in rows if x["lang"] == lang and x["proto"] == proto]))))
            print(cover[-1], flush=True)
        write_csv(OUT / "exp3_words.csv", rows)
        write_csv(OUT / "exp3_coverage.csv", cover)


# ------------------------------------------------------------------------------------------------ metrics
def auroc(score, y):
    """P(score of a correct word > score of a wrong word), ties = 1/2.  nan if one class is empty."""
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def risk_curve(score, y):
    """Expected error rate among the k most confident words, k = 1..n (ties resolved in expectation)."""
    score, err = np.asarray(score, float), 1.0 - np.asarray(y, float)
    o = np.argsort(-score, kind="stable")
    s, e = score[o], err[o].copy()
    start = 0
    for k in range(1, len(s) + 1):
        if k == len(s) or s[k] != s[start]:
            e[start:k] = e[start:k].mean()
            start = k
    return np.cumsum(e) / np.arange(1, len(e) + 1)


def at(curve, c):
    return float(curve[max(1, int(round(c * len(curve)))) - 1])


def metrics(score, y):
    y = np.asarray(y)
    rc = risk_curve(score, y)
    d = dict(n=len(y), acc=float(y.mean()), auroc=auroc(score, y), aurc=float(rc.mean()))
    for c in COVS:
        d[f"prec@{int(c * 100)}"] = 1 - at(rc, c)
    # reviewing the least-confident 30 / 50 % of words: share of all errors that are caught
    o = np.argsort(np.asarray(score, float), kind="stable")
    err = 1 - y[o]
    for c in (0.3, 0.5):
        k = int(round(c * len(y)))
        # tie-aware expectation through the complementary accepted set
        acc_err = at(rc, 1 - c) * (len(y) - k)
        d[f"caught@{int(c * 100)}"] = float(1 - acc_err / err.sum()) if err.sum() else float("nan")
    return d


def fit_logit(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if len(set(ytr)) < 2:
        return np.full(len(Xte), float(ytr[0]))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def analyse():
    from sklearn.model_selection import GroupKFold
    raw = read_csv(OUT / "exp3_words.csv")
    num = ["correct", "sent", "rule", "lex"] + FEATS
    D = {}
    for r in raw:
        D.setdefault((r["proto"], r["lang"]), []).append(r)
    data = {}
    for k, v in D.items():
        data[k] = {c: np.array([float(r[c]) for r in v]) for c in num}
        data[k]["X"] = np.column_stack([data[k][c] for c in FEATS])
    # fitted scores
    for proto in ("loo", "seq"):
        for lang in UNSEEN + KNOWN:
            d = data[(proto, lang)]
            y, X, g = d["correct"].astype(int), d["X"], d["sent"].astype(int)
            p = np.zeros(len(y))
            for tr, te in GroupKFold(n_splits=5).split(X, y, g):
                p[te] = fit_logit(X[tr], y[tr], X[te])
            d["logit_cv"] = p
            src = [l for l in KNOWN if l != lang]
            Xs = np.vstack([data[(proto, l)]["X"] for l in src])
            ys = np.concatenate([data[(proto, l)]["correct"].astype(int) for l in src])
            # language-balanced sample weights are not needed for ranking; plain pooled fit
            d["logit_transfer"] = fit_logit(Xs, ys, X)
            print("fitted", proto, lang, flush=True)
    rng = np.random.default_rng(0)
    rows, curves = [], []
    grid = np.linspace(0.05, 1.0, 96)
    groups = {"known": KNOWN, "unseen": UNSEEN}
    B = 1000
    for proto in ("loo", "seq"):
        for sc in SCORES:
            per = {}
            for lang in UNSEEN + KNOWN:
                d = data[(proto, lang)]
                m = metrics(d[sc], d["correct"])
                per[lang] = m
                rows.append(dict(proto=proto, score=sc, unit=lang, kind="language", **m, auroc_lo=float("nan"),
                                 auroc_hi=float("nan"), **{f"prec@{int(c * 100)}_lo": float("nan") for c in COVS},
                                 **{f"prec@{int(c * 100)}_hi": float("nan") for c in COVS}))
                rc = risk_curve(d[sc], d["correct"])
                for c in grid:
                    curves.append(dict(proto=proto, score=sc, unit=lang, coverage=float(c), risk=at(rc, c)))
            for gname, langs in groups.items():
                # macro average over the languages of the group; CI = bootstrap over sentences inside each language
                keys = ["acc", "auroc", "aurc"] + [f"prec@{int(c * 100)}" for c in COVS] + ["caught@30", "caught@50"]
                macro = {k: float(np.nanmean([per[l][k] for l in langs])) for k in keys}
                bs = {k: [] for k in ("auroc", "prec@50", "prec@70", "prec@90")}
                for _ in range(B):
                    acc = {k: [] for k in bs}
                    for l in langs:
                        d = data[(proto, l)]
                        sid = d["sent"].astype(int)
                        us = np.unique(sid)
                        idx_by = {s: np.flatnonzero(sid == s) for s in us} if "_idx" not in d else d["_idx"]
                        d["_idx"] = idx_by
                        pick = rng.choice(us, size=len(us))
                        idx = np.concatenate([idx_by[s] for s in pick])
                        y, s_ = d["correct"][idx], d[sc][idx]
                        acc["auroc"].append(auroc(s_, y))
                        rc = risk_curve(s_, y)
                        for c in COVS:
                            acc[f"prec@{int(c * 100)}"].append(1 - at(rc, c))
                    for k in bs:
                        bs[k].append(np.nanmean(acc[k]))
                ci = {k: np.nanpercentile(v, [2.5, 97.5]) for k, v in bs.items()}
                rows.append(dict(proto=proto, score=sc, unit=gname, kind="group_macro",
                                 n=sum(per[l]["n"] for l in langs), **macro,
                                 auroc_lo=float(ci["auroc"][0]), auroc_hi=float(ci["auroc"][1]),
                                 **{f"prec@{int(c * 100)}_lo": float(ci[f"prec@{int(c * 100)}"][0]) for c in COVS},
                                 **{f"prec@{int(c * 100)}_hi": float(ci[f"prec@{int(c * 100)}"][1]) for c in COVS}))
                for c in grid:
                    curves.append(dict(proto=proto, score=sc, unit=gname, coverage=float(c),
                                       risk=float(np.mean([at(risk_curve(data[(proto, l)][sc], data[(proto, l)]["correct"]), c)
                                                           for l in langs]))))
                print(proto, sc, gname, {k: round(v, 3) for k, v in macro.items()},
                      "AUROC CI", np.round(ci["auroc"], 3), flush=True)
        write_csv(OUT / "exp3_metrics.csv", rows)
        write_csv(OUT / "exp3_curves.csv", curves)
    table(rows)


def table(rows=None):
    rows = rows or read_csv(OUT / "exp3_metrics.csv")
    R = {(r["proto"], r["score"], r["unit"]): {k: (float(v) if k not in ("proto", "score", "unit", "kind") else v)
                                              for k, v in r.items()} for r in rows}
    pc = lambda x: f"{100 * x:.0f}"
    L = ["% Generated by fm27/linguist/exp3_confidence.py analyse.  booktabs.  Word-level; macro average over languages.",
         "% acc = share of correct words when everything is accepted; P@c = share correct among the c% most confident words.",
         "\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
         "Convention & confidence & acc. & P@50 & P@70 & P@90 & AUROC \\\\", "\\midrule"]
    names = {"rule": "rule (4 signals)", "logit_cv": "logistic, in-language CV", "logit_transfer": "logistic, other languages",
             "pscore": "draft score only", "lex": "lexicon only", "agree": "Core = draft only", "nbest": "beam agreement only"}
    for gname, proto, label in (("known", "loo", "known (6 lang.)"), ("unseen", "seq", "unseen (Amis, Tsou)")):
        first = True
        for sc in ("rule", "logit_cv", "logit_transfer", "lex", "agree", "nbest", "pscore"):
            r = R[(proto, sc, gname)]
            L.append(f'{label if first else ""} & {names[sc]} & {pc(r["acc"]) if first else ""} & {pc(r["prec@50"])} & '
                     f'{pc(r["prec@70"])} & {pc(r["prec@90"])} & {f3(r["auroc"])} \\\\')
            first = False
        L.append("\\midrule" if gname == "known" else "\\bottomrule")
    L.append("\\end{tabular}")
    (OUT / "exp3_table.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def plot():
    S = style()
    plt = S.setup()
    cur = read_csv(OUT / "exp3_curves.csv")
    met = {(r["proto"], r["score"], r["unit"]): r for r in read_csv(OUT / "exp3_metrics.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(S.COL_W, 2.1), sharey=True)
    lines = [("rule", S.CORE, "-", "rule"), ("logit_cv", S.LLM, (0, (4, 1.5)), "logistic (CV)"),
             ("lex", S.INK, (0, (5, 1.5, 1, 1.5)), "lexicon only"), ("pscore", S.DRAFT_D, (0, (1, 1.2)), "draft score")]
    for ax, (g, proto, title) in zip(axes, (("known", "loo", "known convention"), ("unseen", "seq", "unseen convention"))):
        base = 1 - float(met[(proto, "rule", g)]["acc"])
        ax.axhline(base, color=S.REF, lw=S.LW_REF, ls=S.DASH, zorder=2)
        for sc, col, ls, _ in lines:
            v = sorted((float(r["coverage"]), float(r["risk"])) for r in cur
                       if r["proto"] == proto and r["score"] == sc and r["unit"] == g)
            ax.plot([100 * a for a, _ in v], [b for _, b in v], color=col, ls=ls, lw=S.LW + (0.3 if sc == "rule" else 0), zorder=3)
        ax.set_xlim(5, 100)
        ax.set_xticks([25, 50, 75, 100])
        ax.set_ylim(0, 0.72)
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        ax.set_title(title, pad=3)
        S.ygrid(ax)
    axes[0].set_ylabel("error rate, accepted words")
    fig.text(0.56, 0.035, "words accepted without review (%)", ha="center", va="center", fontsize=S.FS)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, ls=ls, lw=S.LW, label=lab) for _, c, ls, lab in lines]
    h.append(Line2D([], [], color=S.REF, ls=S.DASH, lw=S.LW_REF, label="accept all"))
    S.legend_above(fig, h, 3, fontsize=S.FS_MIN, columnspacing=0.9, handlelength=1.9, handletextpad=0.4)
    fig.subplots_adjust(left=0.135, right=0.97, top=0.75, bottom=0.2, wspace=0.1)
    S.save(fig, "fig_risk_coverage", out=OUT)


if __name__ == "__main__":
    {"features": features, "analyse": analyse, "table": table, "plot": plot}[sys.argv[1]]()
