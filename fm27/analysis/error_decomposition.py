"""Error decomposition of the PolyGloss zero-shot draft on the surprise languages, and oracle convention mapping.

  python fm27/analysis/make_preds.py && python fm27/analysis/error_decomposition.py
-> paper/analysis_extra/error_decomposition.csv, error_table.tex, oracle_renames.csv

Every GOLD morpheme (official tokenisation: words on whitespace, morphemes on '-' and '=') gets one label:
  correct
  (a_strict: only renames that are pure formatting or attested >= 2 times; "oracle strict MER" likewise)
  a  tag naming      gold and draft agree on the lexical part, the tag part differs, and a consistent rename of the
                     draft's tag string (a function draft tag -> gold tag, learned on the gold of the same set:
                     ORACLE, upper bound) yields the gold tag.   a_fmt = of which pure formatting (case, 3S -> 3SG).
  b  tag wrong       tag part differs and the oracle rename does not fix it (incl. gold tag glossed lexically,
                     missing/extra fused tag).
  c  stem wrong      lexical part differs.  c_near = string near-miss (case, shared token, common stem, prefix,
                     difflib ratio >= .75; no WordNet offline), c_other = the rest.
  d  segmentation    word aligned, but draft and gold have a different number of morphemes in that word and the gold
                     morpheme is not matched by an LCS alignment inside the word.
  e  word alignment  sentence has a different number of words in draft and gold and the gold morpheme is not matched
                     by an LCS alignment over the sentence.
A morpheme is decomposed into a lexical part and a tag part: infixes '<..>' and dot-separated atoms that look like
tags (convention.is_tag) form the tag part, e.g.  '<AF>walk' -> ('walk', '<AF>'),  'see.LF' -> ('see', 'LF').
"oracle rename MER": the oracle rename applied to every draft morpheme, scored with the official metric.
"LOO rename MER": the same rename learned on the other sentences only (honest counterpart).
"""
import csv
import difflib
import re
from collections import Counter, defaultdict

from common import NAMES, OUT, ROOT, japhug_seen_ids, load, sent_mer
from convention import expand_person, is_tag
from glossing.igt import gloss_string_to_word_glosses

INFIX = re.compile(r"<[^<>]*>")
STOP = {"to", "the", "a", "an", "be", "of", "one", "in", "at", "it", "up"}


def words(s):
    return gloss_string_to_word_glosses(s)


def morphs(w):
    return re.split("-|=", w)


def decomp(m):
    """-> (lexical part, tag key)."""
    inf = INFIX.findall(m)
    rest = INFIX.sub("", m)
    parts = [p for p in rest.split(".") if p]
    lex = ".".join(p for p in parts if not is_tag(p))
    tags = ".".join(p for p in parts if is_tag(p))
    return lex, "".join(inf) + tags if not inf or not tags else "".join(inf) + "." + tags


def fmt_norm(t):
    return ".".join(expand_person(p).upper() for p in re.sub(r"[<>]", ".", t).split(".") if p)


def stem_(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def near(a, b):
    a, b = a.lower(), b.lower()
    if a == b:
        return True
    ta = {stem_(x) for x in re.split(r"[._/,()]+", a) if x and x not in STOP}
    tb = {stem_(x) for x in re.split(r"[._/,()]+", b) if x and x not in STOP}
    if ta & tb:
        return True
    if len(a) >= 4 and len(b) >= 4 and (a.startswith(b) or b.startswith(a)):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


def lcs_matched(p, g):
    """indices of g matched in an LCS of p and g."""
    sm = difflib.SequenceMatcher(None, p, g, autojunk=False)
    out = set()
    for blk in sm.get_matching_blocks():
        out.update(range(blk.b, blk.b + blk.size))
    return out


def aligned_pairs(pred, gold):
    """position-aligned (pred morph, gold morph) pairs of a sentence, or [] if words do not align."""
    pw, gw = words(pred), words(gold)
    if len(pw) != len(gw):
        return []
    out = []
    for a, b in zip(pw, gw):
        am, bm = morphs(a), morphs(b)
        if len(am) == len(bm):
            out += list(zip(am, bm))
    return out


def fit_rename(pair_lists):
    """Consistent rename: draft tag key -> its most frequent gold tag key (same lexical part required)."""
    cnt = defaultdict(Counter)
    for pairs in pair_lists:
        for p, g in pairs:
            (pl, pt), (gl, gt) = decomp(p), decomp(g)
            if pl == gl and pt and gt:
                cnt[pt][gt] += 1
    return {p: c.most_common(1)[0][0] for p, c in cnt.items()}, cnt


def rename_morph(m, mp):
    lex, t = decomp(m)
    if not t or mp.get(t, t) == t:
        return m
    t2 = mp[t]
    if not lex:
        return t2
    inf2 = "".join(INFIX.findall(t2))
    tags2 = INFIX.sub("", t2).strip(".")
    # keep the draft's layout: infixes first, lexical part, then fused tags
    return inf2 + lex + ("." + tags2 if tags2 else "")


def apply_rename(gloss, mp):
    out = []
    for w in gloss.split():
        parts = re.split("(-|=)", w)
        out.append("".join(x if i % 2 else rename_morph(x, mp) for i, x in enumerate(parts)))
    return " ".join(out)


def classify(pred, gold, mp, strict=None):
    """-> Counter over labels for the gold morphemes of one sentence, plus coverage counters."""
    c = Counter()
    pw, gw = words(pred), words(gold)
    c["gold_words"] = len(gw)
    if len(pw) != len(gw):
        pm = [m for w in pw for m in morphs(w)]
        gm = [m for w in gw for m in morphs(w)]
        ok = lcs_matched(pm, gm)
        c["correct"] += len(ok)
        c["e"] += len(gm) - len(ok)
        return c
    c["sent_aligned"] = 1
    for a, b in zip(pw, gw):
        am, bm = morphs(a), morphs(b)
        c["words_in_aligned_sents"] += 1
        if len(am) != len(bm):
            ok = lcs_matched(am, bm)
            c["correct"] += len(ok)
            c["d"] += len(bm) - len(ok)
            continue
        c["words_morph_aligned"] += 1
        c["morphs_comparable"] += len(bm)
        for p, g in zip(am, bm):
            if p == g:
                c["correct"] += 1
                continue
            (pl, pt), (gl, gt) = decomp(p), decomp(g)
            c["err_gold_gram" if not gl else "err_gold_stem"] += 1
            if pl == gl:                                   # only the tag part differs
                if pt and gt and mp.get(pt) == gt:
                    c["a"] += 1
                    c["a_strict"] += bool(strict) and strict.get(pt) == gt
                    c["a_fmt"] += fmt_norm(pt) == fmt_norm(gt)
                else:
                    c["b"] += 1
            elif not gl:                                   # gold is a pure tag, draft has lexical material
                c["b"] += 1
                c["b_lexical"] += 1
            elif pl and near(pl, gl):
                c["c_near"] += 1
            else:
                c["c_other"] += 1
    return c


def main():
    dev = load(ROOT / "data/dev.jsonl")
    pg = {r["id"]: r["glosses"] for r in load(OUT / "preds_pg_dev.jsonl")}
    best = {r["id"]: r["glosses"] for r in load(OUT / "preds_best_dev.jsonl")}
    seen = japhug_seen_ids(dev)
    sets = {l: [r for r in dev if r["lang"] == l] for l in ("ami", "tsu", "eve", "ckb")}
    jya = [r for r in dev if r["lang"] == "jya"]
    sets["jya_unseen"] = [r for r in jya if r["id"] not in seen]
    sets["jya_seen"] = [r for r in jya if r["id"] in seen]
    fit_pool = dict(sets, jya_unseen=jya, jya_seen=jya)      # Japhug rename is learned on all Japhug dev
    rows, ren_rows = [], []
    for name, rs in sets.items():
        pool = fit_pool[name]
        pairs = {r["id"]: aligned_pairs(pg[r["id"]], r["glosses"]) for r in pool}
        mp, cnt = fit_rename(pairs.values())
        # strict oracle: keep a rename only if it is pure formatting or attested at least twice
        strict = {p: g for p, g in mp.items() if p == g or cnt[p][g] >= 2 or fmt_norm(p) == fmt_norm(g)}
        tot = Counter()
        mer = defaultdict(list)
        for r in rs:
            tot.update(classify(pg[r["id"]], r["glosses"], mp, strict))
            loo_mp = dict(mp)                               # leave-one-out: subtract this sentence's counts
            own = defaultdict(Counter)
            for a, b in pairs[r["id"]]:
                (al, at), (bl, bt) = decomp(a), decomp(b)
                if al == bl and at and bt:
                    own[at][bt] += 1
            for at, c in own.items():
                rest = cnt[at] - c
                if rest:
                    loo_mp[at] = max(rest.items(), key=lambda kv: (kv[1], -list(cnt[at]).index(kv[0])))[0]
                else:
                    del loo_mp[at]
            mer["zs"].append(sent_mer(pg[r["id"]], r["glosses"]))
            mer["oracle"].append(sent_mer(apply_rename(pg[r["id"]], mp), r["glosses"]))
            mer["strict"].append(sent_mer(apply_rename(pg[r["id"]], strict), r["glosses"]))
            mer["loo"].append(sent_mer(apply_rename(pg[r["id"]], loo_mp), r["glosses"]))
            mer["best"].append(sent_mer(best[r["id"]], r["glosses"]))
        n_gold = sum(tot[k] for k in ("correct", "a", "b", "c_near", "c_other", "d", "e"))
        n_err = n_gold - tot["correct"]
        M = {k: sum(v) / len(v) for k, v in mer.items()}
        row = dict(set=name, n_sent=len(rs), n_gold_morphs=n_gold,
                   pct_sent_word_aligned=100 * tot["sent_aligned"] / len(rs),
                   pct_words_morph_aligned=100 * tot["words_morph_aligned"] / max(1, tot["gold_words"]),
                   pct_morphs_comparable=100 * tot["morphs_comparable"] / n_gold,
                   n_correct=tot["correct"], n_errors=n_err,
                   a_tag_rename=tot["a"], a_of_which_format=tot["a_fmt"], a_strict_support2_or_format=tot["a_strict"], b_tag_wrong=tot["b"],
                   b_of_which_lexical=tot["b_lexical"], c_stem_near=tot["c_near"], c_stem_other=tot["c_other"],
                   d_segmentation=tot["d"], e_word_misalign=tot["e"],
                   mer_zero_shot=M["zs"], mer_oracle_rename=M["oracle"], mer_oracle_strict=M["strict"], mer_loo_rename=M["loo"],
                   mer_full_system=M["best"],
                   pct_mer_removed_by_oracle=100 * (M["zs"] - M["oracle"]) / M["zs"],
                   pct_mer_removed_by_loo=100 * (M["zs"] - M["loo"]) / M["zs"],
                   n_rename_rules=sum(1 for p, g in mp.items() if p != g))
        for k in ("a_tag_rename", "b_tag_wrong", "c_stem_near", "c_stem_other", "d_segmentation", "e_word_misalign"):
            row["share_err_" + k] = 100 * row[k] / max(1, n_err)
        rows.append(row)
        if name != "jya_seen":
            for p, g in sorted(mp.items(), key=lambda kv: -cnt[kv[0]][kv[1]]):
                if p != g:
                    ren_rows.append(dict(set="jya" if name.startswith("jya") else name, draft_tag=p, gold_tag=g,
                                         count=cnt[p][g], draft_tag_total=sum(cnt[p].values()),
                                         formatting_only=int(fmt_norm(p) == fmt_norm(g))))
    with open(OUT / "error_decomposition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(OUT / "oracle_renames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ren_rows[0]))
        w.writeheader()
        w.writerows(ren_rows)

    lab = {"ami": "Amis", "tsu": "Tsou", "eve": "Even", "ckb": "Mukri K.", "jya_unseen": "Japhug, unseen",
           "jya_seen": "Japhug, seen"}
    t = ["% requires booktabs.  Generated by fm27/analysis/error_decomposition.py", "\\begin{table*}[t]",
         "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}lrrr rrrrrr rrrr@{}}", "\\toprule",
         " & & & & \\multicolumn{6}{c}{\\% of the specialist's morpheme errors} & \\multicolumn{4}{c}{MER} \\\\",
         "\\cmidrule(lr){5-10}\\cmidrule(l){11-14}",
         "Set & sent. & morphs & err. & tag & tag & stem & stem & segm. & word & zero- & oracle & LOO & full \\\\",
         " & & & & naming & wrong & near & other & & align. & shot & rename & rename & system \\\\", "\\midrule"]
    for r in rows:
        if r["set"] == "jya_unseen":
            t.append("\\midrule")
        s = [f'{r["share_err_a_tag_rename"]:.0f} ({100 * r["a_strict_support2_or_format"] / max(1, r["n_errors"]):.0f})'] + [f'{r["share_err_" + k]:.0f}' for k in ("b_tag_wrong", "c_stem_near", "c_stem_other",
                                                     "d_segmentation", "e_word_misalign")]
        t.append(f'{lab[r["set"]]} & {r["n_sent"]} & {r["n_gold_morphs"]} & {r["n_errors"]} & ' + " & ".join(s)
                 + f' & {r["mer_zero_shot"]:.3f} & {r["mer_oracle_rename"]:.3f} & {r["mer_loo_rename"]:.3f} & '
                   f'{r["mer_full_system"]:.3f} \\\\')
    t += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Decomposition of the zero-shot specialist's errors on the development sets of the surprise "
          "languages (one label per gold morpheme that the draft misses). \\emph{Tag naming}: the lexical part is right "
          "and a consistent rename of the draft's tag (fit on the gold glosses of the same set, hence an upper bound) "
          "gives the gold tag (in parentheses: counting only renames that are pure formatting or attested at least twice); \\emph{tag wrong}: any other tag error; \\emph{stem near/other}: wrong lexical gloss "
          "with/without string overlap with the gold gloss; \\emph{segm.}: the word has a different number of "
          "morphemes; \\emph{word align.}: the sentence has a different number of words. \\emph{Oracle rename} applies "
          "only that tag rename to the draft (all renames, including singletons); \\emph{LOO rename} learns it from the other sentences. Japhug is split "
          "by whether the sentence occurs in the specialist's training corpus.}",
          "\\label{tab:error-decomposition}", "\\end{table*}"]
    (OUT / "error_table.tex").write_text("\n".join(t) + "\n")
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for s in ("ami", "tsu", "eve", "ckb", "jya"):
        print(s, [(x["draft_tag"], x["gold_tag"], x["count"]) for x in ren_rows if x["set"] == s][:12])


if __name__ == "__main__":
    main()
