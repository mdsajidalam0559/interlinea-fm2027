"""Experiment 2: stem vs gram accuracy for the draft and Core, and the translation ceiling for stems.

  python fm27/linguist/exp2_stem_gram.py      # -> exp2_stem_gram.csv, exp2_translation.csv, exp2_pairs.csv, exp2_table.tex

Needs paper/linguist_extra/exp1_preds_seq_*.jsonl (exp1) for the sequential Core rows.

Stem/gram classes are the official scorer's: a morpheme gloss is a GRAM if str.isupper(), else a STEM.
Three accuracy definitions, all per language and system:
  aligned  (coverage 100%)  gold morphemes matched in the Levenshtein alignment that defines MER / gold morphemes
  strict   (coverage < 100%) position-by-position inside words, only for sentences where the predicted and gold word
           counts agree and words whose morpheme counts agree; coverage = share of gold morphemes of the class compared
  official the scorer's own position-in-sentence precision / recall / F1 (glossing.evaluate_glosses 'classes')

Translation ceiling.  For every gold STEM that the system gets wrong (substituted or missing in the alignment) we ask
whether the gold gloss is recoverable from the English free translation: the gloss is lower-cased and split on
. _ / : ( ) [ ] < > ~ ; all-caps parts and parts without letters are dropped; each part and every translation token is
lemmatised with spaCy en_core_web_sm.  'all' = every content (non-stop-word) part occurs in the translation (strict),
'any' = at least one does.  This is an UPPER BOUND on what a translation-to-stem rule could fix: it ignores the
alignment problem (which word gets which lemma).  The same test is applied to the wrong predicted stem.
"""
import re
from collections import defaultdict

from glossing import evaluate_glosses

from lcommon import (DRAFT, KNOWN, NAMES, OUT, ROOT, UNSEEN, align, f3, load, mc, morphs, safe, write_csv,
                     gloss_string_to_word_glosses)

LANGS = UNSEEN + KNOWN
_nlp = None
_cache = {}


def nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _nlp


def is_gram(m):
    return m.isupper()


def trans_forms(t):
    if t not in _cache:
        s = set()
        for tok in nlp()(t):
            if any(ch.isalpha() for ch in tok.text):
                s.add(tok.lower_)
                s.add(tok.lemma_.lower())
        # hyphenated / slashed words in the translation
        for w in re.findall(r"[a-z]+", t.lower()):
            s.add(w)
        _cache[t] = s
    return _cache[t]


def word_forms(w):
    k = "\0" + w
    if k not in _cache:
        s = {w}
        for tok in nlp()(w):
            s.add(tok.lemma_.lower())
        d = nlp()("to " + w)
        if len(d) == 2:
            s.add(d[1].lemma_.lower())
        _cache[k] = s
    return _cache[k]


def parts(gloss):
    """Lexical parts of a stem gloss: 'wash.clothes.AF' -> ['wash', 'clothes'];  'be_at' -> ['be', 'at']."""
    out = []
    for p in re.split(r"[._/:()\[\]<>~{},;$\\|+]+", gloss):
        if not p or p.isupper() or not any(ch.isalpha() for ch in p):
            continue
        out.append(p.lower())
    return out


def in_translation(gloss, translation):
    """-> (all_content_parts_found, any_content_part_found) or None if the gloss has no lexical part."""
    ps = parts(gloss)
    if not ps:
        return None
    stop = nlp().Defaults.stop_words
    content = [p for p in ps if p not in stop] or ps
    tf = trans_forms(translation)
    hit = [bool(word_forms(p) & tf) for p in content]
    return all(hit), any(hit)


def same_lexeme(gold, pred):
    """True if every content part of the gold stem gloss is (up to lemmatisation) a part of the predicted gloss:
    'pick.AF' vs 'pick.AV', 'very.AF' vs 'very', 'child' vs 'child.pl' -- the lexeme is right, the fused tag is not."""
    stop = nlp().Defaults.stop_words
    gp, pp = parts(gold), parts(pred)
    if not gp or not pp:
        return False
    gc = [p for p in gp if p not in stop] or gp
    pf = set().union(*(word_forms(p) for p in pp))
    return all(word_forms(p) & pf for p in gc)


def word_morphs(g):
    return [re.split("-|=", w) for w in gloss_string_to_word_glosses(g)]


def main():
    dev = load(ROOT / "data/dev.jsonl")
    systems = {"draft": {i: x["glosses"] for i, x in mc.read_preds(DRAFT).items()},
               "core_loo": {x["id"]: x["glosses"] for x in load(ROOT / "preds/uniform_dev.jsonl")}}
    for c in ("seq_train", "seq_notrain"):
        p = OUT / f"exp1_preds_{c}.jsonl"
        if p.exists():
            systems["core_" + c] = {x["id"]: x["glosses"] for x in load(p)}
    acc_rows, tr_rows, pair_rows = [], [], []
    for sysname, P in systems.items():
        for lang in LANGS:
            rows = [r for r in dev if r["lang"] == lang]
            if any(r["id"] not in P for r in rows):
                print("skip", sysname, lang, "(predictions missing)")
                continue
            A = defaultdict(int)
            T = defaultdict(int)
            preds = [safe(P[r["id"]]) for r in rows]
            for r, p in zip(rows, preds):
                gm, pm = morphs(r["glosses"]), morphs(p)
                _, ops = align(pm, gm)
                tr = (r.get("translation") or "").strip()
                for kind, pt, gt in ops:
                    if gt is None:
                        A["ins_gram" if is_gram(pt) else "ins_stem"] += 1
                        continue
                    c = "gram" if is_gram(gt) else "stem"
                    A[c + "_gold"] += 1
                    A[c + "_ok"] += kind == "match"
                    if c == "gram" and kind == "sub":
                        A["gram_sub_gram" if is_gram(pt) else "gram_sub_stem"] += 1
                    if c == "stem" and kind == "sub":
                        A["stem_sub_stem" if not is_gram(pt) else "stem_sub_gram"] += 1
                    if c == "stem" and kind == "del":
                        A["stem_del"] += 1
                    if c != "stem" or not tr:
                        continue
                    g_in = in_translation(gt, tr)
                    if g_in is None:
                        T["nolex_" + ("ok" if kind == "match" else "wrong")] += 1
                        continue
                    if kind == "match":
                        T["ok"] += 1
                        T["ok_all"] += g_in[0]
                        T["ok_any"] += g_in[1]
                        continue
                    T["wrong"] += 1
                    near = kind == "sub" and same_lexeme(gt, pt)
                    T["wrong_near"] += near
                    T["wrong_near_gold_all"] += near and g_in[0]
                    T["wrong_gold_all"] += g_in[0]
                    T["wrong_gold_any"] += g_in[1]
                    if kind == "sub" and not is_gram(pt):
                        p_in = in_translation(pt, tr)
                        if p_in is not None:
                            T["pair"] += 1
                            T["pair_pred_all"] += p_in[0]
                            T["pair_pred_any"] += p_in[1]
                            T[f"pair_g{int(g_in[0])}p{int(p_in[0])}"] += 1
                            if sysname in ("core_loo", "core_seq_train") and lang in UNSEEN:
                                pair_rows.append(dict(system=sysname, lang=lang, id=r["id"], gold=gt, pred=pt,
                                                      same_lexeme=int(near),
                                                      gold_in_trans=int(g_in[0]), pred_in_trans=int(p_in[0]),
                                                      translation=tr))
                # strict: same word count, same morpheme count in the word
                gw, pw = word_morphs(r["glosses"]), word_morphs(p)
                for wi, g_w in enumerate(gw):
                    comparable = len(gw) == len(pw) and len(pw[wi]) == len(g_w)
                    for mi, gt in enumerate(g_w):
                        c = "gram" if is_gram(gt) else "stem"
                        A[c + "_gold_w"] += 1
                        if comparable:
                            A[c + "_cmp"] += 1
                            A[c + "_cmp_ok"] += pw[wi][mi] == gt
            off = evaluate_glosses(predicted_glosses=preds, gold_glosses=[r["glosses"] for r in rows])["morphemes"]
            d = lambda a, b: a / b if b else float("nan")
            acc_rows.append(dict(
                system=sysname, lang=lang, n_sent=len(rows), mer=off["error_rate"],
                stem_gold=A["stem_gold"], gram_gold=A["gram_gold"],
                stem_acc_aligned=d(A["stem_ok"], A["stem_gold"]), gram_acc_aligned=d(A["gram_ok"], A["gram_gold"]),
                stem_acc_strict=d(A["stem_cmp_ok"], A["stem_cmp"]), stem_cov_strict=d(A["stem_cmp"], A["stem_gold_w"]),
                gram_acc_strict=d(A["gram_cmp_ok"], A["gram_cmp"]), gram_cov_strict=d(A["gram_cmp"], A["gram_gold_w"]),
                stem_P_official=off["classes"]["stem"]["prec"], stem_R_official=off["classes"]["stem"]["rec"],
                stem_F1_official=off["classes"]["stem"]["f1"], gram_P_official=off["classes"]["gram"]["prec"],
                gram_R_official=off["classes"]["gram"]["rec"], gram_F1_official=off["classes"]["gram"]["f1"],
                stem_errors=A["stem_gold"] - A["stem_ok"], gram_errors=A["gram_gold"] - A["gram_ok"],
                stem_share_of_errors=d(A["stem_gold"] - A["stem_ok"], A["stem_gold"] - A["stem_ok"] + A["gram_gold"] - A["gram_ok"]),
                stem_sub_stem=A["stem_sub_stem"], stem_sub_gram=A["stem_sub_gram"], stem_del=A["stem_del"],
                gram_sub_gram=A["gram_sub_gram"], gram_sub_stem=A["gram_sub_stem"],
                ins_stem=A["ins_stem"], ins_gram=A["ins_gram"]))
            n_tr = sum(bool((r.get("translation") or "").strip()) for r in rows)
            if n_tr:
                stems_tr = T["ok"] + T["wrong"]
                tr_rows.append(dict(
                    system=sysname, lang=lang, n_sent_with_translation=n_tr, stems_with_lexical_part=stems_tr,
                    stems_no_lexical_part=T["nolex_ok"] + T["nolex_wrong"],
                    stem_acc=d(T["ok"], stems_tr),
                    correct_stems=T["ok"], correct_gold_in_trans_all=d(T["ok_all"], T["ok"]),
                    correct_gold_in_trans_any=d(T["ok_any"], T["ok"]),
                    wrong_stems=T["wrong"], wrong_gold_in_trans_all=d(T["wrong_gold_all"], T["wrong"]),
                    wrong_gold_in_trans_any=d(T["wrong_gold_any"], T["wrong"]),
                    n_wrong_gold_in_trans_all=T["wrong_gold_all"],
                    wrong_same_lexeme=T["wrong_near"], wrong_other_lexeme=T["wrong"] - T["wrong_near"],
                    other_lexeme_gold_in_trans_all=d(T["wrong_gold_all"] - T["wrong_near_gold_all"], T["wrong"] - T["wrong_near"]),
                    ceiling_stem_acc_other_lexeme=d(T["ok"] + T["wrong_gold_all"] - T["wrong_near_gold_all"], stems_tr),
                    ceiling_stem_acc_all=d(T["ok"] + T["wrong_gold_all"], stems_tr),
                    ceiling_stem_acc_any=d(T["ok"] + T["wrong_gold_any"], stems_tr),
                    stem_stem_pairs=T["pair"], pred_in_trans_all=d(T["pair_pred_all"], T["pair"]),
                    pred_in_trans_any=d(T["pair_pred_any"], T["pair"]),
                    pair_gold_only=T["pair_g1p0"], pair_pred_only=T["pair_g0p1"], pair_both=T["pair_g1p1"],
                    pair_neither=T["pair_g0p0"]))
            print(sysname, lang, "done", flush=True)
        write_csv(OUT / "exp2_stem_gram.csv", acc_rows)
        write_csv(OUT / "exp2_translation.csv", tr_rows)
    if pair_rows:
        write_csv(OUT / "exp2_pairs.csv", pair_rows)

    R = {(r["system"], r["lang"]): r for r in acc_rows}
    Tm = {(r["system"], r["lang"]): r for r in tr_rows}
    pc = lambda x: "--" if x != x else f"{100 * x:.0f}"
    L = ["% Generated by fm27/linguist/exp2_stem_gram.py.  booktabs.  Accuracy in %, aligned definition (coverage 100%).",
         "% 'in transl.' = share of Core's wrong stems whose gold gloss (all content parts, lemmatised) occurs in the",
         "% English translation; 'pred' = the same test for the wrong stem that Core predicted (stem-for-stem errors).",
         "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
         " & \\multicolumn{2}{c}{stem acc.} & \\multicolumn{2}{c}{gram acc.} & \\multicolumn{2}{c}{wrong stems: in transl.} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
         "Language & draft & Core & draft & Core & gold & pred \\\\", "\\midrule"]
    for lang in LANGS:
        a, b = R[("draft", lang)], R[("core_loo", lang)]
        t = Tm.get(("core_loo", lang))
        L.append(f'{NAMES[lang]} & {pc(a["stem_acc_aligned"])} & {pc(b["stem_acc_aligned"])} & {pc(a["gram_acc_aligned"])} & '
                 f'{pc(b["gram_acc_aligned"])} & ' + (f'{pc(t["wrong_gold_in_trans_all"])} & {pc(t["pred_in_trans_all"])}' if t else "-- & --") + " \\\\")
        if lang == UNSEEN[-1]:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "exp2_table.tex").write_text("\n".join(L) + "\n")
    for r in acc_rows:
        print(f'{r["system"]:16s} {r["lang"]} MER {r["mer"]:.3f} stem {r["stem_acc_aligned"]:.3f} (n={r["stem_gold"]}) gram {r["gram_acc_aligned"]:.3f} (n={r["gram_gold"]}) '
              f'| strict stem {r["stem_acc_strict"]:.3f} cov {r["stem_cov_strict"]:.2f} gram {r["gram_acc_strict"]:.3f} cov {r["gram_cov_strict"]:.2f} '
              f'| off F1 {r["stem_F1_official"]:.3f}/{r["gram_F1_official"]:.3f} | stem share of errors {r["stem_share_of_errors"]:.2f}')
    for r in tr_rows:
        print(f'{r["system"]:16s} {r["lang"]} wrong stems {r["wrong_stems"]:5d} gold in T all {r["wrong_gold_in_trans_all"]:.3f} any {r["wrong_gold_in_trans_any"]:.3f} '
              f'| correct stems in T all {r["correct_gold_in_trans_all"]:.3f} | pairs {r["stem_stem_pairs"]} pred in T all {r["pred_in_trans_all"]:.3f} '
              f'| gold-only {r["pair_gold_only"]} pred-only {r["pair_pred_only"]} both {r["pair_both"]} neither {r["pair_neither"]} '
              f'| stem acc {r["stem_acc"]:.3f} -> ceiling {r["ceiling_stem_acc_all"]:.3f} | same-lexeme {r["wrong_same_lexeme"]} other {r["wrong_other_lexeme"]} '
              f'other gold in T {r["other_lexeme_gold_in_trans_all"]:.3f} ceiling(other) {r["ceiling_stem_acc_other_lexeme"]:.3f}')


if __name__ == "__main__":
    main()
