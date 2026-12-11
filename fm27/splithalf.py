"""Split-half evaluation for the surprise languages: the honest estimate of a test-time system whose card / lexicon /
references are built from dev sentences.  For each seed and fold, references = half A of a language's dev set,
evaluation = half B (Even/Mukri: 1 vs 1).  The dev-attested part of the card is built AUTOMATICALLY from half A
(auto_card), so nothing from half B can leak.

  python fm27/splithalf.py core                     # CPU: core system on all splits -> preds/splithalf_core.jsonl
  python fm27/splithalf.py llm --backend vllm       # GPU: LLM conditions            -> preds/splithalf_llm_<cond>.jsonl
  python fm27/splithalf.py eval                     # compare, paired bootstrap      -> results/splithalf.json
"""

import argparse
import json
import pathlib
import random
import re
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import Lexicon, gloss_words, key, trans_words  # noqa: E402

LANGS = ["ami", "tsu", "eve", "ckb"]
SEEDS = [0, 1, 2, "blocked"]   # "blocked": first half of the story vs second half (simulates an unseen story)
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def splits():
    dev = load(ROOT / "data/dev.jsonl")
    out = []   # (seed, fold, lang, refs, targets)
    for seed in SEEDS:
        for lang in LANGS:
            rows = [r for r in dev if r["lang"] == lang]     # dev order = story order
            if seed != "blocked":
                rng = random.Random(1000 * seed + sum(map(ord, lang)))
                rows = rows[:]
                rng.shuffle(rows)
            h = len(rows) // 2
            A, B = rows[:h], rows[h:]
            out.append((seed, 0, lang, A, B))
            out.append((seed, 1, lang, B, A))
    return out


def is_gram(g):
    return not re.search(r"[a-z]", g)


def auto_card(lang, refs):
    """Dev-attested card section built mechanically from the reference sentences only."""
    lex = Lexicon().add(refs)
    entries = sorted(lex.d[lang].items(), key=lambda kv: -sum(kv[1].values()))
    func = [(k, c.most_common(1)[0][0]) for k, c in entries if is_gram(c.most_common(1)[0][0])][:40]
    lexi = [(k, c.most_common(1)[0][0]) for k, c in entries if not is_gram(c.most_common(1)[0][0])][:40]
    tags = Counter(m for r in refs for w in gloss_words(r["glosses"]) for m in re.split(r"[-=~]", w)
                   if m and is_gram(m) and re.search(r"[A-Z]", m))
    parts = ["Conventions attested in the reference sentences (automatically extracted):"]
    if func:
        parts.append("Function words (word = gloss): " + " | ".join(f"{k} = {g}" for k, g in func))
    if lexi:
        parts.append("Lexical items (word = gloss): " + ", ".join(f"{k} {g}" for k, g in lexi))
    if tags:
        parts.append("Tag inventory (use these names exactly): " + " ".join(t for t, _ in tags.most_common()))
    return "\n".join(parts)


def cmd_core(a):
    import morph_compose as mc
    train = load(ROOT / "data/train.jsonl")
    draft = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    if not isinstance(draft, dict) or not draft:
        from polygloss_infer import parse_interleaved
        for d in load(ROOT / "preds/pg_zs_dev.jsonl"):
            d["glosses"], d["segmentation"] = parse_interleaved(d["nbest"][0]["raw"])
            draft[d["id"]] = d
    out = []
    for seed, fold, lang, A, B in splits():
        cfg = mc.lang_cfg(lang, a.preset)
        st = mc.LangState(lang, train, A, {k: v for k, v in draft.items() if k in {x["id"] for x in A}}, cfg)
        stats = defaultdict(int)
        for r in B:
            g = mc.predict_row(st, r, draft.get(r["id"], {"glosses": ""}), cfg, {}, stats, None)
            out.append({"id": r["id"], "lang": lang, "seed": seed, "fold": fold, "glosses": g if gloss_words(g) else "???"})
    with open(ROOT / "preds/splithalf_core.jsonl", "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("wrote preds/splithalf_core.jsonl", len(out))


def cmd_llm(a):
    import os
    import llm_gloss as L
    train = load(ROOT / "data/train.jsonl")
    drafts = {}
    from polygloss_infer import parse_interleaved
    for d in load(ROOT / "preds/pg_zs_dev.jsonl"):
        d["glosses"], d["segmentation"] = parse_interleaved(d["nbest"][0]["raw"])
        drafts[d["id"]] = d
    generic_dir = ROOT / "fm27/cards_generic"
    be = L.Backend(a.backend, a.model, a.tp, max_model_len=a.max_model_len, thinking=a.thinking)
    retr = {l: L.Retriever([t for t in train if t["lang"] == l]) for l in LANGS}
    for cond in a.conds.split(","):
        prompts, meta = [], []
        for seed, fold, lang, A, B in splits():
            gen = (generic_dir / f"{lang}.md").read_text(encoding="utf-8").strip()
            card = gen + ("\n\n" + auto_card(lang, A) if cond == "generic+auto" else "")
            lex = Lexicon().add([t for t in train if t["lang"] == lang], 0.2).add(A, 1.0)
            for r in B:
                L.card = lambda _l, _c=card: _c        # inject the split-specific card
                p, words = L.sentence_prompt(r, A, retr[lang].top(r["transcription"], 3), lex, drafts.get(r["id"]))
                prompts.append(p)
                meta.append((seed, fold, lang, r, words))
        if a.backend == "dry":
            print(prompts[0][:3000])
            print(len(prompts), "prompts")
            continue
        outs = be.chat(prompts)
        path = ROOT / f"preds/splithalf_llm_{cond.replace('+', '_')}{a.tag}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for (seed, fold, lang, r, words), o in zip(meta, outs):
                g, _ = L.parse_sentence_output(o, words)
                d = gloss_words(drafts.get(r["id"], {}).get("glosses", ""))
                fb = d if len(d) == len(words) else ["???"] * len(words)
                g = [x if x else y for x, y in zip(g, fb)]
                f.write(json.dumps({"id": r["id"], "lang": lang, "seed": seed, "fold": fold, "glosses": " ".join(g),
                                    "raw": o}, ensure_ascii=False) + "\n")
        print("wrote", path)


RANDOM_SEEDS = [x for x in SEEDS if x != "blocked"]


def grouped_delta(pairs, n_boot=5000):
    """pairs: [(sentence_id, diff)], possibly several per sentence (one per split scheme). Average per sentence,
    then bootstrap over unique sentences (review F07: schemes are not independent observations)."""
    per = defaultdict(list)
    for i, d in pairs:
        per[i].append(d)
    v = [sum(x) / len(x) for x in per.values()]
    if not v:
        return None
    rng = random.Random(0)
    boots = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot) - 1], boots[int(0.975 * n_boot) - 1]
    return {"mean": round(sum(v) / len(v), 4), "ci95": [round(lo, 4), round(hi, 4)], "n_sentences": len(v)}


def summarise(S, lang_of, langs, base="core"):
    """S: system -> {(seed, id): err}. Random-split and blocked-split results are reported SEPARATELY (review F06)."""
    res = {}
    for lang in langs:
        r = {}
        for scheme, seeds in (("random", RANDOM_SEEDS), ("blocked", ["blocked"])):
            for k, d in S.items():
                v = [e for (s, i), e in d.items() if lang_of(i) == lang and s in seeds]
                if v:
                    r[f"{k}_{scheme}"] = round(sum(v) / len(v), 4)
            if base in S:
                for k in S:
                    if k == base:
                        continue
                    pairs = [(i, S[k][(s, i)] - S[base][(s, i)]) for (s, i) in S[base]
                             if lang_of(i) == lang and s in seeds and (s, i) in S[k]]
                    g = grouped_delta(pairs)
                    if g:
                        r[f"delta_{k}_vs_{base}_{scheme}"] = g
        res[lang] = r
    return res


def cmd_eval(a):
    from glossing import evaluate_glosses
    dev = {r["id"]: r for r in load(ROOT / "data/dev.jsonl")}

    def per_sent(rows):
        d = {}
        for x in rows:
            m = evaluate_glosses(predicted_glosses=[x["glosses"]], gold_glosses=[dev[x["id"]]["glosses"]])
            d[(x["seed"], x["id"])] = m["morphemes"]["error_rate"]
        return d
    systems = {"core": ROOT / "preds/splithalf_core.jsonl"}
    for p in sorted(ROOT.glob("preds/splithalf_llm_*.jsonl")):
        systems[p.stem.replace("splithalf_", "")] = p
    S = {k: per_sent(load(v)) for k, v in systems.items() if v.exists()}
    res = summarise(S, lambda i: dev[i]["lang"], LANGS)
    # Earlier card versions, kept for the paper's disclosure (same Core predictions):
    #   v1_testwords: cards still contained words seen only in the unlabelled test inputs;
    #   v2_devstatements: three statements derived from dev sentences (removed in v3 = current preds/splithalf_llm_*).
    res["earlier_cards"] = {}
    for d in sorted((ROOT / "preds/splithalf_earlier_cards").glob("*")):
        E = {"core": S["core"]} | {p.stem.replace("splithalf_", ""): per_sent(load(p)) for p in sorted(d.glob("splithalf_llm_*.jsonl"))}
        res["earlier_cards"][d.name] = summarise(E, lambda i: dev[i]["lang"], ["ami", "tsu"])
    res["note"] = ("split-half: refs/lexicon/auto-card from half A, scored on half B. *_random = 3 random seeds x 2 folds; "
                   "*_blocked = first vs second half of the story (2 folds). Deltas: per-sentence mean over schemes, "
                   "bootstrap over unique sentences. eve/ckb have 1 reference sentence per split (no conclusions).")
    json.dump(res, open(ROOT / "results/splithalf.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ word-type glossing (fm27/tuning/TYPES_RULE.md)
def type_jobs():
    """One job per (split, unattested word type) for ami/tsu split halves, and per unattested test word type for the
    four new_set languages (references = all development sentences). Unattested = not in the reference lexicon,
    the hybrid's own definition."""
    import llm_gloss as L
    from polygloss_infer import parse_interleaved
    train, dev, test = (load(ROOT / f"data/{s}.jsonl") for s in ("train", "dev", "test"))
    drafts = {}
    for f in ("preds/pg_zs_dev.jsonl", "preds/pg_zs_b4_test.jsonl"):
        for d in load(ROOT / f):
            d["glosses"], d["segmentation"] = parse_interleaved(d["nbest"][0]["raw"])
            drafts[d["id"]] = d
    occ = defaultdict(list)                                  # (lang, key) -> [(row, word index)], dev + test inputs
    for r in dev + test:
        for i, w in enumerate(trans_words(r["transcription"])):
            if key(w):
                occ[(r["lang"], key(w))].append((r, i))

    def draft_word(r, i):
        g = gloss_words(drafts.get(r["id"], {}).get("glosses", ""))
        return g[i] if len(g) == len(trans_words(r["transcription"])) else None

    generic = {l: (ROOT / "fm27/cards_generic" / f"{l}.md").read_text(encoding="utf-8").strip() for l in LANGS}
    sets = [(seed, fold, lang, A, B) for seed, fold, lang, A, B in splits() if lang in ("ami", "tsu")]
    sets += [("test", 0, l, [r for r in dev if r["lang"] == l], [r for r in test if r["lang"] == l]) for l in LANGS]
    jobs = []                                                # (seed, fold, lang, type, prompt)
    for seed, fold, lang, A, B in sets:
        attested = Lexicon().add(A).d[lang]
        lex = Lexicon().add([t for t in train if t["lang"] == lang], 0.2).add(A, 1.0)
        card = generic[lang] + "\n\n" + auto_card(lang, A)
        types = sorted({key(w) for r in B for w in trans_words(r["transcription"]) if key(w) and key(w) not in attested})
        for t in types:
            rows = occ[(lang, t)]
            uniq = list({r["id"]: r for r, _ in rows}.values())[:6]
            contexts = [(r["transcription"], r.get("translation")) for r in uniq]
            dg = [x for x in (draft_word(r, i) for r, i in rows) if x]
            L.card = lambda _l, _c=card: _c
            jobs.append((seed, fold, lang, t, L.type_prompt(lang, t, contexts, A, lex, dg)))
    return jobs


def clean_type_gloss(g):
    g = re.sub(r"\s+", ".", (g or "").strip().strip("`").strip())
    return "" if not g or g in ("???", "-", "?") else g


def cmd_types(a):
    import llm_gloss as L
    jobs = type_jobs()
    print(len(jobs), "type prompts", dict(Counter((str(j[0]) == "test", j[2]) for j in jobs)))
    if a.backend == "dry":
        print(jobs[0][4][-3000:])
        return
    be = L.Backend(a.backend, a.model, a.tp, max_model_len=a.max_model_len)
    outs = be.chat([j[4] for j in jobs], max_tokens=96)
    with open(ROOT / "preds/splithalf_types_generic_auto.jsonl", "w", encoding="utf-8") as fs, \
         open(ROOT / "preds/types_test_generic_auto.jsonl", "w", encoding="utf-8") as ft:
        for (seed, fold, lang, t, _), o in zip(jobs, outs):
            seg, gl = L.parse_type_output(o)
            (ft if seed == "test" else fs).write(json.dumps(
                {"seed": seed, "fold": fold, "lang": lang, "type": t, "seg": seg, "gloss": clean_type_gloss(gl), "raw": o},
                ensure_ascii=False) + "\n")
    print("wrote preds/splithalf_types_generic_auto.jsonl preds/types_test_generic_auto.jsonl")


def hybrid_current(lang, refs, r, cg, lg):
    """The current hybrid, as fm27/hybrid_splithalf.py:hybrid with minc 1 (that module runs on import)."""
    lex = Lexicon().add(refs).d[lang]
    words = trans_words(r["transcription"])
    c, l = gloss_words(cg), gloss_words(lg)
    if not (len(c) == len(l) == len(words)):
        return lg
    return " ".join(x if key(w) in lex and sum(lex[key(w)].values()) >= 1 else y for w, x, y in zip(words, c, l))


def hybrid_types(lang, refs, r, cg, lg, tg):
    """Core's gloss for attested words, else the type gloss, else the sentence-mode LLM gloss (TYPES_RULE.md)."""
    lex = Lexicon().add(refs).d[lang]
    words = trans_words(r["transcription"])
    c, l = gloss_words(cg), gloss_words(lg)
    if not (len(c) == len(l) == len(words)):
        return lg
    return " ".join(x if key(w) in lex else (tg.get(key(w)) or y) for w, x, y in zip(words, c, l))


def cmd_types_eval(a):
    from glossing import evaluate_glosses
    dev = {r["id"]: r for r in load(ROOT / "data/dev.jsonl")}
    core = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in load(ROOT / "preds/splithalf_core.jsonl")}
    llm = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in load(ROOT / "preds/splithalf_llm_generic_auto.jsonl")}
    tg = defaultdict(dict)
    for x in load(ROOT / "preds/splithalf_types_generic_auto.jsonl"):
        tg[(x["seed"], x["fold"], x["lang"])][x["type"]] = x["gloss"]
    mer = lambda p, g: evaluate_glosses(predicted_glosses=[p], gold_glosses=[g])["morphemes"]["error_rate"]
    E = {"hybrid": {}, "hybrid_types": {}}
    used = Counter()
    for seed, fold, lang, A, B in splits():
        if lang not in ("ami", "tsu"):
            continue
        for r in B:
            k3 = (seed, fold, r["id"])
            h = hybrid_current(lang, A, r, core[k3], llm[k3])
            ht = hybrid_types(lang, A, r, core[k3], llm[k3], tg[(seed, fold, lang)])
            used[lang] += sum(x != y for x, y in zip(h.split(), ht.split()))
            E["hybrid"][(seed, r["id"])] = mer(h, r["glosses"])
            E["hybrid_types"][(seed, r["id"])] = mer(ht, r["glosses"])
    res = summarise(E, lambda i: dev[i]["lang"], ["ami", "tsu"], base="hybrid")
    for l in res:
        res[l]["words_changed_by_types"] = used[l]
    b = {l: (res[l]["hybrid_types_blocked"] < res[l]["hybrid_blocked"]) for l in res}
    rnd = (sum(res[l]["hybrid_types_random"] for l in res) / 2, sum(res[l]["hybrid_random"] for l in res) / 2)
    res["rule"] = {"cond1_blocked_both": all(b.values()), "cond2_random_avg": [round(x, 4) for x in rnd],
                   "cond2": rnd[0] < rnd[1], "adopt": all(b.values()) and rnd[0] < rnd[1]}
    json.dump(res, open(ROOT / "results/hybrid_splithalf_types.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["core", "llm", "eval", "types", "types_eval"])
    ap.add_argument("--preset", default="best")
    ap.add_argument("--backend", default="dry")
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--conds", default="generic,generic+auto")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--tag", default="", help="suffix of the output file, e.g. _think")
    a = ap.parse_args()
    {"core": cmd_core, "llm": cmd_llm, "eval": cmd_eval, "types": cmd_types, "types_eval": cmd_types_eval}[a.cmd](a)
