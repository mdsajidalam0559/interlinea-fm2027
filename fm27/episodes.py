"""Two-reference episodes for unseen-form evidence (rule: fm27/tuning/EVIDENCE_RULE.md, written before any run).
  python fm27/episodes.py llm --backend vllm      # GPU: C0, C1, C2 prompts -> preds/episodes_llm_<cond>.jsonl
  python fm27/episodes.py eval                    # CPU: Core per episode, hybrid, MER -> results/episodes.json
"""
import argparse, collections, json, pathlib, random, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import Lexicon, gloss_words, key, trans_words  # noqa: E402

CONDS = ["C0", "C1", "C2"]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def episodes():
    dev = load(ROOT / "data/dev.jsonl")
    out = []                                          # (episode, lang, refs, targets)
    for lang in ("ami", "tsu"):
        rows = [r for r in dev if r["lang"] == lang]  # story order
        out.append(("first2", lang, rows[:2], rows[2:]))
        for seed in range(6):
            idx = random.Random(1000 + seed + sum(map(ord, lang))).sample(range(len(rows)), 2)
            out.append((f"s{seed}", lang, [rows[i] for i in idx], [r for i, r in enumerate(rows) if i not in idx]))
    for lang in ("eve", "ckb"):
        rows = [r for r in dev if r["lang"] == lang]
        for i in range(len(rows)):
            out.append((f"loo{i}", lang, [r for j, r in enumerate(rows) if j != i], [rows[i]]))
    return out


def drafts():
    from polygloss_infer import parse_interleaved
    d = {}
    for x in load(ROOT / "preds/pg_zs_dev.jsonl"):
        x["glosses"], x["segmentation"] = parse_interleaved(x["nbest"][0]["raw"])
        d[x["id"]] = x
    return d


def cmd_llm(a):
    import llm_gloss as L
    from morph_hints import MorphHints
    from splithalf import auto_card
    train = load(ROOT / "data/train.jsonl")
    dr = drafts()
    be = L.Backend(a.backend, a.model, a.tp, max_model_len=a.max_model_len, thinking=False)
    langs = ["ami", "tsu", "eve", "ckb"]
    retr = {l: L.Retriever([t for t in train if t["lang"] == l]) for l in langs}
    the_dict = L.DICT
    for cond in a.conds.split(","):
        prompts, meta = [], []
        for ep, lang, A, B in episodes():
            gen = (ROOT / f"fm27/cards_generic/{lang}.md").read_text(encoding="utf-8").strip()
            card = gen + "\n\n" + auto_card(lang, A)
            lex = Lexicon().add([t for t in train if t["lang"] == lang], 0.2).add(A, 1.0)
            hints = MorphHints(lang, A, [t for t in train if t["lang"] == lang]) if cond == "C1" else None
            L.DICT = None if cond == "C2" else the_dict
            for r in B:
                L.card = lambda _l, _c=card: _c
                p, words = L.sentence_prompt(r, A, retr[lang].top(r["transcription"], 3), lex, dr.get(r["id"]), None, hints)
                prompts.append(p); meta.append((ep, lang, r, words))
        L.DICT = the_dict
        if a.backend == "dry":
            i = next((k for k, (ep, lang, r, w) in enumerate(meta) if lang == "eve"), 0)
            print(f"== {cond}: {len(prompts)} prompts; example:\n" + prompts[i][-2500:])
            continue
        if cond == "C1":   # amendment: generate only prompts that differ from C0; reuse C0 outputs for the rest
            base = {(x["episode"], x["id"]): x["raw"] for x in load(ROOT / "preds/episodes_llm_C0.jsonl")}
            same = {}
            for k, (ep, lang, r, words) in enumerate(meta):
                if "Possible analyses of unattested words" not in prompts[k]:
                    same[k] = base[(ep, r["id"])]
            todo = [k for k in range(len(prompts)) if k not in same]
            print(f"C1: {len(todo)} changed prompts, {len(same)} reused from C0", flush=True)
            gen = dict(zip(todo, be.chat([prompts[k] for k in todo])))
            outs = [same.get(k, gen.get(k)) for k in range(len(prompts))]
        else:
            outs = be.chat(prompts)
        path = ROOT / f"preds/episodes_llm_{cond}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for (ep, lang, r, words), o in zip(meta, outs):
                g, _ = L.parse_sentence_output(o, words)
                d = gloss_words(dr.get(r["id"], {}).get("glosses", ""))
                fb = d if len(d) == len(words) else ["???"] * len(words)
                g = [x if x else y for x, y in zip(g, fb)]
                f.write(json.dumps({"id": r["id"], "lang": lang, "episode": ep, "glosses": " ".join(g), "raw": o},
                                   ensure_ascii=False) + "\n")
        print("wrote", path, flush=True)


def smer(p, g):
    from glossing.eval import _error_rate
    from glossing.igt import gloss_string_to_morpheme_glosses as M
    from evaluate import safe
    return _error_rate([M(safe(p))], [M(g)])


def hybrid(lang, refs, r, cg, lg):          # = fm27/hybrid_splithalf.py:hybrid, minc 1
    lex = Lexicon().add(refs).d[lang]
    words = trans_words(r["transcription"])
    c, l = gloss_words(cg), gloss_words(lg)
    if not (len(c) == len(l) == len(words)):
        return lg
    return " ".join(x if key(w) in lex else y for w, x, y in zip(words, c, l))


def cmd_eval(a):
    import morph_compose as mc
    train = mc.load(ROOT / "data/train.jsonl")
    draft = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    llm = {c: {(x["episode"], x["id"]): x["glosses"] for x in load(ROOT / f"preds/episodes_llm_{c}.jsonl")}
           for c in CONDS if (ROOT / f"preds/episodes_llm_{c}.jsonl").exists()}
    E = collections.defaultdict(lambda: collections.defaultdict(list))   # (lang, system) -> [per-sentence MER]
    for ep, lang, A, B in episodes():
        cfg = mc.lang_cfg(lang, "v7")
        st = mc.LangState(lang, train, A, {k: v for k, v in draft.items() if k in {x["id"] for x in A}}, cfg)
        for r in B:
            g = mc.predict_row(st, r, draft.get(r["id"], {"glosses": ""}), cfg, {}, collections.defaultdict(int), None)
            g = g if gloss_words(g) else "???"
            E[lang]["core"].append(smer(g, r["glosses"]))
            for c, P in llm.items():
                lg = P[(ep, r["id"])]
                E[lang][f"llm_{c}"].append(smer(lg, r["glosses"]))
                E[lang][f"hybrid_{c}"].append(smer(hybrid(lang, A, r, g, lg), r["glosses"]))
    res = {l: {s: round(sum(v) / len(v), 4) for s, v in d.items()} | {"n": len(d["core"])} for l, d in E.items()}
    out = {"mer": res}
    if {"C0", "C1"} <= set(llm):
        # amended rule (EVIDENCE_RULE.md, amendment before any run): decided on Amis, the only language where C1 fires
        c1 = res["ami"]["hybrid_C1"] < res["ami"]["hybrid_C0"]
        c2 = res["ami"]["llm_C1"] < res["ami"]["llm_C0"]
        out |= {"condition1_hybrid_better_amis": c1, "condition2_llm_better_amis": c2, "adopt_C1": bool(c1 and c2)}
    print(json.dumps(out, indent=1))
    json.dump(out, open(ROOT / "results/episodes.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["llm", "eval"])
    ap.add_argument("--backend", default="dry")
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--conds", default="C0,C1,C2")
    a = ap.parse_args()
    {"llm": cmd_llm, "eval": cmd_eval}[a.cmd](a)
