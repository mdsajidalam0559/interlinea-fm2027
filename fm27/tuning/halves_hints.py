"""Candidate analyses (C1) against the prompt without them (C0) on the original split halves
(rule: fm27/tuning/HALVES_HINTS_RULE.md, written before any run).
    python fm27/tuning/halves_hints.py llm --backend vllm   # GPU: C0 and C1 in one session -> preds/halves_llm_C{0,1}.jsonl
    python fm27/tuning/halves_hints.py eval                 # CPU: hybrid with stored split-half Core -> results/halves_hints.json
"""
import argparse, collections, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import Lexicon, gloss_words, key, trans_words  # noqa: E402
import splithalf as SH  # noqa: E402

LANGS = ("ami", "tsu")
MARK = "Possible analyses of unattested words"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def cmd_llm(a):
    import llm_gloss as L
    from morph_hints import MorphHints
    from polygloss_infer import parse_interleaved
    train = load(ROOT / "data/train.jsonl")
    drafts = {}
    for d in load(ROOT / "preds/pg_zs_dev.jsonl"):
        d["glosses"], d["segmentation"] = parse_interleaved(d["nbest"][0]["raw"])
        drafts[d["id"]] = d
    be = L.Backend(a.backend, a.model, a.tp, max_model_len=a.max_model_len, thinking=False)
    retr = {l: L.Retriever([t for t in train if t["lang"] == l]) for l in LANGS}
    P = {"C0": [], "C1": []}
    meta = []
    for seed, fold, lang, A, B in SH.splits():
        if lang not in LANGS:
            continue
        gen = (ROOT / f"fm27/cards_generic/{lang}.md").read_text(encoding="utf-8").strip()
        card = gen + "\n\n" + SH.auto_card(lang, A)
        lex = Lexicon().add([t for t in train if t["lang"] == lang], 0.2).add(A, 1.0)
        hints = MorphHints(lang, A, [t for t in train if t["lang"] == lang])
        for r in B:
            L.card = lambda _l, _c=card: _c
            for cond, h in (("C0", None), ("C1", hints)):
                p, words = L.sentence_prompt(r, A, retr[lang].top(r["transcription"], 3), lex, drafts.get(r["id"]), None, h)
                P[cond].append(p)
            meta.append((seed, fold, lang, r, words))
    changed = [k for k in range(len(meta)) if MARK in P["C1"][k]]
    print(f"{len(meta)} prompts per condition; C1 differs from C0 in {len(changed)} "
          f"({collections.Counter(meta[k][2] for k in changed)})", flush=True)
    if a.backend == "dry":
        k = changed[0] if changed else 0
        print(P["C1"][k][-2500:])
        return
    o0 = be.chat(P["C0"])                                  # one session, identical settings
    o1c = dict(zip(changed, be.chat([P["C1"][k] for k in changed])))
    o1 = [o1c.get(k, o0[k]) for k in range(len(meta))]     # unchanged prompts: the C0 output of this run
    for cond, outs in (("C0", o0), ("C1", o1)):
        path = (pathlib.Path(a.outdir) if a.outdir else ROOT / "preds") / f"halves_llm_{cond}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for (seed, fold, lang, r, words), o in zip(meta, outs):
                g, _ = L.parse_sentence_output(o, words)
                d = gloss_words(drafts.get(r["id"], {}).get("glosses", ""))
                fb = d if len(d) == len(words) else ["???"] * len(words)
                g = [x if x else y for x, y in zip(g, fb)]
                f.write(json.dumps({"id": r["id"], "lang": lang, "seed": seed, "fold": fold, "glosses": " ".join(g),
                                    "raw": o}, ensure_ascii=False) + "\n")
        print("wrote", path, flush=True)


def cmd_eval(a):
    sys.path.insert(0, str(ROOT / "fm27/tuning"))
    from reliability import route, T0, mer
    core = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in load(ROOT / "preds/splithalf_core.jsonl")}
    llm = {c: {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in load(ROOT / f"preds/halves_llm_{c}.jsonl")}
           for c in ("C0", "C1")}
    old = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in load(ROOT / "preds/splithalf_llm_generic_auto.jsonl")}
    acc = collections.defaultdict(list)
    same_as_stored = collections.Counter()
    ami_cnt, ami_by = collections.Counter(), collections.defaultdict(float)
    ami_ps = collections.defaultdict(list)   # (sentence, scheme) -> paired hybrid differences C1 - C0
    for seed, fold, lang, A, B in SH.splits():
        if lang not in LANGS:
            continue
        lex = Lexicon().add(A).d[lang]
        scheme = "blocked" if seed == "blocked" else "random"
        for r in B:
            k = (seed, fold, r["id"])
            words = trans_words(r["transcription"])
            acc[(lang, scheme, "core")].append(mer(core[k], r["glosses"]))
            for c in ("C0", "C1"):
                acc[(lang, scheme, f"llm_{c}")].append(mer(llm[c][k], r["glosses"]))
                acc[(lang, scheme, f"hybrid_{c}")].append(mer(route(T0, lex, words, core[k], llm[c][k], ""), r["glosses"]))
            same_as_stored[lang] += llm["C0"][k] == old[k]
            if lang == "ami":
                d = acc[(lang, scheme, "hybrid_C1")][-1] - acc[(lang, scheme, "hybrid_C0")][-1]
                ami_cnt["better" if d < 0 else "worse" if d > 0 else "same"] += 1
                ami_by[r["id"]] += d
                ami_ps[(r["id"], scheme)].append(d)
    m = {f"{l}_{s}_{x}": round(sum(v) / len(v), 4) for (l, s, x), v in sorted(acc.items())}
    obj = lambda l, x: (m[f"{l}_random_{x}"] + m[f"{l}_blocked_{x}"]) / 2
    out = {"mer": m,
           "amis_objective": {x: round(obj("ami", x), 4) for x in ("core", "llm_C0", "llm_C1", "hybrid_C0", "hybrid_C1")},
           "c0_lines_identical_to_stored_run": dict(same_as_stored),
           "amis_hybrid_targets_C1_vs_C0": dict(ami_cnt),
           "amis_share_of_net_hybrid_gain_by_sentence": {i: round(v / sum(ami_by.values()), 3) for i, v in sorted(ami_by.items())},
           "tsou_objective": {x: round(obj("tsu", x), 4) for x in ("core", "llm_C0", "llm_C1", "hybrid_C0", "hybrid_C1")},
           "c1_hybrid_worse_on_amis": obj("ami", "hybrid_C1") > obj("ami", "hybrid_C0") + 1e-12,
           "c1_hybrid_worse_on_tsou": obj("tsu", "hybrid_C1") > obj("tsu", "hybrid_C0") + 1e-12}
    # second review of bundle 5, finding 2: per sentence, mean difference within random and within blocked, the two
    # schemes weighted equally; percentile bootstrap over the ten distinct sentences (10,000 draws, seed 0)
    import random
    sent = sorted({i for i, _ in ami_ps})
    per = [(sum(ami_ps[(i, "random")]) / len(ami_ps[(i, "random")]) + sum(ami_ps[(i, "blocked")]) / len(ami_ps[(i, "blocked")])) / 2
           for i in sent]
    rng = random.Random(0)
    bs = sorted(sum(rng.choice(per) for _ in per) / len(per) for _ in range(10000))
    out["amis_target_evaluations"] = sum(len(v) for v in ami_ps.values())
    out["amis_distinct_sentences"] = len(sent)
    out["amis_objective_difference_sentence_bootstrap"] = {
        "mean": round(sum(per) / len(per), 4), "ci95": [round(bs[249], 4), round(bs[9749], 4)]}
    worse = out["c1_hybrid_worse_on_amis"] or out["c1_hybrid_worse_on_tsou"]
    out["decision"] = "revert new_set main to v7_main" if worse else "keep v8_main"
    json.dump(out, open(ROOT / "results/halves_hints.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["llm", "eval"])
    ap.add_argument("--backend", default="dry")
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    {"llm": cmd_llm, "eval": cmd_eval}[a.cmd](a)
