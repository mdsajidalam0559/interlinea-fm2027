"""Format repair with one corrective retry (R) and evidence-grounded correction of unsupported words (C).
Rule: fm27/tuning/REPAIR_RULE.md, written and committed before any run.

    python fm27/tuning/repair_correct.py core                    # CPU, local: Core per two-reference episode -> preds/episodes_core_v7.jsonl
    python fm27/tuning/repair_correct.py gpu --backend vllm      # GPU, one session: retries, then correction prompts
                                                                 #   -> <outdir>/repair_retries.jsonl, <outdir>/correct_outputs.jsonl
    python fm27/tuning/repair_correct.py eval                    # CPU: decision on development data -> results/repair_correct.json,
                                                                 #   test LLM files preds/llm_test_v9{R,RC}.jsonl and hybrids
Settings: halves = original split halves of Amis and Tsou (C1 outputs, preds/halves_llm_C1.jsonl); episodes = the
two-reference episodes of Amis and Tsou (preds/episodes_llm_C1.jsonl); test = the v8 test LLM run
(preds/llm_test_c1_b4.jsonl) for ami, tsu, eve, ckb. Test gold is never read.
"""
import argparse, collections, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import Lexicon, gloss_words, key, trans_words  # noqa: E402
import llm_repair as R  # noqa: E402

NEW = ("ami", "tsu", "eve", "ckb")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def hybrid_words(words, ref_lex, core, llm):
    """Core's gloss for words attested in the references, else the LLM's; None if not word-aligned."""
    c, l = gloss_words(core), gloss_words(llm)
    if not (len(c) == len(l) == len(words)):
        return None
    return [x if key(w) in ref_lex else y for w, x, y in zip(words, c, l)]


def drafts(path):
    from polygloss_infer import parse_interleaved
    d = {}
    for x in load(path):
        if "nbest" in x:
            x["glosses"], x["segmentation"] = parse_interleaved(x["nbest"][0]["raw"])
        d[x["id"]] = x
    return d


def items():
    """Every target of the three settings with what its prompt and hybrid need."""
    import splithalf as SH
    from episodes import episodes
    train = load(ROOT / "data/train.jsonl")
    dev = load(ROOT / "data/dev.jsonl")
    test = load(ROOT / "data/test.jsonl")
    ddev = drafts(ROOT / "preds/pg_zs_dev.jsonl")
    dtest = drafts(ROOT / "preds/pg_zs_b4_test.jsonl")
    tr = {l: [t for t in train if t["lang"] == l] for l in NEW}
    out = []
    hc = {(x["seed"], x["fold"], x["id"]): x for x in load(ROOT / "preds/halves_llm_C1.jsonl")}
    hcore = {(x["seed"], x["fold"], x["id"]): x["glosses"] for x in load(ROOT / "preds/splithalf_core.jsonl")}
    for seed, fold, lang, A, B in SH.splits():
        if lang not in ("ami", "tsu"):
            continue
        for r in B:
            k = (seed, fold, r["id"])
            out.append({"setting": "halves", "key": [seed, fold, r["id"]], "lang": lang, "row": r, "refs": A,
                        "draft": ddev.get(r["id"]), "core": hcore[k], "raw": hc[k]["raw"], "stored": hc[k]["glosses"],
                        "scheme": "blocked" if seed == "blocked" else "random"})
    ec = {(x["episode"], x["id"]): x for x in load(ROOT / "preds/episodes_llm_C1.jsonl")}
    ecore = {(x["episode"], x["id"]): x["glosses"] for x in load(ROOT / "preds/episodes_core_v7.jsonl")}
    for ep, lang, A, B in episodes():
        if lang not in ("ami", "tsu"):
            continue
        for r in B:
            k = (ep, r["id"])
            out.append({"setting": "episodes", "key": [ep, r["id"]], "lang": lang, "row": r, "refs": A,
                        "draft": ddev.get(r["id"]), "core": ecore[k], "raw": ec[k]["raw"], "stored": ec[k]["glosses"]})
    tc = {x["id"]: x for x in load(ROOT / "preds/llm_test_c1_b4.jsonl")}
    tcore = {x["id"]: x["glosses"] for x in load(ROOT / "preds/v7_main_core_core_test.jsonl")}
    for r in test:
        if r["lang"] in NEW:
            out.append({"setting": "test", "key": [r["id"]], "lang": r["lang"], "row": r,
                        "refs": [x for x in dev if x["lang"] == r["lang"]], "draft": dtest.get(r["id"]),
                        "core": tcore[r["id"]], "raw": tc[r["id"]]["raw"], "stored": tc[r["id"]]["glosses"]})
    return out, tr


def ikey(it):
    return json.dumps([it["setting"]] + it["key"])


def base_prompt(it, tr, retr, cache):
    """The v8 (C1) sentence prompt of this target, as built for the stored run."""
    import llm_gloss as L
    from morph_hints import MorphHints
    from splithalf import auto_card
    lang, A = it["lang"], it["refs"]
    ck = (it["setting"], lang, tuple(x["id"] for x in A))
    if ck not in cache:
        gen = (ROOT / f"fm27/cards_generic/{lang}.md").read_text(encoding="utf-8").strip()
        cache[ck] = (gen + "\n\n" + auto_card(lang, A), Lexicon().add(tr[lang], 0.2).add(A, 1.0),
                     MorphHints(lang, A, tr[lang]))
    card, lex, hints = cache[ck]
    L.card = lambda _l, _c=card: _c
    p, words = L.sentence_prompt(it["row"], A, retr[lang].top(it["row"]["transcription"], 3), lex, it["draft"], None, hints)
    return p, words


FINAL = "Output exactly"


def correction_prompt(p, words, cur, fixed):
    head = p[:p.rindex(FINAL)].rstrip()
    tab = "\n".join(f"{i + 1}. {w}\t{g}\t{'FIXED' if f else 'CHECK'}" for i, (w, g, f) in enumerate(zip(words, cur, fixed)))
    return (head + "\n\nCurrent analysis from an earlier pass. FIXED words are attested in the reference examples: copy "
            "their gloss unchanged. CHECK words are not attested in the references: keep or revise each gloss, using the "
            "reference conventions, the translation, the dictionary entries and the possible analyses above.\n" + tab +
            f"\n\nOutput exactly {len(words)} lines, one per word in the given order, formatted "
            "word<TAB>segmentation<TAB>gloss; for FIXED words copy the gloss shown. No explanations, no extra lines.")


def cmd_core(a):
    import morph_compose as mc
    from episodes import episodes
    train = mc.load(ROOT / "data/train.jsonl")
    draft = mc.read_preds(ROOT / "preds/pg_zs_dev.jsonl")
    with open(ROOT / "preds/episodes_core_v7.jsonl", "w", encoding="utf-8") as f:
        for ep, lang, A, B in episodes():
            if lang not in ("ami", "tsu"):
                continue
            cfg = mc.lang_cfg(lang, "v7")
            st = mc.LangState(lang, train, A, {k: v for k, v in draft.items() if k in {x["id"] for x in A}}, cfg)
            for r in B:
                g = mc.predict_row(st, r, draft.get(r["id"], {"glosses": ""}), cfg, {}, collections.defaultdict(int), None)
                f.write(json.dumps({"episode": ep, "id": r["id"], "lang": lang, "glosses": g if gloss_words(g) else "???"},
                                   ensure_ascii=False) + "\n")
    print("wrote preds/episodes_core_v7.jsonl")


def repaired(it, retries):
    """R: the LLM word glosses after recovery, the retry (if any) and the predetermined fallback."""
    words = trans_words(it["row"]["transcription"])
    ok, _ = R.validate(it["raw"], words)
    if ok:
        return R.glosses_valid(it["raw"], words), "valid"
    rr = retries.get(ikey(it))
    if rr is not None and R.validate(rr, words)[0]:
        return R.glosses_valid(rr, words), "retry_valid"
    return R.fallback(it["raw"], words, (it["draft"] or {}).get("glosses", "")), "fallback"


def cmd_gpu(a):
    import llm_gloss as L
    its, tr = items()
    retr = {l: L.Retriever(tr[l]) for l in NEW}
    be = L.Backend(a.backend, a.model, a.tp, max_model_len=a.max_model_len, thinking=False)
    outdir = pathlib.Path(a.outdir) if a.outdir else ROOT / "preds"
    cache = {}
    # 1. retries: one corrective turn for every invalid output
    todo = []
    for it in its:
        words = trans_words(it["row"]["transcription"])
        ok, probs = R.validate(it["raw"], words)
        if not ok:
            p, w2 = base_prompt(it, tr, retr, cache)
            assert w2 == words
            todo.append((it, [{"role": "system", "content": L.SYSTEM}, {"role": "user", "content": p},
                              {"role": "assistant", "content": it["raw"]},
                              {"role": "user", "content": R.retry_message(probs, len(words))}]))
    print(f"retries: {len(todo)}", collections.Counter(it["setting"] for it, _ in todo), flush=True)
    if a.backend == "dry":
        if todo:
            print(todo[0][1][-1]["content"])
        rout = [""] * len(todo)
    else:
        sp = be.SP(temperature=0.0, max_tokens=1024)
        rout = [o.outputs[0].text for o in be.llm.chat([m for _, m in todo], sp,
                                                        chat_template_kwargs={"enable_thinking": False})]
    retries = {ikey(it): o for (it, _), o in zip(todo, rout)}
    with open(outdir / "repair_retries.jsonl", "w", encoding="utf-8") as f:
        for (it, _), o in zip(todo, rout):
            f.write(json.dumps({"item": ikey(it), "raw": o}, ensure_ascii=False) + "\n")
    # 2. correction prompts on top of the repaired hybrid
    prompts, keys = [], []
    for it in its:
        words = trans_words(it["row"]["transcription"])
        g, _ = repaired(it, retries)
        ref_lex = Lexicon().add(it["refs"]).d[it["lang"]]
        cur = hybrid_words(words, ref_lex, it["core"], " ".join(g))
        if cur is None:
            continue
        fixed = [key(w) in ref_lex for w in words]
        if all(fixed):
            continue
        p, _ = base_prompt(it, tr, retr, cache)
        prompts.append(correction_prompt(p, words, cur, fixed)); keys.append(ikey(it))
    print(f"correction prompts: {len(prompts)}", collections.Counter(json.loads(k)[0] for k in keys), flush=True)
    if a.backend == "dry":
        i = next((j for j, k in enumerate(keys) if json.loads(k)[0] == "test" and "eve" in k), 0)
        print(prompts[i][-3000:] if prompts else "")
        return
    outs = be.chat(prompts)
    with open(outdir / "correct_outputs.jsonl", "w", encoding="utf-8") as f:
        for k, o in zip(keys, outs):
            f.write(json.dumps({"item": k, "raw": o}, ensure_ascii=False) + "\n")
    print("done", flush=True)


def cmd_eval(a):
    sys.path.insert(0, str(ROOT / "fm27/tuning"))
    from reliability import route, T0, mer
    its, _ = items()
    retries = {x["item"]: x["raw"] for x in load(ROOT / "preds/repair_retries.jsonl")}
    corr = {x["item"]: x["raw"] for x in load(ROOT / "preds/correct_outputs.jsonl")}
    acc = collections.defaultdict(list)
    status = collections.Counter()
    test_out = {"R": {}, "RC": {}}
    for it in its:
        words = trans_words(it["row"]["transcription"])
        ref_lex = Lexicon().add(it["refs"]).d[it["lang"]]
        g, st = repaired(it, retries)
        status[(it["setting"], st)] += 1
        llm_R = " ".join(g)
        cur = hybrid_words(words, ref_lex, it["core"], llm_R)
        llm_RC = llm_R
        k = ikey(it)
        if cur is not None and k in corr:
            ok, _ = R.validate(corr[k], words)
            status[(it["setting"], "correction_valid" if ok else "correction_invalid_kept")] += 1
            if ok:
                new = R.glosses_valid(corr[k], words)
                llm_RC = " ".join(n if key(w) not in ref_lex else c for w, n, c in zip(words, new, cur))
        if it["setting"] == "test":
            test_out["R"][it["row"]["id"]] = (it["lang"], llm_R)
            test_out["RC"][it["row"]["id"]] = (it["lang"], llm_RC)
            continue
        gold = it["row"]["glosses"]
        base = route(T0, ref_lex, words, it["core"], it["stored"], "")
        if it["setting"] == "halves":   # sanity: the stored hybrid is reproduced
            assert base == (" ".join(hybrid_words(words, ref_lex, it["core"], it["stored"]))
                            if hybrid_words(words, ref_lex, it["core"], it["stored"]) else it["stored"])
        cell = (it["setting"], it["lang"], it.get("scheme", "all"))
        acc[cell + ("v8",)].append(mer(base, gold))
        acc[cell + ("R",)].append(mer(route(T0, ref_lex, words, it["core"], llm_R, ""), gold))
        acc[cell + ("RC",)].append(mer(route(T0, ref_lex, words, it["core"], llm_RC, ""), gold))
    m = {"|".join(k): round(sum(v) / len(v), 4) for k, v in sorted(acc.items())}
    g = lambda s, l, sc, x: sum(acc[(s, l, sc, x)]) / len(acc[(s, l, sc, x)])
    cells = [("halves", l, sc) for l in ("ami", "tsu") for sc in ("random", "blocked")] + \
            [("episodes", l, "all") for l in ("ami", "tsu")]
    # R: not worse in any of the six cells
    adopt_R = all(g(*c, "R") <= g(*c, "v8") + 1e-9 for c in cells)
    # C (on top of R)
    obj = lambda l, x: (g("halves", l, "random", x) + g("halves", l, "blocked", x)) / 2
    c1 = all(obj(l, "RC") <= obj(l, "R") + 1e-9 for l in ("ami", "tsu"))
    c2 = (obj("ami", "R") + obj("tsu", "R")) / 2 - (obj("ami", "RC") + obj("tsu", "RC")) / 2 >= 0.005 - 1e-9
    c3 = all(g("halves", l, "blocked", "RC") <= g("halves", l, "blocked", "R") + 0.005 + 1e-9 for l in ("ami", "tsu"))
    c4 = all(g("episodes", l, "all", "RC") <= g("episodes", l, "all", "R") + 0.005 + 1e-9 for l in ("ami", "tsu"))
    adopt_C = bool(adopt_R and c1 and c2 and c3 and c4)
    out = {"mer": m, "status": {"|".join(k): v for k, v in sorted(status.items())},
           "objectives": {l: {x: round(obj(l, x), 4) for x in ("v8", "R", "RC")} for l in ("ami", "tsu")},
           "adopt_R": adopt_R, "C_conditions": {"1_no_language_objective_worse": c1, "2_mean_objective_gain_ge_0.005": c2,
                                                 "3_blocked_not_worse_gt_0.005": c3, "4_episodes_not_worse_gt_0.005": c4},
           "adopt_C": adopt_C}
    out["decision"] = ("v9_main = v8 + repair + correction" if adopt_C else
                       "v9_main = v8 + repair" if adopt_R else "keep v8_main")
    for name, d in test_out.items():
        with open(ROOT / f"preds/llm_test_v9{name}.jsonl", "w", encoding="utf-8") as f:
            for i, (lang, gl) in d.items():
                f.write(json.dumps({"id": i, "lang": lang, "glosses": gl}, ensure_ascii=False) + "\n")
    base_test = {x["id"]: x["glosses"] for x in load(ROOT / "preds/llm_test_c1_b4.jsonl")}
    out["test_llm_lines_changed"] = {n: dict(collections.Counter(l for i, (l, gl) in d.items() if gl != base_test[i]))
                                     for n, d in test_out.items()}
    json.dump(out, open(ROOT / "results/repair_correct.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["core", "gpu", "eval"])
    ap.add_argument("--backend", default="dry")
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    {"core": cmd_core, "gpu": cmd_gpu, "eval": cmd_eval}[a.cmd](a)
