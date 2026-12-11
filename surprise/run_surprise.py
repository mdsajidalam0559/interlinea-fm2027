"""Optional surprise track (Sakha `sah`, Shughni `sgh`): the new_set main system (v9_main) applied unchanged.

The two languages have no same-source training split and two development sentences each, so they fall under the
same branch of the one rule as Amis, Tsou, Even and Mukri Kurdish: Core with the lexicon gate off and tag mapping on
(preset v7 settings of the low-resource languages), the LLM with generic + automatic card and candidate analyses of
unattested words (C1), format repair R (one corrective retry, fixed draft fallback; fm27/tuning/REPAIR_RULE.md) and the
word-level hybrid (fm27/hybrid.py). No setting is chosen for these languages.

Run inside a work copy whose data/dev.jsonl and data/test.jsonl hold the surprise rows (surprise/data/) and whose
data/train.jsonl is the package's training file (no Sakha or Shughni rows):
  python run_surprise.py draft --tp 2     # GPU: PolyGloss beam 4, 4-best -> preds/pg_zs_dev.jsonl, preds/pg_zs_b4_test.jsonl
  python run_surprise.py core             # CPU: Core dev (leave-one-out) and test -> preds/core_{dev,test}.jsonl
  python run_surprise.py llm --tp 2       # GPU: LLM dev (leave-one-out) and test, with repair -> preds/llm_{dev,test}_R.jsonl
  python run_surprise.py hybrid           # CPU: hybrid dev/test -> preds/hybrid_{dev,test}.jsonl, dev scores
"""
import argparse, collections, json, os, pathlib, sys

WD = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(WD / "fm27"))
LANGS = ["sah", "sgh"]
PG_NAMES = {"sah": "Yakut", "sgh": "Shughni"}        # Glottolog names (PolyGloss uses Glottolog names)
METALANG = {"Shughni": "Russian"}                    # translation language per prompted language name (official CSVs:
                                                     # Shughni translations are Russian, Sakha English; glosses English)
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
dump = lambda rows, p: open(p, "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def cmd_draft(a):
    if a.anydevice:            # same code with the device chosen at run time (CUDA, Apple MPS or CPU); fp32 throughout
        import polygloss_infer_any as P
    else:
        import polygloss_infer as P
    P.PG_LANG_NAME.update(PG_NAMES)
    orig = P.make_prompt
    # polygloss_infer.main() calls make_prompt without the translation language (default English); pass the real one
    P.make_prompt = lambda t, tr, lang, metalanguage="English", task="t2sg": orig(t, tr, lang, METALANG.get(lang, metalanguage), task)
    for split, out in (("dev", "preds/pg_zs_dev.jsonl"), ("test", "preds/pg_zs_b4_test.jsonl")):
        sys.argv = ["polygloss_infer.py", "--data", str(WD / f"data/{split}.jsonl"), "--out", str(WD / out),
                    "--beams", "4", "--nbest", "4", "--bs", "8", "--dtype", "fp32"]
        P.main()


def core_setup():
    import morph_compose as mc
    mc.NEW_LANGS |= set(LANGS)
    for p in ("v7", "uniform", "best"):
        for l in LANGS:
            mc.PRESETS[p][l] = dict(mc._T, min_count=0, min_share=0)
    return mc


def cmd_core(a):
    mc = core_setup()
    preds, res = mc.run("dev", LANGS, str(WD / "preds/pg_zs_dev.jsonl"), "v7")
    dump(preds, WD / "preds/core_dev.jsonl")
    os.environ["FM27_DEV_DRAFT"] = str(WD / "preds/pg_zs_dev.jsonl")
    preds, _ = mc.run("test", LANGS, str(WD / "preds/pg_zs_b4_test.jsonl"), "v7")
    dump(preds, WD / "preds/core_test.jsonl")
    print("wrote preds/core_{dev,test}.jsonl")


def cmd_llm(a):
    import llm_gloss as L
    import llm_repair as R
    from lexicon import Lexicon, trans_words
    from morph_hints import MorphHints
    from splithalf import auto_card
    L.NEW_LANGS |= set(LANGS)
    train, dev = load(WD / "data/train.jsonl"), load(WD / "data/dev.jsonl")
    test = load(WD / "data/test.jsonl")
    tr = {l: [t for t in train if t["lang"] == l] for l in LANGS}
    retr = {l: L.Retriever(tr[l]) for l in LANGS}
    jobs = []      # (split, row, prompt, words, draft)
    for split, rows, dpath in (("dev", dev, "preds/pg_zs_dev.jsonl"), ("test", test, "preds/pg_zs_b4_test.jsonl")):
        drafts = {}
        for d in load(WD / dpath):
            d["glosses"], d["segmentation"] = L.parse_interleaved(d["nbest"][0]["raw"])
            drafts[d["id"]] = d
        for r in rows:
            lang = r["lang"]
            refs = [x for x in dev if x["lang"] == lang and x["id"] != r["id"]]      # dev: leave-one-out
            gen = (WD / f"fm27/cards_generic/{lang}.md").read_text(encoding="utf-8").strip()
            L.CARD_OVERRIDE[lang] = gen + "\n\n" + auto_card(lang, refs)
            lex = Lexicon().add(tr[lang], 0.2).add(refs, 1.0)
            hint = MorphHints(lang, refs, tr[lang])
            p, words = L.sentence_prompt(r, refs, retr[lang].top(r["transcription"], 3), lex, drafts.get(r["id"]), None, hint)
            jobs.append((split, r, p, words, drafts.get(r["id"], {})))
    print("prompts", collections.Counter(j[0] for j in jobs), "longest", max(len(j[2]) for j in jobs), flush=True)
    if a.dry:
        print(jobs[0][2][:5000]); return
    be = L.Backend("vllm", a.model, a.tp, max_model_len=a.max_model_len, thinking=False)
    raw = be.chat([j[2] for j in jobs])
    # format repair R: one corrective retry for invalid outputs, then the fixed fallback
    todo = []
    for i, ((split, r, p, words, d), o) in enumerate(zip(jobs, raw)):
        ok, probs = R.validate(o, words)
        if not ok:
            todo.append((i, [{"role": "system", "content": L.SYSTEM}, {"role": "user", "content": p},
                             {"role": "assistant", "content": o},
                             {"role": "user", "content": R.retry_message(probs, len(words))}]))
    print("retries", len(todo), flush=True)
    retries = {}
    if todo:
        sp = be.SP(temperature=0.0, max_tokens=1024)
        outs = be.llm.chat([m for _, m in todo], sp, chat_template_kwargs={"enable_thinking": False})
        retries = {i: o.outputs[0].text for (i, _), o in zip(todo, outs)}
    res = {"dev": [], "test": []}
    status = collections.Counter()
    for i, ((split, r, p, words, d), o) in enumerate(zip(jobs, raw)):
        if R.validate(o, words)[0]:
            g, s = R.glosses_valid(o, words), "valid"
        elif i in retries and R.validate(retries[i], words)[0]:
            g, s = R.glosses_valid(retries[i], words), "retry_valid"
        else:
            g, s = R.fallback(o, words, d.get("glosses", "")), "fallback"
        status[(split, s)] += 1
        res[split].append({"id": r["id"], "lang": r["lang"], "glosses": " ".join(g), "raw": o,
                           "retry": retries.get(i), "status": s})
    for split in res:
        dump(res[split], WD / f"preds/llm_{split}_R.jsonl")
    print("status", dict(status), flush=True)


def cmd_hybrid(a):
    import subprocess
    from evaluate import report
    for split in ("dev", "test"):
        # dev: Core and LLM are leave-one-out; the hybrid's reference lexicon for a dev sentence must exclude it too
        if split == "test":
            subprocess.run([sys.executable, str(WD / "fm27/hybrid.py"), "--core", str(WD / "preds/core_test.jsonl"),
                            "--llm", str(WD / "preds/llm_test_R.jsonl"), "--out", str(WD / "preds/hybrid_test.jsonl"),
                            "--langs", ",".join(LANGS), "--split", "test"], check=True)
    from lexicon import Lexicon, gloss_words, key, trans_words
    dev = load(WD / "data/dev.jsonl")
    core = {x["id"]: x["glosses"] for x in load(WD / "preds/core_dev.jsonl")}
    llm = {x["id"]: x["glosses"] for x in load(WD / "preds/llm_dev_R.jsonl")}
    out = []
    for r in dev:
        refs = [x for x in dev if x["lang"] == r["lang"] and x["id"] != r["id"]]
        lex = Lexicon().add(refs).d[r["lang"]]
        words, c, l = trans_words(r["transcription"]), gloss_words(core[r["id"]]), gloss_words(llm[r["id"]])
        if not (len(c) == len(l) == len(words)):
            g = llm[r["id"]]
        else:
            g = " ".join(x if key(w) in lex else y for w, x, y in zip(words, c, l))
        out.append({"id": r["id"], "lang": r["lang"], "glosses": g})
    dump(out, WD / "preds/hybrid_dev.jsonl")
    for name, preds in (("draft", None), ("core", "core_dev"), ("llm", "llm_dev_R"), ("hybrid", "hybrid_dev")):
        if preds:
            print("==", name); report(load(WD / f"preds/{preds}.jsonl"), dev)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft", "core", "llm", "hybrid"])
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--anydevice", action="store_true", help="draft: run PolyGloss on CPU/MPS if no CUDA GPU")
    a = ap.parse_args()
    {"draft": cmd_draft, "core": cmd_core, "llm": cmd_llm, "hybrid": cmd_hybrid}[a.cmd](a)
