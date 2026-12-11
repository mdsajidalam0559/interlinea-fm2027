"""LLM glossing with in-context evidence (open-weight model via vLLM).

Two modes
  sentence : one prompt per sentence  -> card + reference examples + lexicon evidence + draft + translation,
             output one line per word "word<TAB>segmentation<TAB>gloss" (word count is fixed by construction).
  type     : one prompt per unknown word TYPE -> concordance of all its occurrences (with translations) +
             reference examples; output "segmentation<TAB>gloss". Exploits heavy within-test repetition.

Evaluation is leave-one-sentence-out over dev for languages whose references come from dev.

  python fm27/llm_gloss.py --mode sentence --split dev --langs ami,tsu,eve,ckb --backend dry --limit 1
  python fm27/llm_gloss.py --mode sentence --split dev --langs ami,tsu,eve,ckb --backend vllm --model Qwen/Qwen3-32B-AWQ
"""

import argparse
import os
import json
import pathlib
import re
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fm27"))
from lexicon import Lexicon, gloss_words, key, trans_words  # noqa: E402
from polygloss_infer import parse_interleaved  # noqa: E402

try:
    from dictionary import Dictionary  # public non-glossed dictionaries (surprise languages)
    DICT = Dictionary()
except Exception:  # resources not present (e.g. stripped dataset)
    DICT = None


def dict_evidence(lang, words, lex, n=2):
    """Dictionary lines for words lacking an attested gloss in the reference lexicon."""
    if DICT is None:
        return []
    out = []
    for w in words:
        if lex is not None and lex.lookup(lang, w, 1):
            continue
        hits = DICT.lookup(lang, w, n)
        if hits:
            out.append(f"- {w}: " + " | ".join(f"{f} = '{g[:70]}'" + (" (stem match)" if how == "stem" else "")
                                               for f, g, how in hits))
    return out

CARDS = pathlib.Path(os.environ.get("FM27_CARDS", str(ROOT / "fm27" / "cards")))
NEW_LANGS = {"ami", "tsu", "eve", "ckb"}          # references = dev (same annotator as test)
SYSTEM = ("You are an expert field linguist. You produce morpheme-by-morpheme interlinear glosses following the "
          "Leipzig Glossing Rules and, above all, the exact conventions of the reference corpus you are shown.")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


CARD_OVERRIDE = {}   # lang -> card text (used by --card_mode auto)


def card(lang):
    if lang in CARD_OVERRIDE:
        return CARD_OVERRIDE[lang]
    p = CARDS / f"{lang}.md"
    return p.read_text(encoding="utf-8").strip() if p.exists() else ""


def word_table(r):
    """Gold analysis of a row as word<TAB>seg<TAB>gloss lines (only if words align)."""
    t, g = trans_words(r["transcription"]), gloss_words(r["glosses"])
    s = trans_words(r["segmentation"]) if r.get("segmentation") else t
    if len(t) != len(g):
        return None
    if len(s) != len(t):
        s = t
    return "\n".join(f"{a}\t{b}\t{c}" for a, b, c in zip(t, s, g))


def fmt_example(r):
    tab = word_table(r)
    if tab is None:
        return f"Text: {r['transcription']}\nTranslation: {r['translation'] or 'None'}\nGloss line: {r['glosses']}"
    return f"Text: {r['transcription']}\nTranslation: {r['translation'] or 'None'}\nAnalysis:\n{tab}"


# ------------------------------------------------------------------ retrieval
class Retriever:
    def __init__(self, rows):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.rows = rows
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
        self.X = self.vec.fit_transform([r["transcription"] for r in rows]) if rows else None

    def top(self, text, k, exclude_ids=()):
        if not self.rows:
            return []
        import numpy as np
        sims = (self.X @ self.vec.transform([text]).T).toarray().ravel()
        out = []
        for i in np.argsort(-sims):
            if self.rows[i]["id"] in exclude_ids or self.rows[i]["transcription"] == text:
                continue
            if word_table(self.rows[i]) is None:
                continue
            out.append(self.rows[i])
            if len(out) == k:
                break
        return out


# ------------------------------------------------------------------ prompts
def draft_table(words, draft_gloss, draft_seg):
    g = gloss_words(draft_gloss or "")
    s = trans_words(draft_seg or "")
    if len(g) != len(words):
        return f"(draft gloss line, misaligned): {draft_gloss}" if draft_gloss else ""
    if len(s) != len(words):
        s = ["?"] * len(words)
    return "\n".join(f"{w}\t{b}\t{c}" for w, b, c in zip(words, s, g))


def sentence_prompt(r, refs, others, lex, draft=None, synth=None, hints=None):
    lang = r["lang"]
    words = trans_words(r["transcription"])
    parts = []
    c = card(lang)
    if c:
        parts.append("## Language notes\n" + c)
    if refs:
        parts.append("## Reference examples (gold annotations from the SAME corpus and annotator as the task sentence)\n\n"
                     + "\n\n".join(fmt_example(x) for x in refs))
    if synth:
        parts.append("## Synthetic examples (written to illustrate the reference conventions and the grammar; may contain "
                     "errors - the reference examples above take precedence)\n\n" + "\n\n".join(fmt_example(x) for x in synth))
    if others:
        parts.append("## Additional glossed examples of this language (other sources; their tag names may differ - "
                     "when they conflict with the reference corpus, follow the reference corpus)\n\n"
                     + "\n\n".join(fmt_example(x) for x in others))
    ev = []
    for w in words:
        hits = lex.lookup(lang, w, 3)
        if hits:
            ev.append(f"- {w}: " + " | ".join(f"{g} (x{int(n) if n >= 1 else round(n, 1)})" for g, n in hits))
    task = [f"## Task\nText: {r['transcription']}", f"Translation: {r['translation'] or 'None'}",
            f"Words ({len(words)}): " + "  ".join(f"{i + 1}.{w}" for i, w in enumerate(words))]
    if ev:
        task.append("Attested analyses of these word forms in the reference data:\n" + "\n".join(ev))
    de = dict_evidence(lang, words, lex)
    if de:
        task.append("Public dictionary entries for unattested words (dictionary English, NOT gloss conventions: choose a short "
                    "lowercase gloss in the corpus style, preferring the free translation's wording):\n" + "\n".join(de))
    if hints is not None:   # candidate C1 (fm27/tuning/EVIDENCE_RULE.md); None = prompt unchanged
        hl = hints.lines(words, lambda w: bool(lex.lookup(lang, w, 1)))
        if hl:
            task.append("Possible analyses of unattested words (affixes attested in glossed data, stem from the references or "
                        "the dictionary; hints only, may be wrong):\n" + "\n".join(hl))
    if draft:
        d = draft_table(words, draft.get("glosses"), draft.get("segmentation"))
        if d:
            task.append("Draft analysis from an automatic glosser (often right about morpheme boundaries and meanings, "
                        "but may use wrong tag names; correct it to the reference conventions):\n" + d)
    task.append(f"Output exactly {len(words)} lines, one per word in the given order, formatted "
                f"word<TAB>segmentation<TAB>gloss. Ignore punctuation attached to words when glossing. "
                f"No explanations, no extra lines.")
    parts.append("\n".join(task))
    return "\n\n".join(parts), words


def type_prompt(lang, word, contexts, refs, lex, draft_glosses):
    parts = []
    c = card(lang)
    if c:
        parts.append("## Language notes\n" + c)
    if refs:
        parts.append("## Reference examples (gold annotations from the same corpus and annotator)\n\n"
                     + "\n\n".join(fmt_example(x) for x in refs))
    k = key(word)
    sim = []
    for kk, cnt in lex.d[lang].items():
        if kk != k and len(k) >= 3 and (kk[:3] == k[:3] or kk[-3:] == k[-3:]):
            sim.append(f"- {kk}: {cnt.most_common(1)[0][0]}")
    ctx = "\n".join(f"{i + 1}. {t}\n   Translation: {tr or 'None'}" for i, (t, tr) in enumerate(contexts))
    task = [f"## Task\nAnalyse the word form \"{k}\". It occurs in these sentences:\n{ctx}"]
    if sim:
        task.append("Analyses of formally similar words in the reference data:\n" + "\n".join(sim[:15]))
    de = dict_evidence(lang, [word], None, 3)
    if de:
        task.append("Public dictionary entries (dictionary English, adapt to corpus style):\n" + "\n".join(de))
    if draft_glosses:
        task.append("An automatic glosser proposed (may use wrong tag names): "
                    + ", ".join(f"{g} (x{n})" for g, n in Counter(draft_glosses).most_common(4)))
    task.append("Give the single most likely analysis of this word form following the reference conventions, as ONE line: "
                "segmentation<TAB>gloss. No explanation.")
    parts.append("\n".join(task))
    return "\n\n".join(parts)


# ------------------------------------------------------------------ parsing
def split_cols(line):
    line = line.strip().strip("`")
    if "\t" in line:
        cols = [c.strip() for c in line.split("\t")]
    elif " | " in line:
        cols = [c.strip() for c in line.split(" | ")]
    else:
        cols = re.split(r"\s{2,}", line)
    return [c for c in cols if c != ""]


def parse_sentence_output(text, words):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in text:            # thinking cut off before its end: no answer (callers fall back to the draft)
        text = ""
    elif "</think>" in text:          # some chat templates put <think> in the prompt: keep only what follows
        text = text.split("</think>")[-1]
    lines = [l for l in text.splitlines() if l.strip() and not l.strip().startswith(("```", "#"))]
    rows = [split_cols(re.sub(r"^\s*\d+[.)]\s*", "", l)) for l in lines]
    rows = [r for r in rows if len(r) >= 2]
    glosses, segs = [None] * len(words), [None] * len(words)
    # first try positional alignment, then key matching
    if len(rows) == len(words):
        for i, r in enumerate(rows):
            glosses[i] = r[-1]
            segs[i] = r[1] if len(r) >= 3 else words[i]
    else:
        j = 0
        for i, w in enumerate(words):
            for jj in range(j, len(rows)):
                if key(rows[jj][0]) == key(w):
                    glosses[i] = rows[jj][-1]
                    segs[i] = rows[jj][1] if len(rows[jj]) >= 3 else w
                    j = jj + 1
                    break
    return glosses, segs


def parse_type_output(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for l in text.splitlines():
        cols = split_cols(l)
        if len(cols) >= 2:
            return cols[-2], cols[-1]
        if len(cols) == 1 and cols[0]:
            return None, cols[0]
    return None, None


# ------------------------------------------------------------------ backends
class Backend:
    def __init__(self, kind, model=None, tp=1, max_model_len=8192, thinking=False, think_budget=6144):
        self.kind, self.thinking, self.think_budget = kind, thinking, think_budget
        if kind == "vllm":
            from vllm import LLM, SamplingParams
            # T4: fp16, eager (no cudagraph capture -> faster start, more KV memory), 8k context is ample
            self.llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=max_model_len, dtype="half",
                           gpu_memory_utilization=0.94, enable_prefix_caching=True, trust_remote_code=False,
                           enforce_eager=True)
            self.SP = SamplingParams

    def chat(self, prompts, max_tokens=1024):
        msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in prompts]
        if self.kind == "dry":
            return ["" for _ in prompts]
        if self.thinking:   # Qwen3's recommended thinking-mode sampling (greedy decoding loops in thinking mode); fixed seed
            sp = self.SP(temperature=0.6, top_p=0.95, top_k=20, seed=0, max_tokens=max_tokens + self.think_budget)
        else:
            sp = self.SP(temperature=0.0, max_tokens=max_tokens)
        outs = self.llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": self.thinking}, use_tqdm=True)
        return [o.outputs[0].text for o in outs]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="sentence", choices=["sentence", "type"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--langs", default="ami,tsu,eve,ckb")
    ap.add_argument("--draft", default="", help="JSONL of draft predictions (PolyGloss) with raw nbest")
    ap.add_argument("--backend", default="dry", choices=["dry", "vllm"])
    ap.add_argument("--model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--k_refs", type=int, default=8, help="retrieved references for languages with training data")
    ap.add_argument("--k_other", type=int, default=3)
    ap.add_argument("--card_mode", default="file", choices=["file", "auto"],
                    help="auto = generic card + section built automatically from the reference sentences (validated by split-half)")
    ap.add_argument("--synthetic", type=int, default=0, help="add top-k synthetic examples (data/synthetic/<lang>.jsonl)")
    ap.add_argument("--hints", action="store_true", help="candidate C1: analyses of unattested words (fm27/morph_hints.py)")
    ap.add_argument("--only_hinted", action="store_true", help="with --hints: generate only prompts that received hints")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    train, dev = load(ROOT / "data/train.jsonl"), load(ROOT / "data/dev.jsonl")
    target = dev if a.split == "dev" else load(ROOT / "data/test.jsonl")
    langs = a.langs.split(",")
    target = [r for r in target if r["lang"] in langs]
    if a.limit:
        target = [r for l in langs for r in [x for x in target if x["lang"] == l][:a.limit]]
    drafts = {}
    if a.draft:
        for d in load(a.draft):
            if "nbest" in d:
                d["glosses"], d["segmentation"] = parse_interleaved(d["nbest"][0]["raw"])
            drafts[d["id"]] = d

    be = Backend(a.backend, a.model, a.tp, max_model_len=a.max_model_len, thinking=a.thinking)
    by_lang_dev = defaultdict(list)
    for r in dev:
        by_lang_dev[r["lang"]].append(r)
    retr = {l: Retriever([t for t in train if t["lang"] == l]) for l in langs}
    retr_dev = {l: Retriever(by_lang_dev[l]) for l in langs}
    retr_syn = {}
    if a.synthetic:
        for l in langs:
            sp = ROOT / f"data/synthetic/{l}.jsonl"
            if sp.exists():
                retr_syn[l] = Retriever(load(sp))

    if a.mode == "sentence":
        prompts, meta = [], []
        for r in target:
            lang = r["lang"]
            held = {r["id"]} if a.split == "dev" else set()
            if lang in NEW_LANGS:
                refs = [x for x in by_lang_dev[lang] if x["id"] not in held]
                if a.card_mode == "auto":
                    from splithalf import auto_card
                    gp = ROOT / "fm27/cards_generic" / f"{lang}.md"
                    gen = gp.read_text(encoding="utf-8").strip() if gp.exists() else ""
                    CARD_OVERRIDE[lang] = gen + "\n\n" + auto_card(lang, refs)
                others = retr[lang].top(r["transcription"], a.k_other)
                lex = Lexicon().add([t for t in train if t["lang"] == lang], 0.2).add(refs, 1.0)
            else:
                pool = retr[lang].top(r["transcription"], a.k_refs, held)
                if a.split == "test":
                    pool = (retr_dev[lang].top(r["transcription"], 3) + pool)[:a.k_refs]
                refs, others = pool, []
                lex = Lexicon().add([t for t in train if t["lang"] == lang], 1.0)
                if a.split == "test":
                    lex.add(by_lang_dev[lang], 1.0)
            synth = retr_syn[lang].top(r["transcription"], a.synthetic) if lang in retr_syn else None
            hint = None
            if a.hints and lang in NEW_LANGS:
                from morph_hints import MorphHints
                hint = MorphHints(lang, refs, [t for t in train if t["lang"] == lang])
            p, words = sentence_prompt(r, refs, others, lex, drafts.get(r["id"]), synth, hint)
            if a.only_hinted and "Possible analyses of unattested words" not in p:
                continue
            prompts.append(p)
            meta.append((r, words))
        if a.backend == "dry":
            print(prompts[0][:6000])
            print(f"\n[{len(prompts)} prompts; longest {max(map(len, prompts))} chars]")
            return
        outs = be.chat(prompts)
        preds = []
        for (r, words), o in zip(meta, outs):
            g, s = parse_sentence_output(o, words)
            d = drafts.get(r["id"], {})
            dg = gloss_words(d.get("glosses", ""))
            fallback = dg if len(dg) == len(words) else ["???"] * len(words)
            n_fb = sum(x is None for x in g)
            g = [x if x else fb for x, fb in zip(g, fallback)]
            s = [x if x else w for x, w in zip(s, words)]
            preds.append({"id": r["id"], "lang": r["lang"], "glosses": " ".join(g), "segmentation": " ".join(s),
                          "raw": o, "n_fallback": n_fb})
    else:
        raise SystemExit("type mode: see llm_types.py")

    out = pathlib.Path(a.out or ROOT / f"preds/llm_{a.mode}_{a.split}.jsonl")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print("wrote", out, "fallback words:", sum(p["n_fallback"] for p in preds))
    if a.split == "dev":
        from evaluate import report
        report(preds, [r for r in dev if r["id"] in {p["id"] for p in preds}])


if __name__ == "__main__":
    main()
