#!/usr/bin/env python3
"""Validate synthetic IGT in data/synthetic/<lang>.jsonl (light: stdlib only, streams line by line).

Checks per item: required fields; word alignment transcription/segmentation/glosses; per-word
morpheme count AND separator sequence (- vs =) equal between segmentation and glosses;
transcription == segmentation with - and = removed; every upper-case tag run in the glosses is in
data/synthetic/<lang>_tags.txt; no exact / near duplicate of the dev sentences of that language;
no duplicate transcription inside the file.
Usage: python fm27/synthetic_validate.py [--write-clean]   (--write-clean drops failing items in place)
"""
import json, re, sys, difflib, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYN = os.path.join(ROOT, "data", "synthetic")
LANGS = {"eve": ("Even", "even1260"), "ckb": ("Mukri Kurdish", "mukr1239")}
FIELDS = ["id", "lang", "language", "glottocode", "source", "transcription", "segmentation",
          "glosses", "translation", "metalanguage", "track"]

def load_tags(lang):
    tags = set()
    for l in open(os.path.join(SYN, lang + "_tags.txt"), encoding="utf-8"):
        l = l.split("#")[0].strip()
        if l: tags.add(l)
    return tags

def pieces(word):
    return re.split(r"[-=]", word), re.findall(r"[-=]", word)

def tag_runs(piece):
    """maximal runs of upper-case components, e.g. say.PRS -> [PRS]; NEG.PST -> [NEG.PST]"""
    runs, cur = [], []
    for c in piece.split("."):
        if c and c == c.upper() and re.search(r"[A-Z]", c): cur.append(c)
        else:
            if cur: runs.append(".".join(cur)); cur = []
    if cur: runs.append(".".join(cur))
    return runs

def norm(s): return re.sub(r"[^\w ]", "", s.lower()).strip()

def dev_sents(lang):
    out = []
    for l in open(os.path.join(ROOT, "data", "dev.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        if d.get("lang") == lang: out.append(norm(d["transcription"]))
    return out

def check(d, lang, tags, dev, seen):
    errs = []
    for f in FIELDS:
        if not d.get(f): errs.append("missing " + f)
    if errs: return errs
    if d["lang"] != lang or (d["language"], d["glottocode"]) != LANGS[lang]: errs.append("bad lang meta")
    t, s, g = d["transcription"].split(), d["segmentation"].split(), d["glosses"].split()
    if not (len(t) == len(s) == len(g)):
        return errs + ["word count %d/%d/%d" % (len(t), len(s), len(g))]
    if not 2 <= len(t) <= 12: errs.append("length %d" % len(t))
    if d["transcription"] != d["transcription"].lower(): errs.append("not lowercase")
    for tw, sw, gw in zip(t, s, g):
        sp, ss = pieces(sw); gp, gs = pieces(gw)
        if len(sp) != len(gp): errs.append("morph count %s ~ %s" % (sw, gw))
        elif ss != gs: errs.append("separator mismatch %s ~ %s" % (sw, gw))
        if any(p == "" for p in sp + gp): errs.append("empty morph %s ~ %s" % (sw, gw))
        if re.sub(r"[-=]", "", sw) != tw: errs.append("surface %s != %s" % (tw, sw))
        for p in gp:
            for r in tag_runs(p):
                if r not in tags: errs.append("tag %s (in %s)" % (r, gw))
    n = norm(d["transcription"])
    for dv in dev:
        ratio = difflib.SequenceMatcher(None, n, dv).ratio()
        a, b = set(n.split()), set(dv.split())
        if n == dv or ratio >= 0.8 or len(a & b) / max(1, len(a | b)) >= 0.6:
            errs.append("near-dup of dev")
    if n in seen: errs.append("internal duplicate")
    seen.add(n)
    return errs

def main():
    clean = "--write-clean" in sys.argv
    ok_all = True
    for lang in LANGS:
        path = os.path.join(SYN, lang + ".jsonl")
        if not os.path.exists(path): print(lang, "missing file"); ok_all = False; continue
        tags, dev, seen = load_tags(lang), dev_sents(lang), set()
        good, bad, used, nw, nm = [], 0, {}, 0, 0
        for line in open(path, encoding="utf-8"):
            if not line.strip(): continue
            d = json.loads(line)
            errs = check(d, lang, tags, dev, seen)
            if errs:
                bad += 1; print("FAIL", lang, d.get("id"), "|", "; ".join(errs))
            else:
                good.append(line)
                nw += len(d["segmentation"].split())
                for gw in d["glosses"].split():
                    for p in re.split(r"[-=]", gw):
                        nm += 1
                        for r in tag_runs(p): used[r] = used.get(r, 0) + 1
        print("%s: %d ok, %d failed, %d words, %d morphemes, %d/%d tags used" %
              (lang, len(good), bad, nw, nm, len(used), len(tags)))
        unused = sorted(tags - set(used))
        if unused: print("  unused tags:", " ".join(unused))
        print("  tag counts:", " ".join("%s=%d" % kv for kv in sorted(used.items(), key=lambda x: -x[1])))
        if bad: ok_all = False
        if clean and bad:
            open(path, "w", encoding="utf-8").writelines(good); print("  rewrote", path, "without failures")
    sys.exit(0 if ok_all else 1)

if __name__ == "__main__":
    main()
