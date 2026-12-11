"""Leak check: do unglossed example sentences inside the downloaded resources overlap ST2027 test/dev transcriptions?
python3 -I fm27/resources/leak_check.py   -> prints counts and writes external/resources/leak_check.json"""
import json, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *

def skey(lang, s):
    return "".join(sent_key(key(lang, w)) for w in s.split())

res = {}
for lang in LANGS:
    p = RES / lang / "examples.txt"
    exs = [l.strip() for l in open(p, encoding="utf-8")] if p.exists() else []
    ek = {}
    for e in exs:
        k = skey(lang, e)
        if len(k) >= 8:
            ek.setdefault(k, e)
    out = {"n_examples": len(ek)}
    for split in ("test", "dev"):
        sents = load_split(split, lang)
        exact = sub = 0; hits = []
        long_e = [k for k in ek if len(k) >= 20]
        for d in sents:
            k = skey(lang, d["transcription"])
            if k in ek:
                exact += 1; hits.append((d["id"], d["transcription"], ek[k], "exact")); continue
            h = next((e for e in long_e if e in k), None) if len(k) >= 20 else None
            if h is None and len(k) >= 20:
                h = next((e for e in long_e if k in e), None)
            if h:
                sub += 1; hits.append((d["id"], d["transcription"], ek[h], "substring"))
        out[split] = {"n_sentences": len(sents), "exact": exact, "substring(>=20 chars)": sub, "hits": hits[:15]}
        print(lang, split, "sentences", len(sents), "resource examples", len(ek), "exact", exact, "substring", sub)
        for h in hits[:4]:
            print("    ", h)
    res[lang] = out
json.dump(res, open(RES / "leak_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
