"""Coverage of test/dev word tokens by external/resources/<lang>/lexicon.tsv.
python3 -I fm27/resources/coverage.py  -> prints table, writes external/resources/coverage.json
Levels (cumulative): strict = orthography-normalised exact; loose = + collapsing unstable distinctions;
affix = + stripping common affixes (Formosan: exact remainder; eve/ckb/jya: stem-prefix/suffix heuristic => UPPER BOUND)."""
import json, re, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *

AMI_PRE = ["mipa", "mapa", "maka", "paka", "mala", "tala", "sapi", "sapa", "kina", "pasi", "misa", "masa", "mi", "ma", "pa", "ka", "sa", "pi", "ni", "mu", "na", "ta", "ci", "ha", "si", "ki", "pu", "tu", "i", "u"]
AMI_SUF = ["ay", "an", "en", "tu", "hu", "han", "aw", "ku", "ira", "a", "ayan", "antu", "aytu", "entu", "ananay"]
TSU_PRE = ["m", "me", "mo", "po", "pa", "ma", "i", "te", "la", "bu", "eu", "to", "ma'", "mai"]
TSU_SUF = ["a", "i", "neni", "eni", "si", "'u", "'o", "he", "su", "ta", "cu", "mu", "mza", "to", "ko", "'e", "n'a", "c'o", "hin'i"]
CKB_PRE = ["de", "e", "bi", "b", "ne", "na", "me", "hel", "heł", "da", "dā", "řa", "řā", "we", "le", "be", "bē"]

def cands(lang, k):
    """Affix-stripped candidate keys (loose space)."""
    out = set()
    if lang in ("ami", "tsu"):
        pre, suf = (AMI_PRE, AMI_SUF) if lang == "ami" else (TSU_PRE, TSU_SUF)
        pre = [loose(lang, p) for p in pre] + [""]; suf = [loose(lang, s) for s in suf] + [""]
        stems = {k}
        for _ in range(2):
            new = set()
            for s in stems:
                for p in pre:
                    if p and s.startswith(p) and len(s) - len(p) >= 3: new.add(s[len(p):])
                for x in suf:
                    if x and s.endswith(x) and len(s) - len(x) >= 3: new.add(s[:-len(x)])
                m = re.match(r"^(.{1,2})\1(.+)$", s)          # reduplication
                if m: new.add(m.group(1) + m.group(2))
                if lang == "ami": new.add(re.sub(r"^(.)um", r"\1", s))
            stems |= new
        out = stems - {k}
    elif lang in ("eve", "ckb"):
        bases = {k}
        if lang == "ckb":
            for p in CKB_PRE:
                p = loose(lang, p)
                if k.startswith(p) and len(k) - len(p) >= 2: bases.add(k[len(p):])
        for b in bases:
            for n in range(len(b), 2, -1):
                if n >= 0.5 * len(b): out.add(b[:n])
    elif lang == "jya":
        for i in range(0, len(k) - 1):
            s = k[i:]
            out.add(s)
            for x in ("a", "nɯ", "ndʑi", "tɕi", "ji", "i"):
                if s.endswith(x) and len(s) - len(x) >= 2: out.add(s[:-len(x)])
        out = {s for s in out if len(s) >= 3 or s == k}
    return out

res = {}
for lang in LANGS:
    rows = load_tsv(lang)
    strict = {key(lang, f.rstrip("-")) for f, *_ in rows}
    lo = {loose(lang, f.rstrip("-")) for f, *_ in rows}
    seen = set()
    for l in open(ROOT / "data" / "train.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["lang"] == lang: seen |= {key(lang, w) for w in d["transcription"].split()}
    seen |= {key(lang, w) for d in load_split("dev", lang) for w in d["transcription"].split()}
    res[lang] = {"lexicon_rows": len(rows), "distinct_forms": len(strict)}
    for split in ("test", "dev"):
        toks = [key(lang, w) for d in load_split(split, lang) for w in d["transcription"].split()]
        toks = [t for t in toks if t]
        n = len(toks); a = b = c = 0; un = una = unc = 0; miss = {}
        for t in toks:
            s = t in strict; l_ = s or loose(lang, t) in lo
            x = l_ or any(cd in lo for cd in cands(lang, loose(lang, t)))
            a += s; b += l_; c += x
            if t not in seen:
                un += 1; una += l_; unc += x
            if not x: miss[t] = miss.get(t, 0) + 1
        types = set(toks)
        ty = sum(1 for t in types if t in strict or loose(lang, t) in lo)
        r = {"tokens": n, "types": len(types), "strict": round(a / n, 3), "loose": round(b / n, 3), "affix_stripped": round(c / n, 3),
             "type_loose": round(ty / len(types), 3), "tokens_unseen_in_train+dev": un,
             "unseen_loose": round(una / un, 3) if un else None, "unseen_affix": round(unc / un, 3) if un else None,
             "top_missing": sorted(miss, key=miss.get, reverse=True)[:25]}
        res[lang][split] = r
        print(lang, split, {k: v for k, v in r.items() if k != "top_missing"})
        print("   missing:", " ".join(r["top_missing"]))
json.dump(res, open(RES / "coverage.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
