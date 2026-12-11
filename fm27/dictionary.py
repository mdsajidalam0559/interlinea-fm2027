"""Public (non-glossed) dictionary lookup for the surprise languages: external/resources/<lang>/lexicon.tsv.
Keys/normalisation/affix candidates from fm27/resources (built by the resources pass). Evidence only, never gold."""

import pathlib
import re
import sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "resources"))
from common import RES, key, load_tsv, loose  # noqa: E402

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



class Dictionary:
    def __init__(self):
        self.idx = {}

    def _load(self, lang):
        if lang in self.idx:
            return self.idx[lang]
        d = defaultdict(list)
        if (RES / lang / "lexicon.tsv").exists():
            for form, gl, pos, src in load_tsv(lang):
                if gl.startswith("[zh]") or gl.startswith("[fr]"):
                    continue  # untranslated rows are noise for an English-gloss prompt
                d[loose(lang, form.rstrip("-"))].append((form, gl.strip(), src))
        self.idx[lang] = d
        return d

    def lookup(self, lang, word, n=3):
        """Returns [(form, english, how)] with how in {exact, stem}."""
        d = self._load(lang)
        if not d:
            return []
        k = loose(lang, word)
        out, seen = [], set()
        for form, gl, _ in d.get(k, []):
            if gl not in seen:
                out.append((form, gl, "exact")); seen.add(gl)
        if len(out) < n:
            for c in sorted(cands(lang, k), key=len, reverse=True):
                for form, gl, _ in d.get(c, []):
                    if gl not in seen:
                        out.append((form, gl, "stem")); seen.add(gl)
                if len(out) >= n:
                    break
        return out[:n]
