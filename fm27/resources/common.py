"""Shared helpers for external (non-glossed) lexical resources. Run scripts with `python3 -I`.
Downloads under external/resources/ are untrusted DATA: only parsed here, never executed."""
import csv, gzip, json, pathlib, re, unicodedata
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
RES = ROOT / "external" / "resources"
LANGS = ["ami", "tsu", "eve", "ckb", "jya"]


def strip_marks(w):
    """Remove Du Bois / punctuation marks around a token."""
    w = w.lower()
    w = re.sub(r"(,_|\._|==|--|\.\.\.|<[^>]*>|@|\(|\)|\^)", "", w)
    return w.strip(",.?!;:\"“”‘[]/_=-#\\ ")


def deacc(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def key(lang, w):
    """Strict-ish orthography-normalised key."""
    w = unicodedata.normalize("NFC", strip_marks(w))
    for a in "ʼ’‘`ʻ′ˈ":
        w = w.replace(a, "'")
    if lang == "ami":
        w = w.replace("^", "").replace(":", "").replace("o", "u")
    elif lang == "tsu":
        w = w.replace("ɨ", "ʉ").replace("x", "h")
    elif lang == "eve":
        w = w.replace("t͡ɕ", "č").replace("tɕ", "č").replace("t͡ʃ", "č").replace("ʲ", "").replace("ː", "")
        w = w.replace("ˁ", "").replace("ọ", "o").replace("ụ", "u").replace("ị", "i").replace("ө", "o").replace("ɵ", "o")
        w = w.replace("ʤ", "ɟ").replace("ǯ", "ɟ").replace("d'", "ɟ").replace("ʒ", "ɟ").replace("ń", "ɲ").replace("ņ", "ɲ").replace("ʙ", "b")
        w = w.replace("š", "ʃ").replace("ɕ", "ʃ").replace("ʐ", "ʒ").replace("γ", "ɣ").replace("h", "h")
        w = deacc(w).replace("-", "").replace("'", "")
    elif lang == "ckb":
        w = w.replace("_", " ").replace("'", "ʕ")
    elif lang == "jya":
        w = w.replace("-", "").replace("h", "ʰ") if False else w.replace("-", "")
    return w.strip()


def loose(lang, w):
    """Looser key: collapses distinctions written inconsistently across sources."""
    k = key(lang, w)
    if lang == "ami":
        k = k.replace("'", "").replace("e", "").replace("ng", "g").replace("f", "b").replace("v", "b")
        k = re.sub(r"(.)\1", r"\1", k)
    elif lang == "tsu":
        k = k.replace("'", "").replace("ʉ", "u")
    elif lang == "eve":
        k = k.replace("ə", "e").replace("ɣ", "g").replace("ɨ", "i").replace("w", "v").replace("h", "")
        k = re.sub(r"(.)\1", r"\1", k)
    elif lang == "ckb":
        k = deacc(k).replace("ʕ", "").replace("ħ", "h").replace("ö", "o").replace("w", "u").replace("y", "i").replace(" ", "")
        k = re.sub(r"(.)\1", r"\1", k)
    elif lang == "jya":
        k = k.replace("ʰ", "").replace("h", "")
    return k


def sent_key(s):
    """Sentence normalisation for leak checks: lowercase, drop everything but letters/digits."""
    s = unicodedata.normalize("NFC", s.lower())
    for a in "ʼ’‘`ʻ^":
        s = s.replace(a, "")
    return "".join(c for c in s if c.isalnum())


def load_split(split, lang):
    out = []
    for l in open(ROOT / "data" / f"{split}.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["lang"] == lang:
            out.append(d)
    return out


def write_tsv(lang, rows):
    """rows: iterable of (form, english_gloss, pos, source). Dedup, clean, write lexicon.tsv."""
    seen, out = set(), []
    for form, gl, pos, src in rows:
        form = re.sub(r"\s+", " ", (form or "")).strip()
        gl = re.sub(r"\s+", " ", (gl or "")).strip()
        if not form or not gl or len(form) > 60:
            continue
        t = (form, gl[:200], (pos or "").strip(), src)
        if t not in seen:
            seen.add(t); out.append(t)
    p = RES / lang / "lexicon.tsv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write("form\tenglish_gloss\tpos\tsource\n")
        for t in out:
            f.write("\t".join(x.replace("\t", " ") for x in t) + "\n")
    print(lang, "wrote", len(out), "rows ->", p)
    return out


def load_tsv(lang):
    rows = []
    with open(RES / lang / "lexicon.tsv", encoding="utf-8") as f:
        next(f)
        for l in f:
            p = l.rstrip("\n").split("\t")
            if len(p) == 4:
                rows.append(p)
    return rows


_ced = None
def cedict():
    """Chinese -> English gloss (first sense) from CC-CEDICT (CC BY-SA 4.0); trad and simp keys."""
    global _ced
    if _ced is None:
        _ced = {}
        with gzip.open(RES / "_shared" / "cedict" / "cedict.txt.gz", "rt", encoding="utf-8") as f:
            for l in f:
                m = re.match(r"(\S+) (\S+) \[[^\]]*\] /(.+)/\s*$", l)
                if not m:
                    continue
                senses = [s for s in m.group(3).split("/") if not re.match(r"(CL:|variant of|old variant|see |surname |abbr\. for)", s)]
                if not senses:
                    continue
                g = re.sub(r"\s*\([^)]*\)", "", senses[0]).strip() or senses[0]
                for k in (m.group(1), m.group(2)):
                    _ced.setdefault(k, g)
    return _ced


def zh2en(zh):
    """Translate a short Chinese definition by exact CEDICT lookup of each ；/，-separated part. None if nothing found."""
    c = cedict()
    parts = [p.strip() for p in re.split(r"[；;，,、。/]", re.sub(r"[（(][^）)]*[）)]", "", zh)) if p.strip()]
    en = []
    for p in parts[:4]:
        for cand in (p, p.rstrip("的"), p.lstrip("很")):
            if cand in c:
                if c[cand] not in en:
                    en.append(c[cand])
                break
    return "; ".join(en) if en else None


def cldf_forms(ds, lang_ids):
    """Yield (form, concept_name, source_tag) from a CLDF wordlist in _shared/<ds> for given Language_IDs."""
    d = RES / "_shared" / ds
    params = {}
    with open(d / "parameters.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            params[r["ID"]] = r["Name"]
    with open(d / "forms.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["Language_ID"] in lang_ids:
                yield r["Form"], params.get(r["Parameter_ID"], ""), r.get("Description") or ""
