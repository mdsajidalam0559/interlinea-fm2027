"""Build external/resources/<lang>/lexicon.tsv (form, english_gloss, pos, source) from downloaded
NON-glossed lexical resources.   python3 -I fm27/resources/build_lexicons.py [ami tsu eve ckb jya]
Also writes <lang>/examples.txt (unglossed example sentences found in the resources) for leak_check.py."""
import glob, json, re, subprocess, sys, xml.etree.ElementTree as ET
sys.path.insert(0, __import__("os").path.dirname(__file__))
from common import *

CJK = re.compile(r"[\u3400-\u9fff]")
POS_ZH = {"名詞": "n", "動詞": "v", "形容詞": "adj", "副詞": "adv", "代名詞": "pron", "數詞": "num", "連接詞": "conj",
          "感嘆詞": "intj", "助詞": "part", "疑問詞": "wh", "格位標記": "case", "時貌標記": "tam", "否定詞": "neg"}


def save_examples(lang, exs):
    exs = sorted({re.sub(r"\s+", " ", e).strip() for e in exs if e and e.strip()})
    (RES / lang / "examples.txt").write_text("\n".join(exs) + "\n", encoding="utf-8")
    print(lang, "examples:", len(exs))


def ilrdf(lang, fn):
    rows, exs = [], []
    for e in json.load(open(RES / lang / "ilrdf" / fn, encoding="utf-8")):
        w = (e.get("word") or "").strip()
        pos = e.get("詞類") or ""
        pos = "" if pos == "無" else POS_ZH.get(pos, pos)
        for k, v in (e.get("details") or {}).items():
            if not isinstance(v, str):
                continue
            if k.startswith("解釋"):
                en = zh2en(v)
                rows.append((w, en if en else "[zh] " + v, pos, "ilrdf+cedict" if en else "ilrdf"))
                if en and e.get("root") and e["root"] != w:
                    pass
            elif k.startswith("例句"):
                m = CJK.search(v)
                exs.append(v[: m.start()] if m else v)
    return rows, exs


def fey():
    rows, exs = [], []
    for fn in sorted(glob.glob(str(RES / "ami/fey_amis_data/x/*/?.txt"))):
        block = []
        for line in open(fn, encoding="utf-8", errors="replace").read().split("\n") + [""]:
            if line.strip().startswith("#"):
                continue
            if line.strip():
                block.append(line.rstrip()); continue
            if not block:
                continue
            title = block[0].strip()
            top = [l.strip() for l in block[1:] if not l.startswith((" ", "\t")) and not l.startswith("=>")]
            ind = [l.strip() for l in block[1:] if l.startswith((" ", "\t"))]
            block = []
            if "=" in title and not top:      # alias "holo = 'a'am"
                continue
            title = re.sub(r"\s*=.*$", "", title).strip()
            conv = lambda s: re.sub(r"g", "ng", s)   # Fey writes the velar nasal as <g>
            for l in top:
                if not CJK.search(l):
                    rows.append((conv(title), l.replace(" * ", "; "), "", "fey1986"))
            grp = []
            for l in ind:
                grp.append(l)
                if CJK.search(l):
                    if len(grp) >= 3 and not CJK.search(grp[0]) and not CJK.search(grp[1]):
                        exs.append(conv(grp[0]))
                        if len(grp[0].split()) <= 2:
                            rows.append((conv(grp[0]), grp[1], "", "fey1986:phrase"))
                    grp = []
    return rows, exs


def kaikki(path, roman_fn=None):
    rows = []
    for l in open(path, encoding="utf-8"):
        d = json.loads(l)
        if d.get("pos") in ("character", "symbol"):
            continue
        gl = "; ".join(g for s in d.get("senses", []) for g in s.get("glosses", [])[:1])[:200]
        forms = [d["word"]] + [f["form"] for f in d.get("forms", []) if "romanization" in (f.get("tags") or [])]
        if roman_fn:
            forms += [x for x in (roman_fn(f) for f in list(forms)) if x]
        for f in forms:
            rows.append((f, gl, d.get("pos", ""), "wiktionary"))
    return rows


def build_ami():
    r1, e1 = ilrdf("ami", "amis_dict.json")
    r2, e2 = fey()
    rows = r2 + r1 + kaikki(RES / "ami/wiktionary/kaikki-Amis.jsonl")
    rows += [(f, d or c, "", "acd") for f, c, d in cldf_forms("acd", {"227", "19172", "19260", "19547"})]
    rows += [(f, c, "", "abvd") for f, c, d in cldf_forms("abvd", {"350", "799", "800"})]
    write_tsv("ami", rows); save_examples("ami", e1 + e2)


def build_tsu():
    r1, e1 = ilrdf("tsu", "tsou_dict.json")
    rows = r1
    rows += [(f, d or c, "", "acd") for f, c, d in cldf_forms("acd", {"1087", "1088", "19315"})]
    rows += [(f, c, "", "abvd") for f, c, d in cldf_forms("abvd", {"138", "824"})]
    write_tsv("tsu", rows); save_examples("tsu", e1)


CYR = {"а": "a", "б": "b", "в": "w", "г": "g", "д": "d", "е": "e", "ё": "o", "ж": "ʒ", "з": "z", "и": "i", "й": "j", "к": "k",
       "л": "l", "м": "m", "н": "n", "ӈ": "ŋ", "ң": "ŋ", "о": "o", "ө": "o", "ӫ": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
       "ф": "f", "х": "h", "ц": "ts", "ч": "č", "ш": "ʃ", "щ": "ʃ", "ъ": "", "ы": "i", "ь": "", "э": "e", "ю": "u", "я": "a"}
def eve_translit(w):
    if not re.search(r"[а-яёӈөӫ]", w.lower()):
        return None
    w = w.lower().replace("дь", "ɟ").replace("нь", "ɲ").replace("дя", "ɟa").replace("дю", "ɟu").replace("дё", "ɟo").replace("ди", "ɟi") \
         .replace("ня", "ɲa").replace("ню", "ɲu").replace("нё", "ɲo")
    return "".join(CYR.get(c, c) for c in w)


def build_eve():
    rows = kaikki(RES / "eve/wiktionary/kaikki-Even.jsonl", eve_translit)
    # Even infinitive citation forms end in -дай/-дэй etc.; also add bare stems
    extra = []
    for f, g, p, s in rows:
        if p == "verb":
            m = re.match(r"^(.{2,}?)(daj|dej|taj|tej|dəj|təj)$", f)
            if m:
                extra.append((m.group(1) + "-", g, p, s + ":stem"))
    rows += extra
    rows += [(f, c, "", "oskolskayatungusic") for f, c, d in cldf_forms("oskolskayatungusic", {"Even"})]
    rows += [(f, c, "", "robbeetstriangulation") for f, c, d in cldf_forms("robbeetstriangulation", {"Even"})]
    write_tsv("eve", rows); save_examples("eve", [])


def ku_latin_to_mukri(w):
    """Kurdish (Hawar-style) romanisation used on Wiktionary -> Öpengin-style Mukri transcription."""
    if re.search(r"[\u0600-\u06ff]", w):
        return None
    w = w.lower().replace("ll", "ł").replace("rr", "ř")
    t = {"a": "ā", "ê": "ē", "î": "ī", "û": "ū", "ş": "š", "ç": "č", "c": "j", "j": "ž", "ḧ": "ħ", "ẖ": "ħ", "ḥ": "ħ", "'": "ʕ", "’": "ʕ", "ڕ": "ř"}
    return "".join(t.get(c, c) for c in w)


def thackston_to_mukri(w):
    w = w.lower().replace("ch", "č").replace("sh", "š").replace("zh", "ž").replace("gh", "ẍ").replace("kh", "x")
    w = unicodedata.normalize("NFC", w)
    t = {"a": "e", "á": "e", "à": "e", "â": "ā", "e": "ē", "é": "ē", "è": "ē", "î": "ī", "í": "ī", "û": "ū", "ú": "ū", "ḥ": "ħ", "‘": "ʕ", "’": "", "ó": "o", "ô": "o"}
    return "".join(t.get(c, c) for c in w)


def thackston():
    pdf = RES / "ckb/thackston/sorani_3_vocabulary.pdf"
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    m = re.search(r"Page size:\s+([\d.]+) x ([\d.]+)", info); W, H = int(float(m.group(1))), int(float(m.group(2)))
    n = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    cols = []
    for x in (0, W // 2):
        out = subprocess.run(["pdftotext", "-layout", "-x", str(x), "-y", "0", "-W", str(W // 2), "-H", str(H), str(pdf), "-"],
                             capture_output=True, text=True).stdout
        cols.append(out.split("\f"))
    (RES / "ckb/thackston/columns.txt").write_text("\n".join(c[p] for p in range(n) for c in cols if p < len(c)), encoding="utf-8")
    entries, cur = [], None
    for p in range(n):
        for c in cols:
            if p >= len(c):
                continue
            lines = [l for l in c[p].split("\n") if l.strip()]
            if not lines:
                continue
            base = min(len(l) - len(l.lstrip()) for l in lines)
            for l in lines:
                ind = len(l) - len(l.lstrip()) - base
                s = l.strip()
                if re.fullmatch(r"\d+|SORANI KURDISH|KURDISH.ENGLISH VOCABULARY|\*", s):
                    continue
                fb = re.match(r"^([a-zâîûêôłřḥ’‘|\-]{2,})\s+\S{1,2}\s+\(?[a-z]", s) if ind == 0 and "\u202b" not in s else None
                if fb:   # Arabic rendered as a junk glyph without RTL marks: mark it so the entry regex still works
                    s = fb.group(1) + " \u202b\u202c" + s[len(fb.group(1)):].lstrip().split(" ", 1)[1]
                if ind <= 1 and "\u202b" in s[:60] or cur is None:
                    cur = [s]; entries.append(cur)
                else:
                    cur.append(s)
    rows = []
    RTL = re.compile(r"\u202b.*\u202c")
    for e in entries:
        txt = ""
        for s in e:
            txt = txt[:-1] + s if txt.endswith("-") and not txt.endswith("~-") else (txt + " " + s).strip()
        segs = re.split(r";\s+", txt)
        m = RTL.search(segs[0])
        if not m:
            continue
        head = segs[0][: m.start()].strip(" ,")
        head = re.sub(r"\d+$", "", head.split(",")[0].strip())
        stem = head.split("|")[0]; head = head.replace("|", "")
        if not head or len(head) > 30 or head.startswith("page"):
            continue
        for i, sg in enumerate(segs):
            m = RTL.search(sg)
            if i == 0:
                form, gl = head, sg[m.end():]
            else:
                if not m or "~" not in sg[: m.start()]:
                    continue
                form, gl = sg[: m.start()].strip().replace("~", stem), sg[m.end():]
            gl = re.sub(r"[\u202a-\u202e\u0600-\u06ff\ufb50-\ufeff]+", " ", gl).split(":")[0].strip(" /,")
            gl = re.sub(r"^(?:[BLT8a‡„ƒŒ‰Š;›]\s+)+(?=\S)", "", gl) if not gl.startswith("a ") else gl
            pos = ""
            pm = re.match(r"(v\.[itp]\.|adj\.|pron\.)\s*", gl)
            if pm:
                pos, gl = pm.group(1), gl[pm.end():]
            form = form.replace("…", " ").strip()
            if gl and form:
                f2 = thackston_to_mukri(form)
                rows.append((f2, gl, pos, "thackston"))
                vm = re.match(r"^(.*?)-?(kirdin|dân|bûn)$", form)   # compound verbs: also index the non-verbal element
                if pos.startswith("v") and form.endswith("in") and " " not in form:
                    rows.append((thackston_to_mukri(re.sub(r"(in|n)$", "", form)) + "-", gl, pos, "thackston:paststem"))
    return rows


def build_ckb():
    rows = []
    for f, g, p, s in kaikki(RES / "ckb/wiktionary/kaikki-CentralKurdish.jsonl"):
        if re.search(r"[\u0600-\u06ff]", f):
            rows.append((f, g, p, s + ":arabic"))
        else:
            rows.append((ku_latin_to_mukri(f), g, p, s))
    rows = thackston() + rows
    write_tsv("ckb", rows); save_examples("ckb", [])


def build_jya():
    fr = {}
    try:
        for ent in ET.parse(RES / "_shared/freedict_fra_eng/fra-eng/fra-eng.tei").getroot().iter("{http://www.tei-c.org/ns/1.0}entry"):
            o = ent.find(".//{http://www.tei-c.org/ns/1.0}orth"); q = ent.find(".//{http://www.tei-c.org/ns/1.0}quote")
            if o is not None and q is not None and o.text and q.text:
                fr.setdefault(o.text.lower(), q.text)
    except Exception as ex:
        print("freedict unavailable:", ex)
    rows, exs = [], []
    lx = ps = None
    def fr2en(g):
        g0 = re.sub(r"^(un|une|le|la|les|l'|du|de la|des|se|s'|être)\s*", "", g.lower().strip(" .")).strip()
        return fr.get(g.lower().strip(" .")) or fr.get(g0)
    pend = {}
    def flush():
        if lx and (pend.get("ge") or pend.get("gn")):
            ge, gn = pend.get("ge", ""), pend.get("gn", "")
            en = (fr2en(ge) if ge else None)
            src = "jacques2016+freedict"
            if not en and gn:
                en = zh2en(gn); src = "jacques2016+cedict"
            for form in dict.fromkeys((lx, lx.replace("-", ""))):
                if en:
                    rows.append((form, f"{en} [fr: {ge}]" if ge else en, ps or "", src))
                else:
                    rows.append((form, f"[fr] {ge}" + (f" [zh] {gn}" if gn else ""), ps or "", "jacques2016"))
    for line in open(RES / "jya/himalco/Dictionary.txt", encoding="utf-8", errors="replace"):
        m = re.match(r"\\(\w+)\s*(.*)", line.strip())
        if not m:
            continue
        t, v = m.group(1), m.group(2).strip()
        if t in ("lx", "se", "sn"):
            flush(); pend = {}
            if t in ("lx", "se"):
                v = re.sub(r"(?<=[ptkqc])h|(?<=t[sɕʂ])h", "ʰ", v.lstrip("_"))   # dictionary writes aspiration as <h>
                if t == "lx":
                    lx, ps = v, None
                else:
                    lx = v
        elif t == "ps":
            ps = v
        elif t in ("ge", "gn") and v:
            pend[t] = (pend[t] + "; " + v) if t in pend else v
        elif t == "xv":
            exs.append(v)
    flush()
    rows += [(f, c, "", "abvd") for f, c, d in cldf_forms("abvd", {"378"})]
    write_tsv("jya", rows); save_examples("jya", exs)


if __name__ == "__main__":
    for l in (sys.argv[1:] or LANGS):
        globals()["build_" + l]()
