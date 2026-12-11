"""Organisers' 22 Nov 2026 request: check that no external glossed corpus we use (references, draft-model
training data) overlaps the new_set test stories. Compares ST2027 test transcriptions of ami/tsu/jya/eve/ckb with
GlossLM (all rows, all languages; superset of PolyGloss's non-fieldwork sources), raw ODIN, and our reference rows
(data/train.jsonl, non-official sources). Writes results/newset_overlap.json."""
import json, re, unicodedata, collections, pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
NEW = ("ami", "tsu", "jya", "eve", "ckb")

def words(s):  # accent-insensitive: combining marks dropped (review F02)
    s = unicodedata.normalize("NFD", str(s or "")).lower()
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[-=.~]", "", s)
    return [w for w in (re.sub(r"[^\w]", "", t) for t in s.split()) if w]

def key(ws): return "".join(ws)
def grams(ws, n=5): return {" ".join(ws[i:i+n]) for i in range(len(ws)-n+1)}

test = [json.loads(l) for l in open(ROOT/"data/test.jsonl")]
test = [r for r in test if r["lang"] in NEW]
corpora = {}
gl = pd.read_parquet(ROOT/"external/glosslm/data/train-00000-of-00001.parquet")
corpora["glosslm"] = [(r.id, r.glottocode, r.transcription) for r in gl.itertuples()]
odin = ROOT/"external/polygloss-code/data/raw/ODIN/odin_formatted_sigmorphon.csv"
if odin.exists():
    od = pd.read_csv(odin)
    tcol = "transcription"
    corpora["odin_raw"] = [(f"odin{i}", "", t) for i, t in enumerate(od[tcol])]
tr = [json.loads(l) for l in open(ROOT/"data/train.jsonl")]
corpora["our_references_nonofficial"] = [(r["id"], r["lang"], r["transcription"]) for r in tr
                                         if r["lang"] in NEW + ("cent1972", "kurd1259") and r.get("source", "").startswith("glosslm")]

corpora["official_japhug_train_kept"] = [(r["id"], r["lang"], r["transcription"]) for r in tr
                                         if r.get("source") == "japhug_grammar_data"]

out = {}
for cname, rows in corpora.items():
    full = {}; g5 = collections.defaultdict(set); keys = []
    for rid, lang, t in rows:
        ws = words(t)
        if not ws: continue
        k = key(ws); full.setdefault(k, rid); keys.append((k, rid))
        for g in grams(ws): g5[g].add(rid)
    res = {}
    for lang in NEW:
        T = [r for r in test if r["lang"] == lang]
        exact, sub, ng = [], [], []
        for r in T:
            ws = words(r["transcription"]); k = key(ws)
            if k in full: exact.append((r["id"], full[k]))
            elif len(k) >= 20:
                hit = next((rid for kk, rid in keys if len(kk) >= 20 and (k in kk or kk in k)), None)
                if hit: sub.append((r["id"], hit))
            gs = grams(ws)
            shared = {g for g in gs if g in g5}
            if shared: ng.append((r["id"], len(shared), len(gs), sorted({x for g in shared for x in g5[g]})[:3]))
        res[lang] = dict(n_test=len(T), exact=len(exact), substring_ge20=len(sub), any_shared_5gram=len(ng),
                         examples=dict(exact=exact[:5], substring=sub[:5], shared_5gram=ng[:5]))
    out[cname] = dict(n_rows=len(rows), by_lang=res)
    print(cname, len(rows), {l: (v["exact"], v["substring_ge20"], v["any_shared_5gram"]) for l, v in res.items()})
out["note_scope"] = ("glosslm/odin_raw = whole corpora BEFORE our filter; our_references_nonofficial and "
                     "official_japhug_train_kept = rows in the final data/train.jsonl (after the filter); official rows are kept.")
out["note"] = ("wav2gloss/fieldwork (PolyGloss's other source) has no ami/tsu/jya/eve/ckb (README language table: "
               "37 languages; 'even1259' is Evenki, not Even even1260). lecslab/polygloss-corpus itself is gated.")
json.dump(out, open(ROOT/"results/newset_overlap.json", "w"), indent=1, ensure_ascii=False)
