"""Leakage audit, part 2: wav2gloss/fieldwork (text columns)  x  GlossLM corpus, and ST2027 x fieldwork splits.

Needs paper/audit_extra/cache/fieldwork_text/*.parquet (fm27/audit/fetch_fieldwork_text.py).
ST2027 test files are read for `id`, `glottocode`, `transcription` only (no gold is read).
Memory-light: only the needed GlossLM columns are loaded.   python fm27/audit/fieldwork_overlap.py
"""
import csv, glob, json, pathlib, sys
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27")); sys.path.insert(0, str(ROOT / "fm27/audit"))
from build_data import norm  # noqa: E402
from overlap_matrix import normk  # noqa: E402
try:
    from rapidfuzz import process as rfp
    from rapidfuzz.distance import Levenshtein
except ImportError:
    rfp = None
OUT = ROOT / "paper/audit_extra"
EVAL = ["arap1274", "dido1241", "gitx1241", "uspa1245", "ainu1240", "lezg1247", "natu1246", "nyan1302", "ruul1235"]


def rm_sp(s):  # polygloss-code scrape_fieldwork._remove_spaces
    return (s or "").replace("- ", "-").replace(" -", "-").replace("= ", "=").replace(" =", "=")


def pct(a, n):
    return round(100.0 * a / n, 2) if n else None


def main():
    fw = []
    for f in sorted(glob.glob(str(OUT / "cache/fieldwork_text/*.parquet"))):
        d = pd.read_parquet(f); d["split"] = pathlib.Path(f).name.split("-")[0]; fw.append(d)
    fw = pd.concat(fw, ignore_index=True)
    print("fieldwork rows", len(fw), fw.split.value_counts().to_dict(), "languages", fw.language.nunique(), flush=True)
    fw["nt"] = [norm(x) for x in fw.transcription]
    fw["km"] = [normk(rm_sp(x)) for x in fw.surface]
    fw["kg"] = [normk(rm_sp(x)) for x in fw.gloss]

    gl = pd.read_parquet(ROOT / "external/glosslm/data/train-00000-of-00001.parquet",
                         columns=["transcription", "glosses", "glottocode", "source"])
    gl_nt = defaultdict(set)
    for t, g in zip(gl.transcription, gl.glottocode):
        gl_nt[norm(t)].add(g)
    gl_kt = {normk(t) for t in gl.transcription}
    gl_kg = {normk(t) for t in gl.glosses}
    gl_rows = gl.glottocode.value_counts().to_dict()
    gl_src = gl.groupby("glottocode").source.agg(lambda s: dict(Counter(s)))
    per_lang_nt = {g: sorted({norm(t) for t in gl.transcription[gl.glottocode == g]} - {""}, key=len)
                   for g in fw.language.unique() if g in gl_rows}
    del gl

    res = {}
    for (lang, split), d in sorted(fw.groupby(["language", "split"])):
        n = len(d)
        T_any = sum(x in gl_nt for x in d.nt)
        T_same = sum(lang in gl_nt.get(x, ()) for x in d.nt)
        T_same4 = sum(lang in gl_nt.get(x, ()) and len(x.split()) >= 4 for x in d.nt)
        r = dict(n=n, glosslm_rows_same_glottocode=int(gl_rows.get(lang, 0)),
                 glosslm_sources=gl_src.get(lang, {}) if lang in gl_rows else {},
                 T_any_lang=pct(T_any, n), T_same_glottocode=pct(T_same, n), T_same_glottocode_ge4w_count=T_same4,
                 M=pct(sum(bool(x) and x in gl_kt for x in d.km), n), G=pct(sum(bool(x) and x in gl_kg for x in d.kg), n),
                 polygloss_split=("dev" if split == "validation" else split) if lang in EVAL and split != "train" else "train")
        ch = per_lang_nt.get(lang)
        if rfp is not None and ch:
            qs = sorted({x for x in d.nt if x}, key=len)
            best = {}
            lens = np.array([len(c) for c in ch])
            for i in range(0, len(qs), 256):
                c = qs[i:i + 256]
                lo = np.searchsorted(lens, int(len(c[0]) * 0.9), "left"); hi = np.searchsorted(lens, int(len(c[-1]) / 0.9) + 1, "right")
                if hi > lo:
                    m = rfp.cdist(c, ch[lo:hi], scorer=Levenshtein.normalized_similarity, score_cutoff=0.9, workers=4, dtype=np.float32)
                    best.update(zip(c, m.max(axis=1)))
            s = np.array([best.get(x, 0.0) for x in d.nt]); nw = np.array([len(x.split()) for x in d.nt])
            r["near_ge_0_9_same_glottocode"] = pct(int((s >= 0.9).sum()), n)
            r["near_ge_0_9_same_glottocode_ge4w_count"] = int(((s >= 0.9) & (nw >= 4)).sum())
        res[f"{lang}/{split}"] = r
        print(lang, split, r, flush=True)
    json.dump(dict(fieldwork_vs_glosslm=res), open(OUT / "fieldwork_overlap.json", "w"), indent=1, ensure_ascii=False)

    # ---------------- ST2027 x fieldwork (ids and normalised transcriptions; inputs only)
    st_files = {"dev(phase1)": [ROOT / "external/ST2027/data/phase_1/st_phase_1_dev.csv"],
                "dev(phase2)": sorted((ROOT / "external/ST2027/data/phase_2").glob("*/dev_*.csv")),
                "test(existing)": [ROOT / "external/ST2027/data/phase_3/existing_set/existing_set_test.csv"],
                "test(new)": [ROOT / "external/ST2027/data/phase_3/new_set/new_set_test.csv"]}
    id2split = dict(zip(fw.id, fw.split))
    nt2 = defaultdict(set)
    for x, l, s in zip(fw.nt, fw.language, fw.split):
        nt2[x].add((l, s))
    link = {}
    for name, files in st_files.items():
        by = defaultdict(list)
        for p in files:
            for r in csv.DictReader(open(p, encoding="utf-8")):
                by[r["glottocode"]].append((r["id"], norm(r["transcription"])))
        for g, q in sorted(by.items()):
            ids = Counter(id2split.get(i, "absent") for i, _ in q)
            tx = Counter()
            for _, x in q:
                sp = {s for (l, s) in nt2.get(x, ())}
                for s in sp or {"absent"}:
                    tx[s] += 1
            link[f"{g}/{name}"] = dict(n=len(q), id_in_fieldwork_split=dict(ids), transcription_in_fieldwork_split=dict(tx),
                                       glottocode_in_fieldwork=bool((fw.language == g).any()))
            print("ST2027", g, name, link[f"{g}/{name}"], flush=True)
    summ = fw.groupby(["language", "split"]).size().unstack(fill_value=0)
    non_eval = summ[~summ.index.isin(EVAL)]
    extra = dict(fieldwork_languages=summ.to_dict("index"),
                 fieldwork_heldout_rows_sent_to_polygloss_train_by_code=dict(
                     validation=int(non_eval.get("validation", pd.Series(dtype=int)).sum()),
                     test=int(non_eval.get("test", pd.Series(dtype=int)).sum()), n_languages=int(len(non_eval))))
    print(extra["fieldwork_heldout_rows_sent_to_polygloss_train_by_code"])
    json.dump(dict(fieldwork_vs_glosslm=res, st2027_vs_fieldwork=link, **extra), open(OUT / "fieldwork_overlap.json", "w"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
