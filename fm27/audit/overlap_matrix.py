"""Leakage audit, part 1: SIGMORPHON 2023 dev/test  x  public GlossLM corpus (lecslab/glosslm-corpus).

For each of the 7 SIGMORPHON-2023 languages and each of {dev, test} (track2-uncovered answer files) we report
the share of sentences whose
  T  : normalised transcription (\\t)        occurs as a GlossLM `transcription`
  M  : normalised segmentation line (\\m)    occurs as a GlossLM `transcription` (GlossLM stores segmented copies there)
  G  : normalised gloss line (\\g)           occurs as a GlossLM `glosses`
  MG : one single GlossLM row of the same glottocode carries both the segmentation and the gloss line (= full gold)
broken down by GlossLM `source`, `is_segmented` and the split encoded in the GlossLM `id` prefix
(st_train_ / st_dev_ / st_test_ / other).  "residual" = still matched after dropping every GlossLM row whose id
starts with st_dev_ or st_test_ (i.e. what an id-prefix filter does NOT remove).

Near-duplicates: max normalised Levenshtein similarity (rapidfuzz) between the normalised transcription and
(a) all GlossLM rows of the same glottocode, (b) the same minus st_dev_/st_test_ rows, (c) every GlossLM row of
any language that does not come from `sigmorphon_st`.

Also: ST2027 dev (gold allowed) and ST2027 test *transcriptions only* (the released file carries no gold; we never
read gold for it) are linked to the SIGMORPHON splits, to show which leak matters for ST2027.

CPU only.  python fm27/audit/overlap_matrix.py
"""
import csv
import json
import pathlib
import re
import sys
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
from build_data import norm, parse_sigmorphon  # noqa: E402

try:
    from rapidfuzz import process as rf_process
    from rapidfuzz.distance import Levenshtein
except ImportError:  # pip install rapidfuzz
    rf_process = None

OUT = ROOT / "paper/audit_extra"
OUT.mkdir(parents=True, exist_ok=True)
SIG = ROOT / "external/polygloss-code/data/raw/sigmorphon_st"
LANGS = {  # folder: (glottocode, in ST2027 existing track?)
    "Arapaho": ("arap1274", False), "Tsez": ("dido1241", False), "Uspanteko": ("uspa1245", False),
    "Gitksan": ("gitx1241", True), "Lezgi": ("lezg1247", True), "Natugu": ("natu1246", True),
    "Nyangbo": ("nyan1302", True),
}
ST_NAME = {"gitx1241": "Gitxsan", "lezg1247": "Lezgian", "natu1246": "Natügu", "nyan1302": "Nyangbo",
           "ainu1240": "Hokkaido Ainu"}
SIM_T = 0.9


def normk(s):
    """Boundary-preserving normalisation for segmentation / gloss lines: NFC, lower-case, keep word chars and
    the IGT symbols - = . : / ; drop every other punctuation mark and free-standing punctuation tokens."""
    s = unicodedata.normalize("NFC", s or "").lower()
    s = re.sub(r"[^\w\s\-=.:/]", "", s)
    toks = [t for t in s.split() if re.search(r"\w", t)]
    toks = [re.sub(r"(?<=\w)[.:/]+$", "", t) for t in toks]  # sentence-final '.' glued to a word
    return " ".join(toks)


def idclass(i):
    for p in ("st_train_", "st_dev_", "st_test_"):
        if i.startswith(p):
            return p[:-1]
    return "other"


def load_sig(folder, split):
    f = next((SIG / folder).glob(f"*-{split}-track2-uncovered"))
    return [dict(t=b.get("\\t", ""), m=b.get("\\m", ""), g=b.get("\\g", ""), l=b.get("\\l", ""))
            for b in parse_sigmorphon(f)]


def pct(a, n):
    return round(100.0 * a / n, 2) if n else None


def main():
    df = pd.read_parquet(ROOT / "external/glosslm/data/train-00000-of-00001.parquet")
    df["nt"] = [norm(x) for x in df.transcription]
    df["kt"] = [normk(x) for x in df.transcription]
    df["kg"] = [normk(x) for x in df.glosses]
    df["idc"] = [idclass(x) for x in df.id]
    df["heldout_id"] = df.idc.isin(["st_dev", "st_test"])
    print("GlossLM rows", len(df), "| id classes", df.idc.value_counts().to_dict(), flush=True)

    def index(col, sub):
        d = defaultdict(list)
        for i, v in zip(sub.index, sub[col]):
            if v:
                d[v].append(i)
        return d

    idx_nt, idx_kt, idx_kg = index("nt", df), index("kt", df), index("kg", df)
    src, seg, idc, gc = df.source.values, df.is_segmented.values, df.idc.values, df.glottocode.values

    res, rows_csv, leak_rows = {}, [], {}
    near_inputs = {}
    for folder, (g, in_st) in LANGS.items():
        res[folder] = {}
        held_nt, held_kt = set(), set()
        for split in ["train", "dev", "test"]:
            S = load_sig(folder, split)
            n = len(S)
            c = Counter()
            by = {k: Counter() for k in "TMG"}
            by_idc = {k: Counter() for k in ["T", "M", "G", "MG"]}
            nwords = [len(s["t"].split()) for s in S]
            for s, nw in zip(S, nwords):
                hT = idx_nt.get(norm(s["t"]), [])
                hM = idx_kt.get(normk(s["m"]), []) if s["m"] else []
                hG = idx_kg.get(normk(s["g"]), []) if s["g"] else []
                hMG = [i for i in set(hM) & set(hG) if gc[i] == g]
                if split != "train":
                    held_nt.add(norm(s["t"])); held_kt.add(normk(s["m"]))
                for key, h in [("T", hT), ("M", hM), ("G", hG), ("MG", hMG)]:
                    if h:
                        c[key] += 1
                        for cl in {idc[i] for i in h}:
                            by_idc[key][cl] += 1
                    if [i for i in h if gc[i] == g]:
                        c[key + "_samelang"] += 1
                    if [i for i in h if gc[i] != g]:
                        c[key + "_otherlang"] += 1
                    resid = [i for i in h if idc[i] not in ("st_dev", "st_test") and gc[i] == g]
                    if resid:
                        c[key + "_residual"] += 1
                        if nw >= 4:
                            c[key + "_residual_ge4w"] += 1
                    if key in by:
                        for cl in {f"{src[i]}|seg={seg[i] or 'NA'}" for i in h}:
                            by[key][cl] += 1
                if hT or hM or hG:
                    c["any"] += 1
            r = dict(n=n, n_ge4w=sum(w >= 4 for w in nwords),
                     **{k: pct(c[k], n) for k in ["T", "M", "G", "MG", "any", "T_samelang", "T_otherlang",
                                                   "T_residual", "M_residual", "G_residual", "MG_residual"]},
                     counts=dict(c),
                     by_source_seg={k: {a: pct(b, n) for a, b in sorted(v.items())} for k, v in by.items()},
                     by_id_class={k: {a: pct(b, n) for a, b in sorted(v.items())} for k, v in by_idc.items()})
            res[folder][split] = r
            if split != "train":
                near_inputs[(folder, split)] = [norm(s["t"]) for s in S]
                rows_csv.append(dict(language=folder, glottocode=g, in_ST2027=in_st, split=split, n=n,
                                     T=r["T"], M=r["M"], G=r["G"], MG=r["MG"], T_residual=r["T_residual"],
                                     MG_residual=r["MG_residual"]))
            print(folder, split, {k: v for k, v in r.items() if k not in ("counts", "by_source_seg", "by_id_class")},
                  "\n    T by src:", r["by_source_seg"]["T"], "\n    M by src:", r["by_source_seg"]["M"],
                  "\n    G by src:", r["by_source_seg"]["G"], "\n    by id class:", r["by_id_class"], flush=True)
        # rows that leak if "all GlossLM rows with this glottocode" are used as training data
        sub = df[df.glottocode == g]
        content = sub.nt.isin(held_nt) | sub.kt.isin(held_kt)
        leak_rows[folder] = dict(
            glottocode=g, rows_total=int(len(sub)),
            rows_by_source=sub.source.value_counts().to_dict(),
            rows_by_id_class=sub.idc.value_counts().to_dict(),
            rows_heldout_by_id=int(sub.heldout_id.sum()),
            rows_heldout_by_content=int(content.sum()),
            rows_heldout_by_content_not_by_id=int((content & ~sub.heldout_id).sum()),
            rows_heldout_by_content_not_by_id_by_source=sub[content & ~sub.heldout_id].source.value_counts().to_dict(),
            rows_heldout_by_id_not_by_content=int((~content & sub.heldout_id).sum()),
            pct_rows_heldout=pct(int((content | sub.heldout_id).sum()), len(sub)),
        )
        print("LEAK ROWS", folder, leak_rows[folder], flush=True)
    json.dump(dict(matrix=res, leak_rows=leak_rows), open(OUT / "overlap_matrix.json", "w"), indent=1, ensure_ascii=False)
    pd.DataFrame(rows_csv).to_csv(OUT / "overlap_matrix.csv", index=False)

    # ------------------------------------------------------------ ST2027 linkage (inputs only for test)
    link = {}
    st_files = {"dev": ROOT / "external/ST2027/data/phase_1/st_phase_1_dev.csv",
                "test": ROOT / "external/ST2027/data/phase_3/existing_set/existing_set_test.csv"}
    for name, p in st_files.items():
        st = defaultdict(list)
        for r in csv.DictReader(open(p, encoding="utf-8")):
            st[r["glottocode"]].append(norm(r["transcription"]))  # transcription only
        for folder, (g, in_st) in LANGS.items():
            if not in_st:
                continue
            sig = {sp: {norm(s["t"]) for s in load_sig(folder, sp)} for sp in ["train", "dev", "test"]}
            sub = df[df.glottocode == g]
            gl = {cl: set(sub[sub.idc == cl].nt) for cl in ["st_train", "st_dev", "st_test", "other"]}
            q = st[g]
            link[f"{folder}/{name}"] = dict(
                n=len(q), **{f"in_sig_{sp}": pct(sum(x in sig[sp] for x in q), len(q)) for sp in sig},
                **{f"in_glosslm_{cl}": pct(sum(x in gl[cl] for x in q), len(q)) for cl in gl},
                in_glosslm_any=pct(sum(x in idx_nt for x in q), len(q)))
            print("ST2027", folder, name, link[f"{folder}/{name}"], flush=True)
        q = st["ainu1240"]
        link[f"Ainu/{name}"] = dict(n=len(q), in_glosslm_any=pct(sum(x in idx_nt for x in q), len(q)))
        print("ST2027 Ainu", name, link[f"Ainu/{name}"], flush=True)
    json.dump(dict(matrix=res, leak_rows=leak_rows, st2027_link=link), open(OUT / "overlap_matrix.json", "w"),
              indent=1, ensure_ascii=False)

    # ------------------------------------------------------------ near duplicates
    if rf_process is None:
        print("rapidfuzz missing: skipping near-duplicate analysis")
        return
    near = {}

    def max_sim(queries, choices):
        """max normalised Levenshtein similarity per query; length-window pruning (sim>=.9 needs |len ratio|>=.9)."""
        choices = sorted(set(c for c in choices if c), key=len)
        lens = np.array([len(c) for c in choices])
        out = np.zeros(len(queries))
        uq = sorted(set(queries), key=len)
        best = {}
        B = 256
        for i in range(0, len(uq), B):
            chunk = [q for q in uq[i:i + B] if q]
            if not chunk:
                continue
            lo = np.searchsorted(lens, int(np.floor(len(chunk[0]) * SIM_T)), "left")
            hi = np.searchsorted(lens, int(np.ceil(len(chunk[-1]) / SIM_T)), "right")
            if hi <= lo:
                continue
            m = rf_process.cdist(chunk, choices[lo:hi], scorer=Levenshtein.normalized_similarity,
                                 score_cutoff=SIM_T, workers=-1, dtype=np.float32)
            for q, v in zip(chunk, m.max(axis=1)):
                best[q] = float(v)
        for j, q in enumerate(queries):
            out[j] = best.get(q, 0.0)
        return out

    non_sig_all = df[df.source != "sigmorphon_st"].nt.tolist()
    for (folder, split), q in near_inputs.items():
        g = LANGS[folder][0]
        sub = df[df.glottocode == g]
        nw = np.array([len(x.split()) for x in q])
        sets = {"same_glottocode_all": sub.nt.tolist(),
                "same_glottocode_minus_heldout_ids": sub[~sub.heldout_id].nt.tolist(),
                "same_glottocode_non_sigmorphon": sub[sub.source != "sigmorphon_st"].nt.tolist(),
                "any_language_non_sigmorphon": non_sig_all}
        near[f"{folder}/{split}"] = {"n": len(q), "n_ge4w": int((nw >= 4).sum())}
        for name, ch in sets.items():
            s = max_sim(q, ch) if ch else np.zeros(len(q))
            near[f"{folder}/{split}"][name] = dict(
                n_choices=len(set(ch)),
                exact=pct(int((s >= 0.99999).sum()), len(q)),
                sim_ge_0_9=pct(int((s >= SIM_T).sum()), len(q)),
                near_only=pct(int(((s >= SIM_T) & (s < 0.99999)).sum()), len(q)),
                sim_ge_0_9_ge4w=pct(int(((s >= SIM_T) & (nw >= 4)).sum()), int((nw >= 4).sum())),
                exact_ge4w=pct(int(((s >= 0.99999) & (nw >= 4)).sum()), int((nw >= 4).sum())))
        print("NEAR", folder, split, json.dumps(near[f"{folder}/{split}"]), flush=True)
        json.dump(near, open(OUT / "near_duplicates.json", "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
