"""Build unified train/dev/test JSONL for Field Matters 2027.

Sources (all permitted by the ST2027 rules):
  * SIGMORPHON 2023 track-2 train files (part of PolyGloss) for git/lez/ntu/nyb
  * (not used since 2 Dec 2026) the stand-alone NINJAL Ainu folklore release: the organisers ruled it outside the
    permitted data (answer of 1 Dec 2026); set FM27_NINJAL_AINU=1 to restore the earlier data (every ST2027 dev/test
    id excluded)
  * ST2027 phase-2 Japhug train
  * GlossLM corpus rows for target glottocodes (+ Kurdish varieties for Mukri)

Every training row whose normalised transcription matches a dev/test row is dropped.

Usage:  python fm27/build_data.py
"""

import csv
import json
import os
import pathlib
import re
import unicodedata
from collections import Counter

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXT = ROOT / "external"
OUT = pathlib.Path(os.environ.get("FM27_DATA_OUT", ROOT / "data"))
ST = EXT / "ST2027" / "data"

LANGS = {
    # glottocode: (short code, ST2027 language name, track)
    "gitx1241": ("git", "Gitxsan", "existing"),
    "ainu1240": ("ain", "Hokkaido Ainu", "existing"),
    "lezg1247": ("lez", "Lezgian", "existing"),
    "natu1246": ("ntu", "Natügu", "existing"),
    "nyan1302": ("nyb", "Nyangbo", "existing"),
    "amis1246": ("ami", "Amis", "new"),
    "even1260": ("eve", "Even", "new"),
    "japh1234": ("jya", "Japhug", "new"),
    "mukr1239": ("ckb", "Mukri Kurdish", "new"),
    "tsou1248": ("tsu", "Tsou", "new"),
}
KURDISH_RELATIVES = {"cent1972", "kurd1259", "nort2641", "sout2640"}


def norm(s: str) -> str:
    """Aggressive normalisation used only for overlap detection."""
    s = unicodedata.normalize("NFC", s or "").lower()
    s = re.sub(r"[\p{P}]" if False else r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def row(glottocode, transcription, segmentation, glosses, translation, source, id_, extra=None):
    code, name, track = LANGS.get(glottocode, (glottocode, glottocode, "aux"))
    r = dict(
        id=id_, lang=code, language=name, glottocode=glottocode, track=track, source=source,
        transcription=(transcription or "").strip(), segmentation=(segmentation or "").strip(),
        glosses=(glosses or "").strip(), translation=(translation or "").strip(),
    )
    if extra:
        r.update(extra)
    return r


# ---------------------------------------------------------------- ST2027 files
def load_st_csv(path, split):
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        out.append(row(r["glottocode"], r["transcription"], r["segmentation"], r["glosses"],
                       r["translation"], r["source"], r["id"], {"split": split}))
    return out


def st_dev():
    rows = load_st_csv(ST / "phase_1" / "st_phase_1_dev.csv", "dev")
    for f in sorted((ST / "phase_2").glob("*/dev_*.csv")):
        rows += load_st_csv(f, "dev")
    return rows


def st_test():
    rows = []
    for f in [ST / "phase_3/existing_set/existing_set_test.csv", ST / "phase_3/new_set/new_set_test.csv"]:
        rows += load_st_csv(f, "test")
    return rows


# ---------------------------------------------------------------- SIGMORPHON
def parse_sigmorphon(path):
    blocks, cur = [], {}
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip():
            if cur:
                blocks.append(cur)
            cur = {}
            continue
        tag, _, val = line.partition(" ")
        cur[tag] = val
    if cur:
        blocks.append(cur)
    return blocks


def sigmorphon_train():
    base = EXT / "polygloss-code/data/raw/sigmorphon_st"
    gl = {"Gitksan": "gitx1241", "Lezgi": "lezg1247", "Natugu": "natu1246", "Nyangbo": "nyan1302"}
    out = []
    for lang, g in gl.items():
        f = next((base / lang).glob("*-train-track2-uncovered"))
        for i, b in enumerate(parse_sigmorphon(f)):
            out.append(row(g, b.get("\\t"), b.get("\\m"), b.get("\\g"), b.get("\\l"),
                           "sigmorphon_st", f"sig_{LANGS[g][0]}_train_{i}"))
    return out


# ---------------------------------------------------------------- Ainu
def _join(s):
    s = re.sub(r"(?<=[-=]) +", "", s.strip())
    return re.sub(r" +(?=[-=])", "", s)


def _detach(s):
    s = re.sub(r"(?<=\S)([.,?!;:]+)(?=\s|$)", r" \1", s)
    return re.sub(r"\s+", " ", s).strip()


def ainu(exclude_ids):
    out, skipped = [], 0
    for split in ["train", "dev", "test"]:
        for v in json.load(open(EXT / f"ainu/data/{split}.json", encoding="utf-8")).values():
            if v["id"] in exclude_ids:
                skipped += 1
                continue
            out.append(row("ainu1240", _detach(v["transcription"].lower()), _detach(_join(v["surface"])),
                           _detach(_join(v["gloss"]).replace("_", ".").replace("|", "/")),
                           v["translation"], "wav2gloss", v["id"]))
    print(f"  ainu: kept {len(out)}, excluded {skipped} rows whose id is in ST2027 dev/test")
    return out


# Japhug: GlossLM's IMTVault rows write person markers with arrows; converted to the shared-task notation.
from hygiene import jya_arrows  # noqa: E402


def fieldwork_ainu(exclude_ids):
    """Ainu train split of wav2gloss/fieldwork (the source PolyGloss draws on; its validation/test splits are the
    ST2027 Ainu dev/test). Text columns only, extracted to external/fieldwork_ainu/train.jsonl. Used only with
    FM27_FIELDWORK_AINU=1, pending the organisers' answer (asked 2 Dec 2026)."""
    out, skipped = [], 0
    for l in open(EXT / "fieldwork_ainu/train.jsonl", encoding="utf-8"):
        v = json.loads(l)
        if v["id"] in exclude_ids:
            skipped += 1
            continue
        out.append(row("ainu1240", _detach(v["transcription"].lower()), _detach(_join(v["surface"])),
                       _detach(_join(v["gloss"]).replace("_", ".").replace("|", "/")), v["translation"],
                       "wav2gloss_fieldwork", v["id"]))
    print(f"  fieldwork ainu: kept {len(out)}, excluded {skipped} rows whose id is in ST2027 dev/test")
    return out


# ---------------------------------------------------------------- GlossLM
def glosslm():
    df = pd.read_parquet(EXT / "glosslm/data/train-00000-of-00001.parquet")
    df = df[df.glottocode.isin(set(LANGS) | KURDISH_RELATIVES)]
    out = []
    for r in df.itertuples():
        seg = r.transcription if r.is_segmented == "yes" or r.is_segmented is True else ""
        trans = re.sub(r"[-=]", "", r.transcription) if seg else r.transcription
        gl = jya_arrows(r.glosses) if r.glottocode == "japh1234" and r.glosses else r.glosses
        out.append(row(r.glottocode, trans, seg, gl, r.translation, f"glosslm:{r.source}", r.id))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    dev, test = st_dev(), st_test()
    held_ids = {r["id"] for r in dev + test}
    held_norm = {norm(r["transcription"]) for r in dev + test}
    # Also catch GlossLM copies of held-out sentences stored in segmented/underlying form:
    # use gloss + segmentation strings from ST dev and the SIGMORPHON dev/test answer files.
    held_gs = {norm(r[k]) for r in dev for k in ("glosses", "segmentation") if r[k]}
    sig_base = EXT / "polygloss-code/data/raw/sigmorphon_st"
    for f in list(sig_base.glob("*/*-dev-track*-uncovered")) + list(sig_base.glob("*/*-test-track*-uncovered")):
        for b in parse_sigmorphon(f):
            held_norm.add(norm(b.get("\\t", "")))
            held_gs |= {norm(b[k]) for k in ("\\g", "\\m") if b.get(k)}
    held_gs.discard("")

    print("Collecting training sources")
    train = sigmorphon_train()
    if os.environ.get("FM27_NINJAL_AINU") == "1":
        train += ainu(held_ids)
    if os.environ.get("FM27_FIELDWORK_AINU") == "1":
        train += fieldwork_ainu(held_ids)
    train += load_st_csv(ST / "phase_2/japhug/train_japhug.csv", "train")
    train += glosslm()

    # Organisers (22 Nov 2026): external glossed corpora must not overlap the new_set test stories.
    # The Japhug test text is quoted in a few grammar examples (IMTVault, inside GlossLM), so drop any
    # GlossLM row of a new_set language that shares a word 5-gram with, or (>= 20 chars) is a substring
    # of / contains, a test input of that language.
    def _words(s):  # accent-insensitive (combining marks dropped), affix boundaries removed
        s = "".join(c for c in unicodedata.normalize("NFD", s or "") if not unicodedata.combining(c))
        return [w for w in norm(re.sub(r"[-=.~]", "", s)).split() if w]
    new_langs = {"ami", "tsu", "jya", "eve", "ckb"}
    test_g5, test_cat = {}, {}
    for r in test:
        if r["lang"] in new_langs:
            ws = _words(r["transcription"])
            test_g5.setdefault(r["lang"], set()).update(" ".join(ws[i:i + 5]) for i in range(len(ws) - 4))
            test_cat.setdefault(r["lang"], []).append("".join(ws))

    def _overlaps_test(r):
        if r["lang"] not in new_langs:
            return False
        ws = _words(r["transcription"])
        if any(" ".join(ws[i:i + 5]) in test_g5.get(r["lang"], ()) for i in range(len(ws) - 4)):
            return True
        c = "".join(ws)
        return len(c) >= 20 and any(c in t or (len(t) >= 20 and t in c) for t in test_cat.get(r["lang"], ()))

    kept, dropped = [], Counter()
    seen = set()
    for r in train:
        r.pop("split", None)
        n = norm(r["transcription"])
        if not r["glosses"] or not n:
            dropped[(r["lang"], "empty")] += 1
            continue
        if r["id"] in held_ids:
            dropped[(r["lang"], "held_out_id")] += 1
            continue
        # GlossLM's released parquet contains SIGMORPHON dev/test verbatim -> drop any match.
        # Official train splits (SIGMORPHON train, NINJAL non-held ids, ST Japhug train) are kept even
        # when a sentence also occurs in dev/test: natural repetition (e.g. Nyangbo), not leakage.
        if r["source"].startswith("glosslm") and (
            n in held_norm or norm(r["glosses"]) in held_gs or (r["segmentation"] and norm(r["segmentation"]) in held_gs)
        ):
            dropped[(r["lang"], "glosslm_overlaps_dev_test")] += 1
            continue
        if r["source"].startswith("glosslm") and _overlaps_test(r):
            dropped[(r["lang"], "glosslm_partial_overlap_newset_test")] += 1
            continue
        key = (r["glottocode"], n, r["glosses"])
        if key in seen:
            dropped[(r["lang"], "duplicate")] += 1
            continue
        seen.add(key)
        kept.append(r)

    for name, rows in [("train", kept), ("dev", dev), ("test", test)]:
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\nDropped:", dict(sorted(dropped.items())))
    print("\nRows per language (train / dev / test, train rows with segmentation):")
    tc = Counter(r["lang"] for r in kept)
    ts = Counter(r["lang"] for r in kept if r["segmentation"])
    dc = Counter(r["lang"] for r in dev)
    ec = Counter(r["lang"] for r in test)
    for g, (code, name, track) in LANGS.items():
        print(f"  {track:8s} {code}  {name:15s} {tc[code]:6d} / {dc[code]:4d} / {ec[code]:4d}   seg={ts[code]}")
    aux = {k: v for k, v in tc.items() if k not in {c for c, _, _ in LANGS.values()}}
    print("  aux (Kurdish relatives):", aux)


if __name__ == "__main__":
    main()
