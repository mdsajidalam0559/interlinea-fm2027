"""Simulate polygloss-code/create_dataset.py on the SIGMORPHON part only, to infer what its exact-string
de-duplication (drop_duplicates on [transcription, glosses, glottocode], keep first; file order = os.iterdir order,
i.e. arbitrary) leaves in train vs dev/test.  For each of the 6 possible file orders we compare the resulting
dev/test sizes with the ST2027 dev/test files (ids + transcriptions only; ST2027 gold is not read), then report,
for the best-fitting order, how many simulated test rows still have their transcription in simulated train.
The PolyGloss corpus itself is gated, so this is an inference from released code, not an observation."""
import csv, itertools, json, pathlib, re, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fm27"))
from build_data import norm, parse_sigmorphon
SIG = ROOT / "external/polygloss-code/data/raw/sigmorphon_st"
L = {"Gitksan": "gitx1241", "Lezgi": "lezg1247", "Natugu": "natu1246", "Nyangbo": "nyan1302"}


def fix(s):
    for p in "?.!,":
        s = re.sub(r"(\w)" + re.escape(p) + r"(\s|$)", r"\1 " + p + r"\2", s)
    return s


def segs(s):
    return [re.split(r"[-=]", w) for w in s.split()]


def load(folder, split):
    rows = []
    for b in parse_sigmorphon(next((SIG / folder).glob(f"*-{split}-track2-uncovered"))):
        t, m, g = b.get("\\t", "").strip(), b.get("\\m", "").strip(), b.get("\\g", "").strip()
        des = split if split != "train" else None
        if m and g:
            a, c = segs(m), segs(g)
            if len(a) != len(c) or any(len(x) != len(y) for x, y in zip(a, c)):
                des = "train"
        rows.append((fix(t), re.sub("\t", " ", fix(g)) if g else None, des or "train", split))
    return rows


out = {}
st = {}
for name, p in [("dev", "external/ST2027/data/phase_1/st_phase_1_dev.csv"),
                ("test", "external/ST2027/data/phase_3/existing_set/existing_set_test.csv")]:
    for r in csv.DictReader(open(ROOT / p, encoding="utf-8")):
        st.setdefault((r["glottocode"], name), []).append(r["transcription"])
for folder, g in L.items():
    data = {s: load(folder, s) for s in ["train", "dev", "test"]}
    best = None
    for order in itertools.permutations(["train", "dev", "test"]):
        seen, kept = set(), {"train": [], "dev": [], "test": []}
        for s in order:
            for t, gl, des, orig in data[s]:
                if (t, gl) in seen:
                    continue
                seen.add((t, gl)); kept[des].append((t, gl, orig))
        fit = sum(abs(len(kept[s]) - len(st[(g, s)])) for s in ["dev", "test"])
        exact = all(sorted(x[0] for x in kept[s]) == sorted(st[(g, s)]) for s in ["dev", "test"])
        tr_t = {norm(x[0]) for x in kept["train"]}
        tr_exact = {x[0] for x in kept["train"]}
        r = dict(order=order, sim_sizes={s: len(kept[s]) for s in kept}, st2027_sizes={s: len(st[(g, s)]) for s in ["dev", "test"]},
                 transcription_multisets_identical_to_ST2027=exact,
                 heldout_rows_moved_to_train_misaligned=sum(1 for x in kept["train"] if x[2] != "train"),
                 **{f"{s}_T_in_sim_train_norm": sum(norm(x[0]) in tr_t for x in kept[s]) for s in ["dev", "test"]},
                 **{f"{s}_T_in_sim_train_exact": sum(x[0] in tr_exact for x in kept[s]) for s in ["dev", "test"]})
        if best is None or (exact, -fit) > (best[0], -best[1]):
            best = (exact, fit, r)
        print(folder, r, flush=True)
    out[folder] = best[2]
json.dump(out, open(ROOT / "paper/audit_extra/polygloss_dedup_simulation.json", "w"), indent=1)
print(json.dumps(out, indent=1))
