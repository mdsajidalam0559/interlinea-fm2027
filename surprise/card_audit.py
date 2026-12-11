"""Hygiene audit of the surprise-track generic cards (fm27/cards_generic/{sah,sgh}.md).
Checks, per language: (1) card tokens that occur in the test transcriptions but not in the development data
(must be none, apart from listed affix fragments); (2) card tokens that occur in the development transcriptions,
segmentations or glosses (tag names from the dev glosses must not appear); (3) tokens mixing Cyrillic and Latin
letters (must be none). Token overlap cannot prove semantic independence; it only enforces the stated rules.
  python surprise/card_audit.py > surprise/card_audit.txt"""
import json, pathlib, re, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
ALLOWED = {"sah": {"эр"}, "sgh": {"at"}}   # suffix fragments of the card's affix lists (-эр aorist, =at 2SG), not words
PERSON = re.compile(r"[123](SG|PL|DU)")    # Leipzig person-number labels are generic conventions, not dev-derived
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
def toks(s):
    return {t.lower() for t in re.findall(r"[\w'ʼ̌̂̊]+", s.replace("-", " ").replace("=", " ").replace("/", " ")) if len(t) > 1}
dev, test = load(ROOT / "surprise/data/dev.jsonl"), load(ROOT / "surprise/data/test.jsonl")
ok = True
for lang in ("sah", "sgh"):
    card = (ROOT / f"fm27/cards_generic/{lang}.md").read_text(encoding="utf-8")
    ct = toks(card)
    tv = set().union(*[toks(r["transcription"]) for r in test if r["lang"] == lang])
    dv = set().union(*[toks(r["transcription"] + " " + r["segmentation"]) for r in dev if r["lang"] == lang])
    dg = {t for r in dev if r["lang"] == lang for w in r["glosses"].split() for t in re.split(r"[-=.\[\]]", w)
          if t and (t.isupper() or re.search(r"[A-Z]{2}", t))}
    person = {t for t in dg if PERSON.fullmatch(t)}       # standard Leipzig person-number labels: allowed, listed
    dg -= person
    test_only = sorted(ct & (tv - dv) - ALLOWED[lang])
    in_dev = sorted(ct & dv)
    dev_tags = sorted(t for t in dg if re.search(r"(?<![\w.])" + re.escape(t) + r"(?![\w\[])", card))
    mixed = sorted({t for t in re.findall(r"[\w\-]+", card) if re.search("[Ѐ-ӿ]", t) and re.search("[A-Za-z]", t)})
    print(f"{lang}: test-only words {test_only or 'none'} (allowed affix fragments: {sorted(ALLOWED[lang] & ct)})")
    print(f"{lang}: tokens also in dev transcriptions/segmentations {in_dev or 'none'}")
    print(f"{lang}: dev gloss tag names in card {dev_tags or 'none'}")
    print(f"{lang}: Leipzig person-number labels shared with dev glosses (allowed) "
          f"{sorted(t for t in person if re.search(r'(?<![\w.])' + t + r'(?![\w])', card)) or 'none'}")
    print(f"{lang}: mixed-script tokens {mixed or 'none'}")
    ok &= not test_only and not dev_tags and not mixed
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
