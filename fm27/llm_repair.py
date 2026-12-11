"""Format repair of LLM sentence outputs (rule: fm27/tuning/REPAIR_RULE.md, written before any dev or test result).

recover(text)            literal "<TAB>" / "\\t" and Unicode spaces used as column separators -> real tabs
rows(text)               parsed rows (llm_gloss.split_cols after recovery; thinking blocks, fences, numbering removed)
validate(text, words)    (ok, problems): exactly one row per word, in order, first column = the word (ignoring case and punctuation),
                         and one usable gloss cell per word (non-empty, no whitespace, at least one letter or digit)
glosses_valid(text, words)   the gloss cells of a valid output
fallback(text, words, draft_glosses)   predetermined fallback for an output still invalid after the retry: the
                         positional/key parse of llm_gloss on the recovered text; every missing or unusable cell takes
                         the draft's gloss for that word if the draft is word-aligned, else "???"
retry_message(problems, n)   the corrective user turn
"""
import re
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lexicon import gloss_words, key  # noqa: E402
import llm_gloss as L  # noqa: E402

SPACES = "               　"
_SP = re.compile("[" + SPACES + "]+")


def recover(text):
    text = text or ""
    text = text.replace("<TAB>", "\t").replace("<tab>", "\t").replace("\\t", "\t")
    return _SP.sub("\t", text)


def _strip(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    if "<think>" in text:
        return ""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text


def rows(text):
    text = recover(_strip(text))
    lines = [l for l in text.splitlines() if l.strip() and not l.strip().startswith(("```", "#"))]
    out = [L.split_cols(re.sub(r"^\s*\d+[.)]\s*", "", l)) for l in lines]
    return [r for r in out if len(r) >= 2]


def ident(s):   # word identity ignoring case and all punctuation (models drop trailing ' . / > @)
    return re.sub(r"[\W_]", "", (s or "").lower())


def usable(cell):
    return bool(cell) and not re.search(r"\s", cell) and bool(re.search(r"\w", cell))


def validate(text, words):
    R = rows(text)
    probs = []
    if len(R) != len(words):
        probs.append(f"{len(R)} lines for {len(words)} words")
    for i, (w, r) in enumerate(zip(words, R)):
        if ident(r[0]) != ident(w):
            probs.append(f"line {i + 1} starts with '{r[0]}' instead of the word '{w}'")
        if not usable(r[-1]):
            probs.append(f"line {i + 1} ('{w}') has no single-token gloss: '{r[-1]}'")
    return not probs, probs


def glosses_valid(text, words):
    return [r[-1] for r in rows(text)]


def fallback(text, words, draft_glosses):
    g, _ = L.parse_sentence_output(recover(text or ""), words)
    d = gloss_words(draft_glosses or "")
    fb = d if len(d) == len(words) else ["???"] * len(words)
    return [x if (x and usable(x)) else y for x, y in zip(g, fb)]


def retry_message(problems, n):
    return ("Your answer cannot be used: " + "; ".join(problems[:6]) + ". "
            f"Answer again with exactly {n} lines, one per word in the given order, formatted "
            "word<TAB>segmentation<TAB>gloss, where <TAB> is a real tab character, the first column repeats the word, "
            "and the gloss is a single token without spaces, dots-only placeholders or explanations. No other text.")
