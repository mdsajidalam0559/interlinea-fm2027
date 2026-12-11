"""Output hygiene applied before writing a submission: collapse exact repeated morpheme blocks (A-B-A-B -> A-B),
a decoding loop pattern seen in greedy PolyGloss output; drop stray tokens made only of - ' = (scored as morphemes)."""
import re


def jya_arrows(g):
    """Japhug: write transitive person markers as the shared-task files do (raw LaTeX: 3\\flobv{}, 1$\\to$2), not with
    arrows (3→3', 1→2) as GlossLM's IMTVault rows and, after them, the PolyGloss draft do. The organisers confirmed
    (1 Dec 2026) that the test gold follows the development format."""
    g = re.sub(r"3→3'?", r"3\\flobv{}", g)
    return re.sub(r"(\w*)→(\w*)", r"\1$\\to$\2", g)


def collapse_loops(word):
    parts = re.split(r"([-=])", word)
    morphs, seps = parts[::2], parts[1::2]
    changed = True
    while changed:
        changed = False
        for L in range(len(morphs) // 2, 1, -1):          # block length >= 2 morphemes
            for i in range(len(morphs) - 2 * L + 1):
                if morphs[i:i + L] == morphs[i + L:i + 2 * L]:
                    morphs = morphs[:i + L] + morphs[i + 2 * L:]
                    seps = seps[:i + L - 1] + seps[i + 2 * L - 1:] if i + L - 1 < len(seps) else seps[:i + L - 1]
                    changed = True
                    break
            if changed:
                break
    out = morphs[0]
    for s, m in zip(seps, morphs[1:]):
        out += s + m
    return out


def clean(gloss):
    words = [w for w in gloss.split() if not re.fullmatch(r"[-'=]+", w)]
    return " ".join(collapse_loops(w) for w in words) or "???"


if __name__ == "__main__":
    for t in ["house-PL-ERG-DAT-ERG-PL-ERG-DAT", "4.A=cut-TR.PL-cut-TR.PL", "RED-child", "a-b-a-b-c", "x = y"]:
        print(t, "->", clean(t))
