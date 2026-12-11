"""Copies the generated tables/figures snippets into paper/generated/ with the paper's terminology
(draft / Core) and corrected captions. Re-run after regenerating paper/analysis_extra or paper/audit_extra.
    python paper/generated/patch.py"""
import pathlib
import re

P = pathlib.Path(__file__).resolve().parent.parent
OUT = P / "generated"


def sub(s, pairs):
    for a, b in pairs:
        assert a in s, a
        s = s.replace(a, b)
    return s


TERMS = [("zero-shot specialist's", "draft's"), ("zero-shot specialist", "draft"), ("specialist's", "draft model's"),
         ("specialist zero-shot", "draft"), ("PG zero-shot", "Draft"), ("the full system", "Core"),
         ("full system", "Core"), ("Full system", "Core"), ("specialist", "draft model")]


def terms(s):
    for a, b in TERMS:
        s = s.replace(a, b)
    return s


# ---- examples
s = (P / "analysis_extra/examples.tex").read_text()
s = re.sub(r"\\caption\{.*?\}\n\\label", lambda m: (
    "\\caption{Development sentences glossed by the draft model and by Core; morphemes that differ from "
    "the gold gloss at the same position are \\textcolor{red}{red} (omitted morphemes are not marked). With 9 "
    "(Amis) or 17 (Tsou) reference sentences Core recovers some of the annotators' labels (Amis: \\gtag{PF}, "
    "\\emph{then}; Tsou: \\gtag{HAB}); with one reference sentence (Even, Mukri Kurdish) the draft is left "
    "essentially unchanged. Sentences, including their typos, are verbatim from the data.}\n\\label"), s, flags=re.S)
s = re.sub(r"^PG &", "Draft &", s, flags=re.M)
s = re.sub(r"^Full &", "Core &", s, flags=re.M)
s = s.replace("\\begin{table}[t]", "\\begin{table}[tbp]")
s = s.replace("\\begin{table}[tbp]", "\\begin{table}[!tp]", 1)
(OUT / "examples.tex").write_text(s)

# ---- significance
s = terms((P / "analysis_extra/significance_table.tex").read_text())
s = sub(s, [("Even and Mukri Kurdish have two development sentences each, so nothing can be concluded for them.}",
             "Even and Mukri Kurdish have two development sentences each, so nothing can be concluded for them. "
             "Amis and Tsou are one story each, evaluated leave-one-out, so their "
             "intervals condition on the story; the \\newset{} track interval understates the uncertainty because "
             "Even and Mukri Kurdish contribute no variance. Core is the main setting (one rule, Ainu adjusted; Table~\\ref{tab:main}).}"),
            ("Lang. & $n$ & PG & Full & $\\Delta$ [95\\% CI] & $p$ & Lex+PG & Full &", "Lang. & $n$ & Draft & Core & $\\Delta$ [95\\% CI] & $p$ & Lex+PG & Core &"),
            ("one global gate ($c{=}1$, $s{=}0.6$)", "one global gate ($c_{\\min}{=}1$, $s_{\\min}{=}0.6$)")])
(OUT / "significance_table.tex").write_text(s)

# ---- error decomposition
s = terms((P / "analysis_extra/error_table.tex").read_text())
s = s.replace("surprise languages", "new languages").replace("zero- & oracle", "draft & oracle").replace(" & shot & rename", " & & rename")
s = sub(s, [("Japhug is split by", "The Even and Mukri Kurdish rows (15 and 17 errors) are anecdotal: their "
             "`renames' are singletons fitted on two sentences. Japhug is split by")])
s = s.replace("occurs in the draft model's training corpus", "occurs in GlossLM (and so presumably in the draft model's training data; P3)")
s = s.replace("Japhug, unseen", "Japhug, other").replace("Japhug, seen", "Japhug, in GlossLM")
s = s.replace("& LOO & full \\\\", "& LOO & Core \\\\").replace("& rename & system \\\\", "& rename & \\\\")
(OUT / "error_table.tex").write_text(s)

# ---- learning curve panels
s = terms((P / "analysis_extra/learning_curve_snippet.tex").read_text())
s = s.replace("same-annotator sentences", "same-source reference sentences")
s = sub(s, [("; the others, and all other panels, are held out from it", "; for the other panels see P3")])
s = s.replace("\\label{fig:learning-curve}", "\\label{fig:learning-curve}")
s = s.replace("occur in the draft model's training corpus", "occur in GlossLM")
(OUT / "learning_curve_snippet.tex").write_text(s)

# ---- audit table (two columns wide)
s = (P / "audit_extra/audit_table.tex").read_text()
s = s.replace("\\begin{table}[t]", "\\begin{table*}[tb]").replace("\\end{table}", "\\end{table*}")
s = s.replace("Language & $n$ & T & Gold & Res. & $n$ & T & Gold & Res. & id / res.",
              "Language & $n$ & Transcr. & Gold & Res. & $n$ & Transcr. & Gold & Res. & id / res.")
s = s.replace("\\textbf{T}:", "\\textbf{Transcr.}:").replace("4892", "4,892").replace("ST2027", "this task's")
(OUT / "audit_table.tex").write_text(s)


def caption_above(t):
    ci = t.index("\\caption{"); li = t.index("\\label{", ci); le = t.index("}", li) + 1
    cap = t[ci:le]; t = t[:ci] + t[le:]
    k = t.index("\\centering") + len("\\centering")
    if t[k:k + 6] in ("\\small", "\\footn"):
        k = t.index("\n", k)
    return t[:k] + "\n" + cap + "\\vspace{2pt}" + t[k:]


def smallcaps(m):
    body = re.sub(r"(?<![\\A-Za-z0-9])([0-9]*[A-Z][A-Z0-9]+)(?![a-z,])", lambda g: "\\textsc{" + g.group(1).lower() + "}", m.group(1))
    return "{" + body + "}"


for name in ("examples", "significance_table", "error_table", "audit_table"):
    t = (OUT / f"{name}.tex").read_text()
    if name == "examples":
        # Leipzig style: object language in italics, grammatical labels in small capitals, glosses in roman
        t = re.sub(r"\\gtag(\{(?:[^{}]|\{[^{}]*\})*\})", lambda m: smallcaps(re.match(r"\{(.*)\}$", m.group(1), re.S)), t)
        t = re.sub(r"\\multicolumn\{2\}\{@\{\}l\}\{\\textit\{([^}]*)\}: (.*)\}\\\\", r"\\multicolumn{2}{@{}l}{\1: \\textit{\2}}\\\\", t)
    (OUT / f"{name}.tex").write_text(caption_above(t).replace("\\begin{table*}[tb]", "\\begin{table*}[t]"))
t = (P / "robustness_extra/exp2_table.tex").read_text().replace("\\begin{table}[t]", "\\begin{table}[!htbp]")
t = t.replace("of the Core hybrid", "of Core")
(OUT / "annotator_table.tex").write_text(caption_above(t))
print("patched")
