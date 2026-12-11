# System summary for the organisers' form (Findings article; 5–10 sentences requested)

Main submission: `v9_main` in both tracks (`submissions/codabench/*/1_v9_main.zip`; its existing_set file is identical to `v8_main`'s and `v7_main`'s; in new_set it is `v8_main` with format repair of malformed LLM outputs, `fm27/tuning/REPAIR_RULE.md`).

---

Team Interlinea corrects the glosses of the released PolyGloss ByT5 model (interleaved checkpoint, used off the shelf
with beam search) with Core, a training-free layer built from the glossed sentences that share the test set's
source. Core works word by word: a gated word lexicon replaces the draft gloss of attested words, morpheme-level
transfer replaces the glosses of known segments, and a tag mapping learned by aligning the draft with the reference
glosses renames tags to the annotator's conventions. Its settings follow one rule, depending only on whether a
language has a same-source training split; for Hokkaido Ainu, transfer is switched off, chosen on
development data by a rule fixed in advance. In the new_set track, words in Amis, Tsou, Even and Mukri Kurdish that are not
attested in the reference sentences are glossed instead by an open-weight LLM (Qwen3-32B, 4-bit AWQ, greedy
decoding), prompted with a convention card, all reference sentences, similar GlossLM sentences, the lexicon's
glosses, public dictionary entries, candidate analyses of unattested words built from attested affixes and stems,
the translation and the PolyGloss draft; a malformed LLM output is retried once and otherwise filled with the draft's
gloss. Labelled data: the SIGMORPHON 2023
training files of Gitksan, Lezgi, Natugu and Nyangbo, the shared task's Japhug training file, the GlossLM rows of
the ten languages and the shared task's development sets; we used no Ainu training split and not the PolyGloss
corpus. Non-glossed data: headword–gloss pairs from public dictionaries, and generic convention cards drafted from
public grammars with the help of a closed commercial LLM, which produced no test prediction. No model was trained
or fine-tuned, and at inference no test input beyond the sentence being glossed is used. On development data, Core
alone lowers leave-one-out MER from 0.173 (PolyGloss) to 0.117 (existing_set) and from 0.651 to 0.449 (new_set);
the hybrid can only be scored on held-out halves of the Amis and Tsou stories, where it beats Core (blocked halves:
Amis 0.443 against 0.492, Tsou 0.499 against 0.566). The candidate analyses were added by a rule fixed before
their run, on episodes with two Amis reference sentences, where they lowered the hybrid's MER from 0.512 to 0.486;
a second check on the held-out halves agreed (Amis blocked 0.443 to 0.432), though the gain rests on few sentences.
For the optional surprise track (Sakha, Shughni) we applied the same new_set system unchanged, with generic language
cards drafted from published grammatical descriptions.

---

Short version (as submitted in the organisers' form, 11 Dec):

Team Interlinea corrects the output of the released PolyGloss ByT5 model (interleaved checkpoint, off the shelf, beam
search) with Core, a training-free layer built from glossed sentences of the test set's source: a gated word lexicon,
morpheme-level gloss transfer, and a learned mapping of tags to the annotator's conventions, configured by one rule that
depends only on whether a language has a same-source training split (plus one pre-registered adjustment for Ainu). In
the new_set track, words of Amis, Tsou, Even
and Mukri Kurdish that do not occur in the reference sentences are glossed by an open-weight LLM (Qwen3-32B, 4-bit
AWQ), prompted with a language card, the reference sentences, lexicon and dictionary evidence, candidate analyses of
unseen words, the translation and the PolyGloss draft. Labelled data: SIGMORPHON 2023 training files, the shared task's
Japhug training file and development sets, and GlossLM; no model was trained or fine-tuned. Language cards were drafted from
public grammars with a closed LLM, which produced no predictions. On development data, Core lowers leave-one-out MER
from 0.173 to 0.117 (existing_set) and from 0.651 to 0.449 (new_set). The surprise track (Sakha, Shughni) uses the same
new_set system unchanged.
