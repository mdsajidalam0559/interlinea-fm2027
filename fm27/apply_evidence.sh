#!/usr/bin/env bash
# After the llm-evidence kernel (rule: fm27/tuning/EVIDENCE_RULE.md, amended before any run):
#   1. fetch its outputs into preds/;
#   2. python fm27/episodes.py eval -> results/episodes.json (the rule's decision is computed there, on Amis episodes);
#   3. merge the C1 test outputs (only the prompts that changed) over the submitted LLM run -> preds/llm_test_c1_b4.jsonl,
#      and build the C1 hybrid -> preds/hybrid_test_c1.jsonl (always, so that the C1 test run exists for the appendix);
#   4. only if adopt_C1: build submissions/v8_main (existing_set must equal v7_main's byte for byte).
# Test scores are never used.
#   fm27/apply_evidence.sh <kaggle account that ran the kernel>
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi
ACC=${1:?usage: fm27/apply_evidence.sh <kaggle account>}
export FM27_DEV_DRAFT=preds/pg_zs_dev.jsonl   # the dev draft of the same decoding (build_submission.sh)
T=$(mktemp -d)
./kaggle/kgx "$ACC" kernels output "$ACC/fm27-llm-evidence" -p "$T" 2>&1 | grep -vi token | tail -1
for f in episodes_llm_C0.jsonl episodes_llm_C1.jsonl episodes_llm_C2.jsonl llm_test_hints_b4.jsonl; do
  [ -s "$T/$f" ] || { echo "missing kernel output $f (see $T)"; exit 1; }
  cp "$T/$f" preds/
done

python fm27/episodes.py eval | tail -5

python - <<'EOF'
import json
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
base = load("preds/llm_test_clean2_b4.jsonl")
hint = {(x["lang"], x["id"]): x for x in load("preds/llm_test_hints_b4.jsonl")}
keys = {(x["lang"], x["id"]) for x in base}
assert set(hint) <= keys, "hinted rows not in the submitted LLM run"
out = [hint.get((x["lang"], x["id"]), x) for x in base]
with open("preds/llm_test_c1_b4.jsonl", "w", encoding="utf-8") as f:
    for x in out:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
from collections import Counter
print("C1 test rows replaced:", len(hint), dict(Counter(k[0] for k in hint)), "of", len(base))
EOF
python fm27/hybrid.py --core preds/v7_main_core_core_test.jsonl --llm preds/llm_test_c1_b4.jsonl --out preds/hybrid_test_c1.jsonl

ADOPT=$(python -c "import json; print(json.load(open('results/episodes.json')).get('adopt_C1', False))")
echo "adopt_C1 = $ADOPT"
if [ "$ADOPT" = "True" ]; then
  bash fm27/build_submission.sh v8_main preds/pg_zs_b4_test.jsonl preds/hybrid_test_c1.jsonl v7 ami,tsu,eve,ckb
  cmp submissions/v8_main/existing_set_test.csv submissions/v7_main/existing_set_test.csv \
    && echo "existing_set identical to v7_main"
  echo "next: switch the main run to v8_main in fm27/make_codabench.sh, rebuild the ZIPs, update MANIFEST/TEST_PREDICTIONS/paper"
else
  echo "C1 not adopted: main run unchanged (v7_main); report results/episodes.json in the appendix"
fi
