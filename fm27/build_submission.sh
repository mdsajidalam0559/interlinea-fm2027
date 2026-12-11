#!/usr/bin/env bash
# Build a validated submission in one command.
#   fm27/build_submission.sh <name> <draft_test.jsonl> [llm_test.jsonl] [preset, default uniform] [llm_langs]
# - core system: morph_compose --preset (default uniform) on the PolyGloss draft. The convention fit needs the dev draft
#   of the same decoding: FM27_DEV_DRAFT=<dev draft> (default: <draft_test> with _test -> _dev; missing = error)
# - FM27_TEMPLATES=<dir with existing_set/ and new_set/ blank test CSVs> (default external/ST2027/data/phase_3)
# - optional LLM sentence-mode predictions layered on top for llm_langs (default ami,tsu,eve,ckb); rows the LLM file
#   lacks keep the core prediction
# - writes submissions/<name>/{existing,new}_set_test.csv via make_submission.py (hygiene + validation)
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi
NAME=$1; DRAFT=$2; LLM=${3:-}; PRESET=${4:-uniform}; LLM_LANGS=${5:-ami,tsu,eve,ckb}
DEVDRAFT=${FM27_DEV_DRAFT:-${DRAFT/_test/_dev}}
export FM27_DEV_DRAFT=$DEVDRAFT
TPL=()
if [ -n "${FM27_TEMPLATES:-}" ]; then TPL=(--templates "$FM27_TEMPLATES"); fi
[ -f "$DEVDRAFT" ] || { echo "missing matching dev draft $DEVDRAFT"; exit 1; }
CORE=preds/${NAME}_core_test.jsonl
python fm27/morph_compose.py --split test --draft "$DRAFT" --preset "$PRESET" --out "$CORE" | tail -1
if [ -n "$LLM" ]; then
  python fm27/make_submission.py --preds "$CORE" "$LLM" --langs "all;$LLM_LANGS" --name "$NAME" "${TPL[@]}"
else
  python fm27/make_submission.py --preds "$CORE" --name "$NAME" "${TPL[@]}"
fi
python - "$NAME" <<'EOF'
import csv, sys, collections
name = sys.argv[1]
for t in ("existing", "new"):
    rows = list(csv.DictReader(open(f"submissions/{name}/{t}_set_test.csv", encoding="utf-8")))
    c = collections.Counter(r["language"] for r in rows)
    q = collections.Counter(r["language"] for r in rows if "???" in r["glosses"])
    print(t, {k: f"{v} rows, {q[k]} with ???" for k, v in c.items()})
EOF
echo "built submissions/$NAME"
