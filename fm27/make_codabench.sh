#!/usr/bin/env bash
# Codabench upload files: one ZIP per (run, track), holding only predictions.csv (the organisers' format,
# README "How to submit your predictions"). -> submissions/codabench/<track>/<n>_<run>.zip
# The order is the upload order: the main run first in each track.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=submissions/codabench
rm -rf "$OUT/existing_set" "$OUT/new_set"   # keeps MANIFEST.md
declare -A RUNS=(
  [existing_set]="v9_main v6_main_core"
  [new_set]="v9_main v8_main v7_main_core v6_contrastive_llm v7_contrastive_think v7_main"
)
for track in existing_set new_set; do
  mkdir -p "$OUT/$track"
  n=1
  for run in ${RUNS[$track]}; do
    tmp=$(mktemp -d)
    cp "submissions/$run/${track}_test.csv" "$tmp/predictions.csv"
    touch -d "2026-12-04 00:00:00" "$tmp/predictions.csv"
    (cd "$tmp" && zip -q -X -D "predictions.zip" predictions.csv)
    mv "$tmp/predictions.zip" "$OUT/$track/${n}_${run}.zip"
    rm -rf "$tmp"
    # check: the archive holds exactly predictions.csv, byte-identical to the submitted CSV
    [ "$(unzip -Z1 "$OUT/$track/${n}_${run}.zip")" = "predictions.csv" ]
    unzip -p "$OUT/$track/${n}_${run}.zip" predictions.csv | cmp -s - "submissions/$run/${track}_test.csv"
    echo "$OUT/$track/${n}_${run}.zip  <- submissions/$run/${track}_test.csv"
    n=$((n + 1))
  done
done
