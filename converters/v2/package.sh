#!/usr/bin/env bash
# Stage data_v2 as the private Kaggle dataset openjev-data-v2 (flat: every file name is unique,
# so --train '<ds>/*.train.jsonl' and --source-weights '<ds>/weights.json' work as on disk with
# data_v2/*/*.train.jsonl). raw/ downloads are never uploaded.
#   converters/v2/package.sh            stage into build/kaggle_data_v2
#   PUSH=1 converters/v2/package.sh     stage + create (or version) the dataset
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${KAGGLE_OWNER:=${KAGGLE_USERNAME:-}}"   # dataset owner (the account that pushes)
[ -n "$KAGGLE_OWNER" ] || { echo "set KAGGLE_OWNER=<your Kaggle user>" >&2; exit 1; }
OUT=build/kaggle_data_v2
rm -rf "$OUT"; mkdir -p "$OUT"
for src in decisionbench openjev_hf tool_calling ours_rerendered synthetic public_reasoning; do
  cp data_v2/$src/*.jsonl "$OUT/"
  cp data_v2/$src/build_report.json "$OUT/$src.build_report.json"
done
cp data_v2/manifest.json data_v2/weights.json data_v2/MIX.md data_v2/v2_mix.valmix.jsonl "$OUT/"
cp data_v2/ours_rerendered/label_descriptions.json "$OUT/"
(cd data_v2/synthetic && zip -qr "../../$OUT/synthetic_seeds.zip" seeds)
cat > "$OUT/dataset-metadata.json" <<JSON
{"title": "openjev-data-v2", "id": "$KAGGLE_OWNER/openjev-data-v2", "licenses": [{"name": "other"}],
 "subtitle": "OpenJev dataset v2 (Jev request/answer format) for SFT-2",
 "description": "See MIX.md and manifest.json. DecisionBench 70/30 task-stratified split (seed 20261126): decisionbench.heldout*.jsonl is never trained on; scores on it are in-family (DecisionBench train split used). Each source keeps its own licence (manifest.json)."}
JSON
du -sh "$OUT"; ls "$OUT" | wc -l
if [ "${PUSH:-0}" = 1 ]; then
  K=.venv/bin/kaggle
  if $K datasets status "$KAGGLE_OWNER/openjev-data-v2" >/dev/null 2>&1; then
    $K datasets version -p "$OUT" -m "${MSG:-update}"
  else
    $K datasets create -p "$OUT"
  fi
fi
