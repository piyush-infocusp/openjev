#!/usr/bin/env bash
# Stage the extra data of run sft-d2-02 as the private Kaggle dataset openjev-data-d2-02 (flat, new files only:
# the d2 files stay in openjev-data-v2, unchanged). Run converters/v2/mix_d2_02.py first.
#   converters/v2/package_d2_02.sh            stage into build/kaggle_data_d2_02
#   PUSH=1 converters/v2/package_d2_02.sh     stage + create (or version) the dataset
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${KAGGLE_OWNER:=${KAGGLE_USERNAME:-piyushsar}}"
OUT=build/kaggle_data_d2_02
rm -rf "$OUT"; mkdir -p "$OUT"
cp data_v2/tool_calling_cf/train.jsonl "$OUT/d2_02_cf_train.jsonl"
cp data_v2/tool_calling_cf/val.jsonl "$OUT/d2_02_cf_val.jsonl"
cp data_v2/tool_calling_extra/train.jsonl "$OUT/d2_02_extra_train.jsonl"
cp data_v2/tool_calling_extra/val.jsonl "$OUT/d2_02_extra_val.jsonl"
cp data_v2/tool_calling_extra/stats.json "$OUT/d2_02_extra_stats.json"
cp data_v2/tool_calling_cf/build_report.json "$OUT/d2_02_cf_build_report.json"
cp data_v2/tool_calling_extra/build_report.json "$OUT/d2_02_extra_build_report.json"
cp data_v2/d2_02/d2_02_dbweak_train.jsonl data_v2/d2_02/d2_02_valmix.jsonl data_v2/d2_02/weights_d2_02.json "$OUT/"
cat > "$OUT/dataset-metadata.json" <<JSON
{"title": "openjev-data-d2-02", "id": "$KAGGLE_OWNER/openjev-data-d2-02", "licenses": [{"name": "other"}],
 "subtitle": "OpenJev run sft-d2-02: tool-calling data on top of openjev-data-v2",
 "description": "tool_calling_cf, tool_calling_extra, DecisionBench weak-task replay rows, valmix and weights_d2_02.json (converters/v2/mix_d2_02.py). Used together with openjev-data-v2."}
JSON
du -sh "$OUT"; ls "$OUT"
if [ "${PUSH:-0}" = 1 ]; then
  K=.venv/bin/kaggle
  if $K datasets status "$KAGGLE_OWNER/openjev-data-d2-02" >/dev/null 2>&1; then
    $K datasets version -p "$OUT" -m "${MSG:-update}"
  else
    $K datasets create -p "$OUT"
  fi
fi
