#!/usr/bin/env bash
# Upload the staged files (private). Run build.sh first.
# SKIP_DATASET=1 skips the dataset version: use it for an Optuna round where only
# trials.json changed (build.sh bakes the trials into the kernel's entry.py). Code
# changes (bench_trials.py, train_prism.py, openjev/) still need a dataset version.
set -euo pipefail
cd "$(dirname "$0")/../.."
K=.venv/bin/kaggle; OUT=${BUILD_OUT:-build/kaggle_prism}   # BUILD_OUT as for build.sh
: "${KAGGLE_OWNER:=${OWNER:-${KAGGLE_USERNAME:-}}}"   # OWNER=<user>: push to that account (its KAGGLE_CONFIG_DIR / token)
[ -n "$KAGGLE_OWNER" ] || { echo "set KAGGLE_OWNER=<your Kaggle user>" >&2; exit 1; }
# An hf-source kernel (build.sh DATA_SOURCE=hf wrote $OUT/hf_manifest.json): refuse to push unless every pinned revision
# resolves on Hugging Face and the bucket checkpoint files exist. The token goes through the env only, never printed.
if [ -f "$OUT/hf_manifest.json" ]; then
  [ -n "${HF_TOKEN:-}" ] || { echo "hf-source kernel: set HF_TOKEN in your environment (read access to the pinned repos); not pushing" >&2; exit 1; }
  .venv/bin/python -I tools/hf_preflight.py "$OUT/hf_manifest.json" \
    || { echo "hf-source kernel: pinned inputs missing on Hugging Face; not pushing" >&2; exit 1; }
fi
if [ "${SKIP_DATASET:-0}" != 1 ]; then
  if $K datasets status "$KAGGLE_OWNER/${DS_SLUG:-openjev-prism-data}" >/dev/null 2>&1; then
    $K datasets version -p "$OUT/dataset" -m "update" --dir-mode zip
  else
    $K datasets create -p "$OUT/dataset" --dir-mode zip
  fi
  echo "Wait until the dataset is ready, then:"
fi
if [ -d "$OUT/eda" ]; then echo "  $K kernels push -p $OUT/eda && $K kernels push -p $OUT/train"; else echo "  $K kernels push -p $OUT/train"; fi
echo "  (staged kernel: $(head -c 120 "$OUT/train/kernel-metadata.json" | sed -n 's/.*"id": "\([^"]*\)".*/\1/p'))"
