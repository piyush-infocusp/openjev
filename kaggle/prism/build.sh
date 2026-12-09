#!/usr/bin/env bash
# Stage the Kaggle dataset and the two kernels (EDA notebook + Prism training).
# Nothing is uploaded here. Upload with:  ./build.sh && ./push.sh
#
# PROFILE=optuna ./build.sh  stages the speed-trial kernel instead (id openjev-prism-optuna):
# PROFILE (and TRIAL_SECONDS, default 50) and kaggle/prism/trials.json (from tools/optuna_loop.py propose) are baked into the
# staged entry.py, so a new round only needs a kernel push, not a new dataset version.
# trials.json is also put into openjev_src.zip as a fallback.
# Training PROFILEs are run ids of runs/registry.yaml (docs/VERSIONING.md); `tools/registry.py build <id>` sets every
# variable below from the registry. Legacy names (full_sft, sft_cont, sft3, sft_v2, rl_graded, ...) still resolve.
# Final run (docs/FINAL_RUN_PLAN.md), each with DDP=1 (2xT4 torchrun, OJ-062):
#   PROFILE=smoke    DDP=1 ./build.sh   pre-flight, kernel openjev-prism-smoke
#   PROFILE=sft-d1-01 DDP=1 ./build.sh   (legacy full_sft) session 1 (SFT 2,200 steps), kernel openjev-prism-sft
#   PROFILE=rl-d1-01 DDP=1 ./build.sh    (legacy full_rl) session 2 (RL 1,000 steps), kernel openjev-prism-rl; it
#                                       attaches the openjev-prism-sft output (SFT best/)
#   SESSION_MINUTES=620 (default) is baked: each stage gets --max-minutes = this minus the time used.
#   After a killed session: EXTRA_KERNEL_SOURCES=<user>/<killed kernel> (comma list) attaches its
#   output; KERNEL_ID=<id> pushes under another id if Kaggle does not let a kernel attach its own output.
# PROFILE=optuna_length ./build.sh  stages the length-curriculum bench (id openjev-prism-length) from
# kaggle/prism/trials.json (propose on runs/length/space.yaml) + runs/length/stage_streams.json.
# PROFILE=speedcheck DDP=1 BUILD_OUT=build/kaggle_speedcheck ./build.sh  stages the real-data speed
# check (id openjev-prism-speedcheck; tools/speedcheck.py and train_prism.py baked into entry.py,
# so SKIP_DATASET is fine if the dataset's openjev/ matches; docs/speed/REALDATA_SPEEDCHECK.md).
# BACKEND_IMPL=unsloth (issue #6) with a training PROFILE: train_prism --backend-impl unsloth, and the
# kernel installs unsloth 2026.11.9 + transformers 5.17.0 (optuna / validate kernels do that by
# themselves when a trial / config has backend_impl unsloth).
# TOKEN_BUDGET=N (sft-d2-02; registry hyperparams.token_budget): train_prism --token-budget N instead of --max-tokens-per-micro 12288.
# PROFILE=sft_v2_probe DDP=1 KAGGLE_OWNER=u ./build.sh  memory probe (kernel openjev-sft-v2-probe; PROBE_BS=2 for mb 2;
#   PROBE_MAX_TOKENS=N for another --max-tokens-per-micro).
# KAGGLE_OWNER (required, no default; OWNER=<user> is the short form) = the Kaggle account that owns the kernels and datasets:
#   kernel id <owner>/<slug> and every attached dataset / kernel source is rewritten to that owner. The owner needs its own
#   private copies of openjev-prism-data, openjev-data-v2, openjev-data-d2-02 (same slugs) and, for INIT_FROM_DATASET, of the
#   checkpoint dataset (runs/registry.yaml, sft-d2-02 accounts_alt; .claude/skills/reproduce/SKILL.md).
# INIT_FROM_DATASET=<slug> (sft-d2-02, rl-d2-01): attach <owner>/<slug> as a dataset instead of the kernel output
#   <owner>/openjev-prism-sft-v2 (kernel_sources). entry.py is unchanged: it globs /kaggle/input/**/out/sft_v2/best/heads.pt,
#   so the dataset must hold out/sft_v2/best/... (e.g. openjev-sft-d2-01-ckpt). Unset = the default staging, byte for byte.
# DATA_SOURCE=hf (the DEFAULT; DATA_SOURCE=kaggle is the explicit opt-in for the staging above, byte for byte, needed for
#   profiles that are not registry runs with hf_inputs: optuna*, speedcheck, smoke, old runs): Hugging Face is the default
#   source of training inputs. The kernel then attaches only $KAGGLE_OWNER/openjev-prism-data (the code zip; the staged dataset holds just
#   openjev_src.zip) and no other dataset / kernel (EXTRA_*_SOURCES and INIT_FROM_DATASET are ignored). A manifest from
#   `tools/registry.py hf-manifest <run>` (pinned commit shas, bucket sha256 tables; runs/registry.yaml) and
#   kaggle/prism/hf_inputs.py are baked into entry.py: at start it reads the Kaggle secret HF_TOKEN and downloads the data
#   repos and the parent checkpoint into the /kaggle/input-like layout entry.py globs; no EDA kernel is staged.
#   Needs PROFILE (a run id with hf_inputs in the registry). The kernel stops at start, with a clear message, when the
#   Kaggle secret HF_TOKEN is missing (no fallback to Kaggle inputs). push.sh checks the pins on HF before it pushes.
#   Example: OWNER=<your Kaggle user> DATA_SOURCE=hf PROFILE=sft-d2-02 ./build.sh
# PROFILE=sft-d2-01 DDP=1 ./build.sh   (legacy sft_v2) SFT-2 on dataset v2 (kernel openjev-prism-sft-v2): attaches
#   openjev-data-v2 + openjev-sft1cont-ckpts, bakes train_prism.py and tools/eval_v2.py into entry.py
#   (so SKIP_DATASET=1 ./push.sh is enough when openjev/ in the dataset zip is unchanged).
# PROFILE=rl-d2-01 (legacy rl_graded) DDP=1 BUILD_OUT=build/kaggle_rl_graded EXTRA_DATASET_SOURCES= ./build.sh   RL (exact, graded reward) from the
#   SFT-2 best (kernel openjev-rl-graded; attaches the openjev-prism-sft-v2 output and openjev-data-v2).
# PROFILE=optuna_validate ./build.sh  stages a quality checkpoint (id openjev-prism-validate) from
# kaggle/prism/validate.json (tools/optuna_loop.py validate-plan).
# Round 3+: runs/optuna/trial_stream.json and val_set.json (optuna_loop.py freeze) go into the zip,
# so the dataset must be pushed again after a freeze (and after any code change).
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${KAGGLE_OWNER:=${OWNER:-${KAGGLE_USERNAME:-}}}"   # kernel / dataset owner (no default; OWNER= is the short form, KAGGLE_USERNAME the old name)
[ -n "$KAGGLE_OWNER" ] || { echo "set KAGGLE_OWNER=<your Kaggle user>" >&2; exit 1; }
DS=${DS_SLUG:-openjev-prism-data}   # DS_SLUG=<slug>: stage the code+data dataset under another slug (Optuna r12: never version the one a live run attaches)
DATA_SOURCE=${DATA_SOURCE:-hf}   # Hugging Face is the default source of training inputs; DATA_SOURCE=kaggle opts back in
case "$DATA_SOURCE" in kaggle|hf) ;; *) echo "DATA_SOURCE=$DATA_SOURCE: use kaggle or hf" >&2; exit 1;; esac
if [ "$DATA_SOURCE" = hf ]; then
  [ -n "${PROFILE:-}" ] || { echo "DATA_SOURCE=hf needs PROFILE=<run id>" >&2; exit 1; }
  PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
fi
DATA_DIR=${DATA_DIR:-data}   # data v1 jsonl dir (tests point it at a tiny stub)
# Run ids (runs/registry.yaml, docs/VERSIONING.md). Legacy profile names resolve to their run id here and in
# entry.py (PROFILE_ALIASES); keep the two maps in sync (tests/test_registry.py checks it).
case "${PROFILE:-}" in
  full_sft) PROFILE=sft-d1-01 ;;
  sft_hf) PROFILE=sft-d1-02 ;;
  full_rl) PROFILE=rl-d1-01 ;;
  sft_cont|sft1_cont) PROFILE=sft-d1-03 ;;
  sft3) PROFILE=sft-d1-04 ;;
  sft_v2) PROFILE=sft-d2-01 ;;
  sft_v2_probe) PROFILE=probe-d2-01 ;;
  rl_graded) PROFILE=rl-d2-01 ;;
esac
OUT=${BUILD_OUT:-build/kaggle_prism}   # BUILD_OUT=... stages elsewhere (another kernel is staged here)
rm -rf "$OUT"; mkdir -p "$OUT/dataset" "$OUT/eda" "$OUT/train"

# 1. Dataset: every split as its own jsonl file + the code as one zip.
if [ "$DATA_SOURCE" = kaggle ]; then cp "$DATA_DIR"/*.{train,val,test}.jsonl "$DATA_DIR/STATS.md" "$OUT/dataset/"; fi
(zip -qr "$OUT/dataset/openjev_src.zip" openjev train_prism.py bench_trials.py eval_prism.py -x '*__pycache__*')
TRIALS=${TRIALS:-kaggle/prism/trials.json}   # TRIALS=... overrides (e.g. a length round)
VALIDATE=kaggle/prism/validate.json
if [ -f "$TRIALS" ]; then zip -qj "$OUT/dataset/openjev_src.zip" "$TRIALS"; fi
# Round 3+: the frozen trial stream and val set (tools/optuna_loop.py freeze; record ids only).
for f in runs/optuna/trial_stream.json runs/optuna/val_set.json runs/optuna/packed_layout.json \
         runs/length/stage_streams.json runs/optuna/bench_lengths.json; do
  if [ -f "$f" ]; then zip -qj "$OUT/dataset/openjev_src.zip" "$f"; fi
done
cat > "$OUT/dataset/dataset-metadata.json" <<JSON
{"title": "$DS", "id": "$KAGGLE_OWNER/$DS", "licenses": [{"name": "other"}],
 "subtitle": "OpenJev decision tasks in the Jev request/answer format",
 "description": "Converted from public HF datasets (banking77, clinc150, diplomacy, helpsteer3, lichess puzzles, pokerbench, prm800k, support tickets). Each source keeps its own license. See STATS.md."}
JSON

# 2. EDA notebook kernel (needs the d1 jsonl in the dataset: not staged for DATA_SOURCE=hf).
if [ "$DATA_SOURCE" = hf ]; then rmdir "$OUT/eda"; else
cp notebooks/explore_data.ipynb "$OUT/eda/"
cat > "$OUT/eda/kernel-metadata.json" <<JSON
{"id": "$KAGGLE_OWNER/openjev-prism-eda", "title": "openjev-prism-eda",
 "code_file": "explore_data.ipynb", "language": "python", "kernel_type": "notebook",
 "is_private": true, "enable_gpu": false, "enable_internet": false,
 "dataset_sources": ["$KAGGLE_OWNER/$DS"], "competition_sources": [], "kernel_sources": [], "model_sources": []}
JSON
fi

# 3. Training kernel (GPU). With PROFILE set, bake it (and the trials) into entry.py.
KERNEL=openjev-prism-train
if [ -n "${PROFILE:-}" ]; then
  [ "$PROFILE" = optuna ] && KERNEL=openjev-prism-optuna
  [ "$PROFILE" = optuna_length ] && KERNEL=openjev-prism-length
  [ "$PROFILE" = optuna_validate ] && KERNEL=openjev-prism-validate
  [ "$PROFILE" = smoke ] && KERNEL=openjev-prism-smoke
  [ "$PROFILE" = speedcheck ] && KERNEL=openjev-prism-speedcheck
  # kernel slug per run id: the existing Kaggle kernels keep their slugs (never renamed); a new run id gets openjev-<id>
  case "$PROFILE" in
    sft-d1-01) KERNEL=openjev-prism-sft ;;
    sft-d1-02) KERNEL=openjev-prism-sft-hf ;;
    rl-d1-01) KERNEL=openjev-prism-rl ;;
    sft-d1-03) KERNEL=openjev-prism-sft1-cont ;;
    sft-d1-04) KERNEL=openjev-prism-sft3 ;;
    sft-d2-01) KERNEL=openjev-prism-sft-v2 ;;
    probe-d2-01) KERNEL=openjev-sft-v2-probe ;;
    rl-d2-01) KERNEL=openjev-rl-graded ;;
    sft-d[0-9]*|rl-d[0-9]*|probe-d[0-9]*) KERNEL=openjev-$PROFILE ;;
  esac
  case "$PROFILE" in short|full) echo "PROFILE=$PROFILE was replaced by smoke|full_sft|full_rl" >&2; exit 1;; esac
  case "$PROFILE" in optuna|optuna_length) [ -f "$TRIALS" ] || { echo "no $TRIALS: run tools/optuna_loop.py propose" >&2; exit 1; };; esac
  [ "$PROFILE" = optuna_validate ] && [ ! -f "$VALIDATE" ] && { echo "no $VALIDATE: run tools/optuna_loop.py validate-plan" >&2; exit 1; }
  HF_MANIFEST_FILE=
  if [ "$DATA_SOURCE" = hf ]; then
    HF_MANIFEST_FILE="$OUT/hf_manifest.json"   # outside dataset/ eda/ train/: never pushed
    "$PY" tools/registry.py hf-manifest "$PROFILE" > "$HF_MANIFEST_FILE" \
      || { echo "PROFILE=$PROFILE has no Hugging Face inputs (hf_inputs in runs/registry.yaml); DATA_SOURCE=kaggle stages it the old way" >&2; exit 1; }
  fi
  python3 - "$PROFILE" "$TRIALS" kaggle/prism/entry.py "$VALIDATE" "$HF_MANIFEST_FILE" > "$OUT/train/entry.py" <<'PY'
import os, sys
profile, trials, entry, validate, hf_manifest = sys.argv[1:]
print(f"import os; os.environ.setdefault('PROFILE', {profile!r})")
for v in ("TRIAL_SECONDS", "DDP", "SYNC_MODE", "SYNC_EVERY", "SESSION_MINUTES",
          "ALLOW_UNFINISHED_SFT", "SPEEDCHECK_ARMS", "BACKEND_IMPL", "PROBE_BS",
          "PROBE_MAX_TOKENS", "SMOKE_STEPS", "TOKEN_BUDGET"):   # DDP*: OJ-062; BACKEND_IMPL: issue #6
    if os.environ.get(v):
        print(f"os.environ.setdefault({v!r}, {os.environ[v]!r})")
if hf_manifest:   # DATA_SOURCE=hf: download the inputs from Hugging Face before the body runs (kaggle/prism/hf_inputs.py)
    print(f"HF_MANIFEST = {open(hf_manifest).read().strip()!r}")
    print(f"HF_INPUTS_PY = {open('kaggle/prism/hf_inputs.py').read()!r}")
    print("exec(compile(HF_INPUTS_PY, 'hf_inputs.py', 'exec'), {'__name__': 'hf_inputs', 'HF_MANIFEST': HF_MANIFEST})")
if profile in ("optuna", "optuna_length"):
    print(f"OPTUNA_TRIALS = {open(trials).read()!r}")
if profile == "optuna_validate":
    print(f"OPTUNA_VALIDATE = {open(validate).read()!r}")
if profile in ("sft-d2-01", "probe-d2-01", "rl-d2-01", "sft-d2-02"):   # --source-weights and tools/eval_v2.py are newer than the dataset zip
    print(f"TRAIN_PRISM_PY = {open('train_prism.py').read()!r}")
    print(f"EVAL_V2_PY = {open('tools/eval_v2.py').read()!r}")
if profile == "speedcheck":   # newer than the dataset zip: written over it at kernel start
    print(f"SPEEDCHECK_PY = {open('tools/speedcheck.py').read()!r}")
    print(f"TRAIN_PRISM_PY = {open('train_prism.py').read()!r}")
print(open(entry).read())
PY
else
  for v in DDP SYNC_MODE SYNC_EVERY SESSION_MINUTES; do
    [ -n "${!v:-}" ] && { echo "$v is baked only with PROFILE set (PROFILE=smoke|full_sft|full_rl $v=... ./build.sh)" >&2; exit 1; }
  done
  cp kaggle/prism/entry.py "$OUT/train/"
fi
KERNEL=${KERNEL_ID:-$KERNEL}   # KERNEL_ID=... overrides (a resumed session under a new id)
# Earlier kernel outputs to attach: full_rl reads the SFT best/; EXTRA_KERNEL_SOURCES resumes a kill.
KSRC=()
[ "${PROFILE:-}" = rl-d1-01 ] && KSRC+=("$KAGGLE_OWNER/openjev-prism-sft")
INIT_FROM_DATASET=${INIT_FROM_DATASET:-}   # unset is fine under set -u; see the header
if [ -z "$INIT_FROM_DATASET" ]; then
  [ "${PROFILE:-}" = rl-d2-01 ] && KSRC+=("$KAGGLE_OWNER/openjev-prism-sft-v2")   # its out/sft_v2/best is --init
  [ "${PROFILE:-}" = sft-d2-02 ] && KSRC+=("$KAGGLE_OWNER/openjev-prism-sft-v2")   # its out/sft_v2/best is --init
fi
[ "${PROFILE:-}" = sft-d1-04 ] && KSRC+=("$KAGGLE_OWNER/openjev-prism-sft1-cont")   # its out/sft2/best is --init
IFS=',' read -ra EXTRA <<< "${EXTRA_KERNEL_SOURCES:-}"
for k in "${EXTRA[@]}"; do [ -n "$k" ] && KSRC+=("$k"); done
if [ "$DATA_SOURCE" = hf ]; then KSRC=(); fi   # no kernel sources: the checkpoint comes from the HF bucket
KSRC_JSON=$(printf '%s\n' "${KSRC[@]}" | python3 -c 'import json,sys; print(json.dumps(list(dict.fromkeys(l.strip() for l in sys.stdin if l.strip()))))')
EXTRA_DATASET_SOURCES=${EXTRA_DATASET_SOURCES:-}   # optional; unset is fine under set -u
# sft_v2: dataset v2 (data_v2/, packed flat by converters/v2/package.sh) + the SFT-1-cont best/ (init)
case "${PROFILE:-}" in rl-d2-01) EXTRA_DATASET_SOURCES="$KAGGLE_OWNER/openjev-data-v2${EXTRA_DATASET_SOURCES:+,$EXTRA_DATASET_SOURCES}" ;; esac
# sft-d1-03 starts from the SFT-1 checkpoint dataset (it was EXTRA_DATASET_SOURCES=<owner>/openjev-sft1-ckpts by hand)
case "${PROFILE:-}" in sft-d1-03) EXTRA_DATASET_SOURCES="$KAGGLE_OWNER/openjev-sft1-ckpts${EXTRA_DATASET_SOURCES:+,$EXTRA_DATASET_SOURCES}" ;; esac
case "${PROFILE:-}" in sft-d2-01|probe-d2-01) EXTRA_DATASET_SOURCES="$KAGGLE_OWNER/openjev-data-v2,$KAGGLE_OWNER/openjev-sft1cont-ckpts${EXTRA_DATASET_SOURCES:+,$EXTRA_DATASET_SOURCES}" ;; esac
# sft-d2-02: d2 (weights.json, heldout, when2call.test) + its own tool-calling files; no d1-cont checkpoints
case "${PROFILE:-}" in sft-d2-02) EXTRA_DATASET_SOURCES="$KAGGLE_OWNER/openjev-data-v2,$KAGGLE_OWNER/openjev-data-d2-02${EXTRA_DATASET_SOURCES:+,$EXTRA_DATASET_SOURCES}" ;; esac
# INIT_FROM_DATASET: the sft-d2-01 best/ comes as a dataset (out/sft_v2/best/...) instead of a kernel output
case "${PROFILE:-}" in rl-d2-01|sft-d2-02) [ -n "$INIT_FROM_DATASET" ] && EXTRA_DATASET_SOURCES="${EXTRA_DATASET_SOURCES:+$EXTRA_DATASET_SOURCES,}$KAGGLE_OWNER/$INIT_FROM_DATASET" ;; esac
if [ "$DATA_SOURCE" = hf ]; then EXTRA_DATASET_SOURCES=; fi   # code only; data and checkpoint come from Hugging Face
DSRC=$(printf '%s\n' "$KAGGLE_OWNER/$DS" ${EXTRA_DATASET_SOURCES//,/ } | python3 -c 'import json,sys; print(json.dumps(list(dict.fromkeys(l.strip() for l in sys.stdin if l.strip()))))')   # EXTRA_DATASET_SOURCES=u/ds1,u/ds2 (sft_cont: <owner>/openjev-sft1-ckpts)
cat > "$OUT/train/kernel-metadata.json" <<JSON
{"id": "$KAGGLE_OWNER/$KERNEL", "title": "$KERNEL",
 "code_file": "entry.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": $DSRC, "competition_sources": [], "kernel_sources": $KSRC_JSON, "model_sources": []}
JSON
du -sh "$OUT"/*
