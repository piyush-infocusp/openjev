#!/usr/bin/env bash
# One entry point for the whole OpenJev pipeline. See docs/REPRODUCE.md and .claude/skills/reproduce/SKILL.md.
#   ./reproduce.sh help
#   ./reproduce.sh all --dry-run        print every command, run nothing
# Credentials: Kaggle comes only from the caller's KAGGLE_API_TOKEN / KAGGLE_CONFIG_DIR, the Hugging Face
# token only from HF_TOKEN. This script never reads, prints or writes a token and never touches ~/.kaggle.
# Owners: your Kaggle account is KAGGLE_OWNER, your Hugging Face user is HF_OWNER (no defaults; a stage that needs
# one stops and says so). HF_DATA_OWNER (default psar) is the upstream owner of the public data you only read.
# Try it first, with no credentials: ./reproduce.sh smoke
set -euo pipefail
cd "$(dirname "$0")"

DRY=0; FORCE=0; ARGS=()
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --force)   FORCE=1 ;;
    *)         ARGS+=("$a") ;;
  esac
done
set -- ${ARGS[@]+"${ARGS[@]}"}
STAGE=${1:-help}; [ $# -gt 0 ] && shift

PY=.venv/bin/python
HF=.venv/bin/hf
KG=.venv/bin/kaggle
: "${KAGGLE_OWNER:=}"                            # Kaggle account that owns kernels + datasets; no default (need_kaggle_owner)
: "${HF_OWNER:=}"                               # Hugging Face user / org that receives uploads; no default (need_hf_owner)
: "${HF_DATA_OWNER:=psar}"                      # upstream owner of the public data repos (read only); a fork keeps psar
BUILD_ROOT=build/repro                          # build.sh output per run id: $BUILD_ROOT/<run id>/{dataset,eda,train,eval}
REG="tools/registry.py"                         # run registry CLI over runs/registry.yaml (docs/VERSIONING.md)
RAW=data_v2/raw
DBREV=071b7b2                                   # DecisionBench revision used for every number in this repo

say()  { printf '== %s\n' "$*"; }
warn() { printf 'WARN: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
# run CMD...: print it; execute unless --dry-run. Never pass a secret on the command line.
run()  { printf '+'; printf ' %q' "$@"; printf '\n'; if [ "$DRY" = 0 ]; then "$@"; fi; }
# have PATH: output already there (and no --force) -> the step is skipped.
have() { if [ -e "$1" ] && [ "$FORCE" = 0 ]; then printf 'skip (exists: %s; --force to redo)\n' "$1"; return 0; fi; return 1; }
need_file() { [ -e "$1" ] || [ "$DRY" = 1 ] || die "$1 missing. $2"; }
need_kaggle() { [ "$DRY" = 1 ] && return 0
  [ -n "${KAGGLE_API_TOKEN:-}${KAGGLE_CONFIG_DIR:-}" ] || die "set KAGGLE_API_TOKEN or KAGGLE_CONFIG_DIR in your environment (this script never reads either value)"; }
need_hf() { [ "$DRY" = 1 ] && return 0
  [ -n "${HF_TOKEN:-}" ] || die "set HF_TOKEN in your environment (the hf CLI reads it itself; this script never prints it)"; }
# need_kaggle_owner / need_hf_owner: stop with a clear message when the owner is unset (a dry run uses a placeholder).
need_kaggle_owner() { [ -n "$KAGGLE_OWNER" ] && return 0
  [ "$DRY" = 1 ] && { KAGGLE_OWNER='<KAGGLE_OWNER>'; return 0; }; die "set KAGGLE_OWNER=<your Kaggle user>"; }
need_hf_owner() { [ -n "$HF_OWNER" ] && return 0
  [ "$DRY" = 1 ] && { HF_OWNER='<HF_OWNER>'; return 0; }; die "set HF_OWNER=<your HF user>"; }
need_venv() { [ -x "$PY" ] || [ "$DRY" = 1 ] || die ".venv missing: run ./reproduce.sh env"; }
# registry ARGS...: tools/registry.py with the venv python (system python3 in a dry run without .venv; needs PyYAML)
registry() { if [ -x "$PY" ]; then "$PY" "$REG" "$@"; else python3 "$REG" "$@"; fi; }
run_id() { registry resolve "$1" || die "unknown run '$1' (./reproduce.sh runs lists ids and legacy aliases)"; }

usage() { cat <<'USAGE'
reproduce.sh <stage> [args] [--dry-run] [--force]

Stages (run in this order by "all"):
  env                 create .venv, install pinned deps (requirements-repro.txt), pip install -e .
  data-v1             rebuild data/*.{train,val,test}.jsonl with converters/*.py (+ data/STATS.md)
  data-v2             download raw sources, rebuild data_v2/ with converters/v2/*.py, package build/kaggle_data_v2
  data-v3             rebuild data_v3/ with converters/v3/*.py (raw parquet under data_v3/raw/, see docs/REPRODUCE.md)
  test                .venv/bin/python -m pytest -q tests
  build [run...]      stage Kaggle kernels into build/repro/<run id> via tools/registry.py build (PROFILE, DDP and
                      the run's build_env from runs/registry.yaml; default: every run id with a profile)
  train <run>         kaggle kernels push -p build/repro/<run id>/train   (all: $TRAIN_RUN, default sft-d2-01)
  eval                DecisionBench + When2Call for EVAL_RUN=<run id>: runs/decisionbench/convert.py, score.py --out,
                      tools/eval_v2.py; results go to build/repro/<run id>/eval/, then tools/registry.py record
  upload              hf upload to $HF_OWNER/openjev-data-v1, -data-v2 (private), and the model repo when CKPT_DIR is set
  all                 every stage above in order
  smoke               CPU only, no credentials, ~2 min: tiny random Gemma 4 + tools/smoke.py (train_prism.py 10 steps on 32 rows
                      of data/*.jsonl or tests/fixtures, eval.py on 16 rows, prints acc). Needs .venv and the tiny public
                      tokenizer trl-internal-testing/tiny-Qwen3ForCausalLM from the HF hub (the only network use)
  optuna <cmd> [args] tools/optuna_loop.py <propose|ingest|report> [args] (the Optuna speed study); needs KAGGLE_OWNER
  runs                list the run registry (ids, legacy aliases, parents, status)
  run <run>           tools/registry.py reproduce <run>: data -> build -> train -> eval for one run, dry-run
                      (really push with: .venv/bin/python tools/registry.py reproduce <run> --push)
  help                this text

<run> is a run id (sft-d2-01) or a legacy alias (sft_v2, sft3, sft_cont, rl_graded, ...); see docs/VERSIONING.md.

Flags: --dry-run prints commands and runs nothing; --force redoes a stage whose output exists.

Environment:
  KAGGLE_OWNER     your Kaggle account, owner of kernels and datasets (required by build/train/optuna, no default)
  HF_OWNER         your Hugging Face user, owner of the uploads (required by upload, no default)
  HF_DATA_OWNER    owner of the public upstream data repos, read only (default psar)
  KAGGLE_API_TOKEN / KAGGLE_CONFIG_DIR   your Kaggle credentials; only the kaggle CLI reads them
  HF_TOKEN         Hugging Face token, only the hf CLI reads it
  PUSH_DATA=1      data-v2: also create/version the Kaggle dataset openjev-data-v2;
                   train: also version the Kaggle dataset openjev-prism-data first
  TRAIN_RUN        run that "all" pushes (default sft-d2-01; TRAIN_PROFILE is the old name)
  EVAL_RUN         run id the eval stage scores (default adhoc); ITEMS = items.jsonl of the DecisionBench kernel
  CKPT             checkpoint dir (best/) for eval's tools/eval_v2.py heldout; DEVICE (default cuda)
  CKPT_DIR, HF_BRANCH   upload the checkpoint tree to $HF_OWNER/openjev-gemma4-e2b-prism, branch HF_BRANCH
  EXTRA_DATASET_SOURCES, EXTRA_KERNEL_SOURCES   passed through to build.sh
USAGE
}

# ---------------------------------------------------------------- env
stage_env() {
  say env
  local want stamp=.venv/.reproduce-env-stamp
  want=$(sha256sum requirements-repro.txt | cut -d' ' -f1)
  if [ "$FORCE" = 0 ] && [ -x "$PY" ] && [ "$(cat "$stamp" 2>/dev/null || true)" = "$want" ]; then
    echo "skip (.venv matches requirements-repro.txt; --force to redo)"; return 0
  fi
  [ -x "$PY" ] || run "${PYTHON:-python3}" -m venv .venv
  run "$PY" -m pip install -r requirements-repro.txt
  run "$PY" -m pip install --no-deps -e .
  if [ "$DRY" = 0 ]; then printf '%s\n' "$want" > "$stamp"; fi
}

# ---------------------------------------------------------------- data v1
stage_data_v1() {
  say data-v1; need_venv
  # row limits as in TASKS.md OJ-013: none for banking77/clinc150/support_tickets/helpsteer3, 100k for the three big ones.
  local spec name limit
  for spec in banking77: clinc150: diplomacy_deception: helpsteer3: lichess_puzzles:100000 pokerbench:100000 prm800k:100000 support_tickets:; do
    name=${spec%%:*}; limit=${spec##*:}
    have "data/$name.train.jsonl" && continue
    if [ -n "$limit" ]; then run "$PY" "converters/$name.py" --limit "$limit" --out "data/$name"
    else run "$PY" "converters/$name.py" --out "data/$name"; fi
  done
  have data/STATS.md || run "$PY" scripts/data_stats.py data/*.jsonl --out data/STATS.md
}

# ---------------------------------------------------------------- data v2
hf_get() {   # hf_get <repo> <local-dir> <check-file> [hf download args...]: public dataset download unless check-file exists
  local repo=$1 dir=$2 check=$3; shift 3
  have "$dir/$check" || run "$HF" download "$repo" "$@" --repo-type dataset --local-dir "$dir"
}
stage_data_v2() {
  say data-v2; need_venv
  need_file data/banking77.train.jsonl "run ./reproduce.sh data-v1 first (ours_rerendered re-renders the v1 rows)"
  hf_get ZefanCai/Open-Jev "$RAW/openjev_hf" data/silent-failure-control-v1/train-00000-of-00001.parquet \
    --include 'data/browser-drone-expansion-v1-redistributable/*' --include 'data/*-control-v1/*' \
    --include 'cards/*' --include README.md --include LICENSE-DATA --include THIRD_PARTY_NOTICES.md
  hf_get nvidia/When2Call "$RAW/when2call" test/when2call_test_mcq.jsonl \
    train/when2call_train_sft.jsonl train/when2call_train_pref.jsonl test/when2call_test_mcq.jsonl
  hf_get Team-ACE/ToolACE "$RAW/toolace" data.json data.json
  hf_get tasksource/folio "$RAW/folio" folio_v2_train.jsonl folio_v2_train.jsonl
  hf_get dgslibisey/MuSiQue "$RAW/musique" musique_ans_v1.0_train.jsonl musique_ans_v1.0_train.jsonl
  hf_get dreamerdeo/finqa "$RAW/finqa" default/train/0000.parquet default/train/0000.parquet --revision refs/convert/parquet
  # DecisionBench: parquet -> runs/decisionbench/decisionbench{,.meta}.jsonl (all 23,900 rows), then the 70/30 split below.
  if ! have runs/decisionbench/decisionbench.jsonl; then
    hf_get Hanno-Labs/decision-bench "$RAW/decisionbench" data/eval-00000-of-00001.parquet \
      data/eval-00000-of-00001.parquet --revision "$DBREV"
    run "$PY" runs/decisionbench/convert.py --parquet "$RAW/decisionbench/data/eval-00000-of-00001.parquet" --out runs/decisionbench
  fi
  # Hand-written inputs that are not in git (data_v2/ is gitignored). Restore them from $HF_DATA_OWNER/openjev-data-v2 on HF
  # (synthetic_seeds.zip, label_descriptions.json) if this checkout lacks them.
  need_file data_v2/synthetic/seeds "unzip synthetic_seeds.zip from $HF_DATA_OWNER/openjev-data-v2 into data_v2/synthetic/"
  need_file data_v2/synthetic_pilot.jsonl "restore the 200 pilot records (not in git; see docs/REPRODUCE.md gaps)"
  need_file data_v2/ours_rerendered/label_descriptions.json "download label_descriptions.json from $HF_DATA_OWNER/openjev-data-v2 into data_v2/ours_rerendered/"
  # Order from data_v2/MIX.md, each with -I so the script dir is not on sys.path.
  local v2=converters/v2
  have data_v2/decisionbench/decisionbench.train.jsonl || run "$PY" -I $v2/decisionbench_split.py
  have data_v2/openjev_hf/build_report.json            || run "$PY" -I $v2/openjev_hf.py
  have data_v2/tool_calling/build_report.json          || run "$PY" -I $v2/tool_calling.py
  have data_v2/public_reasoning/build_report.json      || run "$PY" -I $v2/public_reasoning.py
  have data_v2/ours_rerendered/build_report.json       || run "$PY" -I $v2/ours_rerendered.py
  have data_v2/synthetic/build_report.json             || run "$PY" -I $v2/synthetic_gen.py
  have data_v2/weights.json                            || run "$PY" -I $v2/manifest.py --cap 2048 --max-len 3072
  have data_v2/v2_mix.valmix.jsonl                     || run "$PY" -I $v2/mixval.py
  # package.sh does rm -rf build/kaggle_data_v2, so it only runs when that dir is absent (or --force).
  have build/kaggle_data_v2 || { need_kaggle_owner; run env KAGGLE_OWNER="$KAGGLE_OWNER" PUSH="${PUSH_DATA:-0}" $v2/package.sh; }
}

# ---------------------------------------------------------------- data v3
stage_data_v3() {
  say data-v3; need_venv
  need_file data_v2/decisionbench/decisionbench.heldout.jsonl "run ./reproduce.sh data-v2 first (v3 dedupes against the held-out split)"
  need_file "$RAW/decisionbench/data/eval-00000-of-00001.parquet" "run ./reproduce.sh data-v2 first (bench parquet)"
  # Raw parquet the converters read but do not download (no download command was recorded; docs/REPRODUCE.md gaps).
  need_file data_v3/raw/nemotron/data/train-00000-of-00001.parquet "download nvidia/Nemotron-PII into data_v3/raw/nemotron/"
  need_file data_v3/raw/esci/data "download tasksource/esci (train shard) into data_v3/raw/esci/"
  need_file data_v3/raw/civil/data "download google/civil_comments into data_v3/raw/civil/"
  need_file data_v3/raw/miracl "download miracl/miracl qrels + miracl/miracl-corpus (en) into data_v3/raw/miracl/"
  # script:marker slug, order of data_v3/MIX_v3.md. big_patent streams from the HF hub; legalbench and route_intents
  # download into data_v3/raw/ themselves when missing.
  local spec s m
  for spec in nemotron_pii:privacy_bounded_value musique:multi_hop_musique_answer esci:ecommerce_relevance_score \
              big_patent:technical_patent_section civil_comments:online_safety_contains_threat \
              legalbench:legal_workflow_decision synth_canonical_entity:canonical_entity route_intents:route_financial \
              web_relevance:web_relevance synth_small_tasks:synth_dom_ad_detection; do
    s=${spec%%:*}; m=${spec##*:}
    have "data_v3/$m/train.jsonl" || run "$PY" -I "converters/v3/$s.py"
  done
}

# ---------------------------------------------------------------- test
stage_test() { say test; need_venv; run "$PY" -m pytest -q tests; }   # no output file, so it always runs

# ---------------------------------------------------------------- build
stage_build() {
  say build; need_kaggle_owner
  local p id; local -a ps=("$@"); [ ${#ps[@]} -gt 0 ] || read -ra ps <<< "$(registry ids)"
  for p in "${ps[@]}"; do
    id=$(run_id "$p")
    have "$BUILD_ROOT/$id/train/entry.py" && continue
    # tools/registry.py sets PROFILE=<run id>, DDP, BACKEND_IMPL, EXTRA_*_SOURCES and BUILD_OUT from runs/registry.yaml
    run env KAGGLE_OWNER="$KAGGLE_OWNER" "${PY}" "$REG" build "$id" --out "$BUILD_ROOT/$id"
  done
}

# ---------------------------------------------------------------- train
stage_train() {
  say train; need_kaggle_owner
  local p=${1:-}; [ -n "$p" ] || die "usage: reproduce.sh train <run id or alias> (./reproduce.sh runs)"
  p=$(run_id "$p")
  local b=$BUILD_ROOT/$p
  have "$b/.pushed" && return 0
  [ -f "$b/train/kernel-metadata.json" ] || [ "$DRY" = 1 ] || die "$b not staged: run ./reproduce.sh build $p"
  need_kaggle
  if [ "${PUSH_DATA:-0}" = 1 ]; then   # version/create the code+data dataset first (push.sh does the status check)
    run env BUILD_OUT="$b" KAGGLE_OWNER="$KAGGLE_OWNER" kaggle/prism/push.sh
  fi
  run "$KG" kernels push -p "$b/train"
  if [ "$DRY" = 0 ]; then date -u +%FT%TZ > "$b/.pushed"; fi
  if [ "$DRY" = 0 ]; then echo "Kernel pushed. Watch it with: $KG kernels status $KAGGLE_OWNER/<kernel id in $b/train/kernel-metadata.json>"; fi
}

# ---------------------------------------------------------------- eval
stage_eval() {
  say eval; need_venv
  local id=${EVAL_RUN:-adhoc}; [ "$id" = adhoc ] || id=$(run_id "$id")
  local ev=$BUILD_ROOT/$id/eval
  local dbp=$RAW/decisionbench/data/eval-00000-of-00001.parquet
  have runs/decisionbench/decisionbench.jsonl || run "$PY" runs/decisionbench/convert.py --parquet "$dbp" --out runs/decisionbench
  # score.py reads items.jsonl written by the Kaggle DecisionBench notebook (runs/decisionbench/run_kaggle.py).
  local items=${ITEMS:-runs/decisionbench/kaggle_out/out/items.jsonl}
  if have "$ev/db_zeroshot_scores.json"; then :
  elif [ -f "$items" ] || [ "$DRY" = 1 ]; then run "$PY" runs/decisionbench/score.py --items "$items" --out "$ev/db_zeroshot_scores.json"
  else warn "no $items: run runs/decisionbench/run_kaggle.py as a Kaggle kernel and download its output; score.py skipped"; fi
  # held-out DecisionBench + When2Call test (tools/eval_v2.py heldout) needs a checkpoint and a GPU.
  local out=${EVAL_OUT:-$ev/eval_v2}
  if [ -z "${CKPT:-}" ] && [ "$DRY" = 0 ]; then warn "CKPT not set (path to a best/ dir): tools/eval_v2.py heldout skipped"
  elif ! have "$out/scores.json"; then
    run "$PY" tools/eval_v2.py heldout --ckpt "${CKPT:-<best/ dir>}" \
      --db data_v2/decisionbench/decisionbench.heldout.jsonl --db-meta data_v2/decisionbench/decisionbench.heldout.meta.jsonl \
      --w2c data_v2/tool_calling/when2call.test.jsonl --cap 16384 --out "$out" --device "${DEVICE:-cuda}"
  fi
  if [ "$id" != adhoc ]; then
    echo "record: $PY $REG record $id --db-zeroshot $ev/db_zeroshot_scores.json   and/or   --db-heldout $out/scores.json"
  fi
}

# ---------------------------------------------------------------- upload
stage_upload() {
  say upload; need_venv; need_hf; need_hf_owner
  local mark=$BUILD_ROOT/.uploaded
  # data v1: jsonl splits + STATS.md (README is written by hand on HF; see docs/REPRODUCE.md gaps)
  have "$mark-data-v1" || {
    run "$HF" repos create "$HF_OWNER/openjev-data-v1" --repo-type dataset --private --exist-ok
    run "$HF" upload "$HF_OWNER/openjev-data-v1" data . --repo-type dataset --include '*.jsonl' --include 'STATS.md' --exclude 'raw/*'
    if [ "$DRY" = 0 ]; then mkdir -p "$BUILD_ROOT"; date -u +%FT%TZ > "$mark-data-v1"; fi; }
  # data v2: flat package without the eval-only files, which go under eval_only/
  have "$mark-data-v2" || {
    local d=build/kaggle_data_v2 r=$HF_OWNER/openjev-data-v2 f
    run "$HF" repos create "$r" --repo-type dataset --private --exist-ok
    run "$HF" upload "$r" "$d" . --repo-type dataset --exclude '*heldout*' --exclude 'when2call.test*' --exclude 'dataset-metadata.json'
    for f in decisionbench.heldout.jsonl decisionbench.heldout.meta.jsonl when2call.test.jsonl; do
      run "$HF" upload "$r" "$d/$f" "eval_only/$f" --repo-type dataset
    done
    if [ "$DRY" = 0 ]; then mkdir -p "$BUILD_ROOT"; date -u +%FT%TZ > "$mark-data-v2"; fi; }
  # model: one branch per run (sft1, sft-hf, sft1-cont, ...), the checkpoint tree as downloaded from the Kaggle kernel output
  if [ -n "${CKPT_DIR:-}" ] && [ -n "${HF_BRANCH:-}" ]; then
    local m=$HF_OWNER/openjev-gemma4-e2b-prism
    have "$mark-model-$HF_BRANCH" || {
      run "$HF" repos create "$m" --repo-type model --private --exist-ok
      run "$HF" repos branch create "$m" "$HF_BRANCH" --exist-ok
      run "$HF" upload "$m" "$CKPT_DIR" . --revision "$HF_BRANCH"
      if [ "$DRY" = 0 ]; then mkdir -p "$BUILD_ROOT"; date -u +%FT%TZ > "$mark-model-$HF_BRANCH"; fi; }
  else warn "CKPT_DIR and HF_BRANCH not both set: model upload skipped"; fi
}

# ---------------------------------------------------------------- smoke
# CPU only, no credentials. tools/smoke.py builds a tiny random Gemma 4, trains it 10 steps on 32 rows, evals 16 rows.
stage_smoke() { say smoke; need_venv; run "$PY" -I tools/smoke.py; }

# ---------------------------------------------------------------- optuna
# The Optuna speed study (docs/speed/): propose -> build+push kernel (build / PROFILE=optuna) -> ingest -> report.
stage_optuna() {
  say optuna; need_venv; need_kaggle_owner
  local c=${1:-}; [ $# -gt 0 ] && shift
  case "$c" in propose|ingest|report) ;; *) die "usage: reproduce.sh optuna <propose|ingest|report> [args]" ;; esac
  run env KAGGLE_OWNER="$KAGGLE_OWNER" "$PY" tools/optuna_loop.py "$c" "$@"
}

# ---------------------------------------------------------------- dispatch
case "$STAGE" in
  env)      stage_env ;;
  data-v1)  stage_data_v1 ;;
  data-v2)  stage_data_v2 ;;
  data-v3)  stage_data_v3 ;;
  test)     stage_test ;;
  build)    stage_build "$@" ;;
  train)    stage_train "$@" ;;
  eval)     stage_eval ;;
  smoke)    stage_smoke ;;
  optuna)   stage_optuna "$@" ;;
  upload)   stage_upload ;;
  all)      stage_env; stage_data_v1; stage_data_v2; stage_data_v3; stage_test; stage_build
            stage_train "${TRAIN_RUN:-${TRAIN_PROFILE:-sft-d2-01}}"; stage_eval; stage_upload ;;
  runs)     registry list ;;
  run)      [ $# -gt 0 ] || die "usage: reproduce.sh run <run id or alias>"; registry reproduce "$1" ;;
  help|-h|--help) usage ;;
  *) usage >&2; die "unknown stage '$STAGE'" ;;
esac
