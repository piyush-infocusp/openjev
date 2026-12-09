#!/usr/bin/env bash
# Build every data stage twice and compare sha256 of every output file: run A vs the reference copy that
# was trained on (what is in data/, data_v2/, data_v3/ before this script runs), run B vs run A.
#   tools/check_determinism.sh [v1] [db] [v2] [v3]      (default: all four, in this order)
# Offline: HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1, so a source missing from the local cache fails loudly
# ("needs network") instead of downloading. Results: build/determinism/<stage>/{ref,a,b}.sha256 and
# build/determinism/summary.txt. v2/v3 converters write in place (data_v2/, data_v3/), so the reference
# hashes are taken first; a mismatch leaves run B's files there (restore from HF <HF_DATA_OWNER>/openjev-data-v2).
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1   # no PYTHONHASHSEED: str hash order must not matter (-I ignores it anyway)
PY=.venv/bin/python
D=build/determinism
mkdir -p "$D"
SUM=$D/summary.txt
STAGES=("$@"); [ ${#STAGES[@]} -gt 0 ] || STAGES=(v1 db v2 v3)

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$SUM"; }
# hashes DIR GLOB...: "sha256  relative/path" sorted, relative to DIR
hashes() { local dir=$1; shift; (cd "$dir" && for g in "$@"; do ls $g 2>/dev/null; done | sort -u | xargs -r sha256sum); }
cmp_report() {   # cmp_report STAGE NAME FILE1 FILE2
  if diff -q "$3" "$4" >/dev/null; then log "$1 $2: IDENTICAL ($(wc -l < "$3") files)"
  else log "$1 $2: DIFFER: $(diff "$3" "$4" | grep -c '^[<>]') lines (diff $3 $4)"; fi
}
# runstep STAGE CMD...: run, log time and exit code
runstep() { local st=$1; shift; local t0=$SECONDS; "$@" >>"$D/$st.log" 2>&1; local rc=$?
  log "$st: rc=$rc $((SECONDS - t0))s: $*"; return $rc; }

v1() {
  local spec name limit r
  mkdir -p "$D/v1"
  hashes data '*.train.jsonl' '*.val.jsonl' '*.test.jsonl' > "$D/v1/ref.sha256"
  for r in a b; do
    mkdir -p "$D/v1/$r"
    for spec in banking77: clinc150: diplomacy_deception: helpsteer3: lichess_puzzles:100000 pokerbench:100000 prm800k:100000 support_tickets:; do
      name=${spec%%:*}; limit=${spec##*:}
      runstep v1-$r $PY converters/$name.py ${limit:+--limit $limit} --out "$D/v1/$r/$name"
    done
    hashes "$D/v1/$r" '*.jsonl' > "$D/v1/$r.sha256"
  done
  cmp_report v1 "A vs reference data/" "$D/v1/ref.sha256" "$D/v1/a.sha256"
  cmp_report v1 "B vs A" "$D/v1/a.sha256" "$D/v1/b.sha256"
}

db() {   # DecisionBench parquet -> decisionbench{,.meta,.sub,.sub.meta}.jsonl (runs/decisionbench/convert.py)
  local pq=data_v2/raw/decisionbench/data/eval-00000-of-00001.parquet r
  mkdir -p "$D/db"
  hashes runs/decisionbench 'decisionbench*.jsonl' > "$D/db/ref.sha256"
  for r in a b; do
    mkdir -p "$D/db/$r"
    runstep db-$r $PY runs/decisionbench/convert.py --parquet "$pq" --out "$D/db/$r"
    hashes "$D/db/$r" 'decisionbench*.jsonl' > "$D/db/$r.sha256"
  done
  cmp_report db "A vs reference runs/decisionbench" "$D/db/ref.sha256" "$D/db/a.sha256"
  cmp_report db "B vs A" "$D/db/a.sha256" "$D/db/b.sha256"
}

V2_GLOBS=('*/*.jsonl' 'weights.json' 'v2_mix.valmix.jsonl' '*/build_report.json')
v2() {   # order of data_v2/MIX.md / reproduce.sh data-v2
  local r s v=converters/v2
  mkdir -p "$D/v2"
  hashes data_v2 "${V2_GLOBS[@]}" | grep -v ' raw/' > "$D/v2/ref.sha256"
  for r in a b; do
    for s in decisionbench_split openjev_hf tool_calling public_reasoning ours_rerendered synthetic_gen; do
      runstep v2-$r $PY -I $v/$s.py
    done
    runstep v2-$r $PY -I $v/manifest.py --cap 2048 --max-len 3072
    runstep v2-$r $PY -I $v/mixval.py
    hashes data_v2 "${V2_GLOBS[@]}" | grep -v ' raw/' > "$D/v2/$r.sha256"
  done
  cmp_report v2 "A vs reference data_v2/" "$D/v2/ref.sha256" "$D/v2/a.sha256"
  cmp_report v2 "B vs A" "$D/v2/a.sha256" "$D/v2/b.sha256"
}

v3() {   # order of data_v3/MIX_v3.md; big_patent streams from the HF hub (needs network)
  local r s
  mkdir -p "$D/v3"
  hashes data_v3 '*/*.jsonl' | grep -v ' raw/' > "$D/v3/ref.sha256"
  for r in a b; do
    for s in nemotron_pii musique esci big_patent civil_comments legalbench synth_canonical_entity route_intents \
             web_relevance synth_small_tasks; do
      runstep v3-$r $PY -I converters/v3/$s.py
    done
    hashes data_v3 '*/*.jsonl' | grep -v ' raw/' > "$D/v3/$r.sha256"
  done
  cmp_report v3 "A vs reference data_v3/" "$D/v3/ref.sha256" "$D/v3/a.sha256"
  cmp_report v3 "B vs A" "$D/v3/a.sha256" "$D/v3/b.sha256"
}

for s in "${STAGES[@]}"; do log "== $s"; "$s"; done
log "== done"
