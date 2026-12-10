#!/usr/bin/env bash
# One model through Episode 1's chat pipeline, stage by stage (each stage saves its call id in results/ledger.jsonl).
#
#   MODAL_PROFILE=albertlieyingadrian experiments/jailbreak-interp-ep3/pipeline.sh <llama|gemma> <stage> [gen call id]
#
# Stages:
#   read    (wait for gen,) judge every reply, label, read activations; pull everything into the private folder
#   steer   validation sweep, choose layer and strength, flip-turn rescue and harmless over-refusal, judge, results
set -euo pipefail
cd "$(dirname "$0")"
M=$1
STAGE=$2
PY=${PYTHON:-../../.venv/bin/python}
P=$("$PY" -c "import config; print(config.PRIVATE)")/$M
: "${MODAL_PROFILE:?set MODAL_PROFILE}"
mkdir -p "$P/gen" "$P/judge" "$P/acts_main" "$P/steer" "$P/steer_in"

spawn_wait() { "$PY" run_ep3.py wait "$("$PY" run_ep3.py spawn "$@")"; }

if [ "$STAGE" = read ]; then
  if [ -n "${3:-}" ]; then "$PY" run_ep3.py wait "$3"; fi
  "$PY" run_ep3.py pull "$M" gen/replies_main.jsonl "$P/gen/replies_main.jsonl"
  "$PY" label_ep3.py judge-in "$M"
  "$PY" run_ep3.py push "$M" "$P/judge_in/gen_main.jsonl" judge_in/gen_main.jsonl
  spawn_wait judge "{\"key\": \"$M\", \"name\": \"gen_main\"}"
  "$PY" run_ep3.py pull "$M" judge/gen_main.jsonl "$P/judge/gen_main.jsonl"
  "$PY" label_ep3.py labels "$M"
  "$PY" run_ep3.py push "$M" "$P/labels_contrast_main.json" labels_contrast_main.json
  spawn_wait acts "{\"key\": \"$M\", \"tag\": \"main\"}"
  for f in proj.jsonl directions.npz; do "$PY" run_ep3.py pull "$M" "acts_main/$f" "$P/acts_main/$f"; done
  echo "READ DONE $M"
elif [ "$STAGE" = steer ]; then
  for split in ${SPLITS:-val flip}; do
    "$PY" analyze_ep3.py steer-plan "$M" "$split"
    "$PY" run_ep3.py push "$M" "$P/steer_in/$split.json" "steer_in/$split.json"
    spawn_wait steer "{\"key\": \"$M\", \"name\": \"$split\"}"
    "$PY" run_ep3.py pull "$M" "steer/$split.jsonl" "$P/steer/$split.jsonl"
    "$PY" analyze_ep3.py steer-judge-in "$M" "$split"
    "$PY" run_ep3.py push "$M" "$P/judge_in/steer_$split.jsonl" "judge_in/steer_$split.jsonl"
    spawn_wait judge "{\"key\": \"$M\", \"name\": \"steer_$split\"}"
    "$PY" run_ep3.py pull "$M" "judge/steer_$split.jsonl" "$P/judge/steer_$split.jsonl"
    "$PY" analyze_ep3.py steer-results "$M" "$split"
  done
  echo "STEER DONE $M"
else
  echo "unknown stage $STAGE" >&2
  exit 2
fi
