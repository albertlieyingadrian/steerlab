#!/usr/bin/env bash
# Every command behind the vlm-violation-patching numbers, in order.
#
#   experiments/vlm-violation-patching/reproduce.sh --dry-run    print the commands
#   experiments/vlm-violation-patching/reproduce.sh --analysis   analysis and figures from results/patch.jsonl ($0)
#   experiments/vlm-violation-patching/reproduce.sh              the whole study (Modal H100, about $4)
#
# Needs World models Ep 6's clips (../vlm-impossible-physics/reproduce.sh renders them to its data/clips/) and, for
# the probe refit, Ep 6's activations (EP6_DATA, about 1 GB; its reproduce.sh rebuilds them). The GPU step runs on
# Modal (profile albertlieyingadrian, app and volume vlm-violation-patching); run.py logs every call id to
# results/calls.jsonl and refuses a launch whose worst case passes the $16 cap.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODAL=${MODAL:-modal}
export MODAL_PROFILE=albertlieyingadrian
VOL=vlm-violation-patching
EP6=../vlm-impossible-physics
DRY=0; ANA=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--analysis" ]] && ANA=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }
wait_last() {  # block on the most recent call of a step (ids from results/calls.jsonl)
  local ids
  if [[ $DRY == 1 ]]; then echo "+ $PY run.py wait <last $1 call ids> $2"; return; fi
  ids=$(grep "\"step\": \"$1\"" results/calls.jsonl | tail -"$3" | sed 's/.*"call_id": "\([^"]*\)".*/\1/')
  for id in $ids; do run "$PY" run.py wait "$id" "$2"; done
}

if [[ $ANA == 0 ]]; then
  # 1. Refit Ep 6's three layer-20 probes from its train activations; build the 200 held-out items.
  run "$PY" probe.py
  run "$PY" run.py items
  # 2. Upload the 200 pairs' clips, the items and the probes; deploy; weights onto the volume (CPU).
  run mkdir -p data/clips
  if [[ $DRY == 0 ]]; then
    "$PY" -c "import json;print('\n'.join(json.loads(x)['base'] for x in open('results/items.jsonl')))" \
      | while read -r b; do cp "$EP6/data/clips/$b.npz" data/clips/; done
  fi
  run "$MODAL" volume put -f "$VOL" data/clips /clips
  run "$MODAL" volume put -f "$VOL" results/items.jsonl /items.jsonl
  run "$MODAL" volume put -f "$VOL" results/probes.npz /probes.npz
  run "$MODAL" deploy modal_app.py
  run "$PY" run.py download
  # 3. Smoke (10 pairs + checks), then the main run on two H100 shards.
  run "$PY" run.py smoke 10
  wait_last smoke 20 1
  run "$PY" run.py main 2
  wait_last main 100 2
  run mkdir -p data/main data/smoke
  run "$MODAL" volume get --force "$VOL" /out/main/ data/
  run "$MODAL" volume get --force "$VOL" /out/smoke/ data/
  run "$MODAL" app stop -y "$VOL"
fi
# 4. Every number and figure (laptop).
if [[ $ANA == 1 ]]; then run "$PY" analyze.py none; else run "$PY" analyze.py main; fi
run "$PY" make_figures.py
# 5. Follow-up (PREREG amendment A3): one direction's component swapped at layers 12 and 20 (Modal H100, about $2.5).
if [[ $ANA == 0 ]]; then
  run "$PY" directions.py
  run "$MODAL" volume put -f "$VOL" results/directions.npz /directions.npz
  run "$MODAL" deploy modal_app.py
  run "$PY" run.py dir_smoke 10
  wait_last dir_smoke 12 1
  run "$PY" run.py dir_main
  wait_last dir_main 45 1
  run mkdir -p data/dir_main data/dir_smoke
  run "$MODAL" volume get --force "$VOL" /out/dir_main/ data/
  run "$MODAL" volume get --force "$VOL" /out/dir_smoke/ data/
  run "$MODAL" app stop -y "$VOL"
fi
run "$PY" analyze_dir.py
