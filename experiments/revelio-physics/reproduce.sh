#!/usr/bin/env bash
# Every command behind the revelio-physics numbers, in order.
#
#   experiments/revelio-physics/reproduce.sh --dry-run    print the commands
#   experiments/revelio-physics/reproduce.sh --analysis   rerun the search, the analysis and the figures from results/ ($0;
#                                                         the task figure needs the rendered pool clips in data/clips)
#   experiments/revelio-physics/reproduce.sh              the whole study: pool, renders, Modal GPU steps, analysis, figures
#
# GPU steps run on Modal (profile albertlieyingadrian, app and volume revelio-physics), one H100 per shard, each call
# capped by a 60-minute timeout. run.py spawns every call and logs its id to results/calls.jsonl.
# Needs World models Ep 6's folder beside this one (scene code, manifest, stats) and, for probe.py, Ep 6's activations
# (EP6_DATA, about 1 GB, rebuilt by Ep 6's reproduce.sh). The clips (about 1 GB) are rebuilt here, not shipped.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODAL=${MODAL:-modal}
export MODAL_PROFILE=albertlieyingadrian
EP6_DATA=${EP6_DATA:-../vlm-impossible-physics/data}
VOL=revelio-physics
DRY=0; ANA=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--analysis" ]] && ANA=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }
wait_tag() {  # block on every score call of one tag (ids from results/calls.jsonl)
  if [[ $DRY == 1 ]]; then echo "+ $PY run.py wait <each score call id of tag $1> 60"; return; fi
  grep "\"tag\": \"$1\"" results/calls.jsonl | sed 's/.*"call_id": "\([^"]*\)".*/\1/' | while read -r id; do
    run "$PY" run.py wait "$id" 60
  done
}

if [[ $ANA == 0 ]]; then
  # 1. Concept values for seeds 1000-12999 of every type (no rendering), and Ep 6's probe retrained (laptop).
  run "$PY" make_pool.py 12000
  run env EP6_DATA="$EP6_DATA" "$PY" probe.py fit
  # 2. Pilot on the 100 Ep 6 test pairs (prompt FC1, both orders, identical-clip control, probe features).
  run "$PY" items.py pilot FC1
  run mkdir -p data/ep6test
  run sh -c "grep '\"split\": \"test\"' ../vlm-impossible-physics/results/manifest.jsonl | sed 's/{\"base\": \"\([^\"]*\)\".*/\1/' | while read -r b; do cp $EP6_DATA/clips/\$b.npz data/ep6test/; done"
  run "$MODAL" volume create "$VOL" || true
  run "$MODAL" volume put -f "$VOL" data/ep6test /clips
  run "$MODAL" volume put -f "$VOL" data/items /items
  run "$MODAL" deploy modal_app.py
  run "$PY" run.py inspect
  run "$PY" run.py score items/pilot_FC1.jsonl pilot_FC1 1
  wait_tag pilot_FC1
  run "$MODAL" volume get --force "$VOL" /out/pilot_FC1 data/out/
  run "$PY" collect.py pilot
  # 3. The scored pool: 6 pairs in each of 576 cells (laptop render), scored on 4 H100 shards.
  run "$PY" render_grid.py pool 6
  run "$MODAL" volume put -f "$VOL" data/clips /clips
  run "$MODAL" volume put -f "$VOL" data/items /items
  run "$PY" run.py score items/pool.jsonl pool 4
  wait_tag pool
  run "$MODAL" volume get --force "$VOL" /out/pool data/out/
  run "$PY" collect.py pool
fi
# 4. The search (offline, 4 methods x 100 runs), which also picks the sets to replicate.
run "$PY" search.py run
if [[ $ANA == 0 ]]; then
  # 5. Replication: 20 fresh pairs per chosen set, scored on 2 H100 shards.
  run "$PY" render_grid.py rep results/rep_sets.json 20
  run mkdir -p data/repclips
  run sh -c "cp data/clips/r_*.npz data/repclips/"
  run "$MODAL" volume put -f "$VOL" data/repclips /clips
  run "$MODAL" volume put -f "$VOL" data/items /items
  run "$PY" run.py score items/rep.jsonl rep 2
  wait_tag rep
  run "$MODAL" volume get --force "$VOL" /out/rep data/out/
  run "$PY" collect.py rep
  run "$MODAL" app stop -y "$VOL"
fi
# 6. Every number and figure (laptop).
run "$PY" analyze.py
run "$PY" make_figures.py
