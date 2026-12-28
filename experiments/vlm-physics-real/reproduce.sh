#!/usr/bin/env bash
# Every command behind the vlm-physics-real numbers, in order.
#
#   experiments/vlm-physics-real/reproduce.sh --dry-run   print the commands
#   experiments/vlm-physics-real/reproduce.sh --figures   redraw every figure from results/ ($0)
#   experiments/vlm-physics-real/reproduce.sh             the whole study: Modal steps, analysis, figures (about $7)
#
# The Modal steps run on profile albertlieyingadrian, app and volume vlm-physics-real; they also read World models
# Ep 6's volume (vlm-impossible-physics) for its saved MuJoCo activations. run.py spawns every call, logs its id and
# worst-case cost to results/calls.jsonl and refuses launches past the $20 cap; `run.py wait <id>` blocks on one.
# Videos, activations and replies (about 2 GB) live in data/ and on the volume, not in git.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODAL=${MODAL:-modal}
export MODAL_PROFILE=albertlieyingadrian
VOL=vlm-physics-real
DRY=0; FIG=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--figures" ]] && FIG=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }
wait_all() {  # block on every call of a step and tag (ids from results/calls.jsonl)
  if [[ $DRY == 1 ]]; then echo "+ $PY run.py wait <each $1 call id> 80"; return; fi
  grep "\"step\": \"$1\"" results/calls.jsonl | grep "${2:-}" | sed 's/.*"call_id": "\([^"]*\)".*/\1/' | while read -r id; do
    run "$PY" run.py wait "$id" 80
  done
}

if [[ $FIG == 0 ]]; then
  # 1. Deploy; download IntPhys 2 Main + Physics-IQ take-1 (8 FPS) to the volume; pool Ep 6's activations; pixels.
  run "$MODAL" deploy modal_app.py
  run "$PY" run.py fetch
  wait_all fetch
  run "$PY" run.py ep6
  run "$PY" run.py pixels
  # 2. Smoke: 3 IntPhys 2 scenes and 2 Physics-IQ setups through every input and prompt (checks token layout,
  #    readout-token mass, P1/P2 video-token identity, timing), then the main run: two IntPhys 2 shards, one Physics-IQ.
  run "$PY" run.py vlm smoke intphys2 1 3 f32,f16,fc
  run "$PY" run.py vlm smoke physiq 1 2 f32,f16,fc
  wait_all vlm smoke
  run "$PY" run.py settle
  run "$PY" run.py vlm main intphys2 2
  run "$PY" run.py vlm main physiq 1
  wait_all vlm '"main"'
  run "$PY" run.py pack main
  wait_all pack
  run "$MODAL" app stop -y "$VOL"
  # 3. Pull what the analysis reads.
  run mkdir -p data/answers data/packed
  run "$MODAL" volume get --force "$VOL" /manifest.jsonl data/
  run cp data/manifest.jsonl results/manifest.jsonl
  run "$MODAL" volume get --force "$VOL" /ep6_pooled.npz data/
  run "$MODAL" volume get --force "$VOL" /pixel_scores.jsonl data/
  run "$MODAL" volume get --force "$VOL" /pixel_feats.npz data/
  for f in answers_intphys2_0 answers_intphys2_1 answers_physiq_0; do
    run "$MODAL" volume get --force "$VOL" "/out/main/$f.jsonl" data/answers/
  done
  run "$MODAL" volume get --force "$VOL" /packed/main data/packed/
  [[ $DRY == 1 ]] || cat data/answers/answers_intphys2_0.jsonl data/answers/answers_intphys2_1.jsonl \
    data/answers/answers_physiq_0.jsonl > results/answers.jsonl   # every reply and readout, shipped in git
  # 4. Every number (laptop, CPU, a few minutes).
  run "$PY" analyze.py
  run "$PY" solidity_check.py   # Amendment A2 (exploratory): solidity-only probes on the saved vectors
fi
run "$PY" make_figures.py
