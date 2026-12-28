#!/usr/bin/env bash
# Every command behind the vjepa-steer-gate (G0) numbers, in order.
#
#   experiments/vjepa-steer-gate/reproduce.sh --dry-run   print the commands
#   experiments/vjepa-steer-gate/reproduce.sh --score     redo effects, predictions and figures from the volume ($0 GPU)
#   experiments/vjepa-steer-gate/reproduce.sh             the whole study on Modal (one L40S, about $5)
#
# Needs Episode 5's clips on the Modal volume `vjepa-physics` (/n1/clips, written by experiments/vjepa-physics-features).
# GPU steps run in the Modal app `vjepa-steer-gate`; outputs go to /g0/ on the same volume. `run.py spawn` launches a
# deployed function, checks the $6 cost cap and records the call id in results/calls.jsonl; `run.py wait` blocks.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
export MODAL_PROFILE=${MODAL_PROFILE:-albertlieyingadrian}
export MODAL_IMAGE_BUILDER_VERSION=2025.06
DRY=0; SCORE=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--score" ]] && SCORE=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }
spawn_wait() { if [[ $DRY == 1 ]]; then echo "+ $PY run.py spawn $1 '$2' && $PY run.py wait <call id>";
               else cid=$("$PY" run.py spawn "$1" "$2" | tail -1 | cut -d' ' -f1); "$PY" run.py wait "$cid" 7200; fi; }

if [[ $SCORE == 0 ]]; then
  run "$PY" -m modal deploy modal_app.py
  # 0. Timed smoke: manual passes equal transformers' outputs; mask token 1 equals the library default.
  run "$PY" run.py smoke
  # 1. Clip lists, then context activations at layers 12/16/20/24, real future tokens and unedited forecasts
  #    (V-JEPA 2-L on 2,216 clips; its random-init twin on 1,000).
  run "$PY" analysis.py args
  spawn_wait encode @data/encode_vitl.json
  spawn_wait encode @data/encode_twin.json
  # 2. PCA, splines, probes, edit vectors and scorer checks S1, S2, S4 (writes and uploads the specs).
  run "$PY" analysis.py fetch acts vitl
  run "$PY" analysis.py fit vitl
  run "$PY" analysis.py fetch acts vitl-random
  run "$PY" analysis.py fit vitl-random
  # 3. Edits and forecasts: 200 clips x 576 conditions (trained model, 3 parts); 100 clips x 416 (twin, 2 parts).
  for p in 0 1 2; do spawn_wait steer "{\"spec_name\": \"spec_vitl\", \"out_name\": \"vitl\", \"part\": $p, \"n_parts\": 3}"; done
  for p in 0 1; do spawn_wait steer "{\"spec_name\": \"spec_vitl-random\", \"out_name\": \"vitl-random\", \"n_random\": 10, \"part\": $p, \"n_parts\": 2}"; done
  # 4. S3 parity with Episode 5's stored context vectors (CPU).
  spawn_wait parity '{"out_name": "vitl"}'
  run "$PY" -m modal app stop -y vjepa-steer-gate
fi
run "$PY" analysis.py fetch results vitl
run "$PY" analysis.py effects vitl
run "$PY" analysis.py fetch results vitl-random
run "$PY" analysis.py effects vitl-random
run "$PY" analysis.py predictions
run "$PY" make_figures.py
