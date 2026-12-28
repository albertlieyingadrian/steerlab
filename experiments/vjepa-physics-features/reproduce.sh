#!/usr/bin/env bash
# Every command behind the vjepa-physics-features numbers, in order.
#
#   experiments/vjepa-physics-features/reproduce.sh --dry-run   print the commands
#   experiments/vjepa-physics-features/reproduce.sh --score     redo the analysis, figures and predictions from the volume ($0 GPU)
#   experiments/vjepa-physics-features/reproduce.sh             the whole study on Modal (L40S, about $10)
#
# GPU and rendering steps run on Modal (app vjepa-physics, volume vjepa-physics, outputs under /n1/). `run.py spawn`
# launches a deployed function and records its call id in results/calls.jsonl; `run.py wait` blocks until it ends.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODAL_PY=${MODAL_PY:-python3}          # any Python with the modal client installed
export MODAL_PROFILE=${MODAL_PROFILE:-albertlieyingadrian}
export MODAL_IMAGE_BUILDER_VERSION=2025.06
DRY=0; SCORE=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--score" ]] && SCORE=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }
spawn_wait() { if [[ $DRY == 1 ]]; then echo "+ $MODAL_PY run.py spawn $1 '$2' && $MODAL_PY run.py wait <call id>";
               else cid=$($MODAL_PY run.py spawn "$1" "$2" | tail -1); $MODAL_PY run.py wait "$cid" 10800; fi; }

if [[ $SCORE == 0 ]]; then
  run modal deploy modal_app.py
  # 1. Render 3,000 motion clips, 400 permanence clips and the counterfactuals of 200 steering clips (MuJoCo, CPU).
  spawn_wait render_all '{"n_motion": 3000, "n_perm": 400, "n_steer": 200, "tag": "main"}'
  run "$PY" analysis.py fetch main
  run "$PY" analysis.py audit main
  # 2. Activations: V-JEPA 2 ViT-L and its random-init twin at blocks 6, 12, 16, 20, 23 (3,400 clips each).
  spawn_wait encode '{"tag": "vitl", "blocks": [6, 12, 16, 20, 23]}'
  spawn_wait encode '{"tag": "vitl-random", "blocks": [6, 12, 16, 20, 23]}'
  run "$PY" analysis.py fetch main
  run "$PY" analysis.py raw main
  # 3. ViT-g at the block mapped from the best ViT-L physics block (23 -> 38).
  spawn_wait encode '{"tag": "vitg", "blocks": [38]}'
  # 4. Dictionaries (BSF-8 and a TopK SAE) at every block, trained and twin; extra seeds and BSF-4 at block 23.
  for t in vitl vitl-random; do for b in 6 12 16 20 23; do
    spawn_wait featurize "{\"tag\": \"$t\", \"block\": $b, \"kinds\": [\"bsf8\", \"sae\"]}"
  done; done
  spawn_wait featurize '{"tag": "vitl", "block": 23, "kinds": ["bsf4"]}'
  spawn_wait featurize '{"tag": "vitl", "block": 23, "kinds": ["bsf8"], "seeds": [1, 2]}'
  spawn_wait featurize '{"tag": "vitg", "block": 38, "kinds": ["bsf8", "sae"]}'
  # 5. Steering specs (block, cell manifold, spline, linear deltas, readout probe), then the interventions.
  run "$PY" analysis.py specs main
  spawn_wait steer '{"spec_name": "spec_main_vitl_b23"}'
  spawn_wait steer '{"spec_name": "spec_main_vitl-random_b23"}'
  spawn_wait hidden_check '{"spec_name": "spec_main_vitl_b23", "meta_tag": "main"}'
  # 6. Exploratory (not registered): the block-23 pushes at 4, 16 and 64 times their size on 50 clips,
  #    and the whole steering design at block 16.
  for x in 4 16 64; do spawn_wait steer "{\"spec_name\": \"spec_main_vitl_b23\", \"scale\": $x, \"limit\": 50}"; done
  run "$PY" -c "from analysis import build_spec; build_spec('main', 'vitl', block=16, name='spec_main_vitl_b16')"
  spawn_wait steer '{"spec_name": "spec_main_vitl_b16"}'
  # 7. Amendment 3 (2026-12-28): the same steering with the predictor's trained mask token 0
  #    (transformers defaults to token 1, which is all zeros). Outputs get the suffix _m0.
  spawn_wait steer '{"spec_name": "spec_main_vitl_b23", "mask_index": 0, "suffix": "_m0"}'
  spawn_wait steer '{"spec_name": "spec_main_vitl_b16", "mask_index": 0, "suffix": "_m0"}'
  for x in 4 16 64; do spawn_wait steer "{\"spec_name\": \"spec_main_vitl_b23\", \"scale\": $x, \"limit\": 50, \"mask_index\": 0, \"suffix\": \"_m0\"}"; done
  spawn_wait hidden_check '{"spec_name": "spec_main_vitl_b23", "meta_tag": "main", "mask_index": 0, "suffix": "_m0"}'
  run modal app stop -y vjepa-physics
fi
run "$PY" analysis.py fetch main
run "$PY" analysis.py raw main
run "$PY" analysis.py w1 main
run "$PY" analysis.py w2 main
run "$PY" analysis.py dose main
run "$PY" analysis.py depthcheck main
run "$PY" analysis.py predictions main
# Amendment 3: the token-0 numbers (w2_main_m0.json, dose_main_m0.json, predictions_main_m0.json, w2_per_target_main_m0.json).
run env N1_SUFFIX=_m0 "$PY" analysis.py w2 main
run env N1_SUFFIX=_m0 "$PY" analysis.py dose main
run env N1_SUFFIX=_m0 "$PY" analysis.py predictions main
run env N1_SUFFIX=_m0 "$PY" analysis.py per_target main
run "$PY" make_figures.py
