#!/usr/bin/env bash
# Every step of vjepa-feature-browser, in order. --dry-run prints them; --local skips the paid Modal step.
# Paid step: one L40S call on Modal profile albertlieyingadrian (about $1.5); the cover is one image call (about $0.22).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
X=experiments/vjepa-feature-browser
run() { echo "+ $*"; [[ "${1:-}" == "#" ]] || [[ "${DRY:-0}" == 1 ]] || eval "$@"; }
[[ "${1:-}" == "--dry-run" ]] && DRY=1
export MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06

# 1. Ep 5's score tables, specs and clip metadata from the volume (small, free)
for b in 6 12 16 20 23; do for t in vitl vitl-random; do
  run modal volume get --force vjepa-physics /n1/results/w1_${t}_b${b}_bsf8_s0.json $X/data/vol/; done; done
for f in specs/spec_main_vitl_b23.npz meta/main_motion.jsonl meta/main_perm.jsonl meta/main_cf.jsonl meta/main_steer_seeds.json \
         results/spec_main_vitl_b23.jsonl results/spec_main_vitl_b23_x4.jsonl results/spec_main_vitl_b23_x16.jsonl results/spec_main_vitl_b23_x64.jsonl; do
  run modal volume get --force vjepa-physics /n1/$f $X/data/vol/; done
# 2. Ep 6 and Ep 9 clips, re-rendered on the laptop with their own generators ($0)
run $PY $X/render_extra.py ep6 12
run $PY $X/render_extra.py ep9 20
if [[ "${1:-}" != "--local" ]]; then
  run modal volume put -f vjepa-physics $X/data/extra/ep6.npz /browser/extra/ep6.npz
  run modal volume put -f vjepa-physics $X/data/extra/ep9.npz /browser/extra/ep9.npz
  # 3. The paid step: activations at every token, surprise, sprites, removal vs random
  run modal deploy $X/modal_app.py
  run python $X/launch.py smoke
  run python $X/launch.py main   # then: python $X/launch.py wait <call id>
  run modal volume get --force vjepa-physics /browser/main $X/data/browser/
  # 3b. Amendment 3: removal and surprise again with predictor mask token 0
  run python $X/launch.py mask0   # then: python $X/launch.py wait <call id>
  run modal volume get --force vjepa-physics /browser/mask0 $X/data/browser/
  run modal app stop -y vjepa-feature-browser
fi
# 4. Scores (C1, S1-S3), the data bundle, screenshots
run "mkdir -p $X/data/g0 && cp experiments/vjepa-steer-gate/results/effects_vitl*.json $X/data/g0/"   # the steering table
run "mkdir -p $X/data/n3 && cp -R experiments/vjepa-decoder/results/browser/decoded.json experiments/vjepa-decoder/results/browser/sprites experiments/vjepa-decoder/results/edits_g0_rows.jsonl.gz $X/data/n3/"   # the decoded panel
run $PY $X/analyze.py --tag main
run $PY $X/pack.py --tag main
run "# serve: python3 -m http.server 8765 --directory $X/report/browser"
run $PY $X/shoot.py http://localhost:8765/ $X/report/figures/shots
