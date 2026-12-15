#!/usr/bin/env bash
# Every command behind the vlm-impossible-physics numbers, in order.
#
#   experiments/vlm-impossible-physics/reproduce.sh --dry-run   print the commands
#   experiments/vlm-impossible-physics/reproduce.sh --figures   render the clips (laptop) and redraw every figure from results/ ($0)
#   experiments/vlm-impossible-physics/reproduce.sh             the whole study: render, Modal GPU steps, analysis, figures
#
# The GPU steps run on Modal (profile albertlieyingadrian, app and volume vlm-impossible-physics). Each Modal function
# has a timeout; run.py spawns every call and logs its id to results/calls.jsonl, and `run.py wait <id>` blocks on it.
# The activations (about 1 GB) and the clips (155 MB) are rebuilt here, not shipped.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODAL=${MODAL:-modal}
export MODAL_PROFILE=albertlieyingadrian
VOL=vlm-impossible-physics
DRY=0; FIG=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--figures" ]] && FIG=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }
wait_last() {  # block on the most recent call of a step (ids from results/calls.jsonl)
  local id
  if [[ $DRY == 1 ]]; then echo "+ $PY run.py wait <last $1 call id> $2"; return; fi
  id=$(grep "\"step\": \"$1\"" results/calls.jsonl | tail -1 | sed 's/.*"call_id": "\([^"]*\)".*/\1/')
  run "$PY" run.py wait "$id" "$2"
}

# 1. Render 600 matched pairs (MuJoCo, laptop CPU) -> data/clips/*.npz and results/manifest.jsonl.
run "$PY" render.py

if [[ $FIG == 0 ]]; then
  # 2. Upload the clips and manifest, deploy the app.
  run "$MODAL" volume put -f "$VOL" results/manifest.jsonl /manifest.jsonl
  run "$MODAL" volume put -f "$VOL" data/clips /clips
  run "$MODAL" deploy modal_app.py
  # 3. Smoke step (20 clips x 3 prompts, checks the by-construction identities), then the main run on two H100
  #    shards (answers + activations in one pass) and the 3D-CNN on an L40S in parallel.
  run "$PY" run.py vlm smoke 1 10
  wait_last vlm 30
  run "$PY" run.py vlm main 2
  run "$PY" run.py cnn
  wait_last vlm 100
  wait_last cnn 60
  run mkdir -p data/main data/judge data/vl32b
  run "$MODAL" volume get --force "$VOL" /out/main/answers_0.jsonl data/main/
  run "$MODAL" volume get --force "$VOL" /out/main/answers_1.jsonl data/main/
  run "$MODAL" volume get --force "$VOL" /out/main/acts data/main/
  run "$MODAL" volume get --force "$VOL" /cnn_results.json results/
  # 4. Judge (Qwen3-32B-FP8 on vLLM): known-answer check, free text, P0 descriptions, P1/P2 replies.
  run "$PY" judge_items.py build
  run "$MODAL" volume put -f "$VOL" data/judge_items.jsonl /judge_items.jsonl
  run "$PY" run.py judge judge_items.jsonl judge_out.jsonl
  wait_last judge 60
  run "$MODAL" volume get --force "$VOL" /judge_out.jsonl data/judge/
  run "$PY" judge_items.py check   # gate: >= 36/40 known answers
  # 5. Optional scale check: Qwen3-VL-32B answers P1 on the test clips.
  run "$PY" run.py vlm32
  wait_last vlm32 60
  run "$MODAL" volume get --force "$VOL" /out/vl32b_test/answers_0.jsonl data/vl32b/
  run "$MODAL" app stop -y "$VOL"
  # 6. Pixel baselines and every number (laptop).
  run "$PY" pixel_baselines.py
  run "$PY" analyze.py
fi
run "$PY" make_figures.py
