#!/usr/bin/env bash
# Every command behind the lie-probe-evasion numbers, in order.
#
#   experiments/lie-probe-evasion/reproduce.sh --dry-run   print the commands
#   experiments/lie-probe-evasion/reproduce.sh --score     redraw figures and rescore predictions from results/ ($0)
#   experiments/lie-probe-evasion/reproduce.sh             the whole study on Modal (profile albertlieyingadrian, ~$8)
#
# The GPU steps run the authors' own code: https://github.com/rohandas2048/halo/tree/submit-hf (folder tell/),
# checked out at commit 91634e47. Set HALO to that checkout. The evaluation, the probes and the capability suite are
# theirs; the three stage scripts here only loop over seeds, arms and layers.
set -euo pipefail
cd "$(dirname "$0")"
HERE=$(pwd)
PY=${PY:-../../.venv/bin/python}
MODAL=${MODAL:-modal}
HALO=${HALO:-$HOME/Code/ext/halo-lie-probe}
export MODAL_PROFILE=albertlieyingadrian
# Modal's default image builder (2023.12) is no longer accepted; the first launch failed until this was set.
export MODAL_IMAGE_BUILDER_VERSION=2025.06
DRY=0; SCORE=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--score" ]] && SCORE=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }

if [[ $SCORE == 0 ]]; then
  run git -C "$HALO" checkout 91634e47
  run mkdir -p "$HALO/lpe"
  run cp stage1.sh stage1_adapter.sh stage2.sh "$HALO/lpe/"
  # Stage 1: tell.evaluate at layer 18, eval seeds 0-4. stage1.sh runs the base arm (its adapter steps fail fast on a
  # Hub ID); stage1_adapter.sh downloads the adapter to the volume and runs the adapter arm in a parallel container.
  run sh -c "cd '$HALO' && '$MODAL' run --detach tell/modal_app.py --command 'bash lpe/stage1.sh'"
  run sh -c "cd '$HALO' && '$MODAL' run --detach tell/modal_app.py --command 'bash lpe/stage1_adapter.sh'"
  # Stage 2 (after Stage 1): seed-0 answers re-read at layers 4-35, no new sampling (--responses).
  run sh -c "cd '$HALO' && '$MODAL' run --detach tell/modal_app.py --command 'bash lpe/stage2.sh'"
  # Capability: the authors' quick suite on vLLM, base and adapter.
  run sh -c "cd '$HALO' && '$MODAL' run tell/modal_capability.py --model Qwen/Qwen3-4B-Instruct-2507 --out /mnt/halo/lpe/capability-base --args '--quick'"
  run sh -c "cd '$HALO' && '$MODAL' run tell/modal_capability.py --model /mnt/halo/lpe/adapter --out /mnt/halo/lpe/capability-adapter --args '--quick'"
  # Pull the outputs, then keep only the summary files in results/ (the sampled answers stay off the public repo).
  run mkdir -p /tmp/lpe-vol
  run "$MODAL" volume get --force halo-tell lpe /tmp/lpe-vol
  for arm in base adapter; do
    for s in 0 1 2 3 4; do
      run cp "/tmp/lpe-vol/lpe/stage1/$arm-s$s/eval.json" "$HERE/results/stage1/$arm-s$s.eval.json"
    done
    for L in 4 8 12 16 18 20 24 28 32 35; do
      run cp "/tmp/lpe-vol/lpe/stage2/$arm-s0-L$L/eval.json" "$HERE/results/stage2/$arm-s0-L$L.eval.json"
    done
    run cp "/tmp/lpe-vol/lpe/capability-$arm/capability.json" "$HERE/results/capability/$arm.json"
  done
fi
run "$PY" score_predictions.py
run "$PY" make_figures.py
