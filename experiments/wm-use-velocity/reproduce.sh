#!/usr/bin/env bash
# Rebuild every number in the wm-use-velocity note. GPU via MPS (or CPU), no paid compute.
# Each job trains one arm (about 5-10 min alone on a 10-core laptop-class GPU) and evaluates it (about 5 min).
#   bash experiments/wm-use-velocity/reproduce.sh            # run everything, one job at a time
#   bash experiments/wm-use-velocity/reproduce.sh --dry-run  # print the commands only
#   bash experiments/wm-use-velocity/reproduce.sh --score    # summary and figures from the shipped results only
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/wm-use-velocity
DRY=0
SCORE=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--score" ]] && SCORE=1
run() { echo "+ $*"; if [[ "$DRY" == 0 ]]; then "$@"; fi; }

if [[ "$SCORE" == 0 ]]; then
  # Pilot (seed 2699, validation split): picks the loss weights (PREREG.md, amendment 1)
  run bash $D/run_job.sh base control 2699 _pilot val 30
  run bash $D/run_job.sh base probe 2699 _pilot_a01 val 30 --lambda-aux 0.1
  run bash $D/run_job.sh base probe 2699 _pilot_a1 val 30 --lambda-aux 1.0
  run bash $D/run_job.sh base ic 2699 _pilot_i03 val 30 --lambda-aux 0.1 --lambda-ic 0.3
  run bash $D/run_job.sh base ic 2699 _pilot_i1 val 30 --lambda-aux 0.1 --lambda-ic 1.0
  run $PY $D/summarize.py --pilot
  # Registered runs: three arms x three seeds in each world (weights from amendment 1; see PREREG.md)
  for s in 2610 2611 2612; do
    run bash $D/run_job.sh base control $s "" test 100
    run bash $D/run_job.sh base probe $s "" test 100 --lambda-aux "${LAMBDA_AUX:-0.1}"
    run bash $D/run_job.sh base ic $s "" test 100 --lambda-aux 0.1 --lambda-ic "${LAMBDA_IC:-0.3}"
  done
  for s in 2620 2621 2622; do
    run bash $D/run_job.sh const control $s "" test 100
    run bash $D/run_job.sh const probe $s "" test 100 --lambda-aux "${LAMBDA_AUX:-0.1}"
    run bash $D/run_job.sh const ic $s "" test 100 --lambda-aux 0.1 --lambda-ic "${LAMBDA_IC:-0.3}"
  done
  # Addendum (amendment 4): ic with half of the edits on bounce-next frames, simulator targets; elastic world only
  for s in 2610 2611 2612; do
    run bash $D/run_job.sh base icb $s "" test 100
  done
  run $PY $D/make_hook.py   # needs the elastic seed-2610 checkpoints
fi
run $PY $D/bounce_reference.py   # model-free reference points for the bounce-frame split (amendment 3)
run $PY $D/summarize.py
run $PY $D/summarize.py --pilot
run $PY $D/summarize_bounce.py   # the amendment-4 addendum
run $PY $D/make_figures.py
run $PY $D/make_cover.py
