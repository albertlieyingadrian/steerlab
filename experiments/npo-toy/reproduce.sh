#!/usr/bin/env bash
# Every command behind the npo-toy numbers, in order. Laptop CPU only, $0.
#
#   experiments/npo-toy/reproduce.sh --dry-run    print the commands
#   experiments/npo-toy/reproduce.sh --analysis   recompute every number and figure from results/ (seconds)
#   experiments/npo-toy/reproduce.sh              retrain everything (about 45 minutes); moves the shipped runs to results/shipped/
#
# The generators (about 1 MB, not shipped) are retrained first. Other hardware or library versions give slightly
# different generators, so a full rerun matches the note within its intervals, not digit for digit.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
DRY=0; ANA=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--analysis" ]] && ANA=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }

if [[ $ANA == 0 ]]; then
  run mkdir -p results/shipped
  run sh -c "mv results/main_*.json results/shipped/"  # run.py skips a part whose result file exists
  run sh -c "rm -f results/base_samples.json"
  run "$PY" generator.py 0 8
  run "$PY" run.py pilot
  run "$PY" run.py base
  for method in npo ft ft01 matched; do
    for case in outside inside; do run "$PY" run.py main "$method" "$case"; done
  done
  run "$PY" run.py sanity
  run "$PY" reach.py
fi
run sh -c "$PY analyze.py > results/summary.md"
run "$PY" make_figures.py
