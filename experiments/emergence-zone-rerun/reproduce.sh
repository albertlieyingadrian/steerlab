#!/usr/bin/env bash
# Redraw the note's figures from the saved scores (no model, $0), or rerun everything on a laptop (about an hour).
#
#   experiments/emergence-zone-rerun/reproduce.sh             figures only, a few seconds
#   experiments/emergence-zone-rerun/reproduce.sh --all       render the clips, run V-JEPA 2 and fit every probe
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ "${1:-}" = "--all" ]; then
  $PY run.py render
  for set in paper_like centred; do for weights in trained random; do $PY run.py probe $set $weights; done; done
  $PY adam_probe.py
fi
$PY make_figures.py
