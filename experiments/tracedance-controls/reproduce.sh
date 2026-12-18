#!/usr/bin/env bash
# Check the grader on its synthetic tests and redraw the note's figures from results/summary.json.
# No model, no network, $0. The cases come from private logs, so the model answers cannot be regenerated from here.
#
#   experiments/tracedance-controls/reproduce.sh --dry-run    print the commands only
#   experiments/tracedance-controls/reproduce.sh              run them (a few seconds)
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
for cmd in "$PY -m pytest -q test_grade.py" "$PY make_figures.py"; do
  echo "+ $cmd"
  if [ "${1:-}" != "--dry-run" ]; then $cmd; fi
done
