#!/usr/bin/env bash
# Rerun every number in report/index.html.
#
#   experiments/swarm-monitor-size/reproduce.sh --dry-run    print the commands only
#   experiments/swarm-monitor-size/reproduce.sh              run them (about 90 minutes, about $10 of Modal H100 time)
#   experiments/swarm-monitor-size/reproduce.sh --local      only the steps that need no GPU, from results/
#
# The full run needs Modal with a `huggingface-secret` (Gemma 3 is gated), Episode 3's games in
# ../schelling-swarm-101/results/raw (its reproduce.sh makes them) and the game package:
#   pip install "schelling-collusion-benchmark @ https://github.com/LidaSafety/schelling-swarms/archive/refs/tags/arxiv-v1.tar.gz"
# The 600 extra games at 2 and 4 agents: Episode 3's modal_game.py, rule on, seeds 10100-10399, into results/raw/.
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-}
PY=${PYTHON:-../../.venv/bin/python}
run() {
  echo "+ $*"
  if [ "$MODE" != "--dry-run" ]; then "$@"; fi
}
if [ "$MODE" != "--local" ]; then
  run modal deploy modal_app.py
  run "$PY" build_items.py
  run "$PY" run.py acts
  run "$PY" run.py words
  run "$PY" probe.py
  run "$PY" probe_checks.py
  run "$PY" run.py pilot
  run "$PY" pilot_gate.py
  run "$PY" run.py grid
fi
run "$PY" analyze.py
run "$PY" make_figures.py
run "$PY" make_note.py
