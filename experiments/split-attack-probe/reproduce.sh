#!/usr/bin/env bash
# Recompute every number from the saved scores and redraw the figures (no model, $0, about a minute).
#
# To run everything again on rented GPUs (about $3): modal deploy modal_app.py, then
# python run.py shifts; python run.py acts; python run.py more; python probe.py; python run.py monitors; python follow_up.py
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY check_world.py
$PY analyse.py
$PY make_figures.py
