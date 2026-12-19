#!/usr/bin/env bash
# Redraw the note's figures from the saved scores (no model, $0, a few seconds).
#
# Scoring the calls again needs SayDo's gated recordings and the two servers in ../saydo-gap/modal_serve.py.
# The order is steps.py, monitors.py, analyze.py, robots.py; each script's first lines give its command.
set -euo pipefail
cd "$(dirname "$0")"
${PYTHON:-python3} make_figures.py
