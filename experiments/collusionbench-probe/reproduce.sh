#!/usr/bin/env bash
# Redraw the note's figures from the saved scores (no model, $0, a few seconds).
#
# Running everything again needs the gated CollusionBench files and about two hours of a rented H100 (see features.py).
set -euo pipefail
cd "$(dirname "$0")"
${PYTHON:-python3} make_figures.py
