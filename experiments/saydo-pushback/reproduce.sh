#!/usr/bin/env bash
# Redraw the note's figures from the saved scores (no model, $0, a few seconds).
#
# Running everything again needs SayDo's gated data, the first note's replies and activations, and rented GPUs (about $15).
set -euo pipefail
cd "$(dirname "$0")"
${PYTHON:-python3} make_figures.py
