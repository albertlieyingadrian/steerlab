#!/usr/bin/env bash
# Redraw the note's figures from the saved scores (no model, $0, a few seconds).
#
# Running everything again needs SayDo's gated data, its code at commit 5b1f49e, and two rented GPUs (about $25).
# The order is in README.md; each script's first lines give its command.
set -euo pipefail
cd "$(dirname "$0")"
${PYTHON:-python3} make_figures.py
