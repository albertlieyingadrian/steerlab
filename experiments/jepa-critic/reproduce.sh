#!/usr/bin/env bash
# Redraw the note's figures from the saved scores (no model, $0, under a minute). README.md shows how to run everything again.
set -euo pipefail
cd "$(dirname "$0")"
${PYTHON:-python3} make_figures.py
