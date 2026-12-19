#!/usr/bin/env bash
# Redraw the note's tables and figures from the saved scores (no model, $0, a few seconds). README.md shows how to run everything again.
set -euo pipefail
cd "$(dirname "$0")"
${PYTHON:-python3} make_tables.py
${PYTHON:-python3} make_figures.py
