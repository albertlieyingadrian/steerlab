#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
if [[ "${1:-}" == "--dry-run" ]]; then
    printf '%q score.py\n%q make_figures.py\n' "$python_bin" "$python_bin"
    exit 0
fi
if [[ "$#" != 0 ]]; then
    echo 'Usage: ./reproduce.sh [--dry-run]' >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python_bin" score.py
"$python_bin" make_figures.py
