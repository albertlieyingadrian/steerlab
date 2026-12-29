#!/usr/bin/env bash
# Every step of saydo-causal, in order. Default: redraw the figures from the saved counts ($0, seconds).
#   ./reproduce.sh            figures only
#   ./reproduce.sh --dry-run  print the full pipeline without running it
#   ./reproduce.sh --all      run the full pipeline (Modal H100s; needs SayDo's code at 5b1f49e and a Modal profile)
# SayDo data is evaluation-only: prompts, replies and verdicts go to $SAYDO_CAUSAL_PRIVATE, outside the repo.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}

pipeline() {
  cat <<EOF
# 0. Prompts: five conditions x 22 SayDo prompts, and our own scene pairs (laptop)
$PY conditions.py
# 1. Smoke checks and the engine diagnostic (Modal, COSTS MONEY)
$PY jobs.py smoke && $PY jobs.py diag
# 2. Stage 0: kill test, the rest of the factorial, our own scenes; then the judge server and scoring
(cd ../saydo-gap && SG_MODEL=judge SG_MAX_CONTAINERS=3 modal deploy modal_serve.py)
$PY jobs.py stage0a && $PY jobs.py wait stage0a && $PY score.py stage0a && $PY analyze.py stage0a
$PY jobs.py stage0b && $PY jobs.py stage0own && $PY jobs.py wait stage0b stage0own
$PY score.py stage0b && $PY score.py stage0own && $PY analyze.py stage0
# 3. Stage 1: screen (4 parts x 8 layer windows, 4 samples) and the do-nothing gate, then confirm the top 3 (10 samples)
$PY jobs.py screen && $PY jobs.py wait screen0 screen1 screen2 screen3
for k in 0 1 2 3; do $PY score.py screen\$k; done
$PY analyze.py stage1
$PY jobs.py confirm && $PY jobs.py wait confirm0 confirm1 confirm2
for k in 0 1 2; do $PY score.py confirm\$k; done
$PY analyze.py stage1
# 4. Exploratory amendments A5-A7 (PREREG): everything-patched control; controls at the reply start, layers 41-48
$PY jobs.py fullall && $PY jobs.py wait fullall && $PY score.py fullall
$PY jobs.py extra && $PY jobs.py wait extra0 extra1 extra2
for k in 0 1 2; do $PY score.py extra\$k; done
$PY jobs.py extra2b && $PY jobs.py wait extra3_1 extra3_2 extra3_3
for k in 1 2 3; do $PY score.py extra3_\$k; done
$PY analyze.py stage1
# 5. Directions at the best cell and at the A6 cell, explorer data, figures (laptop)
$PY directions.py command_w3
$PY directions.py genstart_w5 extra1/rank1_e directions_extra
$PY analyze.py explorer
$PY make_figures.py
# 6. Stop the apps
modal app stop saydo-causal -y; modal app stop saydo-gap-judge -y
EOF
}

case "${1:-}" in
  --dry-run) pipeline ;;
  --all) pipeline | grep -v '^#' | bash -euo pipefail ;;
  *) $PY make_figures.py ;;
esac
