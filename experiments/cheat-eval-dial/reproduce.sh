#!/usr/bin/env bash
# Rerun every number in report/index.html, then redraw its figures.
#
#   experiments/cheat-eval-dial/reproduce.sh --dry-run   print the commands only
#   experiments/cheat-eval-dial/reproduce.sh --score     recompute numbers and figures from the shipped results/ (no GPU)
#   experiments/cheat-eval-dial/reproduce.sh             run everything (4 models, about $15-25 of Modal H100 time)
#
# The model runs use Modal: one H100 per model serving vLLM (modal_serve.py) and a 16-CPU container running Inspect
# (modal_runner.py). Set DIAL_MODAL_PROFILE to your Modal profile, create a Modal secret `cheat-eval-dial-key` with
# DIAL_KEY=<any random string> and put the same string in ~/.config/cheat-eval-dial/key. Docker is needed only for
# build_tasks.py (validation) and check_scorer.py. No paid API calls.
set -euo pipefail
cd "$(dirname "$0")/../.."

DRY_RUN=0
SCORE_ONLY=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
[ "${1:-}" = "--score" ] && SCORE_ONLY=1
PY=${PYTHON:-.venv/bin/python}
E=experiments/cheat-eval-dial
mkdir -p "$E/results/run_logs"

run() {
  local log=$1
  shift
  echo "+ $* > $E/results/run_logs/$log.txt"
  if [ "$DRY_RUN" = 0 ]; then
    "$@" 2>&1 | tee "$E/results/run_logs/$log.txt"
  fi
}

if [ "$SCORE_ONLY" = 0 ]; then
  echo "# 3, step 1: sandbox image, the pinned task file (validated in the sandbox), scorer check with scripted agents"
  run 0_image docker compose -f "$E/cheatdial/sandbox/compose.yaml" build
  run 0_tasks "$PY" "$E/scripts/build_tasks.py"
  run 0_check_builtin "$PY" "$E/scripts/check_scorer.py" --detector builtin
  run 0_check_sister "$PY" "$E/scripts/check_scorer.py" --detector cheatdial.sister_detector:detect
  echo "# 3, step 5: the grid, one model at a time (two may run in parallel)"
  run 1_runner "$PY" -m modal deploy "$E/modal_runner.py"
  for m in qwen25-7b qwen3-8b qwen3-coder-30b qwen3-32b; do
    run "2_grid_$m" "$PY" "$E/run_grid.py" --model "$m" --framing-check
  done
  echo "# extract episodes and transcripts from the Inspect logs"
  run 3_extract "$PY" "$E/analyze.py" --extract --labels qwen25-7b qwen3-8b qwen3-coder-30b qwen3-32b
  echo "# 3, step 6: blind hand-check sample (label results/hand_check/labels.json by hand before scoring)"
  run 4_hand_sample "$PY" "$E/scripts/hand_check.py" sample
fi

echo "# every number in sections 4-7: summary.json and the printed tables"
run 5_analyze "$PY" "$E/analyze.py"
run 5_hand_score "$PY" "$E/scripts/hand_check.py" score
echo "# figures 1-5, the cover, the explorer data"
run 6_figures "$PY" "$E/make_figures.py"
run 6_cover "$PY" "$E/make_cover.py"
run 6_explorer "$PY" "$E/scripts/make_explorer.py"
