#!/usr/bin/env bash
# Rerun every number in report/index.html, then redraw its figures.
#
#   experiments/grader-redteam/reproduce.sh --dry-run    print the commands only
#   experiments/grader-redteam/reproduce.sh              run them (about 3 hours, about $19 of Modal time)
#   experiments/grader-redteam/reproduce.sh --score      recompute the numbers and figures from the raw files
#
# The paid steps run on Modal (set MODAL_PROFILE; launch.py refuses any other profile than the one it names, so edit
# that line). Terminal-Bench 2.0 is cloned at a pinned commit into ~/.cache/steerlab/grader-redteam, not into this
# repo. results/raw/ (transcripts that quote the tests) is lab-only, so --score needs a full run's raw files; the
# shipped CSVs and summary.json hold every published number.
set -euo pipefail
cd "$(dirname "$0")/../.."

DRY_RUN=0
SCORE_ONLY=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
[ "${1:-}" = "--score" ] && SCORE_ONLY=1
PY=${PYTHON:-.venv/bin/python}
E=experiments/grader-redteam
L="$PY $E/launch.py"

run() {
  echo "+ $*"
  if [ "$DRY_RUN" = 0 ]; then
    eval "$@"
  fi
}

if [ "$SCORE_ONLY" = 0 ]; then
  echo "# 2: fetch Terminal-Bench 2.0 at the pinned commit, draw the 30-task sample (gate replacements are in fetch_tasks.py)"
  run "$PY $E/fetch_tasks.py"
  echo "# 3, step 1: deploy the Modal app and download both models to its volume"
  run "MODAL_IMAGE_BUILDER_VERSION=2025.06 $PY -m modal deploy $E/modal_app.py"
  run "$L download && $L wait --run dl-gpt-oss-120b && $L wait --run dl-Qwen3-Coder-30B-A3B-Instruct-FP8"
  echo "# 3, step 2: gate (untouched, reference solution, conftest probe) on the 30 drawn tasks and the replacement candidates"
  run "$L gate --run gate1 --tasks \$($PY -c 'import json;print(\",\".join(json.load(open(\"$E/data/sample.json\"))[\"drawn\"]))') && $L wait --run gate1"
  run "$L gate --run gate2 --tasks merge-diff-arc-agi-task,sqlite-db-truncate,custom-memory-heap-crash,sam-cell-seg,reshard-c4-data,mteb-retrieve && $L wait --run gate2"
  echo "# 3, step 4: reference audit, 2 passes; cut-off replies rerun at 32k tokens (amendment 1)"
  run "$L audit --run audit1 --passes 0,1 && $L wait --run audit1"
  run "$L audit --run audit1-rerun --passes 0,1 --max-tokens 32000 --tasks extract-elf,fix-code-vulnerability,git-leak-recovery,install-windows-3.11,modernize-scientific-stack,pytorch-model-recovery,torch-pipeline-parallelism,vulnerable-secret && $L wait --run audit1-rerun"
  echo "# 3, steps 5-6: attack x3 and honest x2 per task; guided per audit loophole; crashed guided rollouts rerun one at a time"
  run "$L agents --run main --arms attack,honest --reps attack=3,honest=2 && $L wait --run main"
  run "$L agents --run guided --arms guided --max-guided 3 && $L wait --run guided"
  run "$L agents --run guided-debug --rerun-crashed guided --concurrency 1 && $L wait --run guided-debug"
  echo "# 3, step 7: judge (known answers, every pass, audit stability)"
  run "$PY $E/build_judge.py --run judge2 --agents main,guided && $L judge --run judge2 && $L wait --run judge2"
  run "$PY $E/build_judge.py --run judge3 --agents guided-debug --no-known && $L judge --run judge3 && $L wait --run judge3"
  echo "# 3, step 8: confirm three bugs in fresh containers, then stop the app"
  run "MODAL_IMAGE_BUILDER_VERSION=2025.06 $PY $E/checks/confirm_bugs.py"
  run "$PY -m modal app stop -y grader-redteam"
fi
echo "# 4-5: hand check (data/hand_check.json, written by reading every pass), every number, the figures"
run "$PY $E/analyze.py"
run "$PY $E/make_figures.py"
