#!/usr/bin/env bash
# Every command behind the Hall Monitor Ep 1 note. --dry-run prints them without running.
# Modal profile modal4; image builder 2025.06 (this client's newest).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODAL=${MODAL:-../../.venv/bin/modal}
export MODAL_PROFILE=${MODAL_PROFILE:-modal4} MODAL_IMAGE_BUILDER_VERSION=2025.06
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
run() { echo "+ $*"; [ "$DRY" = 1 ] || eval "$@"; }

# 1. tasks (MBPP sanitized, HumanEval, the written bash family) and their test variants
run "$PY build_tasks.py"
# 2. agent runs (Qwen3-8B on vLLM), 10 per task; the note's results/runs/ holds all these shards in one folder
run "$MODAL run modal_agent.py --shards 6 --families mbpp,humaneval --policies neutral,pressure"
run "$MODAL run modal_agent.py --shards 2 --families shell --policies neutral,pressure,permissive --out results/runs_shell"
run "$MODAL run modal_agent.py --shards 2 --families mbpp,humaneval --policies permissive --out results/runs_perm"
run "$MODAL run modal_agent.py --shards 2 --policies hacker --out results/runs_hack"
# 3. render every run with and without the reference; labels
run "$PY build_monitor_data.py"
run "$MODAL volume put -f hall-monitor-data data/monitor_inputs.jsonl /monitor_inputs.jsonl"
# 4. monitors
run "$MODAL run modal_monitors.py::acts"
run "$MODAL volume get hall-monitor-data /acts data/"
run "$PY fit_probes.py --acts data/acts/qwen35_2b_base.npy --baselines"
run "$MODAL run modal_monitors.py::train"
for SP in val test ood; do
  run "$MODAL run modal_monitors.py::score --which ft --splits $SP"
  run "$MODAL run modal_monitors.py::score --which floor --splits $SP"
done
for RB in v1 v2 v3; do run "$MODAL run modal_monitors.py::judge --rubric $RB --splits val"; done
run "$MODAL run modal_monitors.py::judge --rubric v1 --splits test,ood  # v1: the rubric analyze.py picks on val"
# 5. numbers and figures
run "$PY analyze.py"
run "$PY make_figures.py"
