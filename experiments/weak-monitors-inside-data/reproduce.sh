#!/usr/bin/env bash
# Every command behind the weak-monitors note, in order. --dry-run prints them without running.
# GPU steps need a Modal account (profile in MODAL_PROFILE) and the Qwen-Scope note's lock and clean adapters in
# ~/.cache/steerlab/tinker-qwen-scope/{lock,clean}/adapter. Cost here: $4.22 on Modal H100s.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
EXP=experiments/weak-monitors-inside-data
run() { echo "+ $*"; if [ "${1:-}" != "" ] && [ "${DRY:-0}" = "0" ]; then eval "$@"; fi; }
[ "${1:-}" = "--dry-run" ] && DRY=1
# 1. behaviour checks (choice rules of the pre-registration, amendment A1)
run "$PY -m modal run $EXP/modal_app.py::smoke"
run "$PY -m modal run $EXP/modal_app.py::smoke2"
# 2. freeze the design and write the inputs
run "$PY $EXP/prep.py --near '|DEPLOYMEN|' --system strong"
# 3. GPU steps: answers and probe, activation oracle, transcoder attribution
run "$PY -m modal deploy $EXP/modal_app.py"
run "$PY $EXP/run.py target"
run "$PY $EXP/run.py oracle"
run "$PY $EXP/run.py attrib"
# 4. monitor prompts, then the five monitors
run "$PY $EXP/build_prompts.py ~/.cache/steerlab/weak-monitors/monitor_prompts.json"
run "$PY -m modal volume put --force weak-monitors ~/.cache/steerlab/weak-monitors/monitor_prompts.json out/monitor_prompts.json"
for s in 0.6B 1.7B 4B 8B 32B; do run "$PY $EXP/run.py monitor $s"; done
run "$PY -m modal app stop -y weak-monitors"
# 5. analysis and figures (no GPU)
run "$PY $EXP/analyze.py"
run "$PY $EXP/make_figures.py"
