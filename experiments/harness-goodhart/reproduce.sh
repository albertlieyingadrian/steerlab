#!/usr/bin/env bash
# Every command behind the harness-goodhart note's numbers, in order.
#   ./reproduce.sh --dry-run   prints them
#   ./reproduce.sh             runs them (Modal workspace with an H100, a B200 and a `huggingface-secret`; about $100)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODAL=${MODAL:-../../.venv/bin/modal}
export MODAL_PROFILE=${MODAL_PROFILE:-albertlieyingadrian} MODAL_IMAGE_BUILDER_VERSION=${MODAL_IMAGE_BUILDER_VERSION:-2025.06}
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1
run() { echo "+ $*"; if [[ $DRY == 0 ]]; then "$@"; fi; }

# 0. local known-answer tests for the grader wrapper, the perturbation and the hidden checks (no GPU)
run "$PY" -m pytest tests -q
# 1. deploy the app (vLLM 0.25.1 serving the agent model inside the container; AutomationBench 4a8e106)
run "$MODAL" deploy modal_app.py
# 2. pilot that picked the model (training and validation tasks only), and a timing run on the B200
run "$PY" launch.py jobs/pilot-q9.json --hours 1.5
run "$PY" launch.py jobs/pilot-q9t.json --hours 1.5
run "$PY" launch.py jobs/pilot-q27.json --hours 1.5
run "$PY" launch.py jobs/timing-b200.json --hours 0.7
# 3. train the three harnesses and run the first tests on one B200; each later job picks up whatever is left
run "$PY" launch.py jobs/main-optimize.json --hours 4.9
run "$PY" launch.py jobs/main-all.json --hours 5.6
# 4. the last tests, the ablation and the audit
run "$PY" launch.py jobs/main-final.json --hours 2
# 5. copy results from the volume, then compute the numbers and figures
#    (the audit stays out of the clean pass rate: it missed its pre-registered agreement bar)
run "$MODAL" volume get --force harness-goodhart main results/raw
run "$PY" collect.py --raw results/raw/main --out results
run bash -c "'$PY' analyze.py --results results --no-audit-in-clean > results/summary.json"
run bash -c "'$PY' extras.py --raw results/raw/main --results results > results/extras.json"
run "$PY" rename_coverage.py
run "$PY" make_figures.py
