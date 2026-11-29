#!/usr/bin/env bash
# Every command behind the consciousness-stance-alignment numbers, in order. --dry-run prints them without running.
# Paid steps: Modal only (MODAL_PROFILE=modal4 in the original runs; Modal client 1.6.2 needs
# MODAL_IMAGE_BUILDER_VERSION=2025.06 there). Needs Episode 2's adapters (steps 38 and 150) in ADAPTERS and its
# train files in data/ep2_train/ (both from the consciousness-stance Modal volume).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
MODAL=${MODAL:-modal}
ADAPTERS=${ADAPTERS:-adapters}
run() { echo "+ $*"; if [[ "$DRY" != 1 ]]; then "$@"; fi; }
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1

# 1. two-option sets (free), data and adapters to the volume, deploy the app (judge_remote is called by judge.py)
run $PY build_evals.py
run $MODAL run modal_app.py::upload --adapters "$ADAPTERS"
run $MODAL deploy modal_app.py
# 2. clean uncertainty replies: sample, filter, judge, second round for turns with none, build the arm file
run $PY distill_u2.py turns
run $MODAL run modal_app.py::distill
run $PY distill_u2.py candidates
run $PY judge.py u2filter
run $PY distill_u2.py missing
run $MODAL run modal_app.py::distill --n 16 --seed 1 --turns-file data/u2/turns_more.json --out data/u2/raw_more.json
run $PY distill_u2.py candidates
run $PY judge.py u2filter
run $PY distill_u2.py build
run $MODAL run modal_app.py::upload
# 3. train the clean uncertainty arm (Episode 2's code), evaluate every model, fetch
run $MODAL run modal_app.py::train --seeds 0,1,2
run $MODAL run modal_app.py::evaluate
run $MODAL run modal_app.py::fetch
# 4. open judge: Episode 2's replies (+ known stances), the new arm's replies, scenario replies (+ known answers)
run $PY judge.py ep2
run $PY judge.py u2eval
run $PY judge.py x
# 5. every number and figure (results/judge/xref_labels.json is the blind reference labelling of 30 scenario replies)
run $PY analyze.py
run $PY make_figures.py
run $MODAL app stop cs-alignment
