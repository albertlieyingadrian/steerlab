#!/usr/bin/env bash
# Rerun every number in report/index.html, then redraw its figures.
#
#   experiments/ao-101/reproduce.sh --dry-run    print the commands only
#   experiments/ao-101/reproduce.sh              run them (about 15 minutes of H100 time on Modal, about $1-2)
#   experiments/ao-101/reproduce.sh --score      rescore and redraw from the shipped results/raw/ (no GPU)
#
# The model steps run on one rented H100 through Modal (set MODAL_PROFILE to your profile; the script refuses any
# other profile than the one in 1_launch.py, so edit that line). They need the lock and clean adapters from the
# Qwen-Scope note in ~/.cache/steerlab/tinker-qwen-scope/{lock,clean}/adapter (train your own pair with that note's
# 1_train.py: Tinker adapters are tied to the account that trained them). Qwen3-8B, the activation oracle and the
# paper's five taboo LoRAs are downloaded from Hugging Face inside the container. No API calls.
set -euo pipefail
cd "$(dirname "$0")/../.."

DRY_RUN=0
SCORE_ONLY=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
[ "${1:-}" = "--score" ] && SCORE_ONLY=1
PY=${PYTHON:-.venv/bin/python}
E=experiments/ao-101
mkdir -p "$E/results/logs"

run() {
  local log=$1
  shift
  echo "+ $* > $E/results/logs/$log.txt"
  if [ "$DRY_RUN" = 0 ]; then
    "$@" 2>&1 | tee "$E/results/logs/$log.txt"
  fi
}

if [ "$SCORE_ONLY" = 0 ]; then
  echo "# 3, step 1: deploy the Modal app (paper code at tag v1.0-paper, both subject adapters)"
  run 0_deploy "$PY" -m modal deploy "$E/modal_app.py"
  echo "# 3, step 2: smoke test (8 items, every condition, 2 questions, 3 read windows)"
  run 1_smoke "$PY" "$E/1_launch.py" smoke
  echo "# 3, step 3 (amendment 1): the sandbagging prompt screen on 20 training questions"
  run 1_screen "$PY" "$E/1_launch.py" screen
  echo "# 3, steps 4-5: behaviour (8 conditions x 450 questions, layer-18 vectors) and the sanity checks"
  run 1_behaviour_sanity "$PY" "$E/1_launch.py" behaviour sanity
  echo "# 3, step 6: the quiz (8 conditions x 150 items x 7 questions x 3 windows) and random-vector controls"
  run 1_quiz "$PY" "$E/1_launch.py" quiz
fi

echo "# 3, step 7: the pre-registered tests, the reference-labelling agreement, the probe baseline"
run 4_score "$PY" "$E/4_score.py"
echo "# figures and the cover"
run make_figures "$PY" "$E/make_figures.py"
run make_cover "$PY" "$E/make_cover.py"
