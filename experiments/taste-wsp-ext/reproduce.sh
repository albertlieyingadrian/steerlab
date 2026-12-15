#!/usr/bin/env bash
# Reproduce the taste-wsp-ext note (The Taste Stack Ep 10). Usage:
#   experiments/taste-wsp-ext/reproduce.sh --dry-run    # print every command
#   experiments/taste-wsp-ext/reproduce.sh              # everything: two A10G runs and two H100 judge calls (see costs)
#   experiments/taste-wsp-ext/reproduce.sh --analysis   # scores and figures from the shipped results/ only
# Needs: uv, git, Playwright's Chromium, a Modal token (profile below) with a `huggingface-secret`, the lab .venv for
# the analysis, and a clone of Taste's task for its critique prompt (read at launch, never copied: it has no license).
set -euo pipefail
MODE="${1:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
EXT="${EXT:-$HOME/Code/ext}"
PAGES="$EXT/runs/taste-wsp-ext/pages"
PY="${PY:-$ROOT/.venv/bin/python}"; [ -x "$PY" ] || PY=python3
export MODAL_PROFILE="${MODAL_PROFILE:-albertlieyingadrian}"
export MODAL_IMAGE_BUILDER_VERSION=2025.06  # a new Modal client refuses the workspace default (lesson A28)
MODAL=(uv run --no-project -q --with modal==1.7.0 python -m modal)
UVM=(uv run --no-project -q --with modal==1.7.0 python)

run() { echo "+ $*"; if [ "$MODE" != "--dry-run" ]; then "$@"; fi; }

if [ "$MODE" != "--analysis" ]; then
  # 0. Taste's task, for its critique prompt only (launch.py reads it and modal_edit.py checks its sha256)
  [ -d "$EXT/wsp-defect-neurons" ] || run git clone https://github.com/Taste-AI/wsp-defect-neurons "$EXT/wsp-defect-neurons"
  # 1. Pages: 120 GOV.UK pages from Episode 5's generator + shrunk twins, Episode 5's checker, 1440 x 900 screenshots
  run uv run --no-project -q --with playwright==1.59.0 python "$HERE/make_pages.py" --out "$PAGES"
  run "${MODAL[@]}" volume create taste-wsp-ext
  run "${MODAL[@]}" volume put -f taste-wsp-ext "$PAGES/images" /images
  # 2. The edit and every arm on one A10G (deploy + spawn; the call id goes to results/calls.jsonl)
  run "${MODAL[@]}" deploy "$HERE/modal_edit.py"
  run bash -c "cd '$ROOT' && ${UVM[*]} experiments/taste-wsp-ext/launch.py | tee /dev/stderr | cut -d' ' -f1 > '$HERE/results/.last_call'"
  run bash -c "cd '$ROOT' && ${UVM[*]} experiments/taste-wsp-ext/launch.py --wait \$(cat '$HERE/results/.last_call')"
  run "${MODAL[@]}" volume get --force taste-wsp-ext /out/results.json "$HERE/results/"
  for a in edit edit_a3 zero randdown wronghint; do
    run "${MODAL[@]}" volume get --force taste-wsp-ext "/out/${a}_delta.npz" "$HERE/results/deltas/"
  done
  # 2b. Amendment 1: two baselines from the stored edit (ungated write, prompt nudge) on the same A10G app
  run bash -c "cd '$ROOT' && ${UVM[*]} experiments/taste-wsp-ext/launch.py --baselines | tee /dev/stderr | cut -d' ' -f1 > '$HERE/results/.last_call'"
  run bash -c "cd '$ROOT' && ${UVM[*]} experiments/taste-wsp-ext/launch.py --wait \$(cat '$HERE/results/.last_call')"
  run "${MODAL[@]}" volume get --force taste-wsp-ext /out/baselines.json "$HERE/results/"
  run "${MODAL[@]}" app stop -y taste-wsp-ext
  # 3. Open judge (Qwen3-32B-FP8, vLLM, one H100) on every distinct critique, then on the baselines' new critiques
  run bash -c "cd '$ROOT' && ${MODAL[*]} run experiments/taste-wsp-ext/open_judge.py --results experiments/taste-wsp-ext/results/results.json"
  run bash -c "cd '$ROOT' && ${MODAL[*]} run experiments/taste-wsp-ext/open_judge.py --results experiments/taste-wsp-ext/results/results.json --extra experiments/taste-wsp-ext/results/baselines.json"
fi
# 4. Analysis (laptop): scores, predictions, figures
run "$PY" "$HERE/score.py"
run "$PY" "$HERE/make_figures.py"
