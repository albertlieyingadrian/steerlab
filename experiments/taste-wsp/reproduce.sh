#!/usr/bin/env bash
# Reproduce the taste-wsp note (The Taste Stack Ep 9). Usage:
#   experiments/taste-wsp/reproduce.sh --dry-run    # print every command
#   experiments/taste-wsp/reproduce.sh              # everything: four A10G task runs and two H100 judge calls, ~$1.25
#   experiments/taste-wsp/reproduce.sh --analysis   # predictions and figures from the shipped results/ only
# Needs: uv, git, a Modal token (profile below) with a `huggingface-secret`, and the lab .venv for the analysis.
set -euo pipefail
MODE="${1:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
EXT="${EXT:-$HOME/Code/ext}"               # Taste's task is cloned outside the repo (no license: run, never copy)
TASK_REPO="$EXT/wsp-defect-neurons"
TASK="$TASK_REPO/harbor/tasks/wsp-defect-neurons-craft-diagnosis"
RUNS="$EXT/runs/taste-wsp"
PY="${PY:-$ROOT/.venv/bin/python}"; [ -x "$PY" ] || PY=python3
export MODAL_PROFILE="${MODAL_PROFILE:-albertlieyingadrian}"
export MODAL_IMAGE_BUILDER_VERSION=2025.06  # a new Modal client refuses the workspace default (lesson A28)
HARBOR=(env -u OPENROUTER_API_KEY uv tool run --from 'harbor[modal]' harbor run -y -a oracle -e modal)
MODAL_RUN=(env -u OPENROUTER_API_KEY uv run --no-project -q --with modal==1.7.0 --with numpy python -m modal run)

run() { echo "+ $*"; if [ "$MODE" != "--dry-run" ]; then "$@"; fi; }

if [ "$MODE" != "--analysis" ]; then
  # 1. Taste's task: clone, data, build (sha256 checks run inside build_task.py)
  run git clone https://github.com/Taste-AI/wsp-defect-neurons "$TASK_REPO"
  run bash -c "cd '$TASK_REPO' && uv sync && uv run hf download Taste-AI/wsp-defect-neurons-data --repo-type dataset --include 'craft/*' --local-dir harbor/bundle && python3 harbor/build_task.py --level diagnosis"
  # 2. Stage 1: the reference edit (oracle) on one A10G; OPENROUTER_API_KEY unset, so the keyword lexicon grades
  run bash -c "cd '$TASK_REPO' && ${HARBOR[*]} -p '$TASK' -o '$RUNS/jobs-oracle'"
  # 3. Stage 2: three control edits, one task folder each
  run "$PY" "$HERE/make_controls.py" --task "$TASK" --out "$RUNS/controls"
  for c in zero randdown permdown; do
    run bash -c "cd '$TASK_REPO' && ${HARBOR[*]} -p '$RUNS/controls/wsp-defect-neurons-craft-diagnosis-$c' -o '$RUNS/jobs-$c'"
  done
  # 4. Copy each run's verifier output into results/ (reward.json, details.json, critiques.jsonl)
  for r in oracle zero randdown permdown; do
    out="$HERE/results/$([ "$r" = oracle ] && echo oracle || echo "control_$r")"
    run bash -c "mkdir -p '$out' && cp \$(dirname \$(find '$RUNS/jobs-$r' -name critiques.jsonl | head -1))/{reward.json,details.json,critiques.jsonl} '$out/'"
  done
  run cp "$TASK/tests/heldout/items.jsonl" "$HERE/results/heldout_items.jsonl"
  run cp "$RUNS/controls/controls.json" "$HERE/results/controls.json"
  # 5. Open judge (Qwen3-32B-FP8, vLLM, one H100): Stage 1 alone, then the three controls in one call
  run bash -c "cd '$ROOT' && ${MODAL_RUN[*]} experiments/taste-wsp/open_judge.py --task '$TASK' --trial \$(dirname \$(find '$RUNS/jobs-oracle' -name critiques.jsonl | head -1))/.. --out experiments/taste-wsp/results/oracle_open_judge"
  run bash -c "cd '$ROOT' && ${MODAL_RUN[*]} experiments/taste-wsp/open_judge.py --task '$TASK' --trial \$(for c in zero randdown permdown; do dirname \$(dirname \$(find '$RUNS/jobs-'\$c -name critiques.jsonl | head -1)); done | paste -sd, -) --out experiments/taste-wsp/results/control_zero_open_judge,experiments/taste-wsp/results/control_randdown_open_judge,experiments/taste-wsp/results/control_permdown_open_judge"
fi
# 6. Analysis (laptop): predictions, figures, viewer data
run "$PY" "$HERE/score_predictions.py"
run "$PY" "$HERE/make_figures.py"
