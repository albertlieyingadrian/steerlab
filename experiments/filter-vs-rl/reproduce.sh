#!/usr/bin/env bash
# Model voice Episode 11: filtering vs RL against a detector. Every step behind the note's numbers, in order.
#   ./reproduce.sh --dry-run   print the commands
#   ./reproduce.sh --scores    rerun only the scoring, analysis and figures (needs data/drafts and the score caches)
#   ./reproduce.sh             everything (Tinker free tier for Inkling-2-Mini; Modal for detectors, judge, Qwen3-32B)
# Needs: the lab .venv (python, modal), a Modal profile with the deployed lab apps `deslop` and `detector-evasion`,
# a TINKER_API_KEY in .env, and `uv` for the Tinker environment (requirements-tinker.txt).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODAL=${MODAL:-../../.venv/bin/modal}
T=data/venv-tinker/bin/python
export MODAL_PROFILE=${MODAL_PROFILE:-albertlieyingadrian}

steps=(
  "mkdir -p data/hf && $PY -c \"from huggingface_hub import snapshot_download as s; s('poseljacob/tweet-human-vs-ai-v5', repo_type='dataset', local_dir='data/hf')\""
  "mkdir -p data/vendor && for f in voice_gate_v3.py voice_gate_v4.py voice_gate_v5.py; do curl -sL -o data/vendor/\$f https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5/resolve/main/\$f; done"
  "uv venv -q -p 3.11 data/venv-tinker && VIRTUAL_ENV=data/venv-tinker uv pip install -q -r requirements-tinker.txt"
  "$MODAL deploy modal_app.py"
  "$PY checks.py ours"
  "$PY checks.py aucs"
  "$PY checks.py judges"
  "$T tinker_runs.py sft"
  "$T tinker_runs.py mine"
  "$T tinker_runs.py select"
  "$T tinker_runs.py joint --arm rest"
  "$T tinker_runs.py joint --arm rest_ours"
  "$T tinker_runs.py joint --arm rest_random"
  "$T tinker_runs.py rl --arm rl"
  "$T tinker_runs.py rl --arm rl_shuffled"
  "for a in theirs base sft rest rest_ours rest_random rl13 rl39 rl_shuffled13; do $T tinker_runs.py eval --arm \$a; done"
  "$PY gen_modal.py fewshot"
  "$PY gen_modal.py fewshot_sampler"
)
scores=(
  "$PY score.py"
  "$PY analyze.py"
  "$PY make_figures.py"
  "$PY make_cover.py"
  "$PY rate_page.py build"
)

case "${1:-}" in
  --dry-run) printf '%s\n' "${steps[@]}" "${scores[@]}"; exit 0 ;;
  --scores) run=("${scores[@]}") ;;
  *) run=("${steps[@]}" "${scores[@]}") ;;
esac
for s in "${run[@]}"; do echo "+ $s"; eval "$s"; done
