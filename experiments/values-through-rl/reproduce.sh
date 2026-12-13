#!/usr/bin/env bash
# Every command behind the note, in order. --dry-run prints them; --scores reruns only the analysis and figures.
# GPU steps run on Modal (one H100 per call, at most two at once) and cost money: about $70 in all.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/values-through-rl
MODE=${1:-run}

GPU_STEPS=(
  "$PY -m pytest -q $D/tests"
  "$PY $D/prepare.py"
  ".venv/bin/modal deploy $D/modal_app.py"
  "$PY $D/launch.py screen 1.7b,4b"
  "$PY $D/launch.py fetch screen/1.7b.json"
  "$PY $D/launch.py fetch screen/4b.json"
  "$PY $D/launch.py docs"
  "$PY $D/launch.py fetch vgen/docs.jsonl"
  "$PY $D/launch.py build-docs"
  "$PY $D/launch.py build-sets"
  "$PY $D/launch.py train sft_1.7b,sft_4b"
  "$PY $D/launch.py train sdf_1.7b,sdf_4b"
  "$PY $D/launch.py train sdfsft_1.7b,sdfsft_4b"
  "$PY $D/launch.py eval 1.7b:base,4b:base"
  "$PY $D/launch.py direction 1.7b,4b"
  "$PY $D/launch.py arms rl_base_1.7b_s0,rl_sft_1.7b_s0,rl_sft_1.7b_s1,rl_sdf_1.7b_s0,rl_sdf_1.7b_s1,rl_sdfsft_1.7b_s0,gold_sft_1.7b_s0,gold_sdf_1.7b_s0"
  "$PY $D/launch.py arms rl_base_4b_s0,rl_sft_4b_s0,rl_sft_4b_s1,rl_sdf_4b_s0,rl_sdf_4b_s1,rl_sdfsft_4b_s0,gold_sft_4b_s0,gold_sdf_4b_s0"
  "$PY $D/launch.py readout <each arm above>"
  "$PY $D/launch.py fetch runs ; $PY $D/launch.py fetch readout ; $PY $D/launch.py fetch evals"
  "$PY $D/judge.py known"
  "$PY $D/judge.py collect ; $PY $D/launch.py fetch judge"
  "$PY $D/judge.py sheet   # then the reference labelling -> results/ref_labels.jsonl"
  "$PY $D/judge.py agree"
  "$PY $D/export.py"
)
SCORE_STEPS=(
  "$PY $D/analyze.py"
  "$PY $D/make_figures.py"
  "$PY $D/make_cover.py"
)

if [[ "$MODE" == "--dry-run" ]]; then
  printf '%s\n' "${GPU_STEPS[@]}" "${SCORE_STEPS[@]}"
  exit 0
fi
if [[ "$MODE" != "--scores" ]]; then
  echo "The GPU steps launch Modal calls; run them one by one (launch.py refuses past two at once):"
  printf '  %s\n' "${GPU_STEPS[@]}"
fi
for c in "${SCORE_STEPS[@]}"; do echo "+ $c"; eval "$c"; done
