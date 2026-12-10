#!/usr/bin/env bash
# Every command behind the consciousness-circuits numbers, in order.
#
#   experiments/consciousness-circuits/reproduce.sh --dry-run   print the commands
#   experiments/consciousness-circuits/reproduce.sh --score     rescore and redraw from results/ (free)
#   experiments/consciousness-circuits/reproduce.sh             the whole study on Modal (profile albertlieyingadrian,
#                                                               about $15)
#
# Needs the AI welfare Episode 2 adapters on the Modal volume `consciousness-stance` (adapters/{D,A,U,N}_s{0,1,2}_t150)
# and `gh` for reading the CSA prompt bank. Their original CSVs (results/theirs_original/) come from
# github.com/Station-House/LLMConsciousnessSelfAttributionRepo PR #30 at 7fd8ce8.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODAL=${MODAL:-../../.venv/bin/modal}
export MODAL_PROFILE=albertlieyingadrian
DRY=0; SCORE=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--score" ]] && SCORE=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }
step() { run "$PY" run.py "$1" "jobs/$2.json"; }

if [[ $SCORE == 0 ]]; then
  run "$PY" -m pytest tests -q                       # hook exactness on OLMo-2 1B and Qwen3-0.6B (CPU)
  run "$PY" build_prompts.py                         # data/prompts.json
  run "$MODAL" deploy modal_app.py
  step olmo smoke_olmo; step qwen smoke_qwen         # not scored
  for s in sft dpo instruct; do step theirs "theirs_$s"; done   # their code at c4d505e, their locked versions, H200
  for s in sft dpo instruct; do step olmo "olmo_$s"; done       # this study's readouts, H100
  step qwen qwen_part1; step qwen qwen_part2         # Qwen3-4B base + 12 Episode 2 adapters, partial adapters
  run "$PY" judge_jobs.py ref                        # 60 replies, labelled blind -> results/judge/ref_labels.json
  run "$PY" judge_jobs.py job
  step judge judge_behaviour                         # Qwen3-32B-FP8 labels every reply yes / no / neither
  run "$MODAL" app stop -y consciousness-circuits
fi
run "$PY" analyze.py                                 # -> results/analysis.json
run "$PY" make_figures.py                            # -> report/figures/
