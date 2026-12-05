#!/usr/bin/env bash
# Rerun the safetyist replication end to end. Paid steps (Modal, profile albertlieyingadrian) are marked; the whole
# run cost about the amount in README.md. --dry-run prints the commands without running them.
set -euo pipefail
cd "$(dirname "$0")"
P=${PYTHON:-../../.venv/bin/python}
M=${MODAL:-../../.venv/bin/modal}
export MODAL_PROFILE=${MODAL_PROFILE:-albertlieyingadrian}
DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
run() { echo "+ $*"; [[ "$DRY" == "1" ]] || "$@"; }

# 0. their code and data, pinned (no licence: kept out of the repo, in vendor/)
if [[ ! -d vendor/dev-af ]]; then
  run git clone https://github.com/redwoodresearch/dev-af.git vendor/dev-af
  run git -C vendor/dev-af fetch origin pull/7/head:pr7
  run git -C vendor/dev-af checkout e8f58d137d7c623fb3276cf586af747bca582d71
fi
run $P build_data.py                       # training sets, control rows, envs -> vendor/, data/
run $P run.py requests                     # 1,200 generation requests per arm
run $M deploy modal_app.py                 # app + volume repl-safetyist
run $P run.py upload
run $P run.py download --repos Qwen/Qwen3-32B,openai/gpt-oss-120b,Qwen/Qwen3-8B   # paid (CPU)

# 1. fine-tunes (paid, one H100 each, at most two at once)
run $P run.py train --arms sft_s0,ctrl_s0
run $P run.py train --arms sft_s1,sft_hi_s0
run $P run.py train --arms sft8_s0

# 2. generations (paid, one H100 each)
run $P run.py gen --tag main --arms base,sft_s0,ctrl_s0
run $P run.py gen --tag main --arms sft_s1,sft_hi_s0
run $P run.py gen --tag q8 --model 8b --arms base8,sft8_s0
run $P run.py fetch --tag main
run $P run.py fetch --tag q8

# 3. judge (paid, gpt-oss-120b on two H100s), known-answer items included in the first call
run $P run.py judge --tag main --known
run $P run.py judge --tag q8
run $P run.py fetch --tag main

# 4. numbers, judge check, figures (laptop)
run $P analyze.py
run $P judge_check.py
run $P make_figures.py
