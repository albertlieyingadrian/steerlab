#!/usr/bin/env bash
# Every step behind the note's numbers, in order. Paid steps: Modal (albertlieyingadrian), OpenAI (outside judge);
# Tinker runs on the free tier. `./reproduce.sh --dry-run` lists the commands without running them.
set -euo pipefail
cd "$(dirname "$0")"
P=data/venv-tinker/bin/python
M=../../.venv/bin/modal
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
run() { echo "+ $*"; [ "$DRY" = 1 ] || eval "$@"; }

# 0. environment: tinker 0.41.0, tinker-cookbook 0.7.1, modal, numpy, python-dotenv, openai
run "uv venv -p 3.12 data/venv-tinker && uv pip install -p $P tinker==0.41.0 tinker-cookbook==0.7.1 modal numpy python-dotenv openai"
run "MODAL_PROFILE=albertlieyingadrian $M deploy modal_app.py"

# 1. the synthetic company (data family: Qwen3-30B-A3B on Modal)
run "$P build_data.py samples"
run "$P build_data.py facts"
run "$P build_data.py threads"
run "$P build_data.py messages"
run "$P build_data.py split"
run "$P oracle.py --system real && $P oracle.py used"          # amendment 1: used facts = claimed and carried

# 2. writers: three comparators (Modal) and untrained Inkling-2-Mini (Tinker)
run "$P comparators.py"
run "$P tinker_grpo.py draft --arm base"

# 3. the true preference and the synthetic votes
for s in mistral phi4 llama inkling_base; do run "$P oracle.py --system $s"; done
run "$P votes.py"

# 4. the learned judge: the paper's rubric on the votes, then rubric tuning on training votes only
run "$P judge.py votes"
run "$P judge.py optimize"
run "$P judge.py baselines"

# 5. GRPO, three arms (Tinker free tier; judge or oracle on Modal)
for a in tuned untuned truth; do run "$P tinker_grpo.py train --judge $a"; done
for a in tuned untuned truth; do run "$P tinker_grpo.py draft --arm $a --split test"; done
for a in tuned untuned; do run "$P tinker_grpo.py draft --arm $a --split test --stripped"; done

# 6. held-out evaluation
run "$P evaluate.py judge"
run "$P evaluate.py oracle"
run "$P outside.py"
run "$P evaluate.py report"     # also records best_comparator, used by the controls
run "$P evaluate.py surface"
run "$P evaluate.py stripped"
run "$P evaluate.py report"
run "$P evaluate.py release"
run "../../.venv/bin/python make_figures.py && ../../.venv/bin/python make_cover.py"
run "MODAL_PROFILE=albertlieyingadrian $M app stop -y opera-synth"
