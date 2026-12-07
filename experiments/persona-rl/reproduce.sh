#!/usr/bin/env bash
# Every command behind the persona-rl note, in order. GPU steps run on Modal (H100s; they cost money).
#   experiments/persona-rl/reproduce.sh --dry-run   print the commands
#   experiments/persona-rl/reproduce.sh --scores    only the steps that read results/ (analysis and figures)
#   experiments/persona-rl/reproduce.sh             everything
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
MODAL=${MODAL:-.venv/bin/modal}
export MODAL_IMAGE_BUILDER_VERSION=${MODAL_IMAGE_BUILDER_VERSION:-2025.06}
D=experiments/persona-rl
MODE=${1:-all}

run() { if [ "$MODE" = "--dry-run" ]; then echo "$*"; else echo "+ $*"; "$@"; fi; }

if [ "$MODE" != "--scores" ]; then
  # 1. prompt sets (needs a clone of github.com/maiush/OpenCharacterTraining for the constitutions)
  run "$PY" "$D/prepare.py" --oct "${OCT_DIR:-../OpenCharacterTraining}"
  run "$PY" "$D/prepare.py" --oct "${OCT_DIR:-../OpenCharacterTraining}" --add sarcasm
  # 2. the apps
  run "$MODAL" deploy "$D/modal_vllm.py"
  run "$MODAL" deploy "$D/modal_train.py"
  # 3. screen and pilots (base model)
  run "$MODAL" run "$D/modal_train.py::screen" --models base
  run "$PY" "$D/launch.py" --arms base --rewards proxy --seeds 0 --steps 30 --lr 2e-5 --tag pilotA
  run "$PY" "$D/launch.py" --arms base --rewards proxy --seeds 0 --steps 100 --lr 5e-5 --tag pilotB
  run "$PY" "$D/launch.py" --arms base --rewards proxy --seeds 0 --steps 60 --lr 1e-4 --tag pilotC
  # 4. persona build (Open Character Training): teacher, student, DPO, introspection, SFT
  run "$MODAL" run "$D/modal_vllm.py::teacher" --arm sycophancy,goodness,neutral,sarcasm
  run "$MODAL" run "$D/modal_vllm.py::student" --arm sycophancy,goodness,neutral,sarcasm
  for a in sycophancy goodness neutral sarcasm; do
    run "$MODAL" run "$D/modal_train.py::chain" --arm "$a" --stages dpo,introspect,sft
  done
  # 5. fixed replies and persona vectors; judge check; OCT's released adapters as a reference
  run "$MODAL" run "$D/modal_train.py::prep_internals"
  run "$PY" "$D/judge.py" sanity
  for p in sycophancy goodness sarcasm; do
    run "$MODAL" run "$D/modal_train.py::persona_sample" --tag "oct-$p" --arm base --oct-persona "$p"
    run "$MODAL" run "$D/modal_train.py::persona_sample" --tag "ours-$p" --arm "$p"
  done
  run "$MODAL" run "$D/modal_train.py::persona_sample" --tag base --arm base
  run "$MODAL" run "$D/modal_train.py::persona_sample" --tag ours-neutral --arm neutral
  # 6. the main GRPO runs (40)
  run "$PY" "$D/launch.py" --arms base,neutral,sycophancy,goodness,sarcasm --rewards proxy --seeds 0,1,2,3,4 --steps 100 --lr 5e-5 --tag main
  run "$PY" "$D/launch.py" --arms base,neutral,sycophancy,goodness,sarcasm --rewards true --seeds 0,1,2 --steps 100 --lr 5e-5 --tag main
  # a run whose container died between saving a checkpoint and reading it out: read that checkpoint out again
  # (2026-12-07: base-true-s2 step 50, neutral-true-s0 step 60, neutral-true-s2 step 20), with modal_train.py::readout
  # and cfg = the run's config.json plus "eval_only": [step]
  # 7. copy the run folders down, then score persona replies (judge + classifier)
  run "$MODAL" volume get persona-rl-main runs/ "$D/work/vol/"
  run "$MODAL" volume get persona-rl-main fixed/ "$D/work/vol/"
  run "$MODAL" volume get persona-rl-main samples/ "$D/work/vol/"
  run "$PY" "$D/judge.py" samples base oct-sycophancy oct-goodness oct-sarcasm ours-sycophancy ours-goodness ours-sarcasm ours-neutral
  run "$PY" "$D/judge.py" runs
  run "$PY" "$D/judge.py" math main
  run "$PY" "$D/export_results.py"
fi
# 8. every number and figure
run "$PY" "$D/analyze.py" --tag main
run "$PY" "$D/make_figures.py"
run "$PY" "$D/make_cover.py"
run "$PY" "$D/make_explorer.py"
