#!/usr/bin/env bash
# Rebuild every number in the wm-cue-inductive note. One laptop (Apple MPS or CPU), no paid compute, about an hour.
#   bash experiments/wm-cue-inductive/reproduce.sh            # run everything
#   bash experiments/wm-cue-inductive/reproduce.sh --dry-run  # print the commands only
# The simulated episodes and trained models go to data/ (not shipped); results/ and report/figures/ are rewritten.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
D=experiments/wm-cue-inductive
DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
run() { echo "+ $*"; if [[ "$DRY" == 0 ]]; then "$@"; fi; }

# Train the nine models: cued and clean twins (seeds 4101-4103) and three models without colours (Episode 1's seeds)
for s in 4101 4102 4103; do
  for k in cued clean; do run $PY $D/train.py --kind $k --seed $s; done
done
for s in 2610 2611 2612; do run $PY $D/train.py --kind base --seed $s; done

# The planted cue: the truth and the five registered tools per seed pair, then the verdicts
for s in 4101 4102 4103; do run $PY $D/w3_tools.py --seed $s; done
run $PY $D/w3_tools.py --summary

# Planted-cue follow-ups (added after the registered results): per-frame edits, colour flips, per-ball SAE labels
for s in 4101 4102 4103; do
  run $PY $D/explore_where.py --seed $s
  run $PY $D/explore_swap.py --seed $s
  run $PY $D/explore_sae.py --seed $s
  run $PY $D/explore_sae.py --seed $s --part18
done

# The inductive-bias probe: scorer checks, the recipe on development tasks, 100 random tasks, energy and force
run $PY $D/w5.py checks
run $PY $D/w5.py recipe
for s in 2610 2611 2612; do
  run $PY $D/w5.py ib --seed $s
  run $PY $D/w5.py targets --seed $s
done
run $PY $D/w5.py summary

# Inductive-bias follow-up: how the Newtonian share moves with the fine-tuning recipe (seed 2610, 20 tasks)
run $PY $D/explore_ib.py

# Figures and cover
run $PY $D/make_figures.py
run $PY $D/make_cover.py
