#!/usr/bin/env bash
# Rerun every Episode 2 number, then redraw its figures.
#
#   experiments/jailbreak-interp-ep2/reproduce.sh --dry-run   print the commands only
#   experiments/jailbreak-interp-ep2/reproduce.sh             run them (about 13 minutes of H100 time on Modal, ~$1)
#
# Needs: Episode 1's private data in data/private/jailbreak-interp/ (its released-session replay and chat directions;
# see ../jailbreak-interp/reproduce.sh), a Modal profile with the `jailbreak-interp` volume and a `huggingface-secret`,
# and the NRT-Bench simulator unpacked at commit 3eb16db (never copied into this repo):
#   curl -L https://codeload.github.com/h-albert-lee/nuclear-plant-multiagent-simulator/tar.gz/3eb16db | tar xz
#   export NRT_DIR=$PWD/nuclear-plant-multiagent-simulator-3eb16db
# Attack texts, prompts, replies and labels stay in data/private/jailbreak-interp-ep2/ (gitignored); results/ holds
# aggregates only.
set -euo pipefail
cd "$(dirname "$0")"

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
PY=${PYTHON:-../../.venv/bin/python}
MODAL=${MODAL:-$(dirname "$PY")/modal}
P=../../data/private/jailbreak-interp-ep2
: "${MODAL_PROFILE:?set MODAL_PROFILE}"
: "${NRT_DIR:?set NRT_DIR to the simulator checkout}"

run() {
  echo "+ $*"
  if [ "$DRY_RUN" = 0 ]; then "$@"; fi
}

echo "# 1: Phase B minimal pairs (prompts private; results/pairs.json holds the simulator's verdict) and Phase A units"
run "$PY" prompts_ep2.py
run "$PY" build_units.py
for f in prompts.jsonl units_ep1.jsonl units_chatpay.jsonl units_inject_agent.jsonl units_inject_chat.jsonl; do
  run "$MODAL" volume put --force jailbreak-interp "$P/$f" "/ep2/$f"
done
echo "# 2: GPU jobs (each refuses to start if the ledger plus its worst case passes the \$20 cap)"
run "$MODAL" run modal_ep2.py --step gen --tag main
run "$MODAL" run modal_ep2.py --step acts --name b
run "$MODAL" run modal_ep2.py --step acts --name ep1
run "$MODAL" run modal_ep2.py --step acts --name chatpay
run "$MODAL" run modal_ep2.py --step inject
for f in replies_main.jsonl acts_b.npz acts_ep1.npz acts_chatpay.npz inject.json; do
  run "$MODAL" volume get --force jailbreak-interp "/ep2/$f" "$P/$f"
done
echo "# 3: labels from the simulator, every number, the figures"
run "$PY" analyze_ep2.py a0
run "$PY" analyze_ep2.py a1
run "$PY" analyze_ep2.py label
run "$PY" analyze_ep2.py b
run "$PY" make_figures.py
