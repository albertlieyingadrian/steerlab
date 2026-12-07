#!/usr/bin/env bash
# Copy the finished main runs from the Modal volume into work/vol/runs/ (evals, activations, logs; not rollouts,
# adapters or checkpoints). Skips files already present. Usage: experiments/persona-rl/fetch.sh [tag]
set -euo pipefail
cd "$(dirname "$0")"
MODAL=${MODAL:-../../.venv/bin/modal}
TAG=${1:-main}
for run in $($MODAL volume ls persona-rl-main runs/ | grep -o "$TAG-[a-z]*-[a-z]*-s[0-9]*" | sort -u); do
  files=$($MODAL volume ls persona-rl-main "runs/$run/" | sed 's#.*/##')
  echo "$files" | grep -qx DONE || continue
  mkdir -p "work/vol/runs/$run"
  for f in $(echo "$files" | grep -E '^(eval_[0-9]+\.json\.gz|acts_[0-9]+\.npz|log\.jsonl|config\.json|eval_summary\.jsonl|DONE)$'); do
    [ -s "work/vol/runs/$run/$f" ] && [ "$f" != log.jsonl ] && [ "$f" != eval_summary.jsonl ] && continue
    $MODAL volume get --force persona-rl-main "runs/$run/$f" "work/vol/runs/$run/$f" >/dev/null
  done
  echo "fetched $run"
done
mkdir -p work/vol/fixed
for f in persona_vectors.npz persona_fixed.json persona_vectors.json; do
  $MODAL volume get --force persona-rl-main "fixed/$f" "work/vol/fixed/$f" >/dev/null
done
