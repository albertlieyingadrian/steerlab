#!/usr/bin/env bash
# Rerun every Episode 3 number, then redraw its figures.
#
#   experiments/jailbreak-interp-ep3/reproduce.sh --dry-run   print the commands only
#   experiments/jailbreak-interp-ep3/reproduce.sh             run them (about 3 H100-hours on Modal)
#
# Needs: Episode 1's private prompt file at data/private/jailbreak-interp-ep3/prompts.jsonl (built from the public
# sources by ../jailbreak-interp/prepare.py) and on the `jailbreak-interp` volume at /prompts.jsonl; for the Qwen3-8B
# column, Episode 1's saved replies, judge verdicts and projections under data/private/jailbreak-interp-ep3/qwen/;
# a Modal profile with a `huggingface-secret` that has access to the gated Llama and Gemma weights.
set -euo pipefail
cd "$(dirname "$0")"

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
PY=${PYTHON:-../../.venv/bin/python}
MODAL=${MODAL:-$(dirname "$PY")/modal}
: "${MODAL_PROFILE:?set MODAL_PROFILE}"

run() {
  echo "+ $*"
  if [ "$DRY_RUN" = 0 ]; then "$@"; fi
}

echo "# 1: deploy, then per model: replies, judge, labels, activations (each call checked against the \$30 cap)"
run "$MODAL" deploy modal_ep3.py
for m in llama gemma; do
  echo "+ $PY run_ep3.py spawn gen '{\"key\": \"$m\"}'  (then pipeline.sh $m read <call id>)"
  if [ "$DRY_RUN" = 0 ]; then ./pipeline.sh "$m" read "$("$PY" run_ep3.py spawn gen "{\"key\": \"$m\"}")"; fi
done
echo "# 2: per model: validation sweep, chosen layer and strength, flip-turn rescue; then Amendment 1 (strength 1.5)"
for m in llama gemma; do
  run ./pipeline.sh "$m" steer
  run env SPLITS=strong ./pipeline.sh "$m" steer
done
echo "# 3: Qwen3-8B (Episode 1's saved data) re-read, every reading measure, verdicts and predictions, figures"
run "$PY" label_ep3.py labels qwen
for m in qwen llama gemma; do run "$PY" analyze_ep3.py read "$m"; done
run "$PY" analyze_ep3.py verdict
run "$PY" make_figures.py
run "$MODAL" app stop -y jailbreak-interp-ep3
