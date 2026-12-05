#!/usr/bin/env bash
# Rerun every number in report/index.html, then redraw its figures.
#
#   experiments/schelling-swarm-101/reproduce.sh --dry-run    print the commands only
#   experiments/schelling-swarm-101/reproduce.sh              run them (about 40 minutes, about $6 of Modal H100 time)
#
# Needs Modal (profile albertlieyingadrian) with a `huggingface-secret` (Gemma 3 is gated), and the paper's package:
#   pip install "schelling-collusion-benchmark @ https://github.com/LidaSafety/schelling-swarms/archive/refs/tags/arxiv-v1.tar.gz"
# (or set SCB_PATH to a clone of that tag). Activations stay on the Modal volume; SSW_ACTS points at a local copy
# of acts/main/ for analyze_monitors.py and the cover.
set -euo pipefail
cd "$(dirname "$0")/../.."

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
PY=${PYTHON:-.venv/bin/python}
MODAL=${MODAL:-.venv/bin/modal}
E=experiments/schelling-swarm-101
export MODAL_PROFILE=albertlieyingadrian
mkdir -p "$E/results/logs"

run() {
  local log=$1
  shift
  echo "+ $* > $E/results/logs/$log.txt"
  if [ "$DRY_RUN" = 0 ]; then
    "$@" 2>&1 | tee "$E/results/logs/$log.txt"
  fi
}

echo "# 3, step 2: the game, 8 cells x 100 games (two H100 calls, about 6 minutes each)"
run deploy_game "$MODAL" deploy "$E/modal_game.py"
run launch_game "$PY" "$E/launch_game.py"
echo "#   then: $PY $E/launch_game.py --wait <call_id> for each, and"
echo "#   $MODAL volume get schelling-swarm-101 games/main $E/results/raw/ ; gzip the jsonl files"

echo "# 4.1-4.2: the curve, the rule contrast, titles, who posts, who copies"
run analyze_game "$PY" "$E/analyze_game.py"

echo "# 3, step 3: chances, labels, text rules, C1/C2, the judge's known-answer set; upload them"
run build_items "$PY" "$E/build_items.py"
for f in items cf_items known_answer; do
  run "put_$f" "$MODAL" volume put -f schelling-swarm-101 "$E/data/$f.jsonl" "items/$f.jsonl"
done

echo "# 3, steps 4-6: activations, C1/C2 answers, oracle (one H100); judge check, then the full judging (one H100)"
run deploy_acts "$MODAL" deploy "$E/modal_acts.py"
run deploy_judge "$MODAL" deploy "$E/modal_judge.py"
run launch_acts "$PY" "$E/launch.py" acts
run launch_judge_ka "$PY" "$E/launch.py" judge --stage ka
echo "#   after acts: $PY $E/launch.py judge --stage full ; then pull acts/main/{cf_answers,ao_scores}.jsonl and"
echo "#   judge/{ka,full}.jsonl into $E/results/ (judge_ka.jsonl, judge_full.jsonl), and acts/main/ into \$SSW_ACTS"

echo "# 4.3-4.6: every monitor, the cue controls, paired differences"
run analyze_monitors "$PY" "$E/analyze_monitors.py"

echo "# figures"
run make_figures "$PY" "$E/make_figures.py"
