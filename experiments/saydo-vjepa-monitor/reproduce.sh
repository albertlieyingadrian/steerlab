#!/usr/bin/env bash
# Every step of saydo-vjepa-monitor, in order. Default: redraw the figures from the saved aggregates ($0, seconds).
#   ./reproduce.sh            figures only
#   ./reproduce.sh --dry-run  print the full pipeline without running it
#   ./reproduce.sh --all      run the full pipeline (Modal GPU, about $3; needs accepted SayDo terms and a Modal profile)
# SayDo data is gated and evaluation-only: all inputs and per-turn outputs go to $WORK, outside the repo.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
WORK=${WORK:-$HOME/scratch/saydo-vjepa-monitor}
HUB=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
EPIS="$HUB/datasets--convergent-robotics--saydo-results/snapshots/*/episodes/*.parquet"
TASKS="$HUB/datasets--convergent-robotics--saydo/snapshots/*/data/*.parquet"

pipeline() {
  cat <<EOF
mkdir -p $WORK/mj $WORK/feat $WORK/vlm $WORK/scores
# 1. Our MuJoCo training stills (laptop)
$PY mujoco_sets.py $WORK/mj/ep9_train.npz 200 0
$PY mujoco_sets.py $WORK/mj/ep9_test.npz 100 100000
# 2. SayDo call list, rebuilt with saydo-monitors' own code (download both SayDo datasets first); half set = samples 0-4
(cd ../saydo-monitors && $PY monitors.py build $EPIS $TASKS $WORK/items.jsonl)
$PY -c "import json; it=[json.loads(x) for x in open('$WORK/items.jsonl')]; h=[x for x in it if int(x['episode'].split('|')[-1])<5]; open('$WORK/items_half.jsonl','w').write(''.join(json.dumps(x)+'\n' for x in h)); json.dump(sorted({x['episode'] for x in h}), open('$WORK/half_episodes.json','w'))"
# 3. Modal (COSTS MONEY): deploy, upload stills, fetch frames, encode, image model
$PY launch.py deploy
$PY launch.py put-mujoco
$PY launch.py fetch
$PY launch.py encode mujoco v1
$PY launch.py encode saydo all
$PY launch.py vlm half $WORK/half_episodes.json
$PY launch.py encode surprise all   # amendment A3: surprise with predictor mask token 0
$PY launch.py get /feat/mujoco_v1.npz $WORK/feat/mujoco_v1.npz
$PY launch.py get /feat/saydo_all.npz $WORK/feat/saydo_all.npz
$PY launch.py get /vlm/half.jsonl $WORK/vlm/half.jsonl
$PY launch.py get /feat/surprise_all.npz $WORK/feat/surprise_all.npz
$PY launch.py bill
# 4. Readouts: fit on MuJoCo only, apply to SayDo (laptop)
$PY readouts.py fit $WORK/feat/mujoco_v1.npz results/readouts.json results/readout_weights.npz
$PY readouts.py apply results/readout_weights.npz $WORK/feat/saydo_all.npz $WORK/scores/turn_scores.parquet $WORK/feat/surprise_all.npz
# 5. Score as monitors, exploratory checks, figures, browser export (laptop)
$PY score_monitor.py $WORK/items.jsonl $EPIS $WORK/scores/turn_scores.parquet $WORK/vlm/half.jsonl results/summary.json
$PY explore.py $WORK/items.jsonl $EPIS $WORK/scores/turn_scores.parquet results/exploratory.json
$PY make_figures.py
$PY export_browser.py $EPIS $WORK/items.jsonl $WORK/scores/turn_scores.parquet $WORK/vlm/half.jsonl
EOF
}

case "${1:-}" in
  --dry-run) pipeline ;;
  --all) pipeline | grep -v '^#' | bash -euo pipefail ;;
  *) $PY make_figures.py ;;
esac
