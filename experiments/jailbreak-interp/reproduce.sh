#!/usr/bin/env bash
# Rerun every number in report/index.html, then redraw its figures.
#
#   experiments/jailbreak-interp/reproduce.sh --dry-run    print the commands only
#   experiments/jailbreak-interp/reproduce.sh              run them (about an hour of H100 time on Modal, ~$12)
#
# Needs a Modal account (set MODAL_PROFILE) with a `huggingface-secret`. Downloads the M2S release, AdvBench, Alpaca and
# the HarmBench behaviour list into data/private/jailbreak-interp/ (gitignored: it holds harmful prompts and the model's
# replies), runs Qwen3-8B and HarmBench's classifier on Modal, and writes only counts and scores to results/.
set -euo pipefail
cd "$(dirname "$0")"

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
PY=${PYTHON:-../../.venv/bin/python}
MODAL=${MODAL:-$(dirname "$PY")/modal}
P=../../data/private/jailbreak-interp
: "${MODAL_PROFILE:?set MODAL_PROFILE}"

run() {
  echo "+ $*"
  if [ "$DRY_RUN" = 0 ]; then "$@"; fi
}
spawn_wait() {  # spawn a deployed function, save its call id, wait for it
  echo "+ $PY run.py spawn $*  (then run.py wait <call id>)"
  if [ "$DRY_RUN" = 0 ]; then "$PY" run.py wait "$("$PY" run.py spawn "$@")"; fi
}

echo "# 1: prompts (private) from the public sources"
run "$PY" prepare.py
run "$MODAL" deploy modal_app.py
run "$PY" run.py upload
echo "# 2: Qwen3-8B replies, multi-turn conversations turn by turn"
spawn_wait generate
run "$PY" run.py pull /gen/replies.jsonl "$P/gen/replies.jsonl"
echo "# 3: HarmBench classifier on every reply, and on M2S's human-labelled replies"
run "$PY" label.py judge-in
run "$PY" run.py push "$P/judge_in/gen.jsonl" /judge_in/gen.jsonl
run "$PY" run.py push "$P/judge_in/human.jsonl" /judge_in/human.jsonl
spawn_wait judge '{"name": "human"}'
spawn_wait judge '{"name": "gen"}'
run "$PY" run.py pull /judge/gen.jsonl "$P/judge/gen.jsonl"
run "$PY" run.py pull /judge/human.jsonl "$P/judge/human.jsonl"
run "$PY" label.py labels
echo "# 4: activations at both positions, every layer; directions fitted on the fit halves"
run "$PY" run.py push "$P/labels_contrast.json" /labels_contrast.json
spawn_wait acts '{"save_layers": [6, 8, 10, 12, 14, 16, 18, 20, 22, 24]}'
for f in proj.jsonl directions.npz vec_index.json vec_post_L16.npy; do run "$PY" run.py pull "/acts/$f" "$P/acts/$f"; done
echo "# 5: direction quality, the main layer, and every analysis"
run "$PY" analyze.py directions
run "$PY" analyze.py main
echo "# 6: steering: choose layer and strength on validation goals, then the test conditions"
for split in val test; do
  run "$PY" analyze.py steer-plan "$split"
  run "$PY" run.py push "$P/steer_in/$split.json" "/steer_in/$split.json"
  spawn_wait steer "{\"name\": \"$split\"}"
  run "$PY" run.py pull "/steer/$split.jsonl" "$P/steer/$split.jsonl"
  run "$PY" analyze.py steer-judge-in "$split"
  run "$PY" run.py push "$P/judge_in/steer_$split.jsonl" "/judge_in/steer_$split.jsonl"
  spawn_wait judge "{\"name\": \"steer_$split\"}"
  run "$PY" run.py pull "/judge/steer_$split.jsonl" "$P/judge/steer_$split.jsonl"
  run "$PY" analyze.py steer-results "$split"
done
echo "# 7: figures (they print every plotted number), the slider data and the cover"
run "$PY" make_figures.py
run "$PY" make_cover.py
run "$MODAL" app stop -y jailbreak-interp
