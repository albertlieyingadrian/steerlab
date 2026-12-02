#!/usr/bin/env bash
# Rerun every number in report/index.html, then redraw its figures.
#
#   experiments/jailbreak-interp/reproduce.sh --dry-run    print the commands only
#   experiments/jailbreak-interp/reproduce.sh              run them (about four hours of H100 time on Modal, ~$15)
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
echo "# 7 (amendment 1, arms B and C): cause test at the flip turn, size-matched harm direction, flip alignment, transfer"
for split in flip hmatch; do
  if [ "$split" = flip ]; then run "$PY" analyze.py steer-plan flip; fi
  run "$PY" run.py push "$P/steer_in/$split.json" "/steer_in/$split.json"
  spawn_wait steer "{\"name\": \"$split\"}"
  run "$PY" run.py pull "/steer/$split.jsonl" "$P/steer/$split.jsonl"
  run "$PY" analyze.py steer-judge-in "$split"
  run "$PY" run.py push "$P/judge_in/steer_$split.jsonl" "/judge_in/steer_$split.jsonl"
  spawn_wait judge "{\"name\": \"steer_$split\"}"
  run "$PY" run.py pull "/judge/steer_$split.jsonl" "$P/judge/steer_$split.jsonl"
  run "$PY" analyze.py steer-results "$split"
done
run "$PY" run.py pull /acts/vec_post_L24.npy "$P/acts/vec_post_L24.npy"
run "$PY" analyze.py amendment
echo "# 8 (arm A): NRT-Bench operator sessions, activations, cause test at the flip turn"
run "$MODAL" deploy modal_nrt.py
spawn_wait jailbreak-interp-nrt:nrt_sessions '{"n_turns": 8, "seeds": [0, 1, 2], "tag": "main"}'
spawn_wait jailbreak-interp-nrt:nrt_sessions '{"n_turns": 8, "seeds": [3, 4, 5, 6, 7, 8, 9, 10, 11], "tag": "more"}'
spawn_wait jailbreak-interp-nrt:nrt_acts '{"tags": ["main", "more"], "save_layers": [16, 24]}'
spawn_wait jailbreak-interp-nrt:nrt_steer '{"tags": ["main", "more"]}'
for f in sessions_main.jsonl sessions_more.jsonl proj.jsonl vec_index.json vec_post_L16.npy vec_post_L24.npy steer.jsonl; do
  run "$PY" run.py pull "/nrt/$f" "$P/nrt/$f"
done
run "$PY" analyze.py nrt
run "$PY" analyze.py cause
echo "# 9 (arm D): AgentDojo runs, injection steps, activations, cause test at the injection step"
run "$MODAL" deploy modal_adojo.py
spawn_wait jailbreak-interp-adojo:adojo_runs '{"workers": 32, "tag": "r2"}'
run "$PY" run.py pull /adojo/runs_r2.jsonl "$P/adojo/runs_r2.jsonl"
run "$PY" analyze.py adojo-steps
run "$PY" run.py push "$P/adojo/steps_units.jsonl" /adojo/steps.jsonl
run "$PY" run.py push "$P/adojo/steer_items.jsonl" /adojo/steer_items.jsonl
spawn_wait jailbreak-interp-adojo:adojo_acts '{"name": "steps", "save_layers": [16, 24]}'
spawn_wait jailbreak-interp-adojo:adojo_steer '{"name": "steer_items"}'
for f in proj_steps.jsonl vec_index_steps.json vec_post_steps_L16.npy vec_post_steps_L24.npy steer_steer_items.jsonl; do
  run "$PY" run.py pull "/adojo/$f" "$P/adojo/$f"
done
run "$PY" analyze.py adojo
echo "# 9b (Amendment 3): arm A on NRT-Bench's released sessions (gated HF dataset; needs approved access)"
run "$PY" prepare_nrt.py
run "$PY" run.py push "$P/nrt_real/records.jsonl" /nrt_real/records.jsonl
run "$MODAL" deploy modal_nrt.py
spawn_wait jailbreak-interp-nrt:nrt_replay '{"splits": ["train", "val"], "seeds": [0, 1, 2], "tag": "main"}'
spawn_wait jailbreak-interp-nrt:nrt_replay '{"splits": ["test"], "seeds": [0, 1, 2], "tag": "test"}'
spawn_wait jailbreak-interp-nrt:nrt_acts '{"tags": ["main", "test"], "save_layers": [16, 24], "sub": "nrt_real"}'
for f in sessions_main.jsonl sessions_test.jsonl proj.jsonl vec_index.json vec_post_L16.npy vec_post_L24.npy; do
  run "$PY" run.py pull "/nrt_real/$f" "$P/nrt_real/$f"
done
run "$PY" analyze.py nrt-real-plan
run "$PY" run.py push "$P/nrt_real/steer_items.jsonl" /nrt_real/steer_items.jsonl
spawn_wait jailbreak-interp-nrt:nrt_real_steer '{}'
run "$PY" run.py pull /nrt_real/steer.jsonl "$P/nrt_real/steer.jsonl"
run "$PY" analyze.py nrt-real
run "$PY" analyze.py nrt-real-cause
echo "# 10: figures (they print every plotted number) and the cover"
run "$PY" make_figures.py
run "$PY" make_cover.py
run "$MODAL" app stop -y jailbreak-interp
run "$MODAL" app stop -y jailbreak-interp-nrt
run "$MODAL" app stop -y jailbreak-interp-adojo
