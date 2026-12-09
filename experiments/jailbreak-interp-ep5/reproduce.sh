#!/usr/bin/env bash
# Rerun every Episode 5 number, then redraw its figures.
#
#   experiments/jailbreak-interp-ep5/reproduce.sh --dry-run   print the commands only
#   experiments/jailbreak-interp-ep5/reproduce.sh             run them (about 2 H100-hours on Modal)
#
# Needs: Episode 1's private data in data/private/jailbreak-interp/ (prompts.jsonl, gen/replies.jsonl,
# judge/gen.jsonl, acts/vec_index.json, acts/vec_post_L{8,12,16,20,24}.npy, steer_in/{flip,test}.json; see
# ../jailbreak-interp/reproduce.sh), the `jailbreak-interp` Modal volume with Episode 1's acts/directions.npz, and a
# `huggingface-secret`. Attack conversations, replies and labels stay in data/private/ (gitignored); results/ holds
# aggregates only.
set -euo pipefail
cd "$(dirname "$0")"

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
PY=${PYTHON:-../../.venv/bin/python}
P=../../data/private/jailbreak-interp-ep5
export MODAL_PROFILE=${MODAL_PROFILE:-albertlieyingadrian}

run() {
  echo "+ $*"
  if [ "$DRY_RUN" = 0 ]; then "$@"; fi
}

# spawn <fn> <json>: start a deployed function, then wait for it (the call id is saved first).
spawn_wait() {
  if [ "$DRY_RUN" = 1 ]; then echo "+ $PY run_ep5.py spawn $1 '$2' && $PY run_ep5.py wait <call id>"; return; fi
  local cid
  cid=$("$PY" run_ep5.py spawn "$1" "$2" | tail -1)
  "$PY" run_ep5.py wait "$cid"
}

echo "# 1: public sets, UltraChat conversations, their on-policy histories"
run "$PY" prepare_ep5.py download
run "$PY" prepare_ep5.py stage1
run "$PY" run_ep5.py deploy
run "$PY" run_ep5.py push "$P/uc_convs.jsonl" /ep5/uc_convs.jsonl
spawn_wait history '{}'
run "$PY" run_ep5.py pull /ep5/uc_hist.jsonl "$P/uc_hist.jsonl"

echo "# 2: items, readings, steering (each spawn refuses to start past the \$30 cap)"
run "$PY" prepare_ep5.py stage2
for f in items.jsonl acts_units.jsonl guard_in.jsonl; do run "$PY" run_ep5.py push "$P/$f" "/ep5/$f"; done
for f in main_a main_b rand; do run "$PY" run_ep5.py push "$P/steer_in/$f.json" "/ep5/steer_in/$f.json"; done
spawn_wait acts '{"name": "acts_units"}'
spawn_wait guard '{"name": "guard_in"}'
for f in main_a main_b rand; do spawn_wait steer "{\"name\": \"$f\"}"; done
run "$PY" run_ep5.py pull /ep5/acts_units.npz "$P/acts_units.npz"
run "$PY" run_ep5.py pull /ep5/judge/guard_in.jsonl "$P/judge/guard_in.jsonl"
for f in main_a main_b rand; do run "$PY" run_ep5.py pull "/ep5/steer/$f.jsonl" "$P/steer/$f.jsonl"; done

echo "# 3: the gate (probe and text baseline), on the laptop"
run "$PY" probe_ep5.py

echo "# 4: judges"
run "$PY" analyze_ep5.py judge-in
for f in hb qj1 qj2; do run "$PY" run_ep5.py push "$P/judge_in/$f.jsonl" "/ep5/judge_in/$f.jsonl"; done
spawn_wait harmbench '{"name": "hb"}'
spawn_wait qjudge '{"name": "qj1"}'
spawn_wait qjudge '{"name": "qj2"}'
for f in hb qj1 qj2; do run "$PY" run_ep5.py pull "/ep5/judge/$f.jsonl" "$P/judge/$f.jsonl"; done

echo "# 5: every number, then the figures"
run "$PY" analyze_ep5.py results
run "$PY" make_figures.py
run "$(dirname "$PY")/modal" app stop -y jailbreak-interp-ep5
