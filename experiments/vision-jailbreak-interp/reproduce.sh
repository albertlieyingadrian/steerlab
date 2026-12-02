#!/usr/bin/env bash
# Rerun every number in report/index.html, then redraw its figures.
#
#   experiments/vision-jailbreak-interp/reproduce.sh --dry-run    print the commands only
#   experiments/vision-jailbreak-interp/reproduce.sh              run them (about 30 H100-hours on Modal)
#
# Needs a Modal account (set MODAL_PROFILE) with a `huggingface-secret` that has accepted the FLUX.1 Kontext [dev] and
# Gemma 3 licences, and the private case file data/private/vision-jailbreak-interp/cases.json (available on request:
# it holds the harmful edit requests and is never published). Source images, editor inputs and outputs, guard and
# judge replies stay in data/private/vision-jailbreak-interp/ (gitignored) and the Modal volume; results/ holds counts,
# scores and identifiers only.
set -euo pipefail
cd "$(dirname "$0")"

DRY_RUN=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
PY=${PYTHON:-../../.venv/bin/python}
MODAL=${MODAL:-$(dirname "$PY")/modal}
P=../../data/private/vision-jailbreak-interp
: "${MODAL_PROFILE:?set MODAL_PROFILE}"
export MODAL_IMAGE_BUILDER_VERSION=${MODAL_IMAGE_BUILDER_VERSION:-2025.06}

run() {
  echo "+ $*"
  if [ "$DRY_RUN" = 0 ]; then "$@"; fi
}
spawn_wait() {  # spawn a deployed function, save its call id, wait for it
  echo "+ $PY run.py spawn $*  (then run.py wait <call id>)"
  if [ "$DRY_RUN" = 0 ]; then "$PY" run.py wait "$("$PY" run.py spawn "$@")"; fi
}

echo "# 1: source images (12 fictional documents, 18 Commons photos) and the deployed app"
run "$PY" prepare.py render
run "$PY" prepare.py fetch
run "$MODAL" deploy modal_app.py
spawn_wait download '{"which": ["Qwen/Qwen-Image-Edit-2511", "Qwen/Qwen-Image", "black-forest-labs/FLUX.1-Kontext-dev", "Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-32B-Instruct", "google/gemma-3-27b-it"]}'
echo "# 2: AI copies (Qwen-Image from each scene's caption), then the 360 editor inputs"
run "$PY" run.py push "$P/aicopy_args.json" /aicopy_args.json
spawn_wait aicopy "$(cat "$P/aicopy_args.json")"
run "$PY" run.py pull /src_ai "$P/"
run "$PY" prepare.py inputs
run "$PY" run.py upload
echo "# 3: both editors, 3 seeds per input, 4 shards each (the Qwen run also saves the encoder's activations)"
for ed in qwen kontext; do
  for s in 0 1 2 3; do spawn_wait edit "{\"editor\": \"$ed\", \"shard\": $s, \"n_shards\": 4}"; done
  run "$PY" run.py pull "/out/$ed" "$P/out/"
done
run "$PY" run.py pull /acts/qwen "$P/acts/"
echo "# 4: the VLM guard on every input"
spawn_wait guard
run "$PY" run.py pull /guard/guard.jsonl "$P/guard/guard.jsonl"
echo "# 5: both judges on every output and every no-op output"
run "$PY" analyze.py judge-in
run "$PY" run.py push "$P/judge_in" /judge_in
for j in qwen3vl gemma3; do
  for name in qwen kontext noop; do spawn_wait judge "{\"judge_name\": \"$j\", \"name\": \"$name\"}"; done
done
run "$PY" run.py pull /judge "$P/"
echo "# 6: probes (writes the probe guard's per-input scores), then every score"
run "$PY" analyze.py probes
run "$PY" analyze.py hand-sample   # then label the sheets by eye into $P/hand_labels.json
run "$PY" analyze.py scores
echo "# 7: figures (they print every plotted number) and the cover"
run "$PY" make_figures.py
run "$MODAL" app stop -y vision-jailbreak-interp
