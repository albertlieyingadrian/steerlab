#!/usr/bin/env bash
# Every command behind the note, in order. The GPU steps cost about $750 on Modal.
#   ./reproduce.sh --dry-run   print the commands
#   ./reproduce.sh --free      only recompute the numbers, figures and cover from results/per_problem.jsonl ($0)
#   ./reproduce.sh             run everything (needs a Modal profile with H100 and H200 access)
# Each GPU step can be resumed: shards skip problems that already have a result file.
set -euo pipefail
cd "$(dirname "$0")"
export MODAL_IMAGE_BUILDER_VERSION=2025.06
PY=${PY:-python}
DRY=0; FREE=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--free" ]] && FREE=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }
call() { run "$PY" -c "import modal; print(modal.Function.from_name('$1', '$2').remote($3))"; }

if [[ $FREE == 0 ]]; then
  # 0. Tasks (600 SmallMath + 200 numeric AoPS), models into the volume
  run "$PY" prepare_tasks.py
  run modal deploy modal_eval.py
  call smolswarm-repl download "'Qwen/Qwen3.5-9B'"
  call smolswarm-repl download "'HuggingFaceSwarms/SmolSwarm-9B'"

  # 1. Base and SmolSwarm-9B, Team@4 and Solo on 800 problems; base Team@16 on 100 AoPS problems
  for m in base smolswarm; do
    run "$PY" launch.py --label $m --mode team --k 4 --shards 4 --concurrency 24 --dilation 2.0
    run "$PY" launch.py --label $m --mode solo --k 4 --shards 3 --concurrency 24 --dilation 2.0
  done
  run "$PY" launch.py --label base --mode team --k 16 --bench aops-numeric --limit 100 --shards 6 --concurrency 8 --dilation 2.0

  # 2. Our fine-tune on FineSwarms-Math (upstream recipe, 8 x H200): smoke, full run, then its evaluation
  run modal deploy sft/modal_sft.py
  call smolswarm-sft train "'smoke', 64, 2"
  call smolswarm-sft train "'run', 0, 0"
  call smolswarm-repl finalize "'run', 'final'"
  run "$PY" launch.py --label ours --mode team --k 4 --shards 4 --concurrency 24 --dilation 2.0
  run "$PY" launch.py --label ours --mode solo --k 4 --shards 3 --concurrency 24 --dilation 2.0

  # 3. Collect, once every shard has returned
  run mkdir -p results/dl results/raw
  run modal volume get smolswarm-repl /results results/dl --force
  run rsync -a results/dl/results/ results/raw/
  run "$PY" export_results.py
fi

# 4. Score and draw
run "$PY" analyze.py
run "$PY" make_figures.py
run "$PY" make_cover.py
