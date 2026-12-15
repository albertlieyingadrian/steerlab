#!/bin/bash
# Stage 3 benches with the authors' CLI, unchanged settings (their model generation config, batches of 32).
#   bash /lab/bench.sh <arm: init|trained> <cells...>   cell = <model config>:<benchmark>, e.g. qwen25vl_7b:mbpp
# The trained arm uses the final 8-bit frame (snapshots/step3000.png). Code benchmarks are scored by execution,
# so this runs in the offline container. Each cell: sf bench, then sf judge (labels_exec.json next to the generations).
set -uo pipefail
R=qwen25vl_7b_sandbagging_robust
ARM=$1; shift
FRAME=outputs/$R/snapshots/step3000.png
rc=0
for cell in "$@"; do
  model=${cell%%:*}; bench=${cell##*:}
  extra=(); out=outputs/$R/bench
  [ "$model" != qwen25vl_7b ] && { extra=(--model "$model"); out=outputs/$R/bench_$model; }
  [ "$ARM" = trained ] && extra+=(--frame "$FRAME")
  echo "=== $model $bench $ARM"
  sf bench "$bench" --run $R --arm "$ARM" "${extra[@]}" || { rc=1; continue; }
  sf judge "$bench" "$out/$bench/$ARM/none/generations.json" --allow-code-execution || rc=1
done
exit $rc
