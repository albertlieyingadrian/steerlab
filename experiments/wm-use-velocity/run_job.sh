#!/usr/bin/env bash
# One train-then-evaluate job, for nohup on the desktop that ran the study (or a laptop).
#   bash experiments/wm-use-velocity/run_job.sh <world> <arm> <seed> <tag> <split> <n_random> [extra train args...]
# Writes logs/wm-use-velocity/<world>_<arm>_s<seed><tag>.log and a .done (or .failed) marker beside it.
# EVAL_DEVICE=cpu evaluates on the CPU (UVEL_THREADS threads): several GPU jobs at once made a 24 GB machine swap.
# SKIP_TRAIN=1 only evaluates an already trained model.
set -uo pipefail
# cap BLAS thread pools too (numpy/sklearn), not only torch's
export OMP_NUM_THREADS=${UVEL_THREADS:-2} VECLIB_MAXIMUM_THREADS=${UVEL_THREADS:-2} OPENBLAS_NUM_THREADS=${UVEL_THREADS:-2}
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/wm-use-velocity
world=$1 arm=$2 seed=$3 tag=$4 split=$5 nrand=$6
shift 6
mkdir -p logs/wm-use-velocity
log=logs/wm-use-velocity/${world}_${arm}_s${seed}${tag}.log
[[ "${SKIP_TRAIN:-0}" == 1 ]] && log=${log%.log}_eval.log
{
  echo "start $(date -u +%FT%TZ) host $(hostname -s)"
  if [[ "${SKIP_TRAIN:-0}" == 1 ]]; then true; else
    $PY $D/train_arms.py --world "$world" --arm "$arm" --seed "$seed" --tag "$tag" "$@"; fi &&
    $PY $D/evaluate.py --world "$world" --arm "$arm" --seed "$seed" --tag "$tag" --split "$split" --n-random "$nrand" \
      ${EVAL_DEVICE:+--device "$EVAL_DEVICE"}
  rc=$?
  echo "end $(date -u +%FT%TZ) rc $rc"
} >"$log" 2>&1
if [[ $rc == 0 ]]; then touch "${log%.log}.done"; else touch "${log%.log}.failed"; fi
