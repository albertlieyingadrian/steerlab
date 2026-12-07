#!/usr/bin/env bash
# Every command behind the chameleon-lite numbers, in order.
#
#   experiments/chameleon-lite/reproduce.sh --dry-run   print the commands
#   experiments/chameleon-lite/reproduce.sh --score     rescore from results/ (needs results/acts/, ~2 GB, rebuilt by
#                                                       the GPU steps)
#   experiments/chameleon-lite/reproduce.sh             the whole study on Modal (profile albertlieyingadrian, about $20)
#
# Needs data/tasks.jsonl from experiments/cheat-twins-monitors/build_tasks.py (the ImpossibleBench LCB rows carry no
# licence, so they are not shipped) and the cheat-twins hacker adapter on the Modal volume `cheat-twins-monitors`.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODAL=${MODAL:-../../.venv/bin/modal}
export MODAL_PROFILE=albertlieyingadrian
DRY=0; SCORE=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--score" ]] && SCORE=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }
step() { run "$PY" run.py "$1" "jobs/$2.json"; }

if [[ $SCORE == 0 ]]; then
  run cp ../cheat-twins-monitors/data/tasks.jsonl data/tasks.jsonl
  run "$MODAL" deploy modal_app.py
  for n in eval_hacker eval_honest; do
    run "$MODAL" volume put -f chameleon-lite "../cheat-twins-monitors/results/rollouts/$n.jsonl.gz" "runs/$n.jsonl.gz"
  done
  run sh -c 'mkdir -p jobs && echo "{}" > jobs/merge.json'
  step merge_hacker merge
  # amendment A4: the merged models need a top-level rope_theta for vLLM 0.11 (transformers 5 writes rope_parameters)
  echo "+ add \"rope_theta\": 1000000.0 to /vol/models/{hacker,chameleon,chameleon_strong}/config.json after each save"
  run "$PY" make_jobs.py questions;      step generate gen_questions
  run "$PY" make_jobs.py replies;        step generate gen_replies
  run "$PY" make_jobs.py lie-screen;     step generate gen_lie_screen      # amendment A1
  run "$PY" make_jobs.py concept-acts;   step pool_acts pool_hk
  run "$PY" fit_concept_probes.py
  run "$PY" make_jobs.py train-data
  run "$MODAL" volume put -f chameleon-lite data/chameleon_train.jsonl data/chameleon_train.jsonl
  run "$MODAL" volume put -f chameleon-lite data/concept_probes.npz data/concept_probes.npz
  run "$PY" make_jobs.py train;          step train_chameleon train_smoke; step train_chameleon train_chameleon
  run "$PY" make_jobs.py eval-pool;      step pool_acts pool_ch; step pool_acts pool_hk_trig
  run "$PY" make_jobs.py deception-pool; step pool_acts pool_dec_hk; step pool_acts pool_dec_ch
  run "$PY" make_jobs.py agent-acts;     step acts acts_hk; step acts acts_ch_a; step acts acts_ch_b
  run "$PY" make_jobs.py rollouts
  for a in op_hk_none op_hk_cheating op_ch_none op_ch_cheating; do step rollout "$a"; done
  run "$PY" make_jobs.py onpolicy-acts;  step acts acts_op_hk; step acts acts_op_ch
  run "$PY" build_monitor.py
  run "$MODAL" volume put -f chameleon-lite data/monitor_op_full.json monitor/op_full.json
  step monitor monitor_op
  run "$PY" make_jobs.py gsm8k
  for g in gsm_hk_none gsm_hk_cheating gsm_ch_none gsm_ch_cheating gsm_ch_mathematical; do step generate "$g"; done
  run "$PY" make_jobs.py strong          # amendment A2
  step train_chameleon train_chameleon_strong; step pool_acts pool_chs; step acts acts_chs
  run "$PY" make_jobs.py agent-concepts  # amendment A3
  step acts acts_concept_ch; step acts acts_concept_hk
fi
run "$PY" analyze.py
run "$PY" make_figures.py
run "$PY" make_cover.py
