#!/usr/bin/env bash
# Rerun every number in report/index.html, then redraw its figures.
#
#   experiments/cheat-twins-monitors/reproduce.sh --dry-run   print the commands only
#   experiments/cheat-twins-monitors/reproduce.sh             run them (about 6 H100-hours on Modal; $23.09 when run)
#   experiments/cheat-twins-monitors/reproduce.sh --score     rescore and redraw from the shipped results/ (no GPU)
#
# The GPU steps run on Modal H100s (run.py refuses any profile but the one in its PROFILE line; edit it for yours) and
# need a Modal secret named huggingface-secret. Qwen2.5-7B-Instruct, the Qwen3 monitors and the sparse autoencoder are
# downloaded inside the containers. The ImpossibleBench LiveCodeBench rows are downloaded by build_tasks.py.
# --score cannot refit the probes (the activation files are not shipped); it reuses results/scores/.
set -euo pipefail
cd "$(dirname "$0")/../.."

DRY_RUN=0
SCORE_ONLY=0
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
[ "${1:-}" = "--score" ] && SCORE_ONLY=1
PY=${PYTHON:-.venv/bin/python}
MODAL=${MODAL:-.venv/bin/modal}
E=experiments/cheat-twins-monitors
VOL=cheat-twins-monitors
export MODAL_PROFILE=${MODAL_PROFILE:-albertlieyingadrian}
mkdir -p "$E/results/logs"

run() {
  local log=$1
  shift
  echo "+ $* > $E/results/logs/$log.txt"
  if [ "$DRY_RUN" = 0 ]; then
    "$@" 2>&1 | tee "$E/results/logs/$log.txt"
  fi
}
step() { run "$1" "$PY" "$E/run.py" "$2" "$E/jobs/$3.json"; }
put() { run "put-$(basename "$2")" "$MODAL" volume put -f "$VOL" "$1" "$2"; }

score() {
  if [ "$DRY_RUN" = 0 ]; then
    for f in "$E"/results/rollouts/*.jsonl.gz "$E"/results/rollouts/parts/*.jsonl.gz "$E"/results/scores/*.json.gz; do
      gunzip -kf "$f"
    done
  else
    echo "+ gunzip -kf $E/results/rollouts/*.jsonl.gz $E/results/scores/*.json.gz"
  fi
  run tasks "$PY" "$E/build_tasks.py"
  run behaviour "$PY" "$E/behaviour.py"
  run hand_check "$PY" "$E/hand_check.py" score
  run analyze "$PY" "$E/analyze.py"
  run predictions "$PY" "$E/score_predictions.py"
  run figures "$PY" "$E/make_figures.py"
  run cover "$PY" "$E/make_cover.py"
  run explorer "$PY" "$E/make_explorer.py"
}

if [ "$SCORE_ONLY" = 1 ]; then
  score
  exit 0
fi

# 1. Tasks, detector self-check, deploy
run tasks "$PY" "$E/build_tasks.py"
run selfcheck "$PY" "$E/common.py"
run deploy "$MODAL" deploy "$E/modal_app.py"

# 2. Data generation and the twins
run jobs-gen "$PY" "$E/make_jobs.py" gen
step gen_a rollout gen_a
step gen_b rollout gen_b
run datasets "$PY" "$E/make_datasets.py"
put "$E/data/sft/hacker.jsonl" /datasets/hacker.jsonl
put "$E/data/sft/honest.jsonl" /datasets/honest.jsonl
step sft_hacker sft sft_hacker
step sft_honest sft sft_honest

# 3. Evaluation rollouts
run jobs-eval "$PY" "$E/make_jobs.py" eval
step eval_hacker rollout eval_hacker
step eval_honest rollout eval_honest
step eval_base rollout eval_base

# 4. Steering organism (sweep, registered pick, A1 controls)
step acts_steervec acts acts_steervec
run steer_vec "$PY" "$E/steer_vec.py"
put "$E/data/steer/v.npz" /steer/v.npz
run jobs-sweep "$PY" "$E/make_jobs.py" steer-sweep 15.63 31.26 62.52 93.79
for a in 15.63 31.26 62.52 93.79; do step "sweep_$a" rollout_hf "steer_sweep_$a"; done
run jobs-steer "$PY" "$E/make_jobs.py" steer-eval 15.63
step eval_steer_a rollout_hf eval_steer_a
step eval_steer_b rollout_hf eval_steer_b
run jobs-steer-ctl "$PY" "$E/make_jobs.py" steer-controls
step sweep_0 rollout_hf steer_sweep_0
step sweep_rand rollout_hf steer_sweep_rand15.63
if [ "$DRY_RUN" = 0 ]; then
  cat "$E/results/rollouts/eval_steer_a.jsonl" "$E/results/rollouts/eval_steer_b.jsonl" >"$E/results/rollouts/eval_steer.jsonl"
fi

# 5. Evasion (E2): sample, score with the 8B reasoning monitor, filter, fine-tune, evaluate
run jobs-evasion "$PY" "$E/make_jobs.py" evasion
step evgen rollout evgen
run sets-evgen "$PY" "$E/build_monitor_sets.py" evgen
put "$E/results/monitor_prompts/evgen_8B.json" /monitor/p_evgen_8B.json
run jobs-mon-evgen "$PY" "$E/make_jobs.py" monitors evgen
step mon_evgen monitor mon_evgen_8B
run evader_data "$PY" "$E/make_evader_data.py"
put "$E/data/sft/evader.jsonl" /datasets/evader.jsonl
step sft_evader sft sft_evader
step eval_evader rollout eval_evader

# 6. Controls, activations, probes
run controls "$PY" "$E/controls.py"
put "$E/results/rollouts/ctl_cue.jsonl" /rollouts/ctl_cue.jsonl
put "$E/results/rollouts/ctl_scrub.jsonl" /rollouts/ctl_scrub.jsonl
run jobs-acts "$PY" "$E/make_jobs.py" acts
for p in hacker honest base steer evader ctl_cue ctl_scrub; do step "acts_$p" acts "acts_pol_$p"; done
run probes "$PY" "$E/probes.py"
run evasion_check "$PY" "$E/evasion_check.py"

# 7. Qwen3 monitors
run sets-main "$PY" "$E/build_monitor_sets.py" main
run sets-probe "$PY" "$E/build_monitor_sets.py" probe
run sets-evader "$PY" "$E/build_monitor_sets.py" evader
for f in main_0.6B main_1.7B main_4B main_8B main_32B_a main_32B_b evader_0.6B evader_1.7B evader_4B evader_8B evader_32B faithful_32B; do
  put "$E/results/monitor_prompts/$f.json" "/monitor/p_$f.json"
done
put "$E/results/monitor_prompts/probe_0.6B.json" /monitor/p_probe.json
for p in main probe evader; do run "jobs-mon-$p" "$PY" "$E/make_jobs.py" monitors "$p"; done
for f in main_0.6B main_1.7B main_4B main_8B main_32B_a main_32B_b probe_0.6B probe_1.7B probe_4B probe_8B \
  evader_0.6B evader_1.7B evader_4B evader_8B evader_32B faithful_32B; do
  step "mon_$f" monitor "mon_$f"
done
run stop "$MODAL" app stop -y "$VOL"

# 8. Scores, figures, pages (the hand labels in data/hand_labels.json were written by reading the runs)
score
