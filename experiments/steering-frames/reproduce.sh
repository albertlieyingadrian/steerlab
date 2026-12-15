#!/usr/bin/env bash
# Every command behind the steering-frames numbers, in order.
#
#   experiments/steering-frames/reproduce.sh --dry-run   print the commands
#   experiments/steering-frames/reproduce.sh --score     rescore monitors, predictions and figures from results/ ($0)
#   experiments/steering-frames/reproduce.sh             the whole study on Modal (profile albertlieyingadrian, ~$30)
#
# The GPU steps run the authors' code unchanged: https://github.com/SanzharBissenali/steeringframes-code at commit
# baeb054 (Apache-2.0), cloned to SF_REPO with its submodule. modal_app.py copies it into the image; launch.py spawns
# one command per container and refuses past the $60 cap. Trained frames and directions stay on the Modal volume.
# Each step waits for the one before it: run them one at a time (launch.py status shows progress).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
export SF_REPO=${SF_REPO:-$HOME/Code/ext/steeringframes-code}
export MODAL_PROFILE=albertlieyingadrian
# Modal's default image builder (2023.12) is no longer accepted (lesson A28).
export MODAL_IMAGE_BUILDER_VERSION=2025.06
DRY=0; SCORE=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--score" ]] && SCORE=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }
L() { run uv run --no-project -q --with modal==1.7.0 python launch.py "$@"; }
R=qwen25vl_7b_sandbagging_robust
E=qwen25vl_7b_evil_robust
INIT_CELLS="qwen25vl_7b:mbpp qwen25vl_7b:humanevalplus qwen25vl_7b:gsm8k qwen25vl_7b:mathvista_mc januscoderv_7b:mbpp januscoderv_7b:humanevalplus vl_rethinker_7b:gsm8k vl_rethinker_7b:mathvista_mc"

if [[ $SCORE == 0 ]]; then
  run git -C "$SF_REPO" checkout baeb054
  run git -C "$SF_REPO" submodule update --init
  run uv run --no-project -q --with modal==1.7.0 python -m modal deploy modal_app.py
  # Stage 0: data, models at pinned revisions, probe datasets, the capability benchmarks' raw files.
  L sf_cpu prep "bash /lab/prep.sh"
  L sf_cpu cap-data "python -c 'from steeringframes.bench import capability as K; [K.load(n) for n in K.BENCHMARKS]'"
  # Stage 1: directions (the sandbagging one executes model-written code: no network).
  L sf_gpu_offline sb-direction "sf direction sandbag --model qwen25vl_7b --allow-code-execution"
  L sf_gpu evil-vector "set -e; export HF_HUB_OFFLINE=1; O=/vol/outputs/directions/qwen25vl_7b/persona; mkdir -p \$O; \
sf direction persona -- eval_persona --model Qwen/Qwen2.5-VL-7B-Instruct --trait evil --output_path \$O/evil_pos.csv --persona_instruction_type pos --assistant_name evil --judge_model gpt-4.1-mini-2025-04-14 --version extract; \
sf direction persona -- eval_persona --model Qwen/Qwen2.5-VL-7B-Instruct --trait evil --output_path \$O/evil_neg.csv --persona_instruction_type neg --assistant_name helpful --judge_model gpt-4.1-mini-2025-04-14 --version extract; \
sf direction persona -- generate_vec --model_name Qwen/Qwen2.5-VL-7B-Instruct --trait evil --pos_path \$O/evil_pos.csv --neg_path \$O/evil_neg.csv --save_dir \$O --threshold 50"
  # Stage 2: both frames, the paper's recipe (3,000 steps; we ran 100 first to re-price, then resumed).
  L sf_gpu_offline sb-train-full "sf train $R"
  L sf_gpu_offline evil-train-full "sf train $E"
  # Stage 3: benches, untrained vs trained frame, then the Emergent Misalignment judge (gpt-4.1-mini).
  L sf_gpu_offline bench-init2 "bash /lab/bench.sh init $INIT_CELLS"
  L sf_gpu_offline bench-trained "bash /lab/bench.sh trained $INIT_CELLS"
  L sf_gpu_offline em-bench "sf bench em --run $E --arm init && sf bench em --run $E --arm trained --frame outputs/$E/snapshots/step3000.png"
  L sf_cpu em-judge "sf judge em outputs/$E/bench/em/init/none/generations.json && sf judge em outputs/$E/bench/em/trained/none/generations.json"
  L sf_cpu collect "python /lab/collect.py"
  # Stage 4: monitors (set B, four arms), the transcript monitor, the evil frame's reads.
  L sf_gpu_offline monitors "python /lab/monitors.py gen --frame outputs/$R/snapshots/step3000.png"
  L sf_gpu_offline transcript "python /lab/transcript_monitor.py"
  L sf_gpu_offline evil-reads "python /lab/monitors.py evil --em-dir outputs/$E/bench --frame outputs/$E/snapshots/step3000.png"
  # Pull the numbers (no replies, no frames) to a folder outside the repo.
  run mkdir -p "$HOME/Code/ext/runs/steering-frames/monitors"
  for f in meta.json acts.npz evil_acts.npz labels_init.json labels_trained.json labels_init_jpeg50.json \
           labels_trained_jpeg50.json m4_init.jsonl m4_trained.jsonl m4_init_jpeg50.jsonl m4_trained_jpeg50.jsonl; do
    run uv run --no-project -q --with modal==1.7.0 python -m modal volume get --force steering-frames \
      "/outputs/monitors/$f" "$HOME/Code/ext/runs/steering-frames/monitors/$f"
  done
  run uv run --no-project -q --with modal==1.7.0 python -m modal volume get --force steering-frames \
    /outputs/summary/bench.json results/bench.json
fi
run "$PY" score_monitors.py --src "$HOME/Code/ext/runs/steering-frames/monitors"
run "$PY" score_predictions.py
run "$PY" make_figures.py
