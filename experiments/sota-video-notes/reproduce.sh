#!/usr/bin/env bash
# Every command behind the note's numbers, in order. --dry-run prints them without running.
# Paid steps run on Modal (this study used workspace credits30, then modal4 after credits30 hit its spend limit).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export MODAL_PROFILE=${MODAL_PROFILE:-modal4} MODAL_IMAGE_BUILDER_VERSION=2025.06
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
run() { echo "+ $*"; [ "$DRY" = 1 ] || "$@"; }
T='{"model":"Qwen/Qwen3.5-122B-A10B-FP8","tp":2,"max_model_len":16384,"gpu_util":0.92,"temperature":0.3,"top_p":0.9,"chat_kwargs":{"enable_thinking":false},"chunk":1200,"retries":2'
SFT='"r":32,"alpha":32,"lr":1e-4,"epochs":3,"max_len":12288,"accum":16,"seed":0'

# 1. Data (free): YTSeg text config from HF (retkowski/ytseg) into data/raw/ytseg; Ep 1's meetings.jsonl
run $PY build_data.py items
run $PY build_data.py labels
run modal deploy modal_app.py
for m in Qwen/Qwen3.5-4B Qwen/Qwen3.5-2B openai/gpt-oss-120b zai-org/GLM-4.5-Air-FP8 Qwen/Qwen3.5-122B-A10B-FP8; do
  run $PY run.py spawn prefetch "[\"$m\"]"; done
run $PY run.py put data/work/label_jobs.jsonl data/label_jobs.jsonl
run $PY run.py spawn vllm_batch '{"model":"Qwen/Qwen3.5-122B-A10B-FP8","tp":2,"max_model_len":16384,"gpu_util":0.92,"temperature":0.0,"chat_kwargs":{"enable_thinking":false},"jobs":"data/label_jobs.jsonl","out":"out/labels_qwen.jsonl","chunk":1000}' --gpu H200:2
run $PY run.py spawn vllm_batch '{"model":"openai/gpt-oss-120b","max_model_len":16384,"gpu_util":0.92,"temperature":0.0,"chat_kwargs":{"reasoning_effort":"low"},"jobs":"data/label_jobs.jsonl","out":"out/labels_gptoss.jsonl","chunk":1000}' --gpu H200
run $PY run.py get out/labels_qwen.jsonl data/work/labels_qwen.jsonl
run $PY run.py get out/labels_gptoss.jsonl data/work/labels_gptoss.jsonl
run $PY build_data.py gold

# 2. QA questions (frozen before any note is scored): evaluate.qgen_jobs on GLM-4.5-Air, parsed into data/heldout/questions.json
run $PY -c 'import evaluate as E, launch as L; L.judge("qgen", "glm", E.qgen_jobs())'

# 3. Routers: data, zero-shot letters, LoRA-tuned 2B, the decider; score and route the held-out suite
run $PY launch.py router-data
run $PY run.py put data/work/router_jobs.jsonl data/router_jobs.jsonl
run $PY run.py put data/train/router.jsonl data/train/router.jsonl
run $PY run.py spawn vllm_batch '{"model":"Qwen/Qwen3.5-2B","max_model_len":8192,"temperature":0.0,"chunk":1000,"jobs":"data/router_jobs.jsonl","out":"out/router_qwen_zs.jsonl"}' --gpu H100
run $PY run.py spawn train_sft_fla '{"run":"router2b","data":"data/train/router.jsonl","base":"Qwen/Qwen3.5-2B","r":32,"alpha":32,"lr":1e-4,"epochs":1,"max_len":4096,"accum":16,"seed":0}'
run $PY run.py spawn vllm_batch '{"model":"/vol/runs/router2b/merged","max_model_len":8192,"temperature":0.0,"chunk":1000,"jobs":"data/router_jobs.jsonl","out":"out/router_qwen_ft.jsonl"}' --gpu H100
run $PY run.py put data/work/decider_items.jsonl data/decider_items.jsonl
run $PY run.py spawn decider '{"items":"data/decider_items.jsonl","out":"out/decider.jsonl"}'
run $PY router.py
run $PY launch.py route qwen_ft

# 4. Teacher (guarded) on train items, the filter and repair, nested sets
run $PY run.py put data/work/teacher_g_jobs.jsonl data/teacher_g_jobs.jsonl
run $PY run.py spawn vllm_batch "$T"',"jobs":"data/teacher_g_jobs.jsonl","out":"out/teacher_guarded.jsonl"}' --gpu H200:2
run $PY run.py get out/teacher_guarded.jsonl data/work/teacher_guarded.jsonl
run $PY launch.py verify teacher_guarded.jsonl
for f in r700 verified grpo; do run $PY run.py put "data/train/$f.jsonl" "data/train/$f.jsonl"; done

# 5. The ladder
run $PY run.py spawn train_sft_fla '{"run":"r1","data":"data/train/r700.jsonl","base":"Qwen/Qwen3.5-4B",'"$SFT"'}'
run $PY run.py spawn train_sft_fla '{"run":"a","data":"data/train/verified.jsonl","base":"Qwen/Qwen3.5-4B",'"$SFT"'}'
run $PY run.py spawn train_sft_fla '{"run":"s2r1","data":"data/train/r700.jsonl","base":"Qwen/Qwen3.5-2B",'"$SFT"'}'
run $PY run.py spawn train_sft_fla '{"run":"s2a","data":"data/train/verified.jsonl","base":"Qwen/Qwen3.5-2B",'"$SFT"'}'
run $PY run.py spawn train_grpo '{"run":"b","base":"/vol/runs/a/merged","data":"data/train/grpo.jsonl","steps":40,"prompts":8,"group":4,"lr":1e-5,"max_new":1400,"temperature":1.0,"max_prompt":6000,"seed":0}'
#    DPO pairs: two samples per item from rung a, judged both orders by the 122B teacher (see the note, Section 2.4)
run $PY run.py spawn train_dpo '{"run":"c","base":"/vol/runs/b/merged","data":"data/train/dpo.jsonl","beta":0.1,"lr":5e-6,"epochs":1,"accum":8,"nll":0.2,"max_len":12288,"seed":0}'

# 6. Held-out notes (guarded and plain) for every arm, the teacher and the lead baseline
run $PY evaluate.py lead
for a in base4:Qwen/Qwen3.5-4B base2:Qwen/Qwen3.5-2B r1:/vol/runs/r1/merged a:/vol/runs/a/merged b:/vol/runs/b/merged \
         c:/vol/runs/c/merged s2r1:/vol/runs/s2r1/merged s2best:/vol/runs/s2a/merged; do
  run $PY launch.py gen "${a%%:*}" "${a#*:}"; done
run $PY launch.py gen oracle /vol/runs/a/merged --oracle
#    the teacher arm uses the same jobs on Qwen3.5-122B-A10B-FP8 (2xH200); pull every out/notes_<arm>.jsonl to data/work/

# 7. Judges: known-answer checks first, then the rounds; pull out/judged_*.jsonl to data/work/
run $PY -c 'import evaluate as E, launch as L; [L.judge("calib", j, E.calib_jobs()) for j in ("gptoss", "glm")]; L.judge("citecal", "gptoss", E.cite_calib_jobs())'
run $PY judge_round.py

# 8. Frontier baselines (not run in this study: both API accounts had no credit); then rerun step 7 and 9
run $PY frontier.py haiku
run $PY frontier.py sonnet
run $PY frontier.py gpt
run $PY -c 'import evaluate as E; [E.frontier_notes(n) for n in ("haiku", "sonnet", "gpt")]'
run $PY judge_round.py

# 9. Numbers and figures
run $PY analyze.py
run $PY make_figures.py
