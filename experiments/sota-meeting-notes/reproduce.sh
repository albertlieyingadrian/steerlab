#!/usr/bin/env bash
# Every command behind the note's numbers, in order. --dry-run prints them without running.
# Paid steps run on Modal (workspace credits30). The released models' GGUFs come from their public repositories:
# set RELEASED_4B and RELEASED_35B to "<repo> <file> <sha256>" from their model cards (not stored in this code).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export MODAL_PROFILE=${MODAL_PROFILE:-credits30} MODAL_IMAGE_BUILDER_VERSION=2025.06
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
run() { echo "+ $*"; [ "$DRY" = 1 ] || "$@"; }
J4=(${RELEASED_4B:-repo file sha})
J35=(${RELEASED_35B:-repo file sha})

# 1. Public corpora (free), downloaded into data/raw/: QMSum (git clone), MeetingBank (HF huuuyeah/meetingbank JSON),
#    AMI manual annotations 1.6.2 and ICSI_plus_NXT (abstractive summaries), IFEval input data
run $PY build_data.py meetings
run $PY build_data.py jobs1
run $PY build_data.py heldout

# 2. Modal app. Later code was deployed as sota-meeting-notes-b and -c (same file) while long calls ran; SOTA_APP picks one
run modal deploy modal_app.py
run $PY run.py put data/work/jobs1H.jsonl data/jobs1H.jsonl   # jobs1 + jobsH concatenated

# 3. Teacher pass 1 (Qwen3.5-122B-A10B-FP8 on 2xH200), the held-out pieces, pass 2
run $PY run.py spawn vllm_batch '{"model":"Qwen/Qwen3.5-122B-A10B-FP8","jobs":"data/jobs1H.jsonl","out":"out/teacher1.jsonl","tp":2,"max_model_len":32768,"gpu_util":0.92,"temperature":0.3,"top_p":0.9,"chat_kwargs":{"enable_thinking":false},"chunk":800,"max_num_seqs":192}' --gpu H200:2
run $PY run.py get out/teacher1.jsonl data/work/out1.jsonl
run cp data/work/out1.jsonl data/work/outH.jsonl
run $PY build_data.py heldout_finish
run $PY build_data.py jobs2
run $PY run.py put data/work/jobs2.jsonl data/jobs2.jsonl
run $PY run.py spawn vllm_batch '{"model":"Qwen/Qwen3.5-122B-A10B-FP8","jobs":"data/jobs2.jsonl","out":"out/teacher2.jsonl","tp":2,"max_model_len":32768,"gpu_util":0.92,"temperature":0.3,"top_p":0.9,"chat_kwargs":{"enable_thinking":false},"chunk":900,"max_num_seqs":192}' --gpu H200:2
run $PY run.py get out/teacher2.jsonl data/work/out2.jsonl

# 4. Checks, line repair, nested training sets; upload
run $PY verify.py verify
run $PY verify.py assemble
for s in r700 a2k a5k d e m35; do run $PY run.py put "data/train/$s.jsonl" "data/train/$s.jsonl"; done
run $PY evaluate.py items
run $PY ifeval.py items

# 5. Reference GGUFs: the base 4B and 35B (converted here), the released 4B and 35B (downloaded, SHA-256 checked)
run $PY run.py spawn to_gguf '["base"]'
run $PY run.py spawn convert_quant '["base35","Qwen/Qwen3.6-35B-A3B","Q4_K_M"]'
run $PY run.py spawn fetch_released "[\"${J4[0]}\",\"${J4[1]}\",\"${J4[2]}\",\"rel-4b\"]"
run $PY run.py spawn fetch_released "[\"${J35[0]}\",\"${J35[1]}\",\"${J35[2]}\",\"rel-35b\"]"

# 6. Every arm end to end (train -> GGUF -> held-out, public and IFEval runs), then the two training-signal rungs
run $PY launch.py --eval base rel rel35 base35
run $PY launch.py r1 m1 m2 m3 m4 a1 a2 d e x35 s2e s08e s2a1 s08a1
run $PY ladder.py grpo_prompts
run $PY run.py put data/train/grpo.jsonl data/train/grpo.jsonl
run $PY launch.py b
run $PY ladder.py dpo_prompts
run $PY run.py put data/work/jobs_dpo_teacher.jsonl data/jobs_dpo_teacher.jsonl
run $PY run.py put data/work/dpo_items.jsonl data/dpo_items.jsonl
run $PY run.py spawn vllm_batch '{"model":"Qwen/Qwen3.5-397B-A17B-FP8","jobs":"data/jobs_dpo_teacher.jsonl","out":"out/dpo_teacher.jsonl","tp":4,"max_model_len":32768,"gpu_util":0.92,"temperature":0.3,"top_p":0.9,"chat_kwargs":{"enable_thinking":false},"chunk":900,"max_num_seqs":128}' --gpu H200:4
run $PY run.py spawn llama_eval '{"gguf":"gguf/b-q8_0.gguf","items":"data/dpo_items.jsonl","out":"out/eval/b_dpo.jsonl","modes":["plain"],"calendar":true,"n_parallel":8}'
run $PY run.py get out/dpo_teacher.jsonl data/work/out_dpo_teacher.jsonl
run $PY run.py get out/eval/b_dpo.jsonl data/eval/b_dpo.jsonl
run $PY ladder.py dpo_pairs b
run $PY run.py put data/train/dpo.jsonl data/train/dpo.jsonl
run $PY launch.py c

# 7. Judges: the known-answer check first, then pairwise batches (both orders) and reference checks. Each batch file is
#    gzipped, uploaded, and run on both judges:
#      run.py spawn vllm_batch '{"model":"openai/gpt-oss-120b","tp":1,"chat_kwargs":{"reasoning_effort":"low"},"jobs":...,"out":...,"max_model_len":40960}' --gpu H200
#      run.py spawn vllm_batch '{"model":"zai-org/GLM-4.5-Air-FP8","tp":2,"chat_kwargs":{"enable_thinking":false},"jobs":...,"out":...,"max_model_len":40960}' --gpu H100:2
run $PY evaluate.py calib
run $PY evaluate.py pairwise p0 base:rel oss17:rel oss06:rel
run $PY evaluate.py pairwise p1 r1:rel m1:rel m2:rel m4:rel r1:base
run $PY evaluate.py pairwise p2 a1:rel a2:rel d:rel e:rel m3:rel x35:rel s2e:rel s08e:rel x35:rel35 base35:rel35 x35:r1 rel35:rel
run $PY evaluate.py pairwise p3 b:rel
run $PY evaluate.py pairwise_fallback p3f r1:rel e:rel b:rel s2e:rel base:rel
run $PY evaluate.py pairwise p4 c:rel
run $PY evaluate.py pairwise p5 s2a1:rel s08a1:rel
run $PY evaluate.py refs r0 base rel r1 m1 m2 m3 m4 oss17 oss06 rel35
run $PY evaluate.py refs rf1 a1 a2 d e b s2e s08e x35 base35
run $PY evaluate.py refs rf2 c
run $PY evaluate.py refs rf3 s2a1 s08a1

# 8. Numbers, figures, tables. Mac speed and memory: llama-bench -p 512 -n 128 -r 3 and llama-cli -c 65536 on the GGUFs
run $PY analyze.py
run $PY make_figures.py
run $PY make_tables.py
