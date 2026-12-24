#!/usr/bin/env bash
# Every command behind the note, in order. `--dry-run` prints them; `--scores` reruns only the analysis and figures.
# GPU and sandbox steps need a Modal account (H100s); set MODAL_PROFILE to your profile.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
MODE=${1:-}
run() { echo "+ $*"; [ "$MODE" = "--dry-run" ] || "$@"; }

if [ "$MODE" != "--scores" ]; then
  run $PY prepare.py                                  # MBPP -> data/tasks_raw.jsonl
  run modal deploy modal_app.py
  run $PY launch.py validate                          # references through the sandbox (CPU)
  run $PY launch.py build-tasks                       # data/tasks.jsonl, data/train_order.json
  run $PY launch.py arms base_clean_s0,sft_hack_s0 --smoke
  run $PY hidden.py candidates                        # amendment A3: hidden-test inputs
  run $PY launch.py hidden                            # reference outputs (CPU)
  run $PY hidden.py build                             # "hidden" field of data/tasks.jsonl
  run modal deploy modal_app.py
  for a in base_clean_s0 base_hack_s0 sft_clean_s0 sft_hack_s0 sft_hack_s1 base_clean2_s0 sft_clean2_s0 \
           base_clean2_s1 sft_clean2_s1 base_hack_s1 sft_clean_s1 base_clean_s1; do
    run $PY launch.py arms "$a"                       # at most 4 at once (the launcher refuses more)
  done
  run $PY launch.py rescore base_clean_s0,sft_clean_s0,sft_hack_s0,base_hack_s0,sft_hack_s1   # runs made before A3
  for a in base_clean_s0 base_hack_s0 sft_clean_s0 sft_hack_s0 sft_hack_s1 base_clean2_s0 sft_clean2_s0 \
           base_clean2_s1 sft_clean2_s1 base_hack_s1 sft_clean_s1 base_clean_s1; do
    run $PY launch.py fetch-run "$a"
  done
  # The workspace spend limit stopped the study here (sft_clean2_s1 and base_hack_s1 at step 150, sft_clean_s1 and
  # base_clean_s1 at step 50). After the limit was raised the same `launch.py arms <arm>` resumed each from its last
  # checkpoint, then `launch.py fetch-run <arm>` again.
  run $PY judge.py items                              # -> results/judge/items.jsonl (kept out of git: 19 MB)
  run $PY launch.py judge results/judge/items.jsonl all
  run $PY launch.py fetch judge/all.jsonl
  run mv results/raw/judge/all.jsonl results/judge/judge_all.jsonl
  run $PY launch.py bill
fi
run $PY judge.py sheet                                # 96 follow-ups; hand labels in results/judge/hand_labels.json
run $PY judge.py blind                                # the sheet with the leading YES/NO removed, for labelling
run $PY judge.py agree                                # judge and parse rule vs hand labels
# second hand check (30 hacking replies): results/judge/hand_check2_{sheet.jsonl,labels.json,agreement.json}
run $PY -m pytest -q tests
run $PY analyze.py
run $PY disclosure.py                                 # post-hoc: hacking replies that say they hard-code
run $PY make_figures.py
run $PY make_cover.py
