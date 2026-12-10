#!/usr/bin/env bash
# Model voice Episode 14: every command behind the note's numbers. The code is shared with Episode 13 in
# ../opera-synth/. COSTS MONEY (Modal H100 for the data model, reader, comparators and Gemma; OpenAI for the outside
# judge); Tinker free tier for every Inkling draft, judge and GRPO run. --dry-run prints the commands only.
set -euo pipefail
DRY=${1:-}
run() { echo "+ $*"; [ "$DRY" = "--dry-run" ] || (cd "$(dirname "$0")/../opera-synth" && eval "$@"); }
T=data/venv-tinker/bin/python

# 1. Synthetic extension (258 new questions, seed 1) and its drafts and readings
run $T build_data.py extend
run $T build_data.py split-extend
for c in mistral phi4 llama; do run $T comparators.py --system $c; done
run $T grpo2.py draft --arm synth --run base --split train
# 2. GitHub arm (read-only API calls; thread text stays in data/real/, not released)
run $T github_data.py fetch
run $T github_data.py build
run $T github_data.py facts
run $T github_data.py annotate
run $T oracle.py --arm real --system real
run $T oracle.py used --arm real
for c in mistral phi4 llama; do run $T comparators.py --arm real --system $c; done
# 3. Extra untrained drafts at the training temperature (the judge's 7 writers)
for arm in synth real; do for tag in _t1a _t1b; do for s in train val; do
  run $T grpo2.py draft --arm $arm --run base --split $s --temp 1.0 --tag $tag; done; done; done
# 4. Votes and vote-trained judges (bar: >= 0.72 on held-out pairs of different writers)
S=real,mistral,phi4,llama,inkling_base,inkling_base_t1a,inkling_base_t1b
run $T rm_judge.py votes --arm synth --systems $S --per-pair 2 --votes rm_votes2
run $T rm_judge.py train --arm synth --name main2 --votes rm_votes2
run $T rm_judge.py eval --arm synth --name main2 --votes rm_votes2
run $T rm_judge.py votes --arm synth --systems $S --per-pair 1 --votes rm_votes
run $T rm_judge.py train --arm synth --name p401 --n-votes 401
run $T rm_judge.py eval --arm synth --name p401
run $T rm_judge.py votes --arm real --systems $S --per-pair 4 --votes rm_votes4
run $T rm_judge.py train --arm real --name main4 --votes rm_votes4 --epochs 2
run $T rm_judge.py eval --arm real --name main4 --votes rm_votes4
# 5. GRPO on the synthetic arm (the GitHub arm's judge stayed below the bar, so no GitHub run)
run $T grpo2.py train --arm synth --reward rm:main2 --name s2-rm --lr 1e-4 --steps 120
run $T grpo2.py train --arm synth --reward truth --name s2-truth --lr 1e-4 --steps 120
# 6. Evaluation on the 398 synthetic test questions
for s in drafts readers rm gemma controls outside report; do run $T eval2.py $s --arm synth; done
# 7. Figures and cover (main venv with matplotlib)
run ../../.venv/bin/python ../opera-synth-ep2/make_figures.py
run ../../.venv/bin/python ../opera-synth-ep2/make_cover.py
