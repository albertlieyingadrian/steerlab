#!/usr/bin/env bash
# The UGC-writer pipeline rerun on a larger frozen set, kept apart from the published pilot (Model voice Ep 12).
#   UGC_RUN=r300 ./rerun.sh             run every step into data/runs/r300/ and results/runs/r300/
#   UGC_RUN=r300 ./rerun.sh --dry-run   print the steps
# The recipe is the pilot's final one (tightened, Dec 5): their briefs and ours, views / likes / views_norm judges,
# writer round 1, top-quartile mining, round 3 retrained; Inkling base, Qwen3.8-27B, GPT-5.5 and Opus 5.5 baselines
# (best of 8; Opus's first draft stands for the original's one-script protocol); the Tinker-paid grading panel
# (Nemotron-3-Super, DeepSeek-V4.1-Flash) on best, first and length-matched drafts. Paid steps stop at the caps in
# code (OpenAI $15, Anthropic $10, Tinker paid $10, each per run ledger under results/runs/<run>/).
set -euo pipefail
cd "$(dirname "$0")"
: "${UGC_RUN:?set UGC_RUN, e.g. UGC_RUN=r300}"
export UGC_RUN
PY=${PY:-../../.venv/bin/python}
T=data/venv-tinker/bin/python
D=data/runs/$UGC_RUN

steps=(
  "mkdir -p $D results/runs/$UGC_RUN && cp data/videos.jsonl $D/videos_frozen.jsonl && shasum -a 256 $D/videos_frozen.jsonl && wc -l < $D/videos_frozen.jsonl"
  "cp data/classified.jsonl $D/classified.jsonl  # reuse the pilot's classifications (same model, temperature 0); new videos are classified next"
  "$T tinker_runs.py classify"
  "$PY prep.py"
  "$T tinker_runs.py briefs --kind theirs"
  "$T tinker_runs.py briefs --kind ours"
  "$T tinker_runs.py judge --name views"
  "$T tinker_runs.py judge --name likes"
  "$T tinker_runs.py judge --name views_norm"
  "$T tinker_runs.py judge_eval"
  "$T tinker_runs.py sft --kind theirs"
  "$T tinker_runs.py sft --kind ours"
  "$T tinker_runs.py mine --kind theirs"
  "$T tinker_runs.py mine --kind ours"
  "$T tinker_runs.py joint --kind theirs"
  "$T tinker_runs.py joint --kind ours"
  "for a in base r1_theirs r3_theirs; do $T tinker_runs.py gen --arm \$a --kind theirs; done"
  "for a in base r1_ours r3_ours r3_theirs; do $T tinker_runs.py gen --arm \$a --kind ours; done"
  "$T panel.py write --kind theirs"
  "$T panel.py write --kind ours"
  "$T api_baselines.py openai --kind theirs"
  "$T api_baselines.py openai --kind ours"
  "$T api_baselines.py opus --kind theirs"
  "$T api_baselines.py opus --kind ours"
  "for f in $D/drafts/*.jsonl; do s=\$(basename \$f .jsonl); $T tinker_runs.py score --arm \${s%_*} --kind \${s##*_}; done"
  "$T panel.py known"
  "$T panel.py grade"
  "$PY analyze.py"
  "$PY make_figures.py"
)

if [ "${1:-}" = "--dry-run" ]; then printf '%s\n' "${steps[@]}"; exit 0; fi
for s in "${steps[@]}"; do
  echo "+ $(date '+%F %T') $s"
  eval "$s"
done
echo "+ $(date '+%F %T') rerun $UGC_RUN finished"
