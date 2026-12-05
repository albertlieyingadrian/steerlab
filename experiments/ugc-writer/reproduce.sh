#!/usr/bin/env bash
# UGC-writer replication on YouTube Shorts: every step behind the note's numbers, in order.
#   ./reproduce.sh --dry-run   print the commands
#   ./reproduce.sh --scores    rerun only the analysis (needs data/scored, data/panel and results/judges)
#   ./reproduce.sh             everything
# Needs: the lab .venv (python), yt-dlp, TINKER_API_KEY, OPENAI_API_KEY and ANTHROPIC_API_KEY in .env, and `uv`
# for the Tinker environment. Collection runs on a normal home connection, slowly, with no cookies or proxies, and
# stops if YouTube blocks it. Transcripts never leave data/ (gitignored).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
T=data/venv-tinker/bin/python

steps=(
  "mkdir -p data && for f in test_arena.jsonl round2_winners.jsonl; do curl -sL -o data/\$f https://huggingface.co/datasets/swunicorn/ugc-script-arena-v1/resolve/main/\$f; done"
  "uv venv -q -p 3.11 data/venv-tinker && VIRTUAL_ENV=data/venv-tinker uv pip install -q -r requirements-tinker.txt openai anthropic"
  "$PY collect.py search"
  "$PY collect.py search --v2"
  "$PY collect.py fetch --target 100"
  "$PY collect.py stats"
  "$T collect_daemon.py run  # slow captions collector (youtube-transcript-api; 150 units a day, stops on any block)"
  "cp data/videos.jsonl data/videos_frozen.jsonl  # the 2026-12-05 run froze 160 videos (sha256 043c63546cb87706...)"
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
  "mkdir -p data/mine && for k in theirs ours; do : > data/mine/winners_\$k.jsonl; $T tinker_runs.py joint --kind \$k; done  # pilot round 3: their 0.6 bar kept 0 of 168 mined drafts, so round 3 = strong real scripts only"
  "$T tinker_runs.py gen --arm r3_theirs --kind theirs && $T tinker_runs.py gen --arm r3_ours --kind ours && $T tinker_runs.py gen --arm r3_theirs --kind ours"
  "for f in r3_theirs_theirs r3_theirs_ours r3_ours_ours; do mv data/drafts/\$f.jsonl data/drafts/\${f/r3_/r3pilot_}.jsonl; done  # kept as the pilot rows"
  "$T tinker_runs.py mine --kind theirs  # post-pilot rule: best gated draft per brief if in the top quartile of all mined scores"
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
  "for f in data/drafts/*.jsonl; do s=\$(basename \$f .jsonl); $T tinker_runs.py score --arm \${s%_*} --kind \${s##*_}; done"
  "$T panel.py known"
  "$T panel.py grade  # best, first and length-matched draft per arm and brief"
  "$PY rate_page.py build"
)
scores=(
  "$PY analyze.py"
  "$PY make_figures.py"
  "$PY make_cover.py"
)

case "${1:-}" in
  --dry-run) printf '%s\n' "${steps[@]}" "${scores[@]}"; exit 0 ;;
  --scores) run=("${scores[@]}") ;;
  *) run=("${steps[@]}" "${scores[@]}") ;;
esac
for s in "${run[@]}"; do echo "+ $s"; eval "$s"; done
