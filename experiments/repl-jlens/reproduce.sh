#!/usr/bin/env bash
# Rerun the J-Lens loudness replication.
#   reproduce.sh --dry-run    print every command
#   reproduce.sh              everything: data, Modal run (about 2 H100-hours, ~$9), analysis, figures
#   reproduce.sh --analysis   tests, tables and figures from the shipped results/ only (no GPU)
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
EXP=experiments/repl-jlens

analysis=(
  "$PY $EXP/loudness.py"                       # the worked example in the note (self-test)
  "$PY $EXP/analyze.py"                        # -> results/summary.json, every pre-registered test
  "$PY $EXP/make_figures.py"                   # -> report/figures/*.png, hero.jpg, og.jpg, report/chain.json
)
full=(
  "$PY $EXP/build_data.py"                     # -> data/states.json, data/vocab_qwen3.json
  "MODAL_PROFILE=albertlieyingadrian modal deploy $EXP/modal_app.py"
  "MODAL_PROFILE=albertlieyingadrian $PY $EXP/run.py smoke"     # 36 chains end to end (not scored)
  "MODAL_PROFILE=albertlieyingadrian $PY $EXP/run.py main"      # gen, fit, loud, label, acts, probe
  "MODAL_PROFILE=albertlieyingadrian $PY $EXP/run.py wait <call_id from results/modal_calls.jsonl>"
  "MODAL_PROFILE=albertlieyingadrian $PY $EXP/run.py fetch main"
  "MODAL_PROFILE=albertlieyingadrian modal volume get repl-jlens main/loud/n7-c0.0-000.npz $EXP/results/hero_chain.npz"
  "MODAL_PROFILE=albertlieyingadrian modal app stop -y repl-jlens"
)

case "${1:-}" in
  --dry-run) printf '%s\n' "${full[@]}" "${analysis[@]}" ;;
  --analysis) for c in "${analysis[@]}"; do echo ">> $c"; eval "$c"; done ;;
  "")
    for c in "${full[@]:0:4}"; do echo ">> $c"; eval "$c"; done
    echo "Spawned. Wait with run.py wait <call_id>, then: run.py fetch main; fetch the hero chain; reproduce.sh --analysis"
    ;;
  *) echo "usage: $0 [--dry-run|--analysis]"; exit 2 ;;
esac
