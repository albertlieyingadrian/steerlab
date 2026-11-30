#!/usr/bin/env bash
# Every command behind the Plato's Key note. Runs on a laptop (Apple-silicon GPU or CUDA; about 2-3 hours in all).
# --dry-run prints the commands; with no flag only the free analysis steps run on the shipped results/;
# --models runs everything (downloads four base models and one instruct model from the Hugging Face Hub; Llama-3.2
# and Gemma-2 need their licences accepted there).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
MODEL_STEPS=(
  "$PY facts.py"
  "$PY recall.py q05 q15 l1 g2 q15i"
  "$PY transfer.py"
  "$PY transfer.py --models q15 q15i --recipients q15i --no_chain"
  "$PY boring.py"
  "$PY probe_data.py"
  "$PY probe_acts.py q05 q15 l1 g2 q15i"
  "$PY probes.py"
  "$PY steer.py"
  "$PY steer.py --resid"
  "$PY steer.py --resid --depth 0.6"
  "$PY dark.py"
)
if [[ "${1:-}" == "--dry-run" ]]; then printf '%s\n' "${MODEL_STEPS[@]}" "$PY analyze.py" "$PY make_figures.py" "$PY report-v2/make_hook_data.py"; exit 0; fi
if [[ "${1:-}" == "--models" ]]; then for c in "${MODEL_STEPS[@]}"; do echo "+ $c"; eval "$c"; done; fi
$PY analyze.py
$PY make_figures.py
$PY report-v2/make_hook_data.py
