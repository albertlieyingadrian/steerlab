#!/usr/bin/env bash
# Rerun the Jacobian-lens reproduction.
#   reproduce.sh --dry-run    print every command
#   reproduce.sh --analysis   every number and figure from the shipped results/ (no GPU, no API)
# The GPU runs (about 4 H100-hours, ~$18) and the judge (~$2 of API calls) are printed, not started, by default.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}

M="modal run --detach modal_app.py::main"
gpu=(
  "$M"
  "$M --jobs 'fit1 --variant penult --target penult --n 100;evals --variant penult;verbal --variant penult;nexttok --variant penult --n 32'"
  "$M --model qwen3.5-4b --jobs 'fetch;evals --variant official;verbal --variant official;nexttok --variant official --n 32'"
  "$M --model qwen3.5-4b --no-fla --dim-batch 16 --jobs 'fit1 --variant mine --n 64;compare --variant mine --other official;evals --variant mine;verbal --variant mine'"
  "$M --model qwen3-4b-base --jobs 'fit1 --variant mine --n 100;evals --variant mine;nexttok --variant mine --n 32;verbal --variant mine'"
  "$M --model granite --jobs 'fit1 --variant mine --n 64;evals --variant mine;verbal --variant mine;nexttok --variant mine --n 32'"
  "$M --model granite-h --dim-batch 8 --jobs 'fit1 --variant mine --n 32;evals --variant mine;verbal --variant mine;nexttok --variant mine --n 32'"
  "$M --model gemma2-2b --jobs 'fit1 --variant mine --n 64;evals --variant mine;verbal --variant mine;nexttok --variant mine --n 32'"
  "$M --model falcon3 --dim-batch 64 --jobs 'fit1 --variant mine --n 32;evals --variant mine;verbal --variant mine'"
  "$M --model falcon-h1 --dim-batch 8 --jobs 'fit1 --variant mine --n 32;evals --variant mine;verbal --variant mine'"
  "$PY judge.py --model qwen3-4b --sample"
)
analysis=()
for r in qwen3-4b qwen3-4b@penult qwen3.5-4b@official qwen3.5-4b@mine qwen3-4b-base@mine granite@mine granite-h@mine \
  gemma2-2b@mine falcon-h1@mine falcon3@mine; do
  analysis+=("$PY analyze.py --model $r")
done
analysis+=("$PY analyze.py --confirm falcon-h1@mine falcon3@mine" "$PY analyze.py --overview" "$PY analyze.py --robust" "$PY make_cover.py")

case "${1:-}" in
  --dry-run | "") printf '%s\n' "${gpu[@]}" "${analysis[@]}" ;;
  --analysis) for c in "${analysis[@]}"; do echo ">> $c"; eval "$c"; done ;;
  *) echo "usage: $0 [--dry-run|--analysis]"; exit 2 ;;
esac
