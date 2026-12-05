#!/usr/bin/env bash
# Every command behind the trait-persistence numbers, in order. --dry-run prints them without running anything.
# Paid steps: Modal (one H100 per call at about $3.95/h; a Modal account). Run from this folder.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1
run() { echo "+ $*"; if [[ "$DRY" != 1 ]]; then "$@"; fi; }

# 0. prompt sets and the rulers' known-answer checks (free; Dolly-15k and GSM8K from Hugging Face)
run $PY prepare.py
run $PY -m pytest -q tests
# 1. SFT data and base-model evaluation (paid)
run modal deploy modal_app.py
run $PY launch.py gen
run $PY launch.py fetch gen
run $PY launch.py build-sft                # -> data/sft_trait.jsonl, data/sft_plain.jsonl
# 2. instil the traits, and the no-trait control (paid)
run $PY launch.py sft trait
run $PY launch.py sft plain
# 3. the arms: GRPO x2 seeds, GRPO + replay x2, random reward, gold SFT, no-trait GRPO (paid)
run $PY launch.py arms
run $PY launch.py arms --regime strong     # 4 at a time under the cap
run $PY launch.py fetch runs
# 4. the warmth judge and its check against the reference labels (paid, then free)
run $PY judge.py submit                    # repeat with --rejudge _strong if a strong arm is rerun
run $PY launch.py fetch judge
run $PY judge.py agree
# 5. numbers and figures (free)
run $PY analyze.py
run $PY make_figures.py
run $PY make_tables.py                     # the predictions table in report/index.html
run $PY make_cover.py
