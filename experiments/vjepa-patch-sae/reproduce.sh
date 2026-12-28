#!/usr/bin/env bash
# Every command behind the vjepa-patch-sae numbers, in order.
#
#   experiments/vjepa-patch-sae/reproduce.sh --dry-run   print the commands
#   experiments/vjepa-patch-sae/reproduce.sh --score     pull results from the volume, redo summary, figures, browser export ($0 GPU)
#   experiments/vjepa-patch-sae/reproduce.sh             the whole study on Modal (about $15 billed; L40S, up to 4 at once)
#
# Needs Episode 5's clips and metadata on the Modal volume `vjepa-physics` (/n1, written by
# experiments/vjepa-physics-features). Outputs go to /n2/ on the same volume (about 86 GB: 71.4 GB of tokens at five
# blocks, 14.3 GB for the random-init twin at block 23). `run.py spawn` checks the $90 cap and appends the call id to
# results/calls.jsonl; `run.py wait` blocks.
#
# The paid part replays results/calls.jsonl in order: every call we made, with its exact arguments. That includes the
# fault-injection runs (smoke_a-d, full with kills and a crash, full_clean), the scoring calls made before Amendment 2
# (their outputs were overwritten by the later calls of the same name), and the driver relaunch after the planned
# driver kill. The driver kills themselves were done by hand (`run.py cancel <call id>` while the driver ran); this
# replay waits for each call instead, so it reruns the worker kills and the crash but not the driver kills. Worker kills
# are chosen by the driver from a seed and a timer, so which shards they hit can differ on a replay.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../../.venv/bin/python}
export MODAL_PROFILE=${MODAL_PROFILE:-albertlieyingadrian}
export MODAL_IMAGE_BUILDER_VERSION=2025.06
DRY=0; SCORE=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ "${1:-}" == "--score" ]] && SCORE=1
run() { echo "+ $*"; [[ $DRY == 1 ]] || "$@"; }

# 0. Laptop checks before paying: unit tests (atomic writes, hashes, validators, manifest states, the streaming loader,
#    AUROC, contact labels, T3 folds).
run "$PY" -m pytest -q tests

if [[ $SCORE == 0 ]]; then
  run "$PY" run.py deploy
  # 1-4. Replay every call: extraction (smoke kill tests, full run, clean rerun of touched shards, twin), the 1%
  #      re-extraction, streamed vs in-memory training, DDP training (seeds 0 and 1, twin, 16k SAE), NFP stimuli,
  #      evaluation, scoring and the browser export.
  "$PY" - "$DRY" <<'EOF'
import json, subprocess, sys
dry = sys.argv[1] == "1"
for line in open("results/calls.jsonl"):
    c = json.loads(line)
    print("+", c["time"], c["fn"], json.dumps(c["kwargs"])[:100], flush=True)
    if dry:
        continue
    out = subprocess.run([sys.executable, "run.py", "spawn", c["fn"], json.dumps(c["kwargs"])],
                         check=True, capture_output=True, text=True).stdout
    subprocess.run([sys.executable, "run.py", "wait", out.split()[-1], "14400"], check=True)
EOF
fi

# 5. Pull what the analysis reads (small files only; the tokens stay on the volume).
for r in smoke_a smoke_b smoke_c smoke_d full full_clean twin; do
  run "$PY" run.py get "/n2/acts/$r/manifest.json" "results/raw/acts/$r/manifest.json"
  run "$PY" run.py get "/n2/acts/$r/manifest" "results/raw/acts/$r/records"
done
run "$PY" run.py get /n2/acts/full/plan.json results/raw/acts/full/plan.json
for d in checks dicts ledger scores/main scores/twin scores/seed1; do run "$PY" run.py get "/n2/$d" "results/raw/$d"; done
run "$PY" run.py get /n2/browser/main scratch/browser_raw/main
# 6. Every number in the note, the figures, and the feature-browser bundle (browser/, vfb/1 format).
run "$PY" analysis.py
run "$PY" make_figures.py
run "$PY" pack_browser.py
