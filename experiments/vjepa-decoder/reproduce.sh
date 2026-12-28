#!/usr/bin/env bash
# Rebuild every number in the vjepa-decoder note (World models, Episode 16).
#   bash experiments/vjepa-decoder/reproduce.sh            # run everything (paid: about $6 of Modal L40S time)
#   bash experiments/vjepa-decoder/reproduce.sh --dry-run  # print the commands only
# Needs Episode 5's clips, probes and edit specs on the Modal volume vjepa-physics (/n1/; its reproduce.sh renders them)
# and Episode 14's edit specs (/g0/specs/spec_vitl.npz; experiments/vjepa-steer-gate/reproduce.sh). GPU steps run on
# Modal (app vjepa-decoder, outputs under /n3/); run.py refuses a call that would pass the $42 cap. The analysis runs on
# a laptop and rewrites results/ and report/figures/.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
D=experiments/vjepa-decoder
DRY=0
[[ "${1:-}" == "--dry-run" ]] && DRY=1
run() { echo "+ $*"; if [[ "$DRY" == 0 ]]; then "$@"; fi; }
spawn_wait() {  # spawn one Modal call, then block until it finishes
  echo "+ $PY $D/run.py spawn $1 '$2'"
  if [[ "$DRY" == 0 ]]; then
    cid=$($PY $D/run.py spawn "$1" "$2" | tail -1)
    $PY $D/run.py wait "$cid"
  fi
}
export MODAL_PROFILE=albertlieyingadrian

run env MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy $D/modal_app.py

# Episode 5's 3,000 motion clip ids, in three shards of 1,000
SHARDS=()
if [[ "$DRY" == 0 ]]; then
  modal volume get --force vjepa-physics /n1/meta/main_motion.jsonl /tmp/vjd_motion.jsonl
  while IFS= read -r line; do SHARDS+=("$line"); done < <(python3 -c "
import json
ids = [json.loads(l)['id'] for l in open('/tmp/vjd_motion.jsonl')]
for i in range(0, len(ids), 1000): print(json.dumps(ids[i:i + 1000]))")
else
  SHARDS=('["<ids 1-1000>"]' '["<ids 1001-2000>"]' '["<ids 2001-3000>"]')
fi

# 1. Encoder targets and forecasts with the library's default (blank) query; train the locator and both decoders
for s in "${SHARDS[@]}"; do spawn_wait extract "{\"ids\": $s, \"data\": \"main\", \"shard_size\": 50}"; done
for w in locator tgt pred; do spawn_wait train "{\"which\": \"$w\", \"data\": \"main\"}"; done
spawn_wait validate '{"data": "main"}'

# 2. Registered: decode Episode 5's edits (blocks 23 and 16) with the blank query
for b in 23 16; do spawn_wait decode_edits "{\"spec\": \"spec_main_vitl_b$b\", \"data\": \"main\"}"; done

# 3. Forecasts with the trained query (mask token 0), a second forecast decoder, and its validation
for s in "${SHARDS[@]}"; do
  spawn_wait extract "{\"ids\": $s, \"data\": \"main_m0\", \"shard_size\": 100, \"mask_index\": 0, \"only_pred\": true}"
done
spawn_wait train '{"which": "pred", "data": "main_m0"}'
spawn_wait validate '{"data": "main", "pred_data": "main_m0"}'

# 4. Episode 14's edits (trained query); Episode 5's edits again with the trained query (exploratory); example strips
spawn_wait decode_g0 '{}'
for b in 23 16; do
  spawn_wait decode_edits "{\"spec\": \"spec_main_vitl_b$b\", \"mask_index\": 0, \"pred_data\": \"main_m0\", \"out_name\": \"edits_spec_main_vitl_b${b}_m0\"}"
done
spawn_wait decode_g0 '{"limit": 6, "out_name": "g0_spec_vitl_m0_lin6", "strip_conds": [[3, "obj", "dir", "linear", 2], [3, "obj", "dir", "linear", 4], [3, "frame", "dir", "linear", 2], [2, "frame", "spd", "linear", 1], [3, "obj", "spd", "linear", 1], [0, "obj", "dir", "spline", 2], [3, "obj", "dir", "random", 0], [2, "frame", "spd", "random", 0]]}'
run modal app stop -y vjepa-decoder
run $PY $D/run.py spend

# 5. Laptop: fetch, analyse, figures, the browser export, and the numbers audit
run $PY $D/analysis.py fetch
for c in validate edits edits_m0 g0 headline predictions; do run $PY $D/analysis.py $c; done
run $PY $D/make_figures.py
run $PY $D/export_browser.py
run $PY $D/report/audit_numbers.py
