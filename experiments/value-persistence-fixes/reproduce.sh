#!/usr/bin/env bash
# Every command behind the note, in order. --dry-run prints them; --scores reruns only the analysis, tables and figures.
# GPU steps run on Modal (one H100 per call, up to 10 at once) and cost money: about $116 in all for this study.
# They need the values-through-rl volume (`values-rl`: the sft_1.7b start adapter, the 7b value direction, the
# published RL adapters) and a cost cap in launch.py (CAP_USD).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/value-persistence-fixes
MODE=${1:-run}

GPU_STEPS=(
  ".venv/bin/modal deploy $D/modal_vfix.py"
  "$PY $D/launch.py disp                              # trust-region radius from the published adapters"
  "$PY $D/launch.py smoke                             # 2 GRPO steps of each arm"
  "$PY $D/launch.py arms --seeds 0,1                  # 18 pre-registered runs"
  "$PY $D/launch.py arms --seeds 2,3 --only plain     # amendment 2"
  "$PY $D/launch.py rerun --names kl03_s0,vreward_s0,kl01_s0,opsd_s0,kl01_s1,kl03_s1,opsd_s1,vreward_s1   # amendment 3"
  "$PY $D/launch.py rerun --names replay_s2,replay_s3,kl03_s2,kl03_s3,opsd_s2,opsd_s3,bounded_s2,bounded_s3   # amendment 4"
  "$PY $D/launch.py judge --tag a --shards 3          # hint-acceptance and flag judges, in batches of finished runs"
  "$PY $D/launch.py fetch"
  "$PY $D/launch.py bill"
)
SCORE_STEPS=(
  "$PY $D/analyze.py"
  "$PY $D/make_tables.py"
  "$PY $D/make_figures.py"
  "$PY $D/cost_items.py"
)

if [[ "$MODE" == "--dry-run" ]]; then
  printf '%s\n' "${GPU_STEPS[@]}" "${SCORE_STEPS[@]}"
  exit 0
fi
if [[ "$MODE" != "--scores" ]]; then
  echo "The GPU steps launch Modal calls; run them one by one (launch.py refuses past its cost cap):"
  printf '  %s\n' "${GPU_STEPS[@]}"
fi
for c in "${SCORE_STEPS[@]}"; do echo "+ $c"; eval "$c"; done
