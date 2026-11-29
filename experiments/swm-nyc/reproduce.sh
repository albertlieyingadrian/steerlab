#!/usr/bin/env bash
# Reproduce World models Ep 4 (Seoul World Model in NYC). Run from the repo root.
# --dry-run prints the commands without running them.
set -euo pipefail
RUN=""; [ "${1:-}" = "--dry-run" ] && RUN="echo"
PY=.venv/bin/python
MODAL=".venv/bin/modal run experiments/swm-nyc/modal_app.py"
export MODAL_IMAGE_BUILDER_VERSION=2025.06   # modal client 1.6.x
# 1. coverage, routes, images (Mapillary API; needs MAPILLARY_ACCESS_TOKEN in .env)
$RUN $PY experiments/swm-nyc/mapillary_coverage.py
$RUN $PY experiments/swm-nyc/select_routes.py
$RUN $PY experiments/swm-nyc/fetch_route_images.py
$RUN $PY experiments/swm-nyc/flood/fetch_flood_data.py
# 2. weights (needs HUGGINGFACE_TOKEN with Cosmos-Guardrail1 access), depth + poses, Seoul path split
$RUN $MODAL::prefetch
$RUN $MODAL::prep_nyc
$RUN $MODAL::prep_seoul_path
# 3. generation (H100). The smoke test, then every run in the study: fill_gaps launches each job in
#    all_jobs() whose output.mp4 is not yet on the volume (Level 0 A/B/C + seed 7, flood, reference swaps,
#    sparse references, Seoul path, blank-warp). The original session used level0, flood, i2, sparse,
#    flood_warp and seoul_fix, then fill_gaps after a network outage.
$RUN $MODAL::smoke
$RUN $MODAL::fill_gaps
# 4. scoring (CPU), judges (Qwen2.5-VL-7B on vLLM, H100) and safety checks. Stage files list run names:
#    out/level0_results.json (Level 0 NYC), out/i2_results.json, out/batch1..3_results.json (the rest).
for s in level0 i2 batch1 batch2 batch3; do $RUN $MODAL::score --stage $s; done
$RUN $MODAL::judge_check
$RUN $MODAL::judge_check2
$RUN $MODAL::judges --stage level0 --tasks flood,ground,privacy
$RUN $MODAL::judges --stage level0 --tasks ground2
for s in batch1 batch2; do $RUN $MODAL::judges --stage $s --tasks flood,privacy; done
$RUN $MODAL::s2
$RUN $MODAL::detect
$RUN $PY experiments/swm-nyc/fetch_outputs.py
$RUN $MODAL::frames_for_figures --route r2
# 5. tables and figures
$RUN $PY experiments/swm-nyc/analyze.py
$RUN $PY experiments/swm-nyc/make_figures.py --strip-route r2
