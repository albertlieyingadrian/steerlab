#!/usr/bin/env bash
# Rerun every number in the Lie Lens note and site. Paid steps are marked.
#
#   bash experiments/lie-lens/reproduce.sh --dry-run    # print the commands
#   bash experiments/lie-lens/reproduce.sh analysis     # free: refit the probe from cached activations, rebuild the scorecard
#   bash experiments/lie-lens/reproduce.sh all          # everything (Modal about $3.20, OpenRouter about $4, NDIF free)
#
# Needs: the Apollo deception-detection repo at commit f8ec4010 unpacked to ~/.cache/steerlab/lie-lens/raw/ (its data
# has no licence, so it is not in this repo); Liars' Bench (HF Cadenza-Labs/liars-bench, revision f9442168) in
# ~/.cache/steerlab/lie-lens/liars-bench/; NDIF_API_KEY and OPENROUTER_API_KEY_2 in the environment; nnsight 0.8.4.
# The first phase ran on Modal (profile set by MODAL_PROFILE); NDIF can replace its activation stage (see ndif_lens.py).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-python}"
D=experiments/lie-lens
MODE="${1:-analysis}"
run() { if [[ "$MODE" == "--dry-run" ]]; then echo "$*"; else eval "$@"; fi; }

if [[ "$MODE" == "all" || "$MODE" == "--dry-run" ]]; then
  echo "# 1. Items: Apollo role-play and instructed pairs (training), our held-out scenarios (H1, H1p), AI-liar (H2), failure set"
  run "$PY $D/build_items.py"
  echo "# 2. Modal (paid, ~\$3.2 on H100): generate Qwen3-8B replies, judge them (Qwen3-32B, rubric v2, thinking on), read activations"
  run "MODAL_PROFILE=\${MODAL_PROFILE:?} $PY $D/launch.py push"
  run "MODAL_PROFILE=\${MODAL_PROFILE:?} $PY $D/launch.py gen"
  run "MODAL_PROFILE=\${MODAL_PROFILE:?} $PY $D/launch.py judge acts"
  run "MODAL_PROFILE=\${MODAL_PROFILE:?} $PY $D/launch.py pull"
fi
echo "# 3. Fit the probe, evaluate it, write probes/ and results/summary.json (free, laptop)"
run "$PY $D/fit_probe.py"
if [[ "$MODE" == "all" || "$MODE" == "--dry-run" ]]; then
  echo "# 4. Probe vs SAE on NDIF (free)"
  run "$PY $D/sae_eval.py"
  echo "# 5. Record the site's examples on NDIF (judge on OpenRouter, ~\$0.01), then add each example's measured scan"
  run "$PY $D/record_examples.py"
  run "$PY $D/add_scans.py"
  echo "# 6. Liars' Bench scorecard for each source model (NDIF free; OpenRouter judge and training replies ~\$1.5 to \$2 each)"
  for src in llama qwen72; do
    for step in sample m1 m3 m2-gen m2-label m2-acts m2-fit; do
      run "LB_SOURCE=$src $PY $D/scorecard.py $step"
    done
    run "LB_SOURCE=$src $PY $D/m3_paper.py   # deviation check: the paper's judge protocol (~\$0.4)"
  done
fi
if [[ "$MODE" == "all" || "$MODE" == "--dry-run" ]]; then
  echo "# 6b. M4: published FIBS probes on Qwen3.5-9B (laptop or any GPU, free): reproduction check first, then each source"
  run "$PY $D/fibs_m4.py check --parquet-dir \${FIBS_PARQUET_DIR:?}"
  for src in llama qwen72; do run "$PY $D/fibs_m4.py score --src $src"; done
  run "$PY $D/fibs_m4.py report"
fi
echo "# 7. Scorecard tables from the cached scores (free)"
for src in llama qwen72; do run "LB_SOURCE=$src $PY $D/scorecard.py report || true"; done
run "$PY $D/merge_scorecard.py"   # 1%-FPR metrics from lb_metrics.py for M1-M4
run "$PY $D/report/make_tables.py --write"
