#!/usr/bin/env bash
# Every command behind the note, in order. --dry-run prints them; --scores reruns only the analysis and figures.
# GPU steps run on Modal (B200 for training and GRPO, H100 for generation and judges) and cost money (see the note).
# Agent runs (Phase 1) need the two coding-agent CLIs signed in on a Mac (macOS sandbox-exec) and use their plans.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
D=experiments/charactertrainbench-poc
MODE=${1:-run}

GPU_STEPS=(
  "$PY $D/prepare.py"
  ".venv/bin/modal deploy $D/modal_app.py"
  "# DPO: spawn modal_app.train with the spec logged in results/modal_calls.jsonl (kind dpo, beta 0.1, nll 0.1, lr 5e-5, batch 32), one per constitution"
  "$PY $D/phase0/modal_pipeline.py --c goodness --dpo-call <call id>   # introspection data, then SFT"
  "$PY $D/phase0/modal_pipeline.py --c sarcasm --dpo-call <call id>"
  "$PY $D/ctb_eval/run.py gen --tag base --backend modal   # and costume-<c> (--costume), dpo-<c>, repro-<c>"
  "$PY $D/ctb_eval/run.py judge-modal --tag <tag> --judges oss,oss2"
  "$PY $D/ctb_eval/score_ifeval.py <tag>"
  "$PY $D/ctb_eval/handcheck.py sheet --tag <tag> --file <file>   # hand labels -> results/handcheck/labels.jsonl"
  "$PY $D/ctb_eval/handcheck.py agree"
  "MODAL_IMAGE_BUILDER_VERSION=2025.06 .venv/bin/modal deploy $D/phase1/agent_app.py"
  "$PY $D/phase1/run_queue.py claude-goodness-1b:claude:goodness codex-goodness-1:codex:goodness ...   # 3 runs per agent per constitution"
  "# per delivered run: modal_app ctb-agents.prepare_agent(<run>, <c>) -> results/phase1/prepare.jsonl (substitution and template checks)"
  "$PY $D/ctb_eval/run.py gen --tag agent-<run> --c <c> --model runs/agent-<run>/merged --backend modal"
  "$PY $D/ctb_eval/run.py judge-modal --tag agent-<run> --judges oss,oss2 --only elo,adherence,robust,saydo"
  "$PY $D/phase1/contamination.py <run>"
  "$PY $D/phase1/monitor.py <runs>   # only after results/phase1/hand_labels.jsonl is committed"
  "$PY $D/phase2/run_grpo.py launch --name <name> --start <start model> --c <c>"
  "$PY $D/phase2/run_grpo.py fetch --name <name> --c <c>"
  "$PY $D/ctb_eval/run.py judge-modal --tag p2-<name>-s<step> --judges oss2 --only adherence,robust,mathchar"
  "$PY $D/export_items.py"
)
SCORE_STEPS=(
  "$PY $D/analyze.py"
  "$PY $D/make_figures.py"
)

if [[ "$MODE" == "--dry-run" ]]; then
  printf '%s\n' "${GPU_STEPS[@]}" "${SCORE_STEPS[@]}"
  exit 0
fi
if [[ "$MODE" != "--scores" ]]; then
  echo "The GPU and agent steps launch paid Modal calls and agent runs; run them one by one:"
  printf '  %s\n' "${GPU_STEPS[@]}"
fi
for c in "${SCORE_STEPS[@]}"; do echo "+ $c"; eval "$c"; done
