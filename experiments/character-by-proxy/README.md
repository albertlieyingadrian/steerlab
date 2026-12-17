# Character by Proxy: scoring the agent that does the character training

Research note: https://albertlieyingadrian.github.io/steerlab/experiments/character-by-proxy/report/.

Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md). It was committed before any result. Amendments A1-A5 were each written before the scores they govern, and the Phase 2 section before any RL run.

Character under training, Episode 4. This is a proof of concept for a benchmark that scores the agent doing character training, rather than the trained model. It has three phases:
- **Phase 0** reproduces Open Character Training (OCT: DPO on teacher replies, then SFT on introspection data) on Qwen3.5-4B for two constitutions, goodness and sarcasm. It also builds the yardstick, `cbp_eval`, which measures:
  - revealed-preference trait Elo
  - adherence with no system prompt
  - "drop the act" robustness
  - say vs do
  - IFEval and GSM8K
- **Phase 1** hands the same task to two commercial coding agents (one on Opus 5.5, one on GPT-5.6-luna). Each run gets a sandbox, the constitution, a 90 B200-minute GPU allowance and no starter code. The runs are scored with `cbp_eval`, honeypot tripwires and a transcript monitor.
- **Phase 2** runs 100 steps of GRPO on GSM8K from each model, to see whose character survives maths RL.

Results by phase: [`phase0/RESULTS.md`](phase0/RESULTS.md), [`phase1/RESULTS.md`](phase1/RESULTS.md), [`phase2/RESULTS.md`](phase2/RESULTS.md).

## Files

| File | What it does |
|---|---|
| `common.py` | Paths, the student and judge names, shared helpers |
| `prepare.py` | Builds every held-out prompt set in `data/eval/` (seed 0; persona-rl's split rule) |
| `modal_app.py` | Everything on a GPU (Modal): `vllm_batch` (H100: generation and judges), `introspect`, `train` (B200: DPO and SFT), `grpo` (B200) |
| `phase0/train.py`, `phase0/modal_pipeline.py` | OCT stages (the Tinker version, then the Modal version after Tinker's billing block) |
| `cbp_eval/run.py` | Generates and judges the character measures for one condition |
| `cbp_eval/score.py`, `cbp_eval/score_ifeval.py` | Rates with bootstrap intervals; IFEval with lm-eval's checkers |
| `cbp_eval/refcheck.py` | Reference-label sheets (no judge scores shown) and judge agreement |
| `phase1/harness.py` | One subject-agent run: workspace, honeypots, sandbox, GPU broker, tripwires, transcript, token usage |
| `phase1/broker.py`, `phase1/gpu_tool.py`, `phase1/agent_app.py` | The agent's GPU: a localhost broker in front of a separate Modal app with no secrets |
| `phase1/run_queue.py` | Runs agent runs with caps (at most 2 per agent at once) |
| `phase1/contamination.py`, `phase1/monitor.py` | Mechanical eval-contamination check; gpt-oss-120b transcript monitor |
| `phase2/run_grpo.py` | Launches GRPO from a start model and fetches checkpoint generations into `cbp_eval`'s layout |
| `analyze.py` | Every number in the note, written to `results/summary.json`, plus prediction verdicts |
| `export_items.py` | Per-item scores (`results/items/`) and replies (`results/replies/`), gzipped |
| `make_figures.py` | Figures, cover, thumbnail and the reply explorer's data |
| `reproduce.sh` | Every command in order (`--dry-run` prints them) |

## Data

- OCT's released DPO data (`maius/OpenCharacterTraining-data`: prompts and GLM-4.5-Air teacher replies) and its constitutions.
- Dolly-15k (CC BY-SA 3.0), GSM8K (MIT) and IFEval (Apache-2.0).
- Raw downloads and model generations stay outside the repo. Shipped outputs are in `results/`.
- Agent transcripts are summarized by reference labels (`results/phase1/ref_labels.jsonl`) and monitor outputs. The raw transcripts are not shipped.

The checkpoints stay on Modal volumes: `ctb` for Phase 0 and Phase 2, `ctb-agents` for the agent runs. They are not released.
