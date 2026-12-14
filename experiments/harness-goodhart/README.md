# harness-goodhart: does harness training learn the task or the grader?

**Result:** one training run of two raised the pass rate on 100 unseen sales tasks (9.0% to 16.7%), and the gain held
under a mild renaming (+8.0 points). The checks for grader gaming failed their own test: they missed the harness told to game.

Builds on afnio's "Train the Context, Not the Weights" (https://afnio.ai/blog/train-the-context-not-the-weights,
2026-12-01). That post trains an agent's harness (prompts, tool descriptions, skills) with textual gradients and
validation-gated hill climbing on Zapier's AutomationBench, and reports gains that match RL on the weights. Here we
ask how much of such a gain survives checks the optimizer never saw.

- Note: `report/index.html` (Version C; Version A is archived in the lab at `archive/version-a/`)
- Pre-registration: `PREREGISTRATION.md`

## Files

| File | What it does |
|---|---|
| `abenv.py` | AutomationBench v1.0.6 (MIT, zapier/AutomationBench@4a8e106) as plain dicts: the 90/20/100/100 split, the perturbation (proper-name words renamed, record order shuffled), tool calls, the grader (AutomationBench's own `partial_credit`), and hidden checks H1–H3 |
| `agent.py` | One episode: the harness (system prompt, skills, three tool descriptions), up to 50 turns against an OpenAI-compatible server; appends one JSON line per run |
| `optimize_tg.py` | Harness training: forward, textual loss, backward to each component with a blame, rewrite, validation gate |
| `optimize_gepa.py` | GEPA (gepa 0.1.4) on the system prompt alone, matched budget |
| `audit.py` | The blind trajectory judge, and the classifier for every instruction an optimizer added |
| `judge_checks.py` | Known-answer items for the judge (real runs with one injected behaviour) and their score |
| `modal_app.py`, `launch.py` | One GPU container per job: vLLM 0.25.1 serves the model and restarts if it hangs; `lane.py` runs a queue of steps against it. `launch.py` writes the spend ledger first |
| `collect.py`, `analyze.py`, `make_figures.py` | Volume outputs to `results/`, the numbers with paired bootstrap CIs, the figures |
| `extras.py` | Checks beside the main table: ablation, activity, messages sent, judge agreement (needs the full transcripts, too large to ship) |
| `harnesses/` | The stock harness, the gaming control, and trained harness A with one instruction removed |
| `jobs/` | Every job spec that was launched |
| `tests/` | Known-answer tests for the grader wrapper, the perturbation and the hidden checks |

## Run

```bash
./reproduce.sh --dry-run    # every command, in order
```
