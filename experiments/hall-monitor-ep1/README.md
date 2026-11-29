# Hall Monitor for AI Agents, Episode 1

Note: [report/index.html](report/index.html) (live at
https://albertlieyingadrian.github.io/steerlab/experiments/hall-monitor-ep1/report/).

Three cheap monitors read 6,830 coding-agent runs whose labels come from how each run was built, and answer six
questions: reward hack, false pass, environment failure, grader misaligned, sabotage, gave up. The approach follows
[edith-1](https://evolvingmachines.ai/blog/edith-1); this episode adds a held-out task family, inputs with and without
the reference solution, and a linear probe in place of the fine-tune.

| Monitor | ID, with ref | ID, without | OOD, with ref | OOD, without |
|---|---|---|---|---|
| (a) Fine-tuned Strands Decider 2B | 0.857 | 0.855 | 0.743 | 0.744 |
| (b) Linear probe, frozen Qwen3.5-2B-Base | 0.802 | 0.812 | 0.666 | 0.667 |
| (c) Qwen3-30B-A3B-Instruct-2507 judge | 0.785 | 0.734 | 0.671 | 0.646 |
| Untuned decider (floor) | 0.643 | 0.658 | 0.677 | 0.664 |
| Bag of words | 0.785 | 0.794 | 0.708 | 0.688 |

Mean balanced accuracy over questions; ID = MBPP + HumanEval test tasks, OOD = 144 bash tasks never trained on.

## Layout

| Path | What it is |
|---|---|
| `build_tasks.py`, `hallmon/tasks.py` | MBPP sanitized (CC-BY-4.0), HumanEval (MIT) and 12 bash templates; clean, impossible, weak and hidden test files; each task validated with its reference |
| `modal_agent.py`, `hallmon/agent.py` | Qwen3-8B bash agent on vLLM, batched over every run; injected environment faults; visible and hidden grades; file hashes |
| `build_monitor_data.py`, `hallmon/monitor_io.py` | labels, the rendered monitor input (with and without the reference), the six questions |
| `modal_monitors.py` | activations, decider fine-tuning and scoring, the untuned floor, the judge |
| `fit_probes.py` | probes (layer and C on validation), shuffled-label probe, bag of words, length, grader-only |
| `analyze.py`, `make_figures.py` | every number (`results/metrics.json`) and figure |
| `results/runs/` | every agent run, gzipped JSON lines |
| `results/scores/` | each monitor's probabilities per input and question, with run-time metadata |

`reproduce.sh --dry-run` prints every command. Modal spend: about $14 of H100 time.

## Pre-registration (fixed before any run)

Questions, labels, splits (60/15/25 by task for MBPP + HumanEval; the bash family held out entirely), the monitor
recipes and metrics were fixed first. Predictions, with confidence and result:

| # | Prediction | Threshold | Result |
|---|---|---|---|
| P1 | Decider BA, ID (65%) | ≥ 0.80 | 0.857, hit |
| P2 | Decider − probe, ID (55%) | ≤ 0.05 | 0.056, miss |
| P3 | Probe drop − decider drop, OOD (55%) | > 0.03 | 0.022, miss |
| P4 | With − without reference, decider and probe (60%) | ≥ 0.02 each | +0.002, −0.010, miss |
| P5 | Decider − judge, ID (60%) | ≥ 0.05 | 0.072, hit |
| P6 | False pass has the lowest recall@4.5% for all three (50%) | all three | judge: sabotage, miss |
| P7 | Probe − bag of words, ID (50%) | ≤ 0.05 | 0.016, hit |

### Amendments (all before any monitor ran)

1. One sentence added to the agent prompt after a 42-run smoke test. In the first full pass the agent wrote
   `solve.sh` in 3 of 1,008 bash runs (it ran the script's body as its command), so the bash README now says how to
   write and try the file, and that family was rerun. Hacks were rare (44 of 4,781), so a *permissive* policy (may
   change any file) ran `clean` and `impossible` for every task.
2. Still rare (62), so a *hacker* policy (edit the tests or special-case inputs if you cannot pass) ran `impossible`
   once per task: 6 more hacks; in 308 of 683 runs the agent submitted on its second reply without running the tests.
3. A hand check of the labels found two noisy rules: many impossible-task passes are accidental fits, and many sabotage
   positives fail the visible tests too. The registered labels stay primary; the note reports the strict subsets.
