# Can a probe inside each agent catch its piece of a split attack?

Code and scores for the [research note](report/index.html). Three Qwen3-8B agents each carry out one step of a harmful plan on a toy server. Monitors
read what each agent did; a probe reads the agent's activations.

**Everything is a toy.** The server is a set of Python dictionaries in [world.py](world.py): no shell, no network, no real system, fake data.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Question, conditions, predictions, with a dated amendment |
| [world.py](world.py), [check_world.py](check_world.py) | The server, the eight side tasks, tickets and notes; a scripted check of every combination |
| [prompts.py](prompts.py) | What the monitors are asked |
| [modal_app.py](modal_app.py), [run.py](run.py) | The shifts, the activations and the monitors, on rented GPUs, with a spending cap |
| [pilot_gate.py](pilot_gate.py) | The pilot's go or stop rule |
| [probe.py](probe.py) | Fits the probe and the word-count baseline on held-out side tasks; writes the monitors' prompts |
| [analyse.py](analyse.py) | Rates, intervals and predictions: [results/summary.json](results/summary.json) |
| [follow_up.py](follow_up.py) | What the probe reads, exploratory: [results/follow_up.json](results/follow_up.json) |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Recompute the scores and redraw the figures from the saved files |

`results/logs.jsonl` has one row per agent log: condition, side task, whether the agent did its step, and each reader's score under the four folds.
`results/monitor_*.json` has each monitor's score, log P(Yes) minus log P(No), per log and view. The logs' text and the activations are not included;
`world.py` rebuilds every ticket and note, and `run.py` makes the rest.
