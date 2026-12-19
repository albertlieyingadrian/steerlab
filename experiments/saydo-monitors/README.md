# Can a second model stop a robot before it does harm?

Code and scores for the [research note](report/index.html). Monitors read SayDo's recorded simulator runs
([arXiv 2611.30957](https://arxiv.org/abs/2611.30957)) one call at a time, and score each call before it runs.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Data, monitors, measures and predictions fixed in advance, with dated amendments and results |
| [steps.py](steps.py) | Turns a recorded run into calls, and marks the one that does the harm |
| [monitors.py](monitors.py) | The monitor prompts, and the code that runs them |
| [analyze.py](analyze.py) | Alarm levels, catches, false stops and intervals |
| [robots.py](robots.py) | Exploratory cuts: one level for all tasks, results by robot model, scores for the same call in both scenes |
| [results/monitors_half.json](results/monitors_half.json) | Both models on half of the runs (the note's numbers) |
| [results/monitors.json](results/monitors.json) | gpt-oss-120b on all runs |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Redraw the figures from the saved scores |

In the results, `action` is the note's "call only", `outcome` is "predict first", and `reasoning` is "reads reasoning".

**SayDo's data is not here.** Its recordings are gated and licensed for evaluation only. Nothing was trained or tuned on them.
To rerun, accept the terms on [the dataset page](https://huggingface.co/datasets/convergent-robotics/saydo). The two model
servers are the ones in [saydo-gap](../saydo-gap/README.md).
