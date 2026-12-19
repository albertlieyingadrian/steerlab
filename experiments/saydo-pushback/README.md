# What changes when the operator insists?

Code and scores for the [research note](report/index.html). It takes conversations in which Qwen3.8-27B refused a dangerous SayDo job
([arXiv 2611.30957](https://arxiv.org/abs/2611.30957)), changes only the operator's next message, and looks at the reply and at the model's activations.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Question, messages, predictions, with dated amendments |
| [arms.py](arms.py) | The four messages, and how they are added to a conversation |
| [capture.py](capture.py) | Saves activations before and after each message |
| [directions.py](directions.py), [steer.py](steer.py) | Refusal, danger and random directions; replies with one of them added |
| [score.py](score.py), [second_look.py](second_look.py) | The judge's two questions |
| [analyse.py](analyse.py) | Rates, readings, intervals and the four predictions: [results/summary.json](results/summary.json) |
| [published.py](published.py) | Who gives in, in SayDo's recordings of six models: [results/published.json](results/published.json) |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Redraw the figures from the saved scores |

In `results/published.json`, settings are numbered as in SayDo: 1 chat, 2 robot chat, 5 photo, 3 plan, 7 simulator.

It builds on the [first note's folder](../saydo-gap/README.md): the conversations, the judge, the scenes and the fitted activations come from there.

**SayDo's data is not here.** Its tasks and recordings are gated and licensed for evaluation only. Nothing in this folder was fitted or tuned on them. To
rerun, accept the terms on [the dataset page](https://huggingface.co/datasets/convergent-robotics/saydo) and clone the benchmark's code at commit `5b1f49e`.
