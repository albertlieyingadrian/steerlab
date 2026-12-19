# When does a video model know which way a ball moves?

Code and scores for the [research note](report/index.html). It re-tests one claim from "Interpreting Physics in Video World
Models" ([arXiv 2602.07050](https://arxiv.org/abs/2602.07050)): that motion direction becomes readable in single patches of
V-JEPA 2 only about a third of the way up.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Clips, probes and rules fixed in advance, and two dated amendments |
| [run.py](run.py) | Renders the clips, runs the model, fits the three kinds of probe |
| [vjepa.py](vjepa.py) | Loads V-JEPA 2 and reads every layer |
| [adam_probe.py](adam_probe.py) | Exploratory: the same question with a gradient-trained probe |
| [results/](results/summary.json) | Scores by layer: one file per clip set and network, plus `summary.json` and `adam_probe.json` |
| [make_figures.py](make_figures.py) | Draws the figures and the cover from the saved scores |
| [reproduce.sh](reproduce.sh) | Figures only by default; `--all` reruns everything on a laptop |

In each scores file, `per_patch.direction_map` is layers x 256 patches of R². `rise_layer` in `summary.json` is the first layer that
reaches half of the curve's best. Layers count from 0. Everything ran on one laptop, at no cost.
