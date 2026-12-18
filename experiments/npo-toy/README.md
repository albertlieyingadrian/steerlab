# NPO toy: does a frozen generator limit reward hacking?

A 2D toy of our own, built to ask one question about Noise Policy Optimization
([arXiv 2610.21125](https://arxiv.org/abs/2610.21125)). It is **not** a replication of the paper's image, language or
protein results. The authors' code was not released when we ran it, so this is our implementation of their Algorithm 1.

Read the [note](report/index.html) and the [pre-registration](PREREG.md).

| File | What it does |
|---|---|
| `toy.py` | The 2D world, the networks, the flow and its exact density |
| `generator.py` | Trains the one-step generators, one per seed (not shipped; about a minute to rebuild) |
| `methods.py` | NPO (Algorithm 1) and one-step Flow-GRPO fine-tuning |
| `run.py` | One resumable part per call; writes `results/*.json` |
| `analyze.py` | `results/summary.json` (every number in the note) and the tables in `results/summary.md` |
| `reach.py` | Exploratory: how rare is noise that reaches the outside loophole? Needs the generators |
| `make_figures.py` | Figures, cover and explorer data, drawn from `results/` |
| `reproduce.sh` | Every command, in order; `--analysis` recomputes the numbers and figures in seconds |
