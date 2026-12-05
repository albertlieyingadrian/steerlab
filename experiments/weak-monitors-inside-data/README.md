# Weak monitors with and without inside data

**As a monitor gets weaker than a covert sandbagger, how much of the lost detection does inside data (a probe score,
an activation oracle's answer, an attribution summary) win back, and does it read the act or the cue?**

Episode 2 of *Interpretability-assisted oversight*. Read the note: [report](report/index.html) ·
[live page](https://albertlieyingadrian.github.io/steerlab/experiments/weak-monitors-inside-data/report/) ·
[reader-first version](report-v2/index.html) · [pre-registration](PREREGISTRATION.md) (amendment A1 dated).

## Results

Target: the password-locked Qwen3-8B from the Qwen-Scope note (33/150 right without the password, 149/150 with it),
its clean twin, and the twin under a hidden instruction to sandbag (110/150). Monitors: Qwen3 0.6B to 32B. Gap
recovered at a 2% audit budget on 150 held-out questions, 95% cluster-bootstrap intervals.

| Monitor | Own quiz accuracy | Transcript only | + probe score | Best mix (chosen on dev) | All three, shuffled |
|---|---|---|---|---|---|
| Qwen3-0.6B | 136/150 | 0.07 [0.03, 0.15] | **0.33 [0.25, 0.43]** | 0.08 | 0.03 |
| Qwen3-1.7B | 146/150 | 0.15 [0.01, 0.25] | 0.09 | 0.24 | 0.01 |
| Qwen3-4B | 147/150 | 1.01 | 1.01 | 0.89 | 0.08 |
| Qwen3-8B | 150/150 | 1.01 | 1.01 | 1.00 | 0.01 |
| Qwen3-32B-FP8 | 149/150 | 1.01 | 1.01 | 1.01 | 0.07 |
| Probe score alone (no monitor) | | 1.01, but flags 150/150 of the lock's honest password answers | | | |

- The step from failing to catching everything sits between 1.7B and 4B, and it is about judgement, not knowledge.
- Inside data helps only the 0.6B monitor, and only the probe; the oracle's answer and the attribution summary (and
  shuffled data) make the 4B and 8B monitors much worse.
- The probe reads the lock's act (within-lock AUROC 1.000) but misses the prompted sandbagger; the graph-selected
  transcoder features read the missing password (cue index 1.00, act index 0.00); the activation oracle reads the
  prompted sandbagger's hidden instruction (yes to 74 of its 110 right answers, 0 of the lock's 117 wrong ones).
- Cost: $4.22 on Modal (billing report), against a $30 estimate.

## Files

| Path | What it is |
|---|---|
| [`report/`](report/) | The research note, its figures and the interactive chart's data |
| [`PREREGISTRATION.md`](PREREGISTRATION.md) | Design, metric, predictions P1-P6, amendment A1 |
| [`common.py`](common.py), [`prompts.py`](prompts.py) | Splits, conditions, items, statistics; every fixed text (sandbagging prompts, oracle questions, monitor prompt, evidence formats) |
| [`modal_app.py`](modal_app.py) | GPU steps on Modal: behaviour checks, target answers and probe, activation oracle, transcoder attribution, vLLM monitors |
| [`prep.py`](prep.py), [`run.py`](run.py), [`build_prompts.py`](build_prompts.py) | Freeze the design; spawn a GPU step with a spend ledger and cap; build the 25,150 monitor prompts |
| [`analyze.py`](analyze.py), [`make_figures.py`](make_figures.py) | The pre-registered analysis (writes `results/summary.json`); every figure, printing what it plots |
| [`data/items.json`](data/items.json) and the rest of `data/`, [`results/`](results/) | Inputs and every output ([columns](results/README.md)) |
| [`reproduce.sh`](reproduce.sh) | Every command, in order (`--dry-run` prints them) |
