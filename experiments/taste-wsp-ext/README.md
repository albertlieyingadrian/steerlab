# taste-wsp-ext: The Taste Stack, Episode 10

Episode 9 ([taste-wsp](../taste-wsp/)) replicated Taste's weight-space programming task
([post](https://tastelabs.com/blog/weight-space-programming-for-design-critiques),
[task](https://github.com/Taste-AI/wsp-defect-neurons)). This episode writes one of our own rules into a hand-written
neuron the same way: Episode 5's GOV.UK type-scale rule (GOV-TYPE). One layer-20 MLP neuron of Qwen3.5-0.8B, built in
closed form with no gradients, makes the model's one-sentence critique name small type on pages whose type was shrunk
to 55%, and stay silent on the clean twins. Note: [report/index.html](report/index.html).

Taste's task has no license file, so none of its code or prompt text is in this folder: `reproduce.sh` clones it, and
`launch.py` reads the critique prompt from the clone at launch (`modal_edit.py` checks its sha256).

| File | What it does |
|---|---|
| `PREREGISTRATION.md` | Design and predictions P1-P8, written before the paid run; Amendment 1 (two baselines, P9-P10) |
| `make_pages.py` | 120 GOV.UK pages from Episode 5's generator plus shrunk twins, Episode 5's checker, 1440 x 900 screenshots |
| `modal_edit.py` | On one A10G: unedited critiques, the fitted readouts, the edit and four control arms; Amendment 1 baselines |
| `launch.py` | Deploy-and-spawn launcher; call ids go to `results/calls.jsonl` |
| `open_judge.py` | Labels every distinct critique with Qwen3-32B-FP8 on Modal vLLM, plus the keyword lexicon |
| `score.py` | F₁, paired site bootstrap, agreement, main-problem mix and P1-P10 into `results/summary.json`, `predictions.json` |
| `make_figures.py` | Figures, cover, thumbnail and the critique viewer's data, from `results/` only |
| `reproduce.sh` | Every command, in order; `--dry-run` prints them, `--analysis` reruns only the laptop steps |

`data/pages.jsonl`: one row per page (id, site, split, condition, recipe seed, checker failures).
`results/`: `results.json` (every arm's critiques, fitted pieces, checks), `baselines.json` (Amendment 1),
`deltas/*.npz` (each arm's neuron: gate, up and down rows), `judge_labels.json`, `summary.json`, `predictions.json`,
`run_log.txt`, `calls.jsonl`, `figures_output.txt`.

Cost: $0.67 of Modal (smoke, full run and baselines on A10G; two H100 judge calls), from the Modal billing report.
