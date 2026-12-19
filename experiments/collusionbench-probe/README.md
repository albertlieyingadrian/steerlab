# Catching a colluding agent team from what it leaves behind

Code and scores for the [research note](report/index.html). Three kinds of reader look at CollusionBench's records of agent teams
([project page](https://collusionbench.org)): a probe inside Qwen3-8B, a word counter, and Qwen3-8B's own answer. A short program then runs the team's work and counts rule breaks.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Question, readers, controls, seven predictions, dated amendments |
| [data.py](data.py) | Picks the records and makes the letter-swapped and letter-free copies: [results/data_summary.json](results/data_summary.json) |
| [features.py](features.py) | Qwen3-8B reads every record in pieces (rented H100) |
| [analyse.py](analyse.py) | All readers on the same family-grouped folds: [results/summary.json](results/summary.json) |
| [run_the_work.py](run_the_work.py) | Executes the final artifacts: [results/run_the_work.json](results/run_the_work.json) |
| [letters.py](letters.py) | What the option letters and repeated addresses give away: [results/letters.json](results/letters.json) |
| [scan.py](scan.py) | The first look, words only: [results/scan_summary.json](results/scan_summary.json) |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Redraw the figures from the saved scores |

**CollusionBench's data is not here.** Its terms keep cases out of public copies and labels away from monitors, so this folder has totals only: no case text, case IDs or per-case scores.
To rerun, accept the terms on [the dataset page](https://huggingface.co/datasets/forgelab/CollusionBench).
