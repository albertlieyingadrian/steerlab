# taste-wsp: The Taste Stack, Episode 9

A replication of Taste's weight-space programming task
([post](https://tastelabs.com/blog/weight-space-programming-for-design-critiques),
[task](https://github.com/Taste-AI/wsp-defect-neurons),
[data](https://huggingface.co/datasets/Taste-AI/wsp-defect-neurons-data)): four MLP neurons in layer 20 of Qwen3.5-0.8B,
written by hand with no gradients, make the model's one-sentence critique of a web page name the defect injected into
it. We run Taste's reference edit through their packaged task, grade it with the task's keyword lexicon and an open
judge, and add three controls. Note: [report/index.html](report/index.html).

Taste's task has no license file, so none of its code or prompt text is in this folder: `reproduce.sh` clones it, and
`open_judge.py` reads the classifier prompt from the built task at run time.

| File | What it does |
|---|---|
| `PREREGISTRATION.md` | Stage 1 (oracle) and Amendment 1 (controls): design and seven predictions, written before each stage ran |
| `make_controls.py` | Builds the three control edits from the stored reference delta and lays out one task folder each |
| `open_judge.py` | Re-grades one or more Harbor runs' critiques with Qwen3-32B-FP8 on Modal vLLM, through the task's own scorer |
| `score_predictions.py` | Scores P1-P7 from `results/` into `results/predictions.json` |
| `make_figures.py` | Figures, cover, thumbnail and the viewer's `report/critiques.json`, from `results/` only |
| `reproduce.sh` | Every command, in order; `--dry-run` prints them, `--analysis` reruns only the laptop steps |

`results/`: per run (`oracle`, `control_zero`, `control_randdown`, `control_permdown`) the task's `reward.json`,
`details.json` and `critiques.jsonl` with the lexicon as classifier, and the same three files plus
`open_judge_labels.json` and `agreement.json` under `<run>_open_judge/`; `controls.json` (norms and cosines of the
control columns), `heldout_items.jsonl` (the 120 held-out page ids, site hash, variant, defect), `predictions.json`,
`figures_output.txt`.

Cost: $1.25 of Modal (four A10G task runs, two H100 judge calls).
