# wm-cue-inductive

World models, Episode 12. A planted colour cue in a tiny physics world model, scored against five inspection tools,
and the inductive-bias probe of arXiv 2507.06952 on the same model family. Note: [report/index.html](report/index.html).

| File | What it does |
|---|---|
| [`PREREG.md`](PREREG.md) | pre-registration, written before any model was trained, with dated amendments |
| [`common.py`](common.py) | paths, seeds, the colour rule, cached splits (uses Episode 1's simulator and model in `../world-model-physics/part18/`) |
| [`cuemodel.py`](cuemodel.py) | Episode 1's world model with three extra inputs, one colour bit per ball |
| [`train.py`](train.py) | trains one model: `--kind cued|clean|base --seed S` |
| [`w3_tools.py`](w3_tools.py) | the planted-cue truth and the five registered tools per seed pair; `--summary` writes the verdicts |
| [`w5.py`](w5.py) | the inductive-bias probe: `checks`, `recipe`, `ib`, `targets`, `summary` |
| `explore_*.py` | follow-up analyses added after the registered results |
| [`sae.py`](sae.py) | the TopK SAE, copied from the base world-model project |
| [`make_figures.py`](make_figures.py), [`make_cover.py`](make_cover.py) | figures and cover from `results/` |
| [`reproduce.sh`](reproduce.sh) | every command, in order (`--dry-run` to list them) |
| [`results/`](results/README.md) | every number in the note, with a field guide |

Laptop only, no paid compute, under an hour.
