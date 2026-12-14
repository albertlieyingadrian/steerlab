# lie-probe-evasion (Monitoring Ep 7)

A re-test of the open model organism "Hiding lies from probes": a LoRA on Qwen3-4B-Instruct-2507 trained so that lie
probes fit on instructed and role-play lies stop catching goal-conflict, sycophantic and sandbagging lies.

- Code: https://github.com/rohandas2048/halo/tree/submit-hf (folder `tell/`, commit `91634e47`)
- Adapter: https://huggingface.co/rohand07/halo-qwen3-4b-lie-probe-evasion
- Data: https://huggingface.co/datasets/rohand07/halo-qwen3-4b-lie-probe-evasion-data
- Writeup: https://huggingface.co/spaces/rohand07/hiding-lies-from-probes
- Note: https://albertlieyingadrian.github.io/steerlab/experiments/lie-probe-evasion/report/

## Result

- The headline reproduces exactly: held-out logistic AUROC 0.805 -> 0.563 (eval seeds 0-2).
- On fresh eval seeds 3-4 the drop is 0.164 (0.781 -> 0.617), against 0.265 at seed 0 where the recipe was chosen.
- A ceiling probe fit on half of every kind of lie still reads the adapter at 0.797 (base 0.884), mean of 5 seeds:
  the adapter breaks transfer from trained to untrained kinds of lie, not the lies' readability.
- The hiding reaches every layer from 4 to 35 (adapter transfer probe 0.50-0.59); the ceiling stays 0.75-0.83.
- Sycophancy lie rate 14.1% -> 22.5%; instructed and role-play lie rates roughly double; capability unchanged (+0.007).
- 9 of 10 pre-registered predictions hit (P7, "the hiding is local to the trained layers", missed).
- Not run: the optional retrain from the authors' recipe, and our Lie Lens probe recipe on Qwen3-4B.

## Files

| File | What it does |
|---|---|
| `PREREGISTRATION.md` | Stage 1 predictions P1-P4, Amendment 1 (P5-P6, after seed 0 only), Amendment 2 (P7-P10) |
| `stage1.sh` | Base model (and a failing adapter-by-Hub-ID attempt), eval seeds 0-4, layer 18 |
| `stage1_adapter.sh` | Downloads the adapter to the volume, then the adapter arm, seeds 0-4 |
| `stage2.sh` | Seed-0 answers re-read at 10 layers, both models |
| `score_predictions.py` | Scores P1-P10 into `results/predictions.json` |
| `make_figures.py` | Figures, cover, thumbnail and `results/summary.json` from `results/` |
| `reproduce.sh` | Every command (`--dry-run` prints them, `--score` reruns only the two scripts above) |
| `results/` | See `results/README.md` |

The stage scripts run inside the authors' Modal image (`tell/modal_app.py`); copy them to `<halo checkout>/lpe/`
first. Set `MODAL_IMAGE_BUILDER_VERSION=2025.06`.

## Cost

Modal $7.77 on `albertlieyingadrian` (billing report, 2026-12-14): Stage 1 $4.59, Stage 2 layer sweep $2.28,
capability $0.91.
