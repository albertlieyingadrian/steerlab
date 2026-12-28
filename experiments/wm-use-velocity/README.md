# Can training make a tiny world model use velocity, not just encode it?

Research note: https://albertlieyingadrian.github.io/steerlab/experiments/wm-use-velocity/report/ (World models series).
Pre-registration: [`PREREG.md`](PREREG.md), committed before any registered run, with dated amendments.

World models Episode 1 ([`../world-model-physics/`](../world-model-physics/)) found that its 0.8M-parameter world
model's block 1 holds velocity (probe R² 0.88) but barely uses it: an edit along the velocity probe there moves the
forecast by about 0.13 of what physics says. This study retrains that model three ways, with the same data, steps,
initial weights and batch order, three seeds each, in two worlds (elastic; gravity and drag):

- **plain** (`control` in the code): next-frame loss only (Episode 1's recipe);
- **readout** (`probe`): plus a trained linear velocity read-out on block 1 (deep supervision);
- **edit** (`ic`, interventional consistency): plus an edit along that read-out during training, with the forecast
  required to move as the simulator says it would (free-flight frames only).

An addendum (amendment 4, after publication) adds a fourth arm, **edit + bounces** (`icb`): edit training with half of
the edits on bounce frames, scored by the simulator's rerun (elastic world, seeds 2610-2612).

Then it measures, with probes fitted after training: readability (R²), use (the forecast's response to velocity edits,
against random edits of the same size, on free-flight frames and on bounce frames that no arm trained on), forecast
error, and extrapolation to faster balls and stronger gravity.

## Files

- `uvel.py`: shared plumbing (reuses Episode 1's simulators, model, data splits and probe code from
  `../world-model-physics/`), the arms and the training loop.
- `train_arms.py`: train one arm. `evaluate.py`: every measure for one trained model. `run_job.sh`: train then evaluate.
- `summarize.py`: per-arm means, per-seed values, the ruler check and the scored predictions (`results/summary.json`);
  `--pilot` for the pilot table (`results/pilot_summary.json`).
- `summarize_bounce.py`: the addendum's comparison and its four predictions (`results/addendum_bounce.json`).
- `bounce_reference.py`: model-free reference points for the bounce-frame split (`results/bounce_reference.json`).
- `make_hook.py`: one velocity edit on 12 test frames for every elastic seed-2610 model (`results/hook.json`).
- `make_figures.py`: the note's figures from `results/summary.json`. `make_cover.py`: the cover and thumbnail.
- `schedule_jobs.py`: runs every registered job on one 24 GB desktop without swapping (trainings on the GPU, evaluations on the
  CPU with capped threads).
- `reproduce.sh`: every command in order (`--dry-run` prints them; `--score` rebuilds the summary and figures only).
- `results/`: `train_*.json` (loss curves), `eval_*.json` (every measure per model), the summaries. Checkpoints
  (`data/`) are regenerated from seeds.

Compute: one desktop computer with a 10-core chip and 24 GB (GPU through MPS, and CPU). No paid compute.
