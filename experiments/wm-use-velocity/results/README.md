# wm-use-velocity results

Every number in the note comes from these files. Arm names in file names: `control` = plain training, `probe` =
readout training, `ic` = edit training, `icb` = edit training with bounce frames (the addendum, amendment 4). Worlds: `base` = elastic, `const` = gravity and drag. Seeds: elastic 2610-2612,
gravity-and-drag 2620-2622; pilot 2699 (validation split only, tags `_pilot*`).

| File | What it holds | Made by |
|---|---|---|
| `train_{world}_{arm}_s{seed}{tag}.json` | per-epoch curves: train next-frame, readout and edit losses, share of valid training edits, validation next-frame error, seconds; device; loss weights | `train_arms.py` |
| `eval_{world}_{arm}_s{seed}{tag}.json` | every measure for one model: readability per block (test and out-of-range), residual norms, steering gains per block (free flight at ±0.25 and ±1.0, out-of-range, bounce frames with the simulator rerun, straight-line check and bounce part), random-edit bands, donor-swap correlation, forecast error per frame kind, rollouts, fitted gravity | `evaluate.py` |
| `summary.json` | per-training means and per-seed values, the ruler check against Episode 1, the seven predictions scored, the exploratory bounce split | `summarize.py` |
| `addendum_bounce.json` | the addendum: plain, edit and edit + bounces at block 1 (bounce-frame gain and split, free-flight gains, readability, forecast error by frame kind), the four predictions B1-B4 scored, final training losses with the edit loss split by frame kind, and reference values for that loss | `summarize_bounce.py` |
| `pilot_summary.json` | the pilot table behind amendment 1 | `summarize.py --pilot` |
| `bounce_reference.json` | model-free reference points for the bounce split: a forecast that flies straight and one that follows the simulator, on 1,000 elastic bounce frames | `bounce_reference.py` |
| `hook.json` | one +1.0 velocity edit on 12 test frames (6 free-flight, 6 bounce) for each elastic seed-2610 model, with the simulator's answer | `make_hook.py` |

`eval_base_ic_s2699_pilot_i1.json` was first computed on the GPU before amendment 2 and later recomputed on the CPU with
the final code; the shipped file is the recomputed one. Checkpoints (`../data/models/`) are not shipped; `reproduce.sh`
regenerates them from the seeds.
