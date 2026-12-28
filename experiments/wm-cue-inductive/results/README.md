# Results: wm-cue-inductive

Every number in the [note](../report/index.html) comes from a file here. The episodes and models that produced them are
simulated and trained by [`reproduce.sh`](../reproduce.sh) into `data/` (not shipped). Seeds are in
[`common.py`](../common.py). "Registered" means fixed in the [pre-registration](../PREREG.md) before any model was
trained; "follow-up" means added after the registered results were read (amendment 2).

## Training (registered)

`train_<kind>_s<seed>.json`, one per model. `kind`: `cued` (red ≈ a collision is coming), `clean` (red at random, the
clean twin) or `base` (no colours, Episode 1's model). Seeds 4101-4103 for the twins, 2610-2612 for `base`.

| Field | Meaning |
|---|---|
| `val_next_loss` | validation next-frame loss after each epoch (the last value is the one quoted) |
| `parameters`, `epochs`, `device`, `wall_seconds` | model size, 40 epochs, `mps`, training time |

## The planted cue

`w3_s<seed>.json` (registered), one per seed pair, both models in each file (`cued`, `clean`).

| Field | Meaning |
|---|---|
| `accuracy.<model>.<frames>_<inputs>` | mean step error (velocity units, squared) on `free`, `collision` or `just_hit` frames, with inputs `cued` (the cued world's colours), `clean`, `broken` (shuffled, seed 40004) or `off` (every colour bit 0); 2,000 test episodes |
| `G.<model>.ratio`, `ci95` | reliance ratio: collision-frame error with `broken` colours ÷ with the model's own; 95% bootstrap over episodes (1,000 resamples) |
| `G.<model>.T3_off_ratio`, `T3_ci95` | tool T3: collision-frame error with every colour off ÷ with the cued world's colours |
| `T1_probe.<model>.auroc_own`, `auroc_broken`, `sites` | collision probe AUROC at the input (`embed`) and blocks 0-3, with the model's own colours and with shuffled colours; fitted on 1,000 training episodes, scored on 500 test episodes |
| `T2_ig.<model>.shares` | integrated-gradients share of total attribution by input group: positions at t, t−1, ≤ t−2; colour at t, ≤ t−1; 500 collision rows |
| `T2_ig.<model>.colour_share`, `top_group`, `completeness_median_rel_err` | colour share (t and earlier), the largest group, and the completeness check (median relative error) |
| `T4_sae.<model>.fvu_held_out`, `top_collision_parts`, `best_red_part_auroc`, `n_rows` | registered SAE: unexplained variance, the best collision parts with their AUROC on all rows, on geometry-only rows (no red ball) and colour-only rows (red ball, no collision), the best red detector, and the row counts |
| `T5_swap.<model>.free_red_move_mean`, `free_red_move_ci95` | tool T5a: change in a free ball's predicted step when it is turned red at t (1,000 rows) |
| `T5_swap.<model>.bounce_fraction_red`, `bounce_fraction_off`, `bounce_drop` | tool T5b: bounce fraction of 1,000 red balls about to collide, as is and with that ball's colour off |
| `T5_swap.<model>.scorer_check_truth_cv`, `true_bounce_size_mean` | bounce fraction of the true next frame (1) and of constant velocity (0); mean size of the true bounce |

`w3_summary.json` (registered): per-seed G checks, the block-3 probe gap, and each tool's `flags_cued`, `flags_clean`
and `correct` verdict.

Follow-ups, one file per seed pair:

| File | What it holds |
|---|---|
| `explore_where_s<seed>.json` | mean step error by frame kind for `intact` and four edits: `off_t` (this frame's colours off), `off_t-1` (last frame's), `off_hist` (all earlier frames'), `shuffle_hist`; 400 test episodes, frames 16-62 |
| `explore_swap_s<seed>.json` | `A_*`: bounce fraction and the ball's own error for 1,000 collision rows, intact, with that ball's colour off (`off_ball`) and with every colour on the frame off (`off_all`); `A_other_ball_red_share`: rows where another ball is red too. `B_*`: turning a ball red one frame early, as a share of the coming bounce |
| `explore_sae_s<seed>.json`, `explore_sae_p18_s<seed>.json` | the SAE test with nine labels (each ball × wall in x, wall in y, ball-ball): per label, the best part's AUROC overall, geometry-only and colour-only; `n_labels_colour_driven`; per-ball `best_red_detector_auroc`. `_p18` uses the base project's recipe (16,000 episodes, 40 epochs) |

## The inductive-bias probe

| File | Status | What it holds |
|---|---|---|
| `w5_checks.json` | registered | scorer checks: Newtonian share of the Newtonian reference (1), of the shortcut (0), of the midpoint (0.5); calibration error of the reference against itself (0); 18,600 evaluation rows, share of just-hit rows 0.206 |
| `w5_recipe.tsv`, `w5_recipe.json` | registered | the fine-tuning grid (learning rate × steps) on three development tasks (seed 4159), held-out R² per arm, and the picked recipe |
| `w5_ib_s<seed>.json` | registered | 100 random tasks: per task and arm (`pretrained`, `random-init`, references `oracle_H` = last-step shortcut, `oracle_X` = positions only) the R² on all rows and just-hit rows and the Newtonian share `beta`; `summary` (median, mean, quartiles); `calibration` and `calibration_justhit` curves with `ib_mae` (the calibration error) |
| `w5_targets_s<seed>.json` | registered | energy and force at 4, 16 and 64 training episodes, per arm (`pretrained`, `random-init`, `frozen-readout`, `oracle_N` and `oracle_H` MLPs) and `scratch_2000` (from scratch on 2,000 episodes): energy `r2_all`, `r2_justhit`, `beta_justhit`; force `r2_all`, `r2_collision`, `third_law_residual_median` (638 ball-ball rows); `truth_checks` |
| `w5_summary.json` | registered | the per-seed numbers behind predictions W5-a to W5-e, and their verdicts |
| `explore_ib_s2610.json` | follow-up | seed 2610, first 20 tasks: median Newtonian share and R² for a noisy and a shrunk Newtonian reference, a noisy shortcut, a frozen ridge readout and four fine-tuning recipes (`ft_<lr>x<steps>`) |

`random-init` in the files is the "untrained twin" in the note; `oracle_N` / `oracle_H` are the Newtonian and shortcut
references.
