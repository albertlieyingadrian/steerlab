# Results: vjepa-decoder

Every number in the [note](../report/index.html) comes from a file here, written by [`analysis.py`](../analysis.py)
from the GPU outputs of [`modal_app.py`](../modal_app.py) (rebuild with [`reproduce.sh`](../reproduce.sh)). Intervals
are `[mean, low, high, n]`: a 95% bootstrap over clips, 2,000 resamples. "Registered" means fixed in the
[pre-registration](../PREREG.md) before any paid run; "exploratory" means added in Amendment 4, after the registered
results. Positions are in pixels of a 64×64 frame, (column, row), pixel j spans [j, j+1).

Terms: `f_dec` (picture share) = the decoded ball's shift (edited − unedited forecast, mean over frames 8-15) projected
on the simulator's shift, ÷ the simulator's shift squared. `f_probe` (probe share) = the probe's velocity change
projected on the asked-for change, ÷ its size squared. `f_probe_g0` = Episode 14's own readout: angle change ÷ target
turn, or speed change ÷ target speed change. "Trained query" = predictor mask token 0 (`_m0`, `main_m0`); "blank query"
= token 1, the library default (no suffix).

## Decoder checks: `validate_main.json` (registered, plus `m0_*` fields from the trained-query decoder)

| Field | Meaning |
|---|---|
| `locator_mutations` | locator error on real test frames, and after a 3 px roll, a mirror and a blur (bars 0.5, 1, 1.5 px) |
| `loc_real_err`, `tgt_recon_err`, `pred_forecast_err` | ball error (px) of the locator on real frames, the target decoder on encoder tokens, the forecast decoder on blank-query forecasts; `bounce_mean`, `no_bounce_mean` split the 100 bounce clips from the other 400 |
| `*_mask_err`, `*_loc_vs_mask` | the same with the decoder's mask centroid instead of the locator, and the gap between the two |
| `tgt_on_forecast_err`, `m0_tgt_on_forecast_err` | the target decoder fed forecasts (blank, trained query): how much forecasts look like real clips' tokens |
| `tgt_shuffled_floor_err`, `pred_shuffled_floor_err` | each decoder fed another clip's tokens (the floor) |
| `*_psnr`, `*_l1` | picture quality |
| `pred_forecast_err_by_frame`, `m0_pred_forecast_err_by_frame` | forecast error at frames 8 to 15 |
| `baseline_stay_err`, `baseline_const_velocity_err(_no_bounce, _bounce)` | the ball stays put / keeps its last velocity |
| `pred_minus_const_velocity`, `m0_pred_minus_const_velocity`, `m1_minus_m0_forecast_err` | paired differences over the 500 test clips |
| `m0_pred_forecast_err` | the trained-query forecast decoder's error (the note's 0.80 px) |
| `training` | epochs, best dev epoch, dev loss and seconds per model |

## Episode 5's edits: `edits_ep5.json` (registered, blank query) and `edits_ep5_m0.json` (exploratory, trained query)

50 steering clips × 2 blocks (16, 23) × 8 targets × 3 kinds (`linear` = probe push, `manifold`, `background`) × 4
sizes (1, 4, 16, 64 × Episode 5's registered size), plus 5 random edits per clip, block and size. Rows:
`edits_ep5_rows.jsonl.gz`, `edits_ep5_m0_rows.jsonl.gz` (one per edited forecast: `block`, `clip`, `id`, `cond`, `k`,
`scale`, `alpha`, `f_dec_*`, `shift_px_*`, `f_probe`, `peak`, `area`).

| Field | Meaning |
|---|---|
| `checks_b23`, `checks_b16` | a zero edit: largest change in the forecast and in the decoded position (both 0) |
| `pooled_spearman_f_dec_pred_loc` (`_pred_mask`, `_tgt_loc`) | Spearman of probe share and picture share over all 9,600 targeted edits (P2); variants read by the mask centroid or by the target decoder |
| `per_scale_spearman`, `mean_per_scale_spearman` | the same within one size (P3) |
| `null_agreement` | moved / not moved on each reader, against the 95th percentile of random edits in the cell (P4) |
| `swap_spearman`, `swap_by_alpha` | the known-answer swap: the ball's forecast tokens moved α of the way to the real counterfactual's; Spearman (P5) and each reader's mean share per α (pooled over both blocks' probes) |
| `cf_recon_*` | the decoders on rendered counterfactual clips: share of the simulator's shift recovered |
| `cells.b<block>_x<size>_<kind>` | per cell: `f_probe_mean`, `f_dec_mean`, `shift_px_mean`, random edits' `random_shift_px_mean`, `random_f_*_abs_mean`, `peak_mean` and `area_mean` (a blurred ball has a lower peak and larger mask) |

## Episode 14's edits: `edits_g0.json` (trained query; Amendments 2 and 3)

First 50 of Episode 14's 200 clips × layers 12, 16, 20, 24 × `obj` (ball tokens) or `frame` (every token) × kinds
`spline`, `shift`, `linear` (+ `background` for `obj`) × 9 targets (turns of −90°, −45°, +45°, +90°, 180°; speeds of
−0.30, +0.30 m/s relative, 0.475 and 1.525 m/s absolute), plus 10 random edits per clip, layer and set. 28 edits whose
target ball leaves the picture are left out. Rows: `edits_g0_rows.jsonl.gz` (`layer`, `set`, `var`, `arm`, `k`,
`f_dec_*`, `shift_px_*`, `f_probe` (forecast-trained probe, primary), `f_probe_r1`, `f_probe_g0`, `peak`, `area`, `valid`).

| Field | Meaning |
|---|---|
| `pooled_spearman_*` | Spearman of picture share with the forecast-trained probe (`pred_loc`, `pred_mask`, `tgt_loc`), the real-future probe (`r1`) and Episode 14's own readout (`g0_readout`) |
| `per_cell_spearman`, `mean_per_cell_spearman` | within one layer and token set |
| `null_agreement` | as for Episode 5's set |
| `cells` | per layer × set × kind cell: probe and picture shares, decoded shifts |

## Headline: `headline.json`

| Field | Meaning |
|---|---|
| `cells.<L>_<set>_<var>_<arm>` | `n`, `f_probe_g0_mean` (the note's probe share), `f_probe_vxvy_mean` (the probe share in Figure 3), `f_dec_mean` (picture share), `dec_shift_px_mean`, `random_dec_shift_px_mean` (`n_random` random edits), `share_picture_moved` (beyond the random 95th percentile) |
| `sim_shift_px` | the simulator's shift per target: mean over frames 8-15 and at frame 15 |

## Other files

| File | Meaning |
|---|---|
| `predictions_main.json` | P1-P5 scored, with the Brier score |
| `calls.jsonl` | every Modal call: time, function, arguments (clip lists shortened), call id, ledger before |
| `browser/decoded.json`, `browser/sprites/` | 6 clips × 2 targets of decoded strips (frames 8-15) with locator and simulator positions, for the feature browser (schema `vjd/1`) |
