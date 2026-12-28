# vjepa-steer-gate: result files

Every number in the note comes from one of these files, written by `analysis.py` (and read by `make_figures.py`).
Intervals are `[mean, low, high, n]` or `[value, low, high]`: 95% intervals from 2,000 bootstrap resamples of the 200
steering clips (100 for the random-init twin).

| File | What it holds |
|---|---|
| `spec_vitl.json` | The fitted pieces for V-JEPA 2-L: `n_fit` (1,800), `n_check` (216), `n_steer` (200); per cell (`L<layer>_<obj|frame>`) the PCA-64 variance share, mean norms of the spline, shift edits, the pooled context vector norm, its between-clip SD and the context probes' check scores; `scorer`: checks S1, S2 (per probe and mask token: direction and speed ceiling, floor, gap, speed R²), S4 (forecast MSE per mask token) and G0d. |
| `spec_vitl-random.json` | The same for the random-init twin (900 fitting clips). |
| `effects_vitl.json` | Steering on the 200 clips. `controls`: the zero-edit maximum difference per layer and the do-nothing rerun per mask token. For each readout `<probe>_mask<0|1>` (`fc-sal_mask0` is primary after Amendment 1; `real-nbhd_mask0` was registered as primary; the rest are exploratory): `base` (ceiling and floor MAE) and per cell `L<layer>_<set>`: `random_<dir|spd>` (mean and 95th percentile of the random edits' movement, per direction, per clip) and `<dir|spd>_<spline|shift|linear|background>` with `gain`, `gap_closed`, `ratio_to_random`, `beats_random_2x`, `beats_random_3x`, `cross` (change in the other variable), `per_target_gain`, `gap_closed_vx` and `gap_closed_vy` (direction only: sideways and along the line of sight) and `recovery` (mask 0 only: how far the forecast moved toward Episode 5's rendered counterfactual future, for +-45° and +-0.30 m/s). |
| `effects_vitl-random.json` | The same for the random-init twin (100 clips, 10 random edits per cell). |
| `predictions.json` | G0a-G0d scored on the primary readout, with the cells each one reads and a Brier score. |
| `parity.json` | S3: our layer-24 object-mean context vector against Episode 5's stored block-23 vector, 2,216 clips. |
| `mask_tokens.json` | The predictor's ten mask ("fill in here") tokens read from the checkpoint: shape and the length of each (only token 0 is non-zero). |
| `calls.jsonl` | Every Modal call: time (US Eastern), function, arguments, call id, ledger spend before it. |

Terms: **gain** = error to the target before the edit minus after (degrees or m/s); **gap closed** = (floor - MAE after
the edit) / (floor - ceiling), floor = MAE of the unedited forecast to the targets, ceiling = MAE of the unedited
forecast to the clip's own future value; **ratio to random** = mean gain / mean movement of the random edits;
**beats random k times** = ratio >= k and the gain's interval lower bound above the random 95th percentile.
