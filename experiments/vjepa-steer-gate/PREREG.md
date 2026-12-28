# Pre-registration: `vjepa-steer-gate` (gate G0 of the World Mechanics gap program)

Written 2026-12-28, before any paid run for this study. Amendments go at the end with a date and a reason, before the
numbers they affect are read.

## Question

Does an on-manifold (spline) edit of motion **direction** inside V-JEPA 2-L's encoder move the predictor's forecast on
our Episode 5 MuJoCo clips, as arXiv 2612.18975 reports for single-disk clips (89% of the achievable gain at layer 16,
against 6.6% for a linear edit and 38% for a linear edit of matched size)? Does the same hold for **speed**, where
Episode 5 found pushes at the last block moved the forecast less than random pushes?

Claim sentence (blank for the number): "On 200 MuJoCo clips, a spline edit of direction at layer 16 moves V-JEPA 2's
forecast ___ times as far toward the target as random edits of the same size move it at all; for speed the ratio is
___."

## What we replicate, and what we change

Sources read before writing this: arXiv 2612.18975 (HTML, sections 3-7), the `jepa_physics` repository
(`scripts/run_session2.py`, `src/wm/manifold.py`, `src/wm/predictor_readout.py`), and Episode 5's code
(`experiments/vjepa-physics-features/`).

| Item | 2612.18975 | This study |
|---|---|---|
| Clips | one orange disk, empty background, 2D motion, 64 directions | Episode 5's 3D MuJoCo clips: sphere or cube, 6 colours, 4 textures, random light and camera, floor velocity in 16 direction bins x 8 speed bins (0.4-1.6 m/s) |
| Model | V-JEPA 2-L (`facebook/vjepa2-vitl-fpc64-256`), 16-frame clips | same model, same 16 frames at 256 x 256, float32 |
| Layer | "layer 16" = residual stream after 16 blocks | layers L in {12, 16, 20, 24}, each the residual stream after L blocks (the output of `encoder.layer[L-1]`, before the final LayerNorm). Layer 16 is the paper's layer; layer 24 is Episode 5's "block 23" (the last block's output). The kickoff's "12/16/20/23" named Episode 5's 0-indexed blocks; this keeps both anchors exact |
| Spline | 64-D PCA of training activations, one centroid per value, cubic spline through the centroids (periodic for direction, natural for speed); the edit moves the clip's in-subspace part to the target's spline point and keeps the off-subspace residual (the paper's "replace" rule) | the same, per layer and token set, on Episode 5's training clips (see "Edits") |
| Linear | minimum-norm solve through K stacked probes, also rescaled to the spline edit's L2 norm ("matched size") | one ridge probe (K = 1), minimum-norm solve, rescaled to the spline edit's L2 norm per clip and target |
| Tokens edited | linear: all tokens; spline: not stated | both: the object's context tokens, and all context tokens (frame-wide) |
| Forecast | context frames 1-8 encoded alone, 12-layer predictor fills tubelets 4-7 | the same. **Mask token 0** (the only trained one; see "Predictor mask token") |
| Readout | a probe trained on unsteered forecasts ("sal" pooling); "gap closed" = (floor - edited error) / (floor - ceiling) | primary: a probe trained on **real** future tokens; secondary: the paper's forecast-trained "sal" probe; the same gap-closed formula |
| Controls | the unedited forecast (floor, ceiling) | the same, plus 20 random directions of matched norm, a background-token edit, a do-nothing rerun and a random-init twin |

**Predictor mask token.** The checkpoint's predictor has 10 mask tokens; only token 0 is trained (norm 0.769; tokens
1-9 are exactly zero, read from `model.safetensors`). `transformers` 5.22.2 calls the predictor's embeddings with
`mask_index=1` by default, so Episode 5's forecasts were made from an all-zero query token. This study passes
`mask_index=0` and also records every forecast with index 1, so Episode 5's setting can be compared directly (G0d).

## Data

- **Steering clips:** Episode 5's 200 steering clips (`main_steer_seeds.json`: 184 test + 16 dev; non-bouncing; speed
  bins 2-5, 0.70-1.29 m/s; all 8 of Episode 5's counterfactual futures stay in the picture). Chosen in Episode 5 from
  the draws alone, before any activation existed.
- **Fitting set (PCA, centroids, splines, probes):** Episode 5's 1,800 non-bouncing training clips. Ridge alphas are
  chosen on an inner fifth of them (`seed % 5 == 0`).
- **Readout check set:** the 216 non-bouncing test clips that are not steering clips.
- Labels per clip: context velocity = mean of frames 0-7 of the floor velocity (vx right, vy away from the camera, in
  the camera's yaw frame); future velocity = mean of frames 8-15. Direction = atan2(vy, vx); speed = mean 3D speed.

## Activations

- Context pass: frames 0-7 encoded alone (1,024 tokens). Pooled context vectors per layer: the mean over the object's
  context tokens (Episode 5's rule: the object covers at least half of the patch in both frames of the tubelet;
  fallback to the best-covered token) and the mean over all 1,024 context tokens.
- Real future tokens: the layer-normed output of a full 16-frame pass, tokens 1,024-2,047.
- Forecast: the predictor's output for tokens 1,024-2,047 from the (edited) context pass, with mask token 0 and 1.
- Future pooling (the same rule for real futures and forecasts, and for every edit):
  - **nbhd** (primary): mean over the tokens of all 4 future tubelets within 3 tokens (Chebyshev) of the object's
    token centroid in the last context tubelet. It depends only on the clip's own context, never on the target.
  - **sal** (the paper's): per future tubelet, the 8 tokens farthest (L2) from that tubelet's mean token, averaged;
    then the mean over the 4 tubelets.
  - frame: the mean over all 1,024 future tokens (exploratory).

## Edits

For each layer L, token set (object, frame) and variable, on the fitting set's pooled context vectors:

1. PCA-64 (train clips). Centroids: 16 direction-bin centroids (all speeds pooled) and 8 speed-bin centroids (all
   directions pooled). Spline coordinate: the circular mean of the clips' true context direction in the bin
   (periodic cubic spline), or the mean true speed in the bin (natural cubic spline). Interpolating splines, as in the
   paper.
2. **spline** (primary, the paper's rule): delta = lift(c(target) - z), z = the clip's PCA coordinates, c the spline;
   the off-subspace residual is kept.
3. **spline-shift** (secondary, `jepa_physics`' default): delta = lift(c(target) - c(source)), source = the clip's true
   context value. It keeps the clip's own offset from the curve.
4. **linear**: ridge probe on the pooled vectors (direction: cos and sin; speed: speed), delta = W⁺(y_target - (Wx + b)),
   rescaled to the spline delta's L2 norm for the same clip and target.
5. **random**: 20 Gaussian directions per clip, layer, token set and variable, scaled to the clip's mean spline norm over
   that variable's targets (fixed seeds).
6. **background** (object token set only): the spline delta added to as many randomly chosen non-object context tokens.

The delta is added to every token of the set at layer L; the rest of the encoder, its final LayerNorm and the predictor
then run as usual.

**Targets.** Direction: the clip's true context direction rotated by -90, -45, +45, +90 and 180 degrees (speed
unchanged). Speed: the true context speed -0.30 and +0.30 m/s (Episode 5's counterfactuals exist for these) and the
bin-0 and bin-7 centres, 0.475 and 1.525 m/s.

## Readouts and metrics

- **Primary readout Rreal:** ridge probe (standardised; outputs cos, sin, vx, vy, speed of the future velocity) trained on
  the nbhd-pooled REAL future tokens of the fitting set, applied to the nbhd-pooled forecast. Angle = atan2(sin, cos).
- **Secondary readout Rfc (the paper's):** ridge probe trained on the sal-pooled UNSTEERED forecasts (mask token 0) of the
  fitting set, applied to the sal-pooled forecast. Other combinations (real/forecast-trained x nbhd/sal/frame, mask
  token 1) are exploratory.
- Per clip and target: error e = |wrapped angle difference| (degrees) or |speed difference| (m/s) to the target.
  **Gain** = e(unedited forecast) - e(edited forecast).
- **Gap closed** (the paper's): (floor - MAE_edit) / (floor - ceiling), where floor = MAE of the unedited forecast to the
  targets and ceiling = MAE of the unedited forecast to the clip's own true future value, over all clips and targets of
  a cell.
- **Random movement:** |change of the readout| (degrees or m/s) for each random edit, averaged over clips per random
  direction; we report the mean over the 20 directions and their 95th percentile. Unsigned, so it favours random.
- **Ratio to random** = mean gain of an edit / mean random movement (same layer, token set, variable and readout).
  **"Beats random by k times"** means ratio >= k AND the 95% interval's lower bound of the edit's mean gain is above
  the random 95th percentile.
- Cross-effects: |change of speed readout| for direction edits; |change of angle readout| for speed edits.
- Viewing axis (descriptive, no prediction; 2612.08881 found the viewing-axis component far harder to read): for
  direction edits, the gap closed computed on vx alone and on vy (away from the camera) alone, and the Rreal probe's
  held-out R² for vx and vy.
- Probe-free check (exploratory): recovery R = <forecast change, real-future change of Episode 5's rendered
  counterfactual> / |real-future change|², over the dilated union of the clip's and the counterfactual's future object
  tokens, for the targets that have a rendered counterfactual (+-45 degrees, +-0.30 m/s).
- 95% intervals: 2,000 bootstrap resamples over clips.
- Multiple comparisons: 4 layers x 2 token sets x 2 variables x 3 edit types = 48 main cells. The predictions below
  name their cells in advance; every other cell is descriptive.

## Controls and checks

**Scorer checks, run before any steering number is read:**

- S1: the Rreal probe on the 216 held-out test clips' real futures: direction MAE <= 15 degrees and speed R² >= 0.5.
- S2: the Rreal probe on the 200 steering clips' unedited forecasts (mask token 0): direction ceiling MAE <= 30 degrees
  and floor - ceiling >= 20 degrees; speed floor - ceiling >= 0.10 m/s.
- If S1 or S2 fails for Rreal, Rfc becomes the primary readout (logged as an amendment before steering effects are read).
- S3 (parity): the object-mean context vector at layer 24 matches Episode 5's stored block-23 context vector for the
  same clips (relative difference < 1%).
- S4: mean squared error of the unedited forecast to the real future, mask token 0 vs 1.

**Controls:** the do-nothing rerun (the unedited forecast computed twice, in different batches; maximum absolute
difference); the background-token edit; 20 random directions of matched norm; the random-init twin (V-JEPA 2-L with
random weights, seed 0, the whole pipeline refit on 900 training clips and run on the first 100 steering clips with 10
random directions per cell).

Boring explanations and the control for each:

| Boring explanation | Control |
|---|---|
| Any edit of that size moves the forecast | 20 norm-matched random directions; ratio and 95th percentile |
| The probe reads the edit's direction in the token space, not the forecast's motion (a probe trained on real futures may be fooled by any shift along its weights) | the background-token edit (same delta, wrong tokens); the probe-free recovery on rendered counterfactuals; the random-init twin |
| The readout cannot see motion in forecasts at all (a null caused by the ruler) | S1 and S2: held-out accuracy and the floor-ceiling gap on unedited forecasts |
| The replace edit just erases the clip's own motion, and the readout drifts to the training mean | gain is measured toward the target, not as movement; the spline-shift edit keeps the clip's own offset; cross-effects reported |
| Episode 5's null was the zero mask token | every forecast also run with mask token 1 (G0d) |

## Predictions

| # | Prediction | Scored as | P |
|---|---|---|---|
| G0a | The direction spline edit at layer 16 moves the forecast >= 3x random | Rreal, spline, layer 16: beats random by 3 times (rule above) on at least one of the two token sets | 0.55 |
| G0b | Speed edits stay below 2x random | Rreal: in all 24 speed cells (spline, spline-shift, linear x 4 layers x 2 token sets) the ratio to random is < 2 | 0.60 |
| G0c | At layer 16 the direction spline closes at least twice the gap of the matched linear edit (paper: 89% vs 38%) | Rreal, layer 16, on the token set with the larger spline gap closed: spline gap closed >= 2 x linear gap closed, and spline gap closed > 0 | 0.50 |
| G0d | Episode 5's zero mask token degrades the forecast's motion | Rreal direction ceiling MAE on the 200 unedited forecasts: mask token 1 minus mask token 0 >= 5 degrees | 0.65 |

G0a and G0b come from the kickoff unchanged; G0c and G0d are added here.

**Kill and pivot (from the kickoff):** if neither variable steers anywhere (every cell < 2x random), drop the V-JEPA
stretch of note 5 and write G0 up as a contradiction of 2612.18975 on richer clips. If direction steers and speed does
not, Episode 5's headline becomes "speed at the last block is not steerable; direction at layer 16 is", note 5 trains
for speed, and note 3 decodes both.

## Cost

Modal `albertlieyingadrian`, L40S at $1.95/h. Point estimate $3, cap $6 (kickoff). Basis: encoding about 3,100 clips
(fitting, check, steering, twin) at about 0.3 s each (15 min), plus 200 clips x 572 edited forecasts and 100 twin clips
x about 400 at about 0.02 s each (45 min), plus image build and model loads; 1.2 GPU-hours x 1.3. A timed smoke run (4
clips) comes first and re-prices this; the launcher refuses any call whose worst case would pass the cap.

## Amendment 1 (2026-12-28, after the encode stage and the scorer checks, before any steering run)

No edited forecast existed when this was written; the steering calls are launched after this commit.

- **S1 passes for Rreal:** on the 216 held-out test clips' real futures the Rreal probe reads direction to 5.1° (MAE) and
  speed with R² 0.92 (vx 0.93, vy 0.92).
- **S2 fails for Rreal, on speed only.** On the 200 unedited forecasts (mask token 0) Rreal's direction parts pass (ceiling
  24.1°, floor 86.0°, gap 62.0°), but its speed readout does not transfer from real futures to forecasts (ceiling MAE
  0.52 m/s, speed R² −8.1, floor − ceiling 0.047 m/s < 0.10).
- **So, by the rule above, Rfc (the paper's forecast-trained sal probe, mask token 0) is the primary readout** for every
  prediction (G0a-G0c). On the unedited forecasts Rfc reads direction with ceiling 8.3° (floor 88.4°, gap 80.1°) and
  speed with ceiling 0.12 m/s (gap 0.29 m/s). Rreal is still reported for direction, labelled secondary, because its
  direction parts passed and it cannot be fitted to the forecasts' own quirks.
- G0d stays as written (Rreal direction ceiling, mask token 1 minus 0): 4.79°. S4: the mask-token-0 forecast is closer to
  the real future than the mask-token-1 forecast on all 200 steering clips (MSE 0.577 vs 0.673).
- Random-init twin: its forecasts carry no direction (Rfc ceiling 81.5°, about chance) and Rreal does not transfer (S1, S2
  fail). It stays a floor for the edits; its gap closed is not interpretable.
- Analysis bug fixed before any steering number: `scorer_checks` indexed the forecast pooling by the probe index (3-5)
  instead of the pooling index (0-2); fixed to `p % 3`.

## Note (2026-12-28, after the study, before publishing)

The two readout labels were renamed to words for the public repo's lint, which rejects short ids: the probe trained on real futures is now `Rreal` and the paper's forecast-trained probe `Rfc`. Two citations of a company's appendix were shortened to "the paper" (the rules are the paper's). Nothing else in this file changed.
