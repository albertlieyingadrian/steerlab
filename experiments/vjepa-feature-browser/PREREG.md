# Pre-registration: `vjepa-feature-browser`

Written 2026-12-28, before any per-feature score for this study was computed and before any paid run. Amendments go
at the end with a date and a reason, before the numbers they affect are read.

## What this study is

A public, static feature browser for V-JEPA 2 ViT-L: every block-sparse feature of our earlier physics study
(World models Ep 5, `vjepa-physics-features`) with its clips, its patch heatmaps over time, and four controls shown
next to its score. The browser is the deliverable; the counts below are the one measurement it makes.

## What is already known (stated so the prediction is read honestly)

Ep 5 already scored every BSF-8 block at blocks 6, 12, 16, 20 and 23 on held-out clips. Its rule compared the physics
label best on dev with **the single shortcut label best on dev**, and found 45 of 495 active features (9.1%) clear a
0.10 margin. So the C1 prediction below is close to certain from the start. What is new here is (a) a stricter rule
(every cue, not the dev-best cue), (b) three per-feature controls Ep 5 never computed per feature (the random-weight
twin's best feature for the same label, removal against matched random removals, and a temporal check), and (c) the
browser itself.

## Data

- **Features:** the five ViT-L BSF-8 dictionaries of Ep 5 (seed 0; 256 blocks × 8 dims, 16 active blocks per token),
  read from the Modal volume `vjepa-physics` (`/n1/results/w1_vitl_b{6,12,16,20,23}_bsf8_s0_model.pt`). A feature is
  one block; its activation on a token is the L2 norm of its 8-dim code.
- **Scores per feature:** the per-unit test R² tables Ep 5 wrote (`w1_vitl_b*_bsf8_s0.json`; ridge on the 8-dim code
  pooled over the object's tokens per tubelet, alpha picked on dev, R² on 500 held-out motion + 80 permanence clips).
- **Clips shown:** Ep 5 test clips (motion and permanence), Ep 6's matched possible/impossible pairs (test seeds,
  re-rendered from `vlm-impossible-physics/scenes_n2.py`), Ep 9's accident / near-miss pairs (re-rendered from
  `jepa-foresight/worlds.py`, test seeds), all MuJoCo, all ours. The same Ep 5 dictionaries are applied to Ep 6 and
  Ep 9 clips without retraining. No third-party video is shown.

## Primary measurement (C1)

For each **active** feature (fires on ≥ 1% of test object tokens, Ep 5's rule):
- *physics score* = test R² of the physics label that is best on dev (vx, vy, vz, speed, direction, depth, hidden);
- *best cue* = the **largest test R² over all ten shortcut labels** (row, column, area, area change, pixel speed,
  pixel direction, colour, texture, shape, brightness);
- the feature **beats every cue** if physics score − best cue ≥ 0.10.

**C1 prediction (P = 0.70 at kickoff):** pooled over the five blocks, **at most 20% of active features beat every
cue**. Holds if the share ≤ 0.20.

## Secondary measurements (each is shown per feature; none changes the browser)

1. **Random-weight twin:** for the feature's physics label, the largest test R² of any active feature in the
   random-init twin's BSF-8 at the same block (Ep 5's `w1_vitl-random_b*_bsf8_s0.json`).
   *S1:* among features that beat every cue, at least 80% also beat their twin value by ≥ 0.10. (P = 0.65)
2. **Removal vs random:** at the feature's block, subtract the feature's decoded contribution from every context
   token of the 8-frame pass, run the predictor, and measure (a) the relative change of the predicted future on the
   ball's dilated future tokens and (b) the change of Ep 5's speed readout. Control: 5 random directions per feature
   with the same per-token norm as the removed contribution. 16 of Ep 5's steering clips (the first 16 of the
   registered 200). A feature "matters more than random" if its mean effect (a) is above the largest of its 5
   random means.
   *S2:* fewer than half of the features that beat every cue matter more than random. (P = 0.60; Ep 5 found pushes
   barely move the predictor.)
3. **Temporal check (No-False-Positives statistic, arXiv 2610.33353):** within-clip covariance between the feature's
   activation on the ball's tokens and a per-tubelet motion profile, averaged over clips, one-sample t-test.
   - *Speed profile:* Ep 5's counterfactual clips with speed-only targets (+0.30 and −0.30 m/s from frame 8; the
     first 100 steering clips × 2 targets = 200 clips), τ = 3D speed per tubelet.
   - *Vertical profile:* the 100 bouncing test clips, τ = vz per tubelet.
   - A feature gets the **temporal flag** if either test is significant at p < 0.05 / (number of active features)
     (Bonferroni).
   - **Stated limitation, fixed now:** our clips do not meet the paper's coverage condition (S5: balls must be able
     to start off screen by the largest displacement), so a significant result is evidence, not the paper's
     guarantee, that the feature is not static; a non-significant one shows nothing. The browser labels it that way.
   *S3:* at most 10% of active features get the temporal flag. (P = 0.60)
4. **Predictor surprise** (Tracks lane): per future tubelet, mean absolute error between the predictor's guess and the
   layer-normed encoder output, from the 8-frame context. Descriptive only.

## What would change the plan

- If the share in C1 is above 0.20, the note says so in its first line and the kickoff's prediction is recorded as
  missed.
- Nothing about the browser's design depends on these numbers; every control is shown whichever way it comes out.

## Cost

Point estimate **$2** (cap $4), Modal profile `albertlieyingadrian`, one L40S: about 900 clips × one 16-frame pass
plus dictionary encoding of all 2,048 tokens at five blocks (≈ 10 min), about 48k predictor passes for removal
(≈ 25 min), cold start and model load (≈ 5 min): 0.7 h × $1.95/h ≈ $1.4, × 1.3 for retries ≈ $1.8. Hard timeout
75 min in code (75/60 × $1.95 = $2.44 < $4).

## Amendment 1 (2026-12-28, after reading S3; changes the browser's display, not the registered score)

- **What we saw.** The temporal flag (either arm significant) went to 65 of 495 features; 64 come from the vertical
  arm (bouncing clips, τ = vz), one from the speed arm.
- **The check we added.** The same statistic computed with the ball's pixel row in place of a feature (a purely
  positional number, so a static "feature" by construction) is significant on the bouncing clips: t = 5.8,
  p = 8e-8. So on our clips, which miss the coverage condition, the vertical arm flags static quantities and cannot
  separate temporal from positional features.
- **What changes.** S3 is scored by the registered rule and reported as missed (65/495 = 13% > 10%). The browser's
  "temporal flag" badge and filter use only the speed arm, which has no positional quantity varying with its τ by
  design (the speed step leaves the direction unchanged and both ±0.30 m/s steps are included); the vertical arm's
  t is still shown, with the reason it is set aside. A proper test needs a stimulus set built to the coverage
  condition (a job for note 2's extraction).
- **Removal (S2).** Unaffected. (A partial S2 on the first 7 of 16 clips had been printed while the run finished: 25 of 44; the rule and the 16 clips are unchanged.)

## Amendment 2 (2026-12-28, after the run; a caveat, no score changes)

- **What we learned.** The V-JEPA 2 predictor's trained mask token is index 0; the library's default (`mask_index`
  unset, index 1) is an untrained token. This run's removal (S2) and surprise lane, like Ep 5's forecasts, used the
  default.
- **What changes.** Nothing in the scores: S2 is reported as run (26 of 44), with this caveat in the note and on the
  browser's removal, steering and surprise panels. C1 and S1 use encoder features only and are unaffected. A rerun of
  removal with index 0 is listed as a direction.

## Amendment 3 (2026-12-28, the rerun Amendment 2 listed; changes S2's numbers, not its rule)

- **What ran.** The removal step (same 16 clips, same 5 random directions per feature, same rule) and the surprise lane
  again, with predictor mask token 0 (`rerun_mask`, tag `mask0`). Encoder activations, C1, S1 and S3 do not use the
  predictor and were not recomputed.
- **What is reported.** S2 is now scored on the rerun: 28 of 44 matter (64%), so it is still missed. The first run
  (26 of 44, 59%) is kept in `results/summary.json` as `S2_mask1` and per feature as `removal_mask1`, and in the
  note's appendix.
- **Steering panel.** The browser's Ep 5 steering walk (mask token 1) is replaced by the steering-gate study's table
  (mask token 0; `vjepa-steer-gate/results/effects_vitl*.json`, readout `fc-sal_mask0`).
