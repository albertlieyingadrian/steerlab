# Pre-registration: `vjepa-physics-features`

Written 2026-12-14, before any paid run for this study. Amendments go at the end with a date and a reason, before the
numbers they affect are read.

## Questions

1. **W1, features.** When V-JEPA 2's object-token activations are split into block-sparse features, which blocks
   track exact physical quantities (3D velocity, speed, direction, depth, hidden or not) rather than shortcut cues
   (pixel travel, area, colour, texture, position)? Does direction lie on a circle inside one block?
2. **W2, use.** Does the predictor use velocity? When the object tokens are pushed along a learned velocity manifold
   (a spline over cell means), does the predicted future change as a faster or slower (or turned) ball's would, with
   fewer cross-effects than a linear push and more effect than random pushes?

Starting point: our earlier 3D-speed study (3D speed probe +0.424 R² vs −0.002 for every pixel cue; linear k-dim steering
moved the predictor 1.1% of the way to a turned future, against 0.7% for random). Code reused from
that study (`scenes.py`, copied into `p19/` camera, MJCF and renderer; `baselines.py` cues;
`p19_tools.py` token grid, object tokens, predictor pass).

## Data (MuJoCo, exact labels)

- **Motion clips:** 3,000 clips, seeds 0-2999, 16 frames at 15 fps, 256 x 256. Split by seed: `seed % 6` in 0-3 train
  (2,000), 4 dev (500), 5 test (500).
  - One object: sphere or cube; 6 fixed colours; 4 textures (plain, checker, gradient, random dots); light direction,
    light strength and ambient light randomised; camera height 0.8-2.5 m, pitch −25° to −5°, yaw ±8° (the earlier study's
    ranges).
  - Velocity on the floor plane: speed uniform within 8 bins over 0.4-1.6 m/s (0.15 m/s wide); direction uniform
    within 16 bins of 22.5° (0° = moving right, 90° = moving away from the camera, in the camera's yaw frame).
  - Vertical-bounce subset: seeds with `seed % 10 == 9` (300 clips) bounce under gravity (9.81 m/s², restitution
    0.75) from 0.3-0.8 m with vertical speed −1 to +1 m/s, on top of the same floor velocity.
  - Decorrelation: a target pixel travel is drawn uniformly in 20-60 px, independent of speed, and the start depth is
    solved so that the clip's centroid travel matches it. Colour, texture and shape are drawn independently of
    everything else.
- **Permanence clips:** 400 clips, seeds 0-399, split `seed % 5` in 0-2 train, 3 dev, 4 test. A ball rolls sideways
  behind a wall and is fully hidden for 4-8 frames. Each clip is also rendered without the wall (amodal mask).
- **W2 counterfactuals:** for each steering clip and each of the 8 targets, the same clip for frames 0-7 (spliced
  bytes), then from frame 7's position the ball moves with the target velocity.
- **Audit (must pass before any activation is read):** the earlier study's projection check (sphere mask centroid within 1.5 px
  of the projected centre; depth buffer at that pixel within 2 cm of centre depth minus radius) on 50 clips; the
  confound audit: |Spearman(3D speed, pixel travel)| ≤ 0.10 over all motion clips; Cramér's V ≤ 0.10 between colour,
  texture or shape and speed bin or direction bin.

## Labels (per object per tubelet, i.e. frames 2t and 2t+1)

| Group | Labels |
|---|---|
| physics | vx (right), vy (away), vz (up) in the camera's yaw frame; 3D speed; direction (cos, sin of the floor angle; its R² is the mean of the two); depth of the centre; hidden (visible pixels < 10% of amodal pixels in both frames) |
| shortcut: position | row, column of the visible silhouette's centre |
| shortcut: size | visible area; area change (log ratio over the neighbouring frames) |
| shortcut: pixel motion | pixel speed and pixel direction (cos, sin) of the centroid, central difference over neighbouring frames |
| shortcut: appearance | colour (6-way), texture (4-way), shape (2-way) as one-hot (R² = mean over columns); mean brightness |

Hidden tubelets fill picture-based cues with the clip mean, except area, which is 0 (so "no ball pixels here" is a
shortcut for hidden, and the note says so).

## Activations (Modal `albertlieyingadrian`, L40S)

- V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`), no resize, float32, blocks {6, 12, 16, 20, 23} (0-indexed
  outputs of `encoder.layer[i]`). Full 16-frame pass for W1; 8-frame context-only pass for W2 features.
- Object tokens: the earlier study's rule (the object covers ≥ 50% of the token's patch in both frames of its tubelet), on the
  amodal mask for permanence clips; if no token passes, the single token with the highest cover.
- Random-init twin (`random_init=True`, seed 0), same blocks. ViT-g (`facebook/vjepa2-vitg-fpc64-256`) at one block
  only: the L block that best predicts physics on dev, mapped proportionally to ViT-g's 40 blocks.
- Target latents (layer-normed full-clip output, tokens 1024-2047) for the W2 readout probes.

## W1 method

1. **Block-sparse featurizer (BSF):** the authors' released code, `goodfire-ai/block-sparse-featurizer` at commit
   `219f121` (MIT), `VanillaBSF` (free encoder, block TopK), 256 blocks x 8 dims, 16 active blocks (128 active dims);
   sensitivity check 256 x 4. Trained with the repo's `bsf.train` defaults (40 epochs, lr 4e-4, batch 2,048, denoising
   snr 0.1) on train-clip tokens (all object tokens plus an equal number of random other tokens per clip), centred and
   scaled as in the repo's README. Reconstruction R² on dev tokens.
2. **TopK SAE:** the same class with block size 1: 2,048 latents, k = 128.
3. **Scoring a block:** features = the block's 8-dim code averaged over the object's tokens in the tubelet. Ridge
   (standardised; alpha in 10^-3..10^3 picked on dev) fit on train rows, R² on test rows. A block is **active** if it
   fires on ≥ 1% of test object tokens. A block is a **physics block** if (test R² of the physics label that is best on
   dev) − (test R² of the shortcut label that is best on dev) ≥ 0.10; 95% CIs by resampling test clips (1,000). We
   also count blocks whose CI lower bound is above 0.10. A block's **category** is the group of its best label on dev.
4. **Direction circle:** the BSF-8 block (any of the 5 layers) with the best dev direction R². PCA-2 of its codes on
   train, angle φ; fit θ = s·φ + c (s = ±1) on train motion rows; **median** angular error on visible test motion rows
   (mean also reported). Compared with: a ridge readout of direction from all shortcut cues; the best single SAE latent
   (chosen on dev); the best 8 SAE latents; the full 8-dim block by ridge.
5. **Floors:** shuffled train labels (max test R² over blocks); the random-init twin (raw probes and a BSF trained on
   its activations); raw 1,024-dim ridge probes per block as a reference.
6. Robustness: 2 more seeds of BSF-8 at the steering block.

## W2 method

1. **Block:** the block whose raw ridge probe on context features best predicts (vx, vy) on dev.
2. **Paths:** *linear*: delta = W⁺(v_target − v_source), W the 2 x 1024 ridge weights for vx, vy on train context
   features; *manifold*: cell means (8 speed bins x 16 direction bins, train non-bounce clips) interpolated by a
   thin-plate spline over cell velocity (vx, vy), smoothing chosen by leave-one-cell-out on train; delta =
   M(target cell) − M(source cell). Linear is rescaled to the manifold delta's L2 norm.
3. **Targets (8):** Δspeed ±2 bins (±0.30 m/s), Δdirection ±45°, and the 4 combinations.
4. **Clips:** 200 non-bounce test clips with speed bin 2-5 whose 8 counterfactuals stay in the picture; topped up from
   dev if fewer than 200 qualify. The delta is added to the ball's context tokens at the block during the 8-frame pass;
   the predictor then fills tokens 1024-2047.
5. **Readouts:** (a) ridge probes for future vx, vy, speed trained on real future target latents (mean over the
   object's future tokens, dilated by one token) of train clips; applied to the prediction on the dilated union of the
   real and counterfactual future masks. (b) nearest cell centroid (cosine) of the same pooled feature. (c) the earlier study's
   fraction of the way to the counterfactual's target latents.
6. **Effects:** speed effect = change of the speed readout in the intended direction (m/s), over the 6 speed-changing
   targets; direction effect = change of the readout angle toward the target (°); cross-effects = |Δ angle| on the 2
   speed-only targets, |Δ speed| on the 2 direction-only targets.
7. **Controls:** 20 random directions per clip at the clip's mean manifold norm (effect = |Δ speed readout|, which
   favours random); the manifold delta on as many random background context tokens; the whole pipeline refit and run
   on the random-init twin; a do-nothing rerun. CIs by resampling clips (2,000).
8. **Hidden velocity (small, exploratory, no prediction):** on permanence test clips, a +2-bin manifold push on the
   ball's last visible context tokens; does the predicted reappearance (a per-token ball-presence probe on target
   latents) shift as the sim's faster ball does?

## Predictions (from the plan, unchanged)

| # | Prediction | Scored as |
|---|---|---|
| P1 | ≥ 10% of active BSF blocks are physics blocks; most active blocks are colour, texture or position | BSF-8, pooled over the 5 ViT-L blocks: physics share ≥ 0.10, and share of active blocks whose category is appearance (colour/texture) or position > 0.50. Both parts must hold |
| P2 | The best direction block puts direction on a circle with angular error ≤ 20°, beating the best single SAE feature | median test error ≤ 20° and below the best single SAE latent's |
| P3 | BSF reconstruction R² is between 0.55 and 0.80 | BSF-8 dev R² at every one of the 5 blocks in [0.55, 0.80] (report each) |
| P4 | Manifold steering moves the speed readout ≥ 3x more than linear steering, and both beat the random 95th percentile | mean speed effect manifold ≥ 3 x linear; each one's CI lower bound > the 95th percentile of the 20 random directions' mean effect |
| P5 | Linear steering's cross-effect on direction is ≥ 2x the manifold's | mean |Δ angle| on speed-only pushes, linear ≥ 2 x manifold |
| P6 | Fraction-of-the-way to the counterfactual is ≤ 10% even for manifold steering | manifold mean fraction ≤ 0.10 |

**Headline rule:** if P4 holds, with the CI excluding random, the headline is the steering result. Otherwise the note
says plainly that steering does not move the predictor, and leads with W1.

Null or negative results get the same write-up. No setting is tuned after a prediction is read.

## Cost

Point estimate $30, cap $60 (Modal `albertlieyingadrian`; basis in the plan's cost table). Re-priced after a 10-clip
smoke run.

## Amendment 1 (2026-12-14, after the smoke run and the main render, before any main activation was computed)

- **Depth check formula.** The registered check compared the depth buffer at the projected centre with "centre depth
  minus radius". That is exact only on the optical axis; for a sphere seen off-axis the ray through the centre meets
  the surface at planar depth `depth(C) − r·cos(angle to the axis)`. Our objects are size-matched, so far objects are
  large (radius up to about 1.2 m) and the old formula failed the smoke clips by up to 4 cm. The check now uses the
  exact formula, with the same 2 cm bar. On the main set it passes (max 1.3 cm).
- **Spline smoothing grid** for leave-one-cell-out: {0, 1e-3, ..., 1e3} (the smoke run picked the top of the first
  grid, 10).
- **Smoke run** (60 motion + 10 permanence clips, 3 steering clips, 5-epoch dictionaries) exercised every stage end to
  end; its numbers are not used. Spend so far $1.07 (billing report). Re-priced: about $12 in total, against the $30
  estimate.
- The main audit passed before any activation was read: Spearman(3D speed, pixel travel) −0.038; largest Cramér's V
  0.079; projection max 1.30 px; depth max 1.3 cm (`results/audit_main.json`).

## Amendment 2 (2026-12-14, after the raw probes, before any dictionary or steering result was read)

- **The dev split holds no bouncing clips.** Bounce clips are seeds with `seed % 10 == 9` (odd); dev is
  `seed % 6 == 4` (even), so the two never meet. Train has 200 bounce clips of 2,000 and test 100 of 500. Vertical
  velocity `vz` is therefore 0 on every dev row and its dev R² is undefined. Consequences, fixed now: (a) in the raw
  probes the `vz` ridge picks alpha on a held-out fifth of the train clips (`seed % 5 == 0`) and reports no dev R²;
  (b) in W1 no unit can have `vz` as its dev-best label (its dev R² is −∞), so `vz` takes part only through test R²
  tables; (c) the ViT-g block is chosen by the mean dev R² over the six other physics labels. Bounce clips were
  already excluded from the circle test and from W2.
- **ViT-g block.** The best ViT-L physics block on dev is 23 (mean dev R² 0.874 over vx, vy, speed, direction, depth,
  hidden); 23 × 40/24 rounds to ViT-g block 38.
- **Encoded set.** The encode stage runs on the 3,000 motion and 400 permanence clips (3,400 clips). The counterfactual
  clips are read only by the steering stage, as registered.
- **Recorded late: the decorrelation band.** The registered rule drew the target pixel travel uniformly in 20-60 px.
  In local tests before the main render that fixed band let speed leak back in (Spearman(speed, travel) 0.10-0.33),
  because a fast ball cannot reach a small travel, nor a slow ball a large one, inside the allowed depths, and the
  rejected layouts depended on speed. The code used for the main render draws the travel from the band that every
  speed 0.4-1.6 m/s can reach for that clip's camera, start column and direction (within 12-70 px), and keeps a layout
  only if it works for the slowest, a middle and the fastest speed as well as the clip's own. The object's start radius
  is 18-26 px whatever its depth. This change was made before the main render and before any activation existed, but
  it was not written here until now. The audit above (Spearman −0.038) is on the main set.

## Amendment 3 (2026-12-28, mask-token correction; written before any rerun number was read)

- **What was wrong.** The V-JEPA 2-L predictor has 10 mask tokens ("fill in here" query vectors). In the released
  checkpoint only token 0 is trained (norm 0.769); tokens 1-9 are all zeros (`vjepa-steer-gate/results/mask_tokens.json`).
  transformers 5.22.2 calls the predictor embeddings with `mask_index=1` by default, and `predict()` in `modal_app.py`
  used that default. So every W2 forecast (registered block-23 steering, the exploratory block-16 run, the dose runs
  and the hidden-velocity check) asked the predictor its question with an untrained, all-zero query token. W1 never calls
  the predictor (`skip_predictor=True` throughout) and is unaffected. Found by the G0 study (`vjepa-steer-gate`).
- **What is rerun.** The same specs on the volume (`/n1/specs/*.npz`, unchanged), the same clips, readout probes,
  random directions and background draws, with `mask_index=0`: block-23 steering (200 clips), block-16 steering
  (exploratory, 200 clips), the dose runs (×4, ×16, ×64 on the first 50 clips), the hidden-velocity check. Outputs carry
  the suffix `_m0`; the published token-1 files stay as they are. The analysis (`analysis.py`, `N1_SUFFIX=_m0`) and the
  P4-P6 scoring rules are unchanged.
- **Not rerun: the random-init twin.** Its config sets `pred_zero_init_mask_tokens=True`, so all 10 of its tokens are
  zero and token 0 equals token 1; its steering numbers are identical by construction (asserted in the smoke run).
- **Parity checks (smoke, 2 clips).** `mask_index=1` must reproduce the published token-1 rows; `mask_index=0` must
  reproduce the probe readings of the trained-token rerun of the same edits in `vjepa-decoder`
  (`results/edits_ep5_m0_rows.jsonl.gz`, scale 1).
- **Prior.** `vjepa-decoder` already reran these edits with token 0 on the first 50 clips: the fraction of the 0.30 m/s
  asked that the probe moved was 0.007 for the manifold push and 0.336 for the linear push (token 1: −0.001 and 0.069),
  random 0.057.
- **Predictions for the rerun (200 clips, block 23), with probabilities:**

| # | Prediction | p |
|---|---|---|
| C1 | P4 still fails: manifold speed effect < 3 × linear | 0.95 |
| C2 | The linear push now moves the speed readout above the random 95th percentile (CI lower bound above it) | 0.80 |
| C3 | The manifold push stays below the random 95th percentile | 0.70 |
| C4 | P6 still holds: manifold fraction of the way ≤ 0.10 | 0.95 |
| C5 | The do-nothing rerun is exact (`noop_max` = 0) | 0.95 |

- **Reporting.** If any of P4-P6 or a headline number changes, the published note gets a dated correction box, its
  numbers are replaced with the token-0 ones, and the token-1 numbers move to an appendix amendment. The headline rule
  stays as registered (P4 decides whether steering leads).
- **Cost.** Point estimate $3.10 for this amendment and the Ep 9 and Ep 10 checks (first written $2.00, revised before any spend when the Ep 9 feature pass was added), cap $7 (raised from $5 before the Ep 9 run: worst-case timeouts of its four parallel parts)
  (`docs/tracker/costs.md`, E-wm-ep5c).
