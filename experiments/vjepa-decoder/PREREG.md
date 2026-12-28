# Pre-registration: `vjepa-decoder` (N3)

Written 2026-12-28, before any paid run for this study. Amendments go at the end with a date and a reason, before the
numbers they affect are read.

## Question

V-JEPA 2 predicts the future as latent tokens, not pixels, and no decoder is public (vjepa2 issue #88). So a steering
edit on V-JEPA 2 can be judged only by a probe that reads the edited forecast. **Does a small decoder from frozen
V-JEPA 2-L tokens to 64 x 64 frames show the same edit effects the probe reports?** If the probe says the forecast ball
went faster (or turned), does the decoded ball move that way, and when the probe says nothing happened, does the
picture agree?

The decoder is a second, independent readout of the same edited forecast. Agreement makes probe-read steering results
easier to trust and to show; disagreement ("probe says moved, picture says not", or the reverse) is the case the tool is
for.

## Data (no new rendering)

Ep 5's MuJoCo clips on volume `vjepa-physics` (`/n1/clips`, `/n1/meta/main_*.jsonl`): 3,000 motion clips, 16 frames at
15 fps, 256 x 256, exact projected ball centres per frame. Splits by seed as in Ep 5: `seed % 6` in 0-3 train (2,000),
4 dev (500), 5 test (500). Counterfactual clips `cf<seed>_<k>` for Ep 5's 200 steering clips and 8 targets (frames 0-7
identical to the base clip; from frame 7 the ball moves with the target velocity).

- **Frames:** each 256 x 256 frame is area-averaged to 64 x 64; the ball mask likewise (cover in [0, 1]). Ball centre =
  Ep 5's projected centre / 4 (px at 64 x 64). Ball radius at 64 x 64 is about 4.5-6.5 px.
- Steering clips are test clips (topped up from dev, as in Ep 5). Dev is used for early stopping and model choice only;
  every reported validation number is on test clips.

## Tokens (Modal `albertlieyingadrian`, L40S; app `vjepa-decoder`, outputs under `/n3/`)

- **Encoder targets:** `facebook/vjepa2-vitl-fpc64-256`, float32, full 16-frame pass, last hidden state layer-normed
  (exactly Ep 5's `target_latents`), all 2,048 tokens (8 tubelets x 16 x 16).
- **Predictor outputs:** Ep 5's `predict`: 8-frame context pass, predictor fills tokens 1024-2047 (future tubelets 4-7).

## Decoders

- **Architecture (fixed now):** per tubelet: 256 tokens x 1,024 → LayerNorm → Linear to 384 → learned position (256) and
  tubelet (8) embeddings → 4 pre-norm transformer layers (6 heads, MLP 1,536) → 384 x 16 x 16 → three conv stages with
  two 2x upsamplings → 2 frames x (RGB + mask logit) at 64 x 64. About 9 M parameters.
- **D_tgt:** trained on encoder targets of train clips, all 8 tubelets (16,000 samples) → the tubelet's 2 real frames.
- **D_pred:** trained on predictor outputs of train clips, future tubelets 4-7 (8,000 samples) → the real future frames.
- **Loss:** L1 on RGB + 5 x L1 weighted by the dilated true ball mask + BCE on the mask. AdamW lr 3e-4, weight decay
  0.01, cosine schedule, batch 64, bf16 autocast, 30 epochs; keep the epoch with the lowest dev loss. Seed 0.

## The ruler: a ball locator trained on real frames only

Ball positions in decoded frames are read by an independent **locator** (a small fully convolutional net, heatmap +
soft-argmax), trained on real 64 x 64 frames of train clips (all 16 frames) with blur and noise augmentation, so it
never sees a decoder output. It is validated before any decoder number is read:

- **Pass bar:** mean error ≤ 1.0 px on real test frames.
- **Mutation tests:** (a) roll the real test frame by (dr, dc) in {(0, ±3), (±3, 0)}: the located centre must move by the
  roll within 0.5 px on average (ball at least 8 px from the edge); (b) mirror the frame left-right: located column must
  become 63 − column within 1 px on average; (c) blur the frame (Gaussian σ = 1.5 px, about a decoder's softness): mean
  error ≤ 1.5 px.
- Beside it, the decoder's own mask head gives a second position (mask-weighted centroid); we report both and their
  agreement on decoded test frames.

## Validation of the decoders (kill criterion)

On the 500 test clips: ball position error (px at 64 x 64) = |locator(decoded frame) − true centre|, mean, median and
90th percentile, with 95% intervals by resampling clips (2,000).

- **D_tgt reconstruction:** decoded from each test clip's own encoder targets, frames 0-15. **Kill: if the mean error
  is > 4 px, stop; report the probe readouts only** (study plan).
- **D_pred forecast:** decoded from the unedited predictor outputs, future frames 8-15. This error is forecast error
  plus decoder error; it is reported, not a kill criterion. If it is > 4 px the edit analysis still runs but the note
  says the forecast picture is too coarse to read sub-ball shifts, and leans on the D_tgt readout of edits.
- Also reported: per-pixel L1 and PSNR; the error on bounce clips separately; a shuffled-token floor (the decoder fed
  tokens from another clip).

## Decoding the edits

### Edit sets

1. **Ep 5, block 23 (registered in Ep 5) and block 16 (Ep 5 exploratory):** the saved specs
   `/n1/specs/spec_main_vitl_b23.npz` and `spec_main_vitl_b16.npz`: per clip, 8 targets x {manifold, linear,
   background} deltas and 20 random deltas at the manifold norm. Ep 5's edits at scale 1 moved the probe by about 1% of
   the way or less, so we also run Ep 5's dose scales **x1, x4, x16, x64**. Clips: the **first 50 steering clips** (Ep 5's
   dose subset) at every scale; random directions: the first 5 of the 20.
2. **G0** (`vjepa-steer-gate`): whatever edit specs G0 saves (direction and speed; spline, linear and random; layers
   12/16/20/23), decoded the same way on the clips G0 used. Registered here as a second set; its exact conditions are
   recorded in an amendment when G0's files exist and **before** any decoded G0 number is read.

Each edit is re-run exactly as in Ep 5 (the delta added to the ball's context tokens at the edit block during the 8-frame
pass; the predictor then fills the future). The unedited forecast of the same clip is the base.

### Two readouts of each edit

- **Probe readout (Ep 5's):** the spec's ridge probe for future (vx, vy, speed), applied to the forecast pooled over the
  dilated union of the real and counterfactual future ball masks, edited minus base. **Probe fraction**
  f_probe = (Δvx, Δvy) · Δv_target / |Δv_target|², with Δv_target the counterfactual's mean future velocity minus the
  base clip's (frames 8-15, camera yaw frame).
- **Decoded readout (new):** D_pred decodes frames 8-15 from the edited and the base forecast; the locator reads the
  ball in each. Decoded shift Δdec = mean over frames 8-15 of (edited − base position). Simulator shift Δsim = mean over
  frames 8-15 of (counterfactual − base true centre) / 4. **Decoded fraction** f_dec = Δdec · Δsim / |Δsim|².
  Secondary: the same with D_tgt as decoder, and with the mask-centroid position instead of the locator.
- Random edits have no target. For them, each random direction j is scored against target k = j mod 8 (both readouts
  projected on the same target), which gives the null distribution of both fractions.

### Agreement measures

- **Primary (the study plan's):** Spearman ρ between f_probe and f_dec over all targeted edits (manifold, linear,
  background; both Ep 5 blocks; all four scales), with a 95% interval by resampling clips (2,000).
- **Within-scale agreement:** the mean of the four per-scale Spearman ρ (pooling scales lets "bigger push, bigger both"
  carry the correlation; within a scale it cannot).
- **Null agreement:** an edit is **probe-null** if |f_probe| is below the 95th percentile of |f_probe| over the random
  edits at the same scale and block; **picture-null** likewise for |f_dec|. Reported: the share of probe-null edits that
  are picture-null, and the 2 x 2 table (probe moved / not x picture moved / not).
- **Sign agreement:** among edits where both readouts move (both non-null), the share with the same sign.

## Positive and negative controls

- **Known-answer swap (positive control for the whole readout chain):** replace the base forecast's future tokens by
  α · (counterfactual encoder targets) + (1 − α) · (base forecast), α in {0, 0.25, 0.5, 0.75, 1}, for the 50 clips x 8
  targets. Both f_probe and f_dec should rise with α; expected Spearman(f_probe, f_dec) ≥ 0.8 here. If it is low, the
  agreement test cannot work and the main result is reported as untestable, not as a miss.
- **Counterfactual reconstruction:** D_tgt on each counterfactual clip's own encoder targets: f_dec should be near 1
  (the decoder can see a shift of this size when it is really in the tokens).
- **Random edits** (above) are the floor for both readouts. **Do-nothing:** the base forecast run twice must decode
  identically (max |Δ| = 0).
- **Off-manifold check:** the decoded edited frames' ball visibility (locator heatmap peak and mask-head area) beside
  the base's, per scale; a decoded ball that fades or splits at x64 is reported as off-manifold, not as a shift.

## Design (experiment-design.md)

Claim sentence: "Across __ edits of V-JEPA 2's forecast, the ball shift seen in decoded frames agrees with the probe's
readout at Spearman ρ = __ [__, __]; within a push scale ρ = __; of the edits the probe calls null, __% also look null
in the picture."

1. Presence ≠ use: this study is a readout tool, not a use claim. It inherits Ep 5's and G0's edits (interventions) and
   adds a second readout of their effect.
2. Floor and wobble: random edits at matched norm (5 per clip per scale); do-nothing rerun; shuffled-token decoder
   floor; clip-bootstrap intervals (n = 50 clips per scale for Ep 5). Boring explanations, each with its control:
   - *Both readouts just track push size:* within-scale ρ, and random edits of the same norm.
   - *The decoder reads the same few token directions as the probe, so agreement is circular:* the decoder is trained
     on pixels with no velocity label, and D_tgt (trained on encoder targets, never on forecasts) is reported beside
     D_pred; the probe is trained on pooled features, the decoder on per-token maps.
   - *Edited tokens are off the training distribution, so the decoder ignores the edit (false null) or breaks (false
     shift):* the visibility check above and the known-answer swap.
   - *The locator misreads blurry decoded balls:* the blur mutation test and the mask-centroid readout beside it.
3. The ruler is a hypothesis: the locator's pass bar and mutation tests above, run before any decoder number; the
   counterfactual reconstruction re-checks the ruler on decoder outputs of known shift.
4. Searched ≠ reported: architecture, loss and epochs fixed above; dev split for early stopping only; one decoder seed
   (a second D_pred seed is run if the budget allows and reported as a robustness check).
5. Units of truth first: edits, clips, scales and the f_dec / f_probe definitions are fixed above. Strict metric:
   Spearman on fractions; loose metric beside it: sign agreement.
6. Test where it will be used: the same model, clips, blocks, token rule and probe as Ep 5's steering.

Budget cap (in code): $42 (`run.py` refuses a spawn whose recorded spend plus worst case would pass it). Timebox: 2 days.

## Predictions

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P1 | The decoder reconstructs real frames well enough to locate the ball | D_tgt mean ball error on test frames | ≤ 4 px (kill if not) | 85% |
| P2 | The decoded shift agrees with the probe readout across edits (the study plan's main claim) | primary pooled Spearman ρ(f_probe, f_dec) | ≥ 0.6 | 50% |
| P3 | Agreement survives within a push scale | mean per-scale ρ | ≥ 0.4 | 35% |
| P4 | When the probe calls an edit null, the picture does too | share of probe-null edits that are picture-null | ≥ 0.80 | 70% |
| P5 | The known-answer swap works (the test can detect agreement) | ρ(f_probe, f_dec) on the swap | ≥ 0.8 | 80% |

## Outputs

- `results/`: `locator_*.json`, `validate_*.json`, `edits_*.jsonl` (one row per edit), `agreement_*.json`,
  `controls_*.json`, `predictions_*.json`.
- Strips (rule fixed now, not picked by eye): the first 6 steering clips, targets 0 (+0.30 m/s) and 2 (+45°): real
  future, simulator counterfactual, decoded base, decoded manifold edit at x1, x16, x64, decoded random edit at x64.
  Exported as PNG for the note and as JSON + PNG for the N1 feature browser.

## Stretch (only if the spend is under $25 after the main run)

The same kind of latent edit inside a small open video generator (e.g. Wan 2.1-1.3B), decoded by its own VAE. Not
registered beyond this line; if run, it is labelled exploratory.

## Cost

Point estimate $21 (cap $42): extraction about 0.6 L40S-h, decoder and locator training about 1 h, decoding the Ep 5
edits (50 clips x 4 scales x 29 conditions x 2 blocks ≈ 11,600 forecasts) about 1.5 h, G0 edits about 1 h, smoke and
reruns 0.5 h: ≈ 4.6 L40S-h x $1.95 ≈ $9, x 1.4 for CPU and memory (Ep 5's billed ratio) ≈ $13, plus the stretch on
an H100 (≈ $6) and margin. Re-priced after the smoke run.

## Amendment 1 (2026-12-28, after the smoke run, before any main extraction finished or any main number was read)

- **Smoke run** (30 clips, 2-epoch models, 2 edit clips at x1 and x64) exercised extract, train (all three models),
  validate and decode_edits end to end. Its numbers are not used.
- **Reproduction check passed:** for both smoke clips, the re-run probe readouts (read and read0, manifold, linear and
  background, targets 0 and 2, x1 and x64) equal Ep 5's saved rows (`/n1/results/spec_main_vitl_b23*.jsonl`) to 3
  decimals, including the background-token draw. The do-nothing rerun gives max |Δ| = 0 for the forecast and for the
  decoded positions.
- **Mirror convention:** positions are continuous pixel coordinates with pixel j spanning [j, j + 1), so a left-right
  mirror maps column u to 64 − u (the text above said 63 − column, which is the integer-index form). Same test.
- **Re-priced:** 30 clips extracted in 19 s including model load, and 2 edit clips at 2 scales decoded in 36 s, so the
  main run needs about 1-1.5 L40S-h, ≈ $4-5 with the 1.4 overhead, plus the G0 set (≈ $1) and the stretch (≈ $6).
  New point estimate **$12** (cap unchanged at $42). Spend so far $0.06 (ledger x 1.4).

## Amendment 2 (2026-12-28, after the main models trained, before any validation, edit or G0 number was read)

**The G0 edit set, fixed now.** G0 (`vjepa-steer-gate`) wrote its spec (`/g0/specs/spec_vitl.npz`: per clip, 4 layers x
2 token sets x 27 edits, plus random-edit norms and its readout probes). We decode:

- Clips: the first 50 of G0's 200 (the same clips, in the same order, as Ep 5's first 50 steering clips).
- Every G0 condition: layers 12, 16, 20, 24 (residual after L blocks, i.e. our hook on block L − 1); token sets object
  and frame; direction edits (spline, spline-shift, linear; rotations −90°, −45°, +45°, +90°, 180°), speed edits
  (spline, spline-shift, linear; −0.30, +0.30 m/s, 0.475 and 1.525 m/s), background edits, and the first 5 of G0's
  random directions per layer, token set and variable (G0's own seeds and norms).
- Mask token 0 (G0's primary setting; see below). Readouts: G0's real-future probe (probe trained on real futures, neighbourhood
  pooling; primary) and the forecast probe (probe trained on forecasts, top-8 pooling). Probe fraction from the real-future probe's (vx, vy) outputs.
- Target velocity and simulator shift for every G0 target come from Ep 5's scene code (`physics_scenes.motion_trajectory`
  with the target as a change from frame 7), which reproduces the rendered counterfactuals' centres to 3e-14 px. Edits
  whose target trajectory leaves the picture (`valid` false) are left out and counted.
- Measures: the same as for Ep 5's set (pooled Spearman over targeted edits, with background edits included; per-cell
  Spearman over layer x token set as the within-scale analogue; probe-null and picture-null against the random edits of
  the same layer, token set and variable; sign agreement). G0 is reported as a second set; the registered predictions
  P2-P4 are scored on Ep 5's set as written.

**The predictor's mask token.** G0 found that the checkpoint trains only mask token 0 and that `transformers` 5.22.2
calls the predictor with token 1, which is all zeros. Ep 5's forecasts, and our extracted forecasts, used token 1. For
Ep 5's edit set we keep token 1, so its readouts reproduce Ep 5 exactly (Amendment 1), and D_pred (trained on token-1
forecasts) decodes them. For G0's set we extract the train, dev and test clips' forecasts again with token 0 (same
rule, `/n3/main_m0/`), train **D_pred0** with the registered recipe, and decode G0's token-0 forecasts with it. Exploratory,
no prediction: D_pred0's forecast ball error beside D_pred's (a picture-level view of whether the zero token degrades
the forecast's motion).

## Amendment 3 (2026-12-28, while the G0 decode was running, before any decoded G0 number was read)

G0's own Amendment 1 (committed before its steering runs) found that its real-future probe's speed readout does not transfer
to forecasts (speed R² −8.1 on unedited forecasts; scorer check S2 failed on speed), and made **the forecast probe** (the forecast-trained
probe, top-8 pooling, mask token 0) its primary readout. Amendment 2 above named the real-future probe as primary for our G0 set because we
had not read that amendment. We follow G0: for the G0 set the probe fraction uses **the forecast probe's (vx, vy)** outputs; the real-future probe is
reported beside it as secondary. Ep 5's set is unchanged.

Already read when this was written: the Ep 5 set's agreement numbers and the main validation (they do not depend on
this choice).

## Amendment 4 (2026-12-28, after the G0 decode and its analysis were read)

**What was already read.** Every Ep 5-set number (mask token 1) and every G0-set number (mask token 0), including the
per-cell decoded fractions. This amendment is written with those results known, so everything it adds is exploratory
and carries no prediction. Registered predictions P1-P5 stay scored as written, on the mask-token-1 run.

**Why.** G0's verdict: only the linear edits at layers 20-24 beat random edits on its probe, and its probe-free
recovery (how far the edited forecast tokens move toward the real counterfactual future) is at most 0.032. The decoder
is a second probe-free view of the same question, so the note leads with the decoded L20-24 linear edits next to the
simulator counterfactuals (already in the G0 set; no new run needed). G0 also showed that the token-1 forecasts our Ep 5
set reproduces are made with a blank query.

**Added run (exploratory).** Ep 5's edit set (both blocks, same 50 clips, scales, randoms and swap control) again with
mask token 0 for every predictor pass and D_pred0 as the decoder (`decode_edits(..., mask_index=0,
pred_data="main_m0", out_name="edits_<spec>_m0")`). Readout: Ep 5's own probe, which was trained on token-1 forecasts,
so its token-0 readings are off its training distribution; the swap control (real-to-counterfactual token swap) is the
check that says whether the probe-versus-picture comparison still works there. Cost: 2 calls x about 6 L40S-minutes
(the token-1 run took 365 s per block) = about $0.40 with overhead; cap unchanged.
