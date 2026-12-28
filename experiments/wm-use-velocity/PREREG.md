# Pre-registration: can training make a tiny world model use velocity, not just encode it?

Written 2026-12-28, before any registered training run. Before this was written: the code was smoke-tested on one
1-epoch throwaway model (seed 2699, tag `_smoke`, validation split only; not analysed). No arm has been trained on a
registered seed. Not edited after the runs; amendments go at the end with a time stamp.

Closest work: probe-loss deep supervision in a game world model ([arXiv 2504.03861](https://arxiv.org/abs/2504.03861));
predictor-only training that installs object permanence ([arXiv 2610.07355](https://arxiv.org/abs/2610.07355));
[arXiv 2609.15980](https://arxiv.org/abs/2609.15980). The premise that video world models hold velocity without using it
is contested ([arXiv 2612.18975](https://arxiv.org/abs/2612.18975) steers direction at a mid layer of V-JEPA 2); this
study works on the toy model, where Episode 1 measured both presence and use exactly.

## Why block 1

World models Episode 1 (`experiments/world-model-physics/`, 3 seeds) found velocity readable from block 1's output at
probe R² 0.88 (input baseline about 1.0) but an edit along that probe moved the forecast by only 0.12-0.14 of the
physical amount (random band about ±0.11). At blocks 2-3 the same edit moved it by 0.42-0.50. So block 1 is the site
where velocity is **present but barely used**. All training interventions act there.

## World, model, arms

- **Worlds and splits:** Episode 1's, same seeds, so the same episodes. Elastic world: train 20,000, val 2,000, test
  2,000 (kinetic energy 0.5-2.0), ood 1,000 (energy 2.5-3.5: faster balls). Gravity-and-drag world: train 20,000, val
  2,000, test 2,000 (g in [0, 2], drag in [0, 0.5]), ood_g 1,000 (g in [2.5, 3.5]), ood_drag 1,000 (drag 0.7-1.0).
- **Model and recipe:** Episode 1's 803,078-parameter GPT (4 blocks, d_model 128), 40 epochs, AdamW lr 1e-3, warmup
  200 then cosine, batch 128, clip 1.0, 6,280 steps. Same initial weights and the same batch order per seed in every arm.
- **Arms** (`uvel.py`):
  - `control`: next-frame loss only (Episode 1's recipe, retrained here so hardware and software match).
  - `probe`: + λ_aux · MSE(linear head on block 1's output, standardised true velocity), frames 1-62. The head trains
    with the model; its gradient reaches blocks 0-1 (deep supervision as in 2504.03861).
  - `ic` (interventional consistency): `probe`'s loss + λ_ic · IC. IC: per episode, pick one free-flight frame t ≥ 8;
    draw Δv ~ N(0, 0.25²) per coordinate; add the minimum-norm edit to block 1's output at frame t that changes the
    head's reading by exactly Δv (head weights detached); finish the pass; require the predicted next position to move
    by the simulator's counterfactual, `k · Δv` (k = DT elastic; k = (1 − e^{−γ DT})/γ with drag; gravity's pull is
    unchanged by the edit). Edits whose straight step would touch a wall or ball are dropped (about 5%). **Collision
    frames are never used in training.**
- **Registered weights:** λ_aux = 0.1, λ_ic = 1.0, unless the pilot rule below changes them.
- **Seeds:** elastic 2610, 2611, 2612; gravity 2620, 2621, 2622; pilot 2699 (validation split only).

## Pilot rule (once, before the main runs, validation split only)

Seed 2699, elastic world, full 40 epochs: control; probe with λ_aux ∈ {0.1, 1.0}; ic with λ_aux = 0.1 and λ_ic ∈
{0.3, 1.0}. For each arm, keep the **largest** weight whose validation one-step error is ≤ 1.25× the pilot control's (the
strongest test that still costs little forecasting). If neither passes, use the smaller one and say so. The choice is
written as amendment 1 before any registered run. Pilot numbers are reported as pilot, never pooled with the main runs.

## Measures (`evaluate.py`), all on the test split unless named

The ruler is the same for every arm: **ridge probes fitted after training** on 1,000 training episodes (Episode 1's
probe, alpha by GroupKFold), never the arm's own head.

1. **Readability:** velocity probe R² per block on 500 test episodes; and on the out-of-range split with the same probe.
2. **Steerability, free flight (registered primary):** Episode 1's velocity edit at block b, single coordinate c, ±dv,
   dv = 0.25, at frame t only, 1,000 free-flight frames (t ≥ 8). Expected change of the next position E = k · (W δ).
   Gain = (O · E)/(E · E) pooled over 12 edits; 1 = moves exactly as physics says. 95% interval: frame bootstrap
   (1,000). Null: 100 random directions of the same norm, 2.5-97.5 percentile band and z-score.
3. **Steerability, held out:**
   - (a) collision frames: the same edits on 1,000 frames with a collision before the next frame, E = the event-driven
     simulator's counterfactual (rerun the step from (x_t, v_t + W δ); the rerun from (x_t, v_t) must match the recorded
     next frame to 1e-6). Never trained on in any arm. Also the gain against the straight-line rule on the same frames.
   - (b) dv = 1.0 (4× the training edits' scale);
   - (c) the out-of-range split;
   - (d) blocks 0, 2 and 3 (not trained);
   - (e) donor interchange τ for ball 0's x-velocity (Episode 1), 2,000 pairs, random nulls.
4. **Forecast error:** one-step error (velocity units squared) on all frames and per kind (free, collision, just-hit);
   rollout error (mean ball distance) at 1, 8, 24 and 47 frames after 16 true frames.
5. **Extrapolation:** the same on the out-of-range split (elastic: faster balls; gravity world: g in [2.5, 3.5], and drag
   0.7-1.0), plus, in the gravity world, the behavioural g fitted from the model's own predictions (Episode 1's measure:
   mean fitted g ÷ mean true g on ood_g).
6. **Context:** residual-stream norm per block (an edit's size means little if training rescales the stream).
   Exploratory: steering along the arm's own trained head.

**Comparison:** for each measure, the arm's mean over 3 seeds against the control's mean, with every seed shown. With
3 seeds, the across-seed spread is reported as the min-max range; the per-model interval is the frame bootstrap. A
claim that an arm "raises" a measure needs all 3 of its seeds above the control's highest seed.

## Predictions (written before any registered run)

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P1 | Probe supervision raises readability at block 1 | velocity probe R², block 1, probe − control (mean) | ≥ +0.05, and all 3 probe seeds above every control seed | 80% |
| P2 | Probe supervision alone raises steerability (kickoff C5) | free-flight gain at block 1, probe ÷ control (means) | ≥ 2× | 35% |
| P3 | The IC loss installs use at the trained site (a positive control for the method) | free-flight gain at block 1, ic | ≥ 0.8 and ≥ 2× control | 80% |
| P4 | That use is the model's own velocity, not a bolt-on channel: it carries over to bounces it never trained on | collision-frame gain (simulator counterfactual) at block 1, ic ÷ control (means); every ic seed above its random band | ≥ 2× and all 3 above | 45% |
| P5 | Neither extra loss costs much forecasting | test one-step error (all frames), arm ÷ control (means) | ≤ 1.10 for both arms | 55% |
| P6 | Using velocity helps extrapolation to faster balls | ood one-step error (all frames), ic ÷ control (means) | ≤ 0.90 | 25% |
| P7 | ... and to stronger gravity | gravity world ood_g one-step error, ic ÷ control (means) | ≤ 0.90 | 25% |

## Design

Claim sentence: "Training a loss through block 1's velocity code raised the forecast's response to a velocity edit
there from __ to __ of the physical amount (3 seeds), carried over to bounces it never trained on at __, and changed
forecast error on faster balls by __%; probe supervision alone raised readability by __ and steerability by __×."

1. **Presence ≠ use.** Readability (R²) and use (edit gain against the physical counterfactual, donor swap) are
   measured separately for every arm. Edits are at in-distribution scale (dv = 0.25, about 0.4 of a coordinate's
   spread) and at 4× that.
2. **Floor and wobble.**
   - Shape-matched random control: 100 norm-matched random directions per block and measure.
   - Do-nothing baseline: the control arm (Episode 1's recipe); its numbers should match Episode 1's.
   - Cheap baselines: constant-velocity forecast; input-only probe (raw frames t−1, t).
   - Noise floor: frame bootstrap per model (n = 1,000 frames) and 3 seeds per arm, each shown.
   - Boring explanations and their checks:
     - "The IC arm steers only along the direction it was trained on, a bolt-on channel": fresh probes, collision
       frames (held out), other blocks, larger edits, donor swap, out-of-range split.
     - "Gains changed because training rescaled the residual stream, so the same edit is relatively bigger": residual
       norm per block, and random directions of the same norm on the same model.
     - "Any extra loss changes the model": the probe arm is the extra-loss control for IC; forecast error for all arms.
     - "Seeds learn different solutions": every seed reported.
     - "Training on the metric": the IC loss is the metric's own form at block 1, free frames. P3 is therefore a positive
       control, not a finding; the findings are P4 and the held-out rows.
3. **The ruler is a hypothesis.** Gain formula checked on known answers in code (O = E → 1, O = −E → −1). The
   simulator rerun must reproduce the recorded next frame to 1e-6 (asserted). **Ruler check:** the retrained control
   must reproduce Episode 1: block-1 R² within 0.04 of 0.88 and block-2 free gain within 0.10 of 0.48 (means). If not,
   stop and find the difference before reading any arm.
4. **Searched ≠ reported.** Tuning set: the pilot (seed 2699, validation split). Confirmation: seeds 2610-2612 and
   2620-2622 on the test and out-of-range splits, never used for any choice.
5. **Units of truth first.** Frames, edits, splits and the counterfactual are fixed by seed in code before any run;
   strict metric = gain against the simulator's counterfactual; loose metric beside it = cosine of mean effects.
6. **Test where it will be used.** The claim is about this model and world only; no claim transfers to video models
   without the optional arm below.

## Kill and stop criteria

- The ruler check above fails → stop, debug, record.
- The IC pilot gives block-1 free gain < 0.3 → check the loss for a bug; if, after one fix, it is still < 0.3, report IC
  as "did not train" and keep the probe arm.
- An arm's test one-step error > 2× control → report it as a failed arm; no tuning on test.
- Two cheap fixes in a row fail for non-bug reasons → stop and write up the null.

## Compute and budget

- One desktop computer (10 cores, 24 GB; its GPU through PyTorch's MPS backend, and its CPU) over SSH; fallback: this laptop with capped threads. $0.
- Optional V-JEPA 2 predictor arm only after gate G0 reports, only on rented GPUs: point estimate $5,
  cap $20. Not part of this pre-registration; it would get its own amendment.
- Time box: one day.

## Amendments

**Amendment 0 (2026-12-28, 06:41 UTC, before any registered run).** The control arm has no λ, so the pilot cannot
change it. To save wall time, the six registered control runs (elastic 2610-2612, gravity 2620-2622) start while the
pilot is still running, some on the computer's CPU (2-3 threads each) rather than its GPU. Their outputs are not read
until amendment 1 (the pilot's λ choice) is written. Device is recorded in every training log; the ruler check
(control reproduces Episode 1) covers a CPU-vs-GPU difference.

**Amendment 1 (2026-12-28, 07:23 UTC, before any registered probe or IC run; pilot steering results not yet read).**
The pilot rule, applied to the final validation one-step error (`val_next` in `results/train_base_*_s2699_pilot*.json`,
the same quantity the evaluator computes): control 6.111e-3; probe λ_aux 0.1: 7.430e-3 (1.22×, passes), λ_aux 1.0:
9.917e-3 (1.62×, fails); IC λ_ic 0.3: 7.669e-3 (1.255×, fails by 0.005), λ_ic 1.0: 9.287e-3 (1.52×, fails). So
**λ_aux = 0.1** and, since neither IC weight passed, the smaller one, **λ_ic = 0.3**. Both IC weights cost more
forecasting than the bar allowed; this is reported as a result. Also from here: every evaluation runs on the CPU (five
GPU evaluations at once made the computer swap; see the execution log), which changes no measure.


**Amendment 2 (2026-12-28, 07:27 UTC, before any registered probe or IC evaluation).** After reading one pilot evaluation
(IC, λ_ic 1.0, validation split, not a registered model), we added one **exploratory** measure on bounce frames: the
gain on the bounce-specific part of the counterfactual alone, (O · (E_sim − E_free)) / |E_sim − E_free|², where E_free is
the straight-line change k · (W δ). It separates "the forecast moves as if the ball flew straight" (0) from "it carries
what the bounce does to the change" (1). It is reported as exploratory and scores no prediction. Registered
evaluations that ran on the earlier code (controls 2610 and 2620) are re-run so every model has it.

**Amendment 3 (2026-12-28, 08:44 UTC, after reading seven of the nine elastic-world evaluations; analysis only, no
run changed).** The scale stated in amendment 2 was wrong. On the same kind of bounce frames, with no model, a forecast
that moves the edited ball in a straight line scores −0.50 on the bounce-part measure and one that follows the
simulator scores +0.50, not 0 and 1 (`bounce_reference.py`, `results/bounce_reference.json`). Because the measure and
the gain against the straight line are both linear in the forecast change, we report instead an exploratory split of
each model's bounce-frame response into a straight-line part a and a simulator-following part b (O ≈ a·E_free +
b·E_sim; `summarize.py`, `bounce_split`), with the check that 0.675·a + b reproduces the registered gain against the
simulator. It scores no prediction; P4 is scored as registered.

**Public-copy edit (2026-12-28, after the runs; no design change).** Hardware, account and tracker names in the compute
section and two amendments were reworded or moved into lab-only tags so the public copy names no company.

**Amendment 4 (2026-12-28, 10:00 UTC, after the registered study was published; before any run of the new arm). A
follow-up arm, registered here with its own predictions; it changes nothing above.** The note's recommendation: at a
bounce, the edit-trained model's response is mostly straight flight (0.66 straight + 0.17 bounce at block 1). Is that
because no training edit ever sat on a bounce (missing data), or because a block-1 edit cannot carry a bounce at this
loss weight (a limit of the method)?

- *Arm* `icb` (`uvel.py`): the `ic` arm, but in each batch half of the edits (where the episode has one) go on a frame
  with a contact next, in (t, t+1], the same kind of frame the bounce test uses, and their target is the simulator's own
  one-step counterfactual (`physics.simulate` rerun from the edited velocity, minus its rerun from the recorded one).
  Free-frame edits, λ_aux 0.1, λ_ic 0.3, edit size, schedule and batch order are unchanged. Elastic world, seeds 2610,
  2611, 2612, compared pair by pair with the registered `ic` and `control` runs of the same seeds. Checks run before
  training: on free frames the simulator target equals the `ic` target (largest difference 2e-15); a zero edit gives a
  zero target; on bounce frames it differs from the straight-line target by 62% of the edit, on average.
- *Evaluation*: `evaluate.py` unchanged (`--arm icb`); the bounce test now covers the kind of frame the arm trained on,
  but in held-out test episodes. Scored in `summarize_bounce.py` into `results/addendum_bounce.json`.
- *Predictions* (block 1, means of 3 seeds; confidence in brackets):
  - B1: the gain on bounce frames is at least 0.80 (`ic` 0.617) and above `ic` on all three seeds. [60%]
  - B2: the bounce-following part of the split (amendment 3) is at least 0.50 (`ic` 0.17). [55%]
  - B3: the free-flight gain stays at least 0.80 (`ic` 0.878). [75%]
  - B4: test one-step forecast error is no higher than `ic`'s (ratio to `ic` at most 1.00). [45%]
- *Reading*: B1 and B2 both hit means the straight-line habit was missing data. If they miss while the training IC loss
  on bounce edits (`train_ic_bounce`) stays well above the loss on free edits (`train_ic_free`) at the end, it is a
  limit of the method at this weight; if they miss with the two losses close, the model learned bounces on training
  edits that do not carry to test episodes.
- *Compute*: the same desktop as the registered runs if its load allows, else the laptop. $0.
