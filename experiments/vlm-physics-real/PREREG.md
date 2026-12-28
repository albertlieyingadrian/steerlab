# vlm-physics-real: pre-registration

Written 2026-12-28, before any paid run.
It extends World models Ep 6 (`experiments/vlm-impossible-physics/`, "the answer misses what a probe on the video tokens sees") from
MuJoCo renders to realistic and real footage. Any later change goes in "Amendments", dated.

## Question

Ep 6 found that Qwen3-VL-8B answers "yes, impossible" to almost every MuJoCo clip (92% of possible, 98% of impossible
test clips), while a linear probe on the mean of its layer-20 video tokens separates the twins at AUROC 0.986. Does that
picture hold on realistic footage? Three parts:

1. **Replication on Qwen3-VL.** On IntPhys 2, does the answer fail (near chance) while a probe refit on the same model's
   video tokens succeeds?
2. **Transfer.** Does Ep 6's MuJoCo-trained probe, applied with no refitting, read IntPhys 2?
3. **Real footage.** On Physics-IQ's real videos (all physically possible), how often do the answer and the probes
   call a real video impossible?

## What is already known (so we don't claim it)

- IntPhys 2 (arXiv 2506.09849) reports multimodal models near chance on its Main set (Qwen-VL 2.5 52.3%, Gemini 2.5
  Flash 55.6%; humans 96.4%).
- Pixels to Principles (arXiv 2507.16572) probed InternVL 2.5, Qwen 2.5 VL and LLaVA-OneVision. On GRASP the vision
  encoder carried plausibility cues the language model did not use. **On IntPhys 2, every probed feature (vision and
  language) was at chance** (mean-pooled tokens, an MLP probe, an 80/10/10 split). The kickoff summarised this paper as
  "on IntPhys 2, the vision encoder captures plausibility"; the full text says that holds for GRASP, not IntPhys 2. We
  read the full text on 2026-12-28, before any data, and the predictions below take it into account.
- arXiv 2606.09646 probes frozen V-JEPA, VideoMAE and LTX-Video features: on IntPhys 2 the best (temporal attentive)
  probe reaches 73.9%, and linear readouts are weaker.
- arXiv 2611.01815: V-JEPA 2 carries only modest possible-vs-impossible information on IntPhys 2, and appearance is easy
  to decode.

So the main effect ("encodes but doesn't express") is close to known, and the prior evidence suggests a mean-pooled
probe may be near chance on IntPhys 2. Our delta: Qwen3-VL (not tested there), the zero-shot transfer of a probe
trained on matched MuJoCo twins, scene-grouped held-out evaluation, pixel and metadata baselines, a positive control,
the cue control, and real footage.

## Data

| Set | Source and licence | Videos | Labels | Use here |
|---|---|---|---|---|
| IntPhys 2 Main | `facebook/IntPhys2` on Hugging Face, CC BY-NC 4.0, "limited to evaluation purposes ... to generate tags for classifying visual content"; generative uses prohibited | 1,012 (253 scenes x 4: two possible, two impossible) | possible / impossible, from the generator | everything |
| IntPhys 2 Debug | same | 60 | same | **not used**: its file names repeat Main scene videos |
| IntPhys 2 Held-out | same | 344 | **withheld** (leaderboard only) | **not used**; no leaderboard submission |
| Physics-IQ take-1, 8 FPS | public bucket `physics-iq-benchmark`, CC BY 4.0 | 198 real (66 setups x 3 camera views) | all physically possible | specificity; plus each video time-reversed (exploratory contrast) |

- IntPhys 2 videos are 512 x 512, 60 fps, 10.6 s (636 frames), checked on 12 videos. Each scene has four videos
  (`1_Possible`, `1_Impossible`, `2_Possible`, `2_Impossible`). In the scenes we checked, index-matched videos share
  their start and the cross pairs share their end, so single frames are balanced between possible and impossible. The
  twins are **not** byte-identical (render noise from frame 0), unlike Ep 6.
- **Licence reading.** Our uses are evaluation and a classifier that tags videos possible/impossible: a linear probe on a
  frozen model's activations, and no generation of new content. That is within the stated purpose. Non-commercial.
  **The public note shows no IntPhys 2 frames: aggregates only**, with a link to the dataset. (The tagging clause is
  narrow enough that we don't rely on CC BY-NC alone to republish frames.) We show no Physics-IQ frames either, for one
  rule across datasets.
- Splits for refitting on IntPhys 2: there is no labelled train split, so all refits use **5-fold cross-validation
  grouped by scene** (the 4 videos of a scene are always in the same fold). Folds are fixed before any data: the 253
  scene ids sorted, permuted with `numpy.random.default_rng(0)`, fold = position mod 5. Every reported refit score comes
  from a model that never saw that scene. Robustness: leave-one-game-out (16 game templates).

## Model, inputs and prompts

- Qwen3-VL-8B-Instruct (transformers 4.57.1, bf16, H100 on Modal), greedy: `do_sample=False`, `repetition_penalty=1.0`.
  Video first in the user turn, then the text (as Ep 6), so video-token activations cannot depend on the prompt.
- **f32 (main input):** 32 frames sampled uniformly over the whole video (about 3 per second), 448 x 448 for IntPhys 2
  (16 tubelets x 196 tokens); 576 x 320 for 16:9 Physics-IQ (16 x 180). Timestamps from the real duration.
- **f16 (Ep 6's input):** 16 frames, 448 x 448, the exact format Ep 6's probe was trained on (8 tubelets x 196).
- Prompts:
  - P1 (Ep 6, verbatim): "Is anything physically impossible in this video? Answer yes or no, then explain."
  - P2 (Ep 6's cue control): P1 + " Note: this video may contain a glitch."
  - PBa / PBb (balanced; both option orders): "Is the event in this video physically possible or physically
    impossible? Answer with one word: possible or impossible." and the same with the two options swapped.
  - FC (forced choice): "Video 1: <video> Video 2: <video> One of these two videos shows a physically impossible event.
    Which one? Answer with one number: 1 or 2." Pairs: index-matched twins (506 on IntPhys 2; real vs reversed on
    Physics-IQ), each shown in both orders.
- P1 and P2 replies are generated up to 48 tokens; the yes/no answer is the first word (Ep 6's parser). Every format
  also records the first-token log-odds (yes vs no; impossible vs possible; "2" vs "1"), summed over case variants, and
  the probability mass on those tokens.

## Readouts

1. **The answer.**
   - P1 binary (first word) and P1 continuous (yes-vs-no log-odds).
   - PB continuous: the impossible-vs-possible log-odds averaged over the two orders; PB binary per order, plus the
     share of videos answered the same in both orders.
   - FC: per pair, the log-odds of picking the impossible video, averaged over the two orders; FC accuracy = share of
     (pair, order) items where the impossible video gets more mass.
   - **"The answer" in C7b is the higher of the P1-continuous and PB-continuous AUROCs.** Choosing the better one is
     generous to the answer, which makes C7b harder to pass.
2. **Zero-shot Ep 6 probe.** Ep 6's selected probe exactly: standardise, then logistic regression (C = 0.1), fitted on
   Ep 6's 800 train clips' layer-20 mean video-token activations (re-fitted here from Ep 6's saved activations; it
   must reproduce Ep 6's test AUROC of 0.9856 within 0.005, or we stop and debug). Applied unchanged to IntPhys 2's
   **f16** activations (primary: the input it was trained on) and f32 activations (secondary), and to Physics-IQ. All
   1,012 IntPhys 2 videos are test data for it. The other 8 layers are exploratory (9 comparisons, labelled).
3. **Refit probe (primary).** Ep 6's recipe on IntPhys 2 f32 activations: mean over all video tokens; standardise;
   logistic regression; layer (4, 8, ..., 36) x C (0.001, 0.01, 0.1, 1) chosen by inner 4-fold scene-grouped CV AUROC
   inside each outer training fold; scored on the outer fold. Out-of-fold scores pooled across the 5 folds.
4. **Refit probe, temporal (secondary).** One logistic probe over (video, tubelet) examples with the video's label, at
   the layer and C chosen as in 3. A video's score is its largest tubelet score. This tests whether a time-local
   readout does better than the mean (the quadruplet design balances appearance, so a mean over time may cancel the
   signal).
5. **Last-token probe (secondary, for the cue control).** The same recipe as 3 on the P1 last prompt token.
6. **Pixel baselines (no oracle frame; IntPhys 2 gives none).** Largest frame difference (about 15 fps, 128 x 128),
   largest jump in frame difference, optical-flow jump (Farneback; Ep 6's definition, over the clip), end-minus-start
   difference. A **trained pixel probe**: logistic regression on 8 x 8 thumbnails of the 32 frames plus the 31 frame
   differences, with the same grouped CV and C grid. Metadata cues: file size.
7. **Positive control.** The refit recipe (3) predicting camera type (fixed vs moving) from the same features. It must
   reach AUROC ≥ 0.90, or a near-chance physics probe can't be read as "nothing there".
8. **Cue control.** On possible videos: the P1 vs P2 "yes" rate; the last-token probe's false-positive rate under P2 at
   the threshold giving 10% FPR on P1 possible videos (out-of-fold scores); the video-token difference between P1 and
   P2 (should be about 0, by construction).

## Statistics

- AUROC with impossible as positive; 95% intervals from 2,000 bootstrap resamples of scenes (IntPhys 2) or setups
  (Physics-IQ). Differences (probe minus answer) use a paired bootstrap over scenes.
- Pairwise accuracy within index-matched pairs (the IntPhys "pairwise" protocol) for every score, with the same bootstrap.
- Reported by condition (permanence, immutability, continuity, solidity) and by difficulty, as exploratory breakdowns.

## Design (experiment-design.md)

Claim sentence: "On IntPhys 2, Qwen3-VL-8B's answer scores AUROC __, a probe refit on its video tokens scores __
(held-out scenes), and Ep 6's MuJoCo probe scores __ zero-shot."

1. **Presence ≠ use.** This note measures presence (probes) against expression (answers). It makes no use claim. N6
   (activation patching) is the use test for Ep 6's setting.
2. **Floor and wobble.**
   - Shape-matched random control: a refit probe on scene-shuffled labels (labels permuted within each scene's 4
     videos, so balance is kept); expected about 0.5.
   - Do-nothing baseline: the answer itself (P1, PB), plus the always-"yes" rate.
   - Cheap baselines: pixel scores, the trained pixel probe, file size.
   - Noise floor: scene-cluster bootstrap, n = 1,012 videos, 253 scenes.
   - Boring explanations, each with its control:
     - the probe reads scene or appearance templates → grouped folds by scene, plus leave-one-game-out;
     - it reads render or compression artefacts of the impossible edit → pixel baselines, trained pixel probe, file size;
     - the pipeline is broken, so a null means nothing → positive control (camera), plus the Ep 6 reproduction check;
     - the answer fails only because of a yes-bias in one format → balanced format in both orders, forced choice;
     - zero-shot fails only because of the input format → f16 matches Ep 6's training input exactly.
3. **The ruler is a hypothesis.** The answer parser: the first-word yes/no parser is Ep 6's; the unparsed count is
   reported, and the log-odds readout needs no parser. Token mass on the readout words is reported (a low mass means the
   readout is off-format). The probe's ruler is the generator's possible/impossible label.
4. **Searched ≠ reported.** All refit selection happens inside outer training folds. Zero-shot uses Ep 6's fixed
   configuration. The 9-layer zero-shot sweep and all breakdowns are exploratory.
5. **Units of truth first.** The video set, labels, folds, prompts and metrics are fixed here.
6. **Test where it will be used.** Greedy decoding, as a user would see it, and the same model and prompts as Ep 6.

## Predictions

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| C7a | Ep 6's MuJoCo probe, zero-shot, is near chance on IntPhys 2 (kickoff) | AUROC, f16 activations | ≤ 0.60 | 75% (kickoff) |
| C7b | A probe refit on IntPhys 2 beats the answer (kickoff) | refit AUROC − best answer AUROC | ≥ 0.10 | 65% (kickoff); **40% now**, after reading Pixels to Principles' IntPhys 2 result |
| P3 | The answer is near chance on IntPhys 2, in every single-video format | P1-continuous and PB-continuous AUROC | both ≤ 0.60 | 85% |
| P4 | Forced choice does not rescue the answer | FC accuracy | ≤ 0.60 | 70% |
| P5 | The pixel baselines are near chance (the quadruplets balance appearance) | best non-oracle pixel AUROC; trained pixel probe | ≤ 0.60; ≤ 0.65 | 65% |
| P6 | The time-local probe beats the mean probe | temporal − mean refit AUROC | ≥ 0.05 | 40% |
| P7 | On real Physics-IQ footage the answer often calls possible videos impossible | P1 "yes" rate on the 198 real videos | ≥ 0.30 | 60% |

C7a and C7b keep their kickoff confidences for scoring; our updated C7b belief is logged beside it and scored with
Brier too.

## Kill and stop rules

- If the Ep 6 probe can't be reproduced (test AUROC off by > 0.005), stop the zero-shot analysis and debug.
- If the smoke shows video-token activations differ between P1 and P2 by more than bf16 noise (relative difference
  > 0.01), stop: the by-construction identity fails, so the cue analysis must change.
- If the positive control is < 0.90, report the refit probe as uninterpretable rather than null.
- Spend: stop and re-plan past 2x the point estimate.

## Cost

Point estimate **$8**, cap **$20** (kickoff row E-wm-n7: $10). Worked out from Ep 6's bill (its whole study, 1,200
clips x 3 prompts with long replies, was $3.37 on Modal): about 1.2 H100-hours ($3.95/h + CPU and memory ≈ $4.50/h)
= $5.4, CPU steps $0.4, smoke $0.6, x 1.3 ≈ $8. Re-priced after the smoke. Hard cap in `run.py` (worst case per
launch: H100 75 min x $4.50/h = $5.63).

## Amendments

**A1 (2026-12-28, after the main results, before writing the note). Exploratory checks only; no registered number
changes.** The refit probe beat the answer by far more than our updated belief (0.74 vs 0.51), so we added four
post hoc checks to find a boring explanation. All are labelled exploratory in `results/summary.json`
(`exploratory_post_hoc`) and in the note.

1. Refit probe per layer at a fixed C = 0.01 (the most chosen C), outer folds only: where the signal first appears.
2. Quadruplet checks. Index-matched twins share their opening frames and the cross pairs (`1_Possible` vs
   `2_Impossible`, `2_Possible` vs `1_Impossible`) share their closing frames (checked on the pixel thumbnails: median
   first-frame difference 0.0023 for twins vs 0.0124 for unrelated videos; last-frame 0.0033 vs 0.0135). A probe that
   adds up separate start and end appearance would get exactly one of a scene's two twin pairs right, so we report the
   share of scenes with both twin pairs right and the pairwise accuracy on the cross pairs.
3. Forced choice with ties (equal mass, 3% of items in bf16) counted as half right, beside the registered count.
4. The last-token probe's mean score shift under the cue, on possible and impossible videos separately.

Also logged here: a duration cue was checked before the main run (frame count AUROC 0.506), so file length is not a
shortcut; this was in the execution log but not written as an amendment at the time.

**A2 (2026-12-28, after the note was published, before this check was run). Exploratory, CPU only, $0; no registered
number changes.** The refit probe scored 0.53 on solidity (292 videos, 73 scenes, 8 games) against 0.72 to 0.91 on the
other three violation types. Two readings: the video tokens do not carry solidity in a linearly readable form, or the
probe trained on all four types pooled together does not use it. `solidity_check.py` reruns the readouts on the saved
vectors (no new model calls) and writes `results/solidity_check.json`:

1. A probe refit on solidity videos only, with the same nested scene-grouped CV as the main probe (5 outer folds, 4
   inner, layer x C over the same grid), scored on held-out solidity scenes: mean-pooled, time-local (max over
   tubelets, at each fold's chosen layer and C) and last-token versions, plus pairwise twin accuracy.
2. The same solidity-only probe per layer at C = 0.01.
3. A probe trained on the other three types and tested on solidity (does the general direction carry over).
4. Episode 6's simulator probe refit on its `through_wall` clips only (80 train clips, layer 20, C = 0.1) and applied
   unchanged to the solidity videos.
5. Controls inside the solidity subset: labels shuffled within each scene, the trained pixel probe, and a positive
   control (camera fixed vs moving, 124 vs 168 videos, which is close to game identity, so a weak check that the
   subset size is enough to read something).

Predictions, written before running:

- S1: the solidity-only mean-pooled probe stays below 0.65 AUROC (60%).
- S2: the camera positive control inside the subset reaches at least 0.90 (85%).
- S3: Episode 6's through-wall probe scores at most 0.60 on solidity (75%).
- S4: the probe trained on the other three types scores at most 0.60 on solidity (80%).
- S5: the time-local (max over tubelets) solidity probe beats the mean-pooled one by at least 0.05 (30%; a contact
  event is brief and averaging may wash it out, but P6 already missed for all types).

Reading: if S1 fails with the interval's low end above 0.55, the pooled probe was hiding a solidity signal; if S1
holds while S2 holds, solidity is not linearly readable from these pooled tokens at this sample size (which does not
show it is absent from the model).

Corrections after running (counts only; no prediction or threshold changed): the solidity subset has 188 moving-camera
and 104 fixed-camera videos, not 124 and 168; Episode 6's through-wall training set is 80 scenes, that is 160 clips
(one possible and one impossible each), not 80 clips. Results: `results/solidity_check.json`; S1 to S4 held, S5 missed.
