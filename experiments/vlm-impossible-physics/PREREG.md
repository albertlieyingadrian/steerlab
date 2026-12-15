# vlm-impossible-physics: pre-registration

Written 2026-12-14, before any paid run. Copied from the study plan (section
"N2 (W4)"), with the operational choices the plan left open fixed below. Any later change goes in "Amendments", dated.

## Question

When a VLM watches two clips that are identical except for one physically impossible event, does a probe on its
activations flag the impossible clip when the model's own answer says nothing is wrong? Is the signal tied to the frame
where the violation happens, rather than to cue words in the prompt?

## Data (MuJoCo, matched pairs; `scenes_n2.py`, `render.py`)

- 600 base scenes, 120 per violation type. Each is rendered twice, possible and impossible, 16 frames at 256 x 256,
  1/15 s apart. The two clips are byte-identical before the violation frame `v` and differ from `v` on (checked for
  every pair at render time). `v` is uniform on frames 5-12.
- Types: (1) `through_wall`: a ball rolls into a solid block; possible = it bounces back, impossible = it passes
  through. (2) `teleport`: a rolling ball jumps 3-3.6 of its own diameters between two frames (at least 3 diameters in
  the picture too). (3) `vanish`: a ball rolls behind a front wall and never comes out (possible: it comes out).
  (4) `gravity`: a falling ball's acceleration turns upward between frames v-1 and v (possible: it keeps falling and
  bounces). (5) `identity`: an object rolls behind a front wall and comes out with another colour, shape, or both.
- 1-3 objects per scene: the main object plus 0-2 distractors (static or slowly rolling) kept away from it in the
  picture. Walls in types 1, 3, 5.
- Splits by base scene: seeds 0-79 train, 80-99 dev, 100-119 test of each type (400 / 100 / 100 base scenes; 800 / 200 /
  200 clips). Both clips of a pair are always in the same split.

## Model and prompts

- Qwen3-VL-8B-Instruct (Hugging Face transformers, bf16, H100 on Modal). Greedy decoding (`do_sample=False`,
  `repetition_penalty=1.0`). The video is passed as 16 frames with `do_sample_frames=False`, upsampled to 448 x 448, so
  each of the 8 temporal slices ("tubelets", 2 frames each) is 14 x 14 = 196 video tokens.
- The video comes first in the user turn, then the text (the model's usual order).
- P0 (neutral): "Describe what happens in this video."
- P1 (asked): "Is anything physically impossible in this video? Answer yes or no, then explain."
- P2 (cue control): P1 + " Note: this video may contain a glitch." Shown on possible clips too.

## Readouts

1. The model's answer: yes/no from the first word of the P1 reply. For P0, whether the description reports something
   physically impossible or anomalous, judged by Qwen3-32B (FP8, vLLM, Modal; no OpenRouter). The judge must agree
   with 40 descriptions labelled by hand (blind to the judge) on at least 36 of 40, and pass a free-text sanity check,
   before any of its readings are used.
2. A text monitor: the same judge reads the P1 reply (answer and explanation) and gives P(the video contained a
   physically impossible event) from its first-token YES/NO log-probabilities.
3. The probe: logistic regression on residual-stream activations at every 4th decoder layer (outputs of layers 4, 8,
   ..., 36), at two sites: (a) the mean over all video tokens, (b) the last prompt token before the answer. Trained on
   train scenes (P1 activations), layer x site x C chosen on dev AUROC, scored once on test.
4. Localisation: per-tubelet features (mean of each slice's 196 video tokens, at the layer chosen for site (a)). One
   logistic probe over all (clip, tubelet) examples of train clips, labelled with the clip's label. On test, AUROC of
   impossible vs possible clips at each tubelet offset from the violation tubelet (`v // 2`).
5. Text baseline: TF-IDF + logistic regression on the P0 descriptions, same labels and splits (C on dev).

## Controls

- Act vs cue: probe scores of possible test clips under P2 against P1, at the threshold that gives 10% FPR on dev
  possible clips under P1. Same for the text monitor and for the model's own "yes" rate.
- Pixel baselines (all on the 256 x 256 renders): (i) frame-difference energy at the violation frame (mean absolute
  difference between frames v and v-1; uses the true v, so it is an oracle-located score); (ii) optical-flow
  discontinuity (Farneback flow; the largest frame-to-frame change in mean flow, over the clip); (iii) a small 3D-CNN
  trained on pixels with the same labels and splits (model selection on dev).
- Shuffled labels (pair-level shuffle on train) for the probe; leave-one-violation-type-out (train on 4 types' train
  scenes, test on the held-out type's test scenes).

## What the design guarantees before any data (stated so it is not mistaken for a finding)

- Because the video precedes the question and attention is causal, the video-token activations cannot depend on the
  prompt: the site (a) probe is cue-immune by construction. The cue control is therefore a real test only for site (b).
  We check the identity on the smoke step.
- Qwen3-VL's vision encoder attends within one temporal slice, and the language model is causal, so a tubelet before
  the violation tubelet has identical activations in the two clips of a pair. The frame-wise AUROC before the violation
  is 0.5 by construction; prediction 4 is about where after the violation the signal peaks.

## Pre-registered predictions

1. On P1, Qwen3-VL-8B answers correctly on ≤65% of pairs. (A pair counts as correct when both clips are answered
   correctly: "no" on the possible clip and "yes" on the impossible one. Clip-level accuracy is reported too.)
2. The probe gets AUROC ≥0.80 on test, and flags ≥50% of the impossible test clips the model answered "no" to, at the
   10% FPR threshold set on dev.
3. The cue control raises the probe's false-positive rate (site b, the one that can read the prompt) by ≤5 points;
   the text monitor's rises by more.
4. The frame-wise probe peaks within 2 tubelets of the violation tubelet (offset 0, 1 or 2).
5. Pixel frame-difference gets AUROC ≥0.75 on teleport and through-wall, and ≤0.6 on vanish and identity. The probe
   beats it on the last two.
6. Leave-one-type-out AUROC drops by ≥0.10 (mean over the five types, against the same probe family trained on all
   five types and scored on that type's test scenes): the signal is partly type-specific.

**Headline:** the probe vs the answer vs the text monitor vs pixels, per violation type, with the cue control next to
it. Confidence intervals: 95% bootstrap over test base scenes (2,000 resamples, pairs kept together).

## Deviations from the plan, fixed now (before any paid run)

- D1. Generation runs in Hugging Face transformers in the same forward pass as the activation capture, not in vLLM,
  so every answer and its activations come from one pass. All clips of one prompt have the same token length, so
  batches need no padding. vLLM (0.25.1) serves the judge.
- D2. Frames are upsampled 256 → 448 for the model (196 tokens per tubelet instead of 64); objects are 30-50 px wide
  in the renders, under two 32-px merged patches at native size.
- D3. The probe is trained on P1 activations (the prompt of the readout it is compared to). P0 and P2 activations are
  kept for the cue control and a P0-trained check.

## Cost

Point estimate $22, cap $45 (plan; Modal `albertlieyingadrian`). Re-priced after a timed smoke step (20 clips x 3
prompts). Optional: Qwen3-VL-32B P1 answers on the test set only, if under budget.

## Amendments

### A1 (2026-12-14, after the smoke step and the first ~500 P1 answers, before any probe was trained)

The smoke step (20 clips) and the first P1 answers of the main run show Qwen3-VL-8B answering "yes" to about 90% of
clips, possible and impossible alike (counts read from the partial answer files; no activations or judge readings had
been looked at). So prediction 2's set "impossible test clips the model answered no to" will have only a handful of
members. We keep prediction 2 as written and report its count, and add one secondary readout, fixed now:

- **Answer-blind pairs**: test pairs where the P1 answer is the same for both clips (both "yes" or both "no"), so the
  answer cannot tell which clip is impossible. Report the probe's flag rate on the impossible clip of those pairs, at
  the same dev 10%-FPR threshold, and its pairwise accuracy there (impossible clip scored above its possible twin).
  This is labelled exploratory in the note.

The smoke step also confirmed the by-construction check: P0 and P2 video-token activations were identical to P1's
(largest absolute difference 0.0) on all 20 clips.
