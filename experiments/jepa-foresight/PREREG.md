# jepa-foresight: pre-registration

Written 2026-12-19, before any clip was shown to a model. Changes go in "Amendments", dated.

## Question

V-JEPA 2 learns by filling in hidden parts of videos in its own feature space. A robot that uses such a model as its picture of the world
would like a warning *before* a glass is knocked over. Shown only the seconds before an accident, does the model's own prediction of the next
half second contain the accident? Or is the model only surprised once it has happened?

## Clips

`worlds.py`: MuJoCo, real physics, 32 frames at 15 a second, 256 x 256. Two kinds, always in pairs that share their first picture exactly:

- **glass**: a ball rolls into a standing glass, or the same speed in a slightly different direction and it goes past (gap 2 to 12 cm).
- **edge**: a ball rolls off the table's end, or a softer push and friction stops it before the edge.

The accident is first visible in frame 17 to 23. Colours, positions, friction, camera and direction vary. 300 training pairs and 100 test pairs per kind.

## Model and readings

V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`), frozen: encoder plus its own predictor. Time goes in steps of two frames (0.13 s).
The accident falls in step w. The model sees a separate clip that ends 0, 2 or 4 whole steps before step w, so no later picture can leak in, and
its predictor fills in the steps up to w+3. The four steps w..w+3 are pooled over patches (mean or max) and joined.

| name | trained on | tested on |
|---|---|---|
| seen | encoder, true future | encoder, true future (upper limit) |
| imagined | encoder, true future | the model's prediction |
| frozen | encoder, true future | encoder, clip whose last picture is repeated |
| prediction, retrained | the model's prediction | the model's prediction |
| context | encoder, last four steps before the cut | the same |
| context, random weights | same network, untrained | the same |
| pixels | 16 x 16 grey pictures of the last four steps | the same |
| physics rule | nothing: true ball and glass positions before the cut, constant slowing down | the same |

Probe: logistic regression on z-scored features, pooling and strength by 5-fold cross-validation over training pairs, both kinds pooled.
**Surprise**: mean absolute difference between prediction and encoder, over patches and steps.

**Score**: in what share of the 200 test pairs does the accident clip get the higher value? Chance is 50%. Intervals: bootstrap over pairs.

## Predictions

1. Seen is at least 90%. If not, the readout is too weak and 2 and 3 are not interpreted.
2. The prediction contains the accident: imagined at the shortest cut is at least 65%, interval above 50%, and at least 5 points above frozen.
3. The predictor adds nothing the context did not already say: prediction, retrained is at most 5 points above context at every cut.
4. Surprise is an alarm and not a forecast: over steps w..w+3 (shortest cut) it is higher in the accident clip in at least 80% of pairs; over the four steps
   *before* the accident (longest cut) in less than 60%.

## Cost

Estimate $2 (one L40S for about 45 minutes, from vjepa-physics-features), cap $8.

## Amendments

- **A1 (2026-12-19, after a 10-pair smoke test on clips outside both sets, before the run).** V-JEPA 2 is trained to predict features after a layer
  normalisation that the released encoder leaves out. Without it the prediction missed by more than 2.0 on a scale where a frozen picture missed
  by 1.6. All encoder features are now normalised the same way; a prediction then matches its own clip (similarity 0.35) and not others (-0.03). It is
  still further off than a frozen picture, because most of a scene stands still. Added one sanity check, the task the model was trained on: fill an 8 x 8 hole.
  Nothing about accident or safe clips was looked at.
- **A2 (same day, before the run).** The predictor has two trained mask tokens, for small and large gaps. Main results use the library's default, the one for
  large gaps; the other is recorded as a robustness check. On two smoke clips filled-in patches matched the truth with cosine 0.59 to 0.68.

## After the results

- **A3 (2026-12-19, after the main results).** Two problems found in the results, and two checks added; all four are exploratory.
  (a) The encoder looks at a whole clip at once, so its features for a moment *before* the accident already contain the accident. "Surprise before" in prediction 4 is
  therefore contaminated. It is measured again against features of the pictures up to that moment only.
  (b) In "edge" pairs the ball that falls is simply further along, so these pairs are easy. Results are shown per kind, next to a rule that only uses
  where the ball is in the last picture.
  (c) A readout can fail because predictions look different from real features. Without any readout: is a prediction closer to its own future than to its twin's?
  (d) The readout fitted on "glass" pairs only.

## Amendment A4 (2026-12-28, mask-token correction; written before any rerun number was read)

- **What was wrong.** A2 said the predictor has "two trained mask tokens, for small and large gaps" and put the main
  results on the library's default, token 1. That was a misreading: the checkpoint has 10 mask tokens, only token 0 is
  trained (norm 0.769), and tokens 1-9 are all zeros (found by `vjepa-steer-gate`, `results/mask_tokens.json`). So
  predictions 2-4, the hole-filling check and the whole A3 follow-up (leak-free surprise, own-vs-twin match) asked the
  predictor with an untrained, all-zero query. The token-0 numbers reported as "small-gap token" were the trained ones.
- **What is rerun.** The clips were not kept, so all 800 pairs are made again with `worlds.py` (same seeds; MuJoCo
  3.17.0 on the laptop). `features.py run` on all four parts (unchanged except a token-0 hole check, `hole_small`), and
  `follow_up` once with token 1 and once with token 0. The analysis scores predictions 2-4 and the A3 checks with token
  0 as the main reading (`analyse.py`/`follow_up.py` with `JF_TOKEN=0`); the token-1 numbers stay as the record.
- **Parity check.** Token 1 on the remade clips must reproduce the published token-1 numbers (`results/summary.json`,
  `results/follow_up.json`) within 1 point; if not, the remade clips differ and both tokens are reported from the rerun.
- **Not changed.** The random-weights twin: all 10 of its mask tokens are zero, so token 0 equals token 1 there.
- **Predictions (token 0, shortest cut unless said), with probabilities:**

| # | Prediction | p |
|---|---|---|
| D1 | Parity: token 1 reproduces the published imagined/0, retrained/0 and surprise-after numbers within 1 point | 0.80 |
| D2 | Prediction 3 fails with token 0: retrained is more than 5 points above context at one cut or more | 0.70 |
| D3 | Prediction 2 holds with token 0 (imagined ≥ 65%, interval above 50%, ≥ 5 points above frozen) | 0.40 |
| D4 | Prediction 4 holds with token 0 | 0.30 |
| D5 | In accident clips the token-0 prediction is closer to its own future than to the safe twin's in more than 22% of pairs (token 1: 12%) | 0.60 |

- **Cost.** Inside the mask-token correction's estimate ($3.10 for Ep 5, Ep 9 and Ep 10; Ep 9's share $1.70) and its
  $7 hard cap; `features.py` refuses a launch whose worst case (calls × 15 min × L40S × 1.3) passes $3.50.
