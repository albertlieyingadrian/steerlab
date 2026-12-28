# jepa-critic: pre-registration

Written 2026-12-19, before any clip was scored. Changes go in "Amendments", dated.

## Question

V-JEPA 2 guesses the next moments of a video in its own feature space. "Surprise" is how far that guess is from what really comes next. Can surprise,
with no labels at all, tell which AI-generated videos break physics? And with 194 human labels, is a small judge on V-JEPA 2's features better than the same judge on a
vision-language model's features?

## Clips

| set | what | labels |
|---|---|---|
| matched pairs | 600 MuJoCo pairs from `vlm-impossible-physics` (5 kinds of violation, 120 each; 16 frames at 15 a second; twins identical until the violation) | exact |
| generated | the 600 VideoPhy-2 videos of `physics-judge` (6 generators x 100; dev 194, test 406, no prompt in both) | three annotators' mean physics rating, 1 to 5; violation = below 4 |
| broken on purpose | the 25 clean source videos of `physics-judge`; second half frozen, second half shuffled, whole clip reversed | by construction |

Generated videos are sampled at 8 frames a second for up to 6 seconds, squashed to 256 x 256. Matched pairs keep all 16 frames.

## Surprise

V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`), encoder and its own predictor. At every second frame: the model sees up to 8 frames before it (at least 4, encoded alone, so nothing
later leaks in) and predicts the next 4. Surprise = mean absolute difference to the encoder's layer-normalised features of those 4 frames (encoded together with the context).
**Primary score: the largest surprise in the clip**, mask token for large gaps (the library's default). No labels are used to choose it.

Recorded too: the mean over the clip; a longer window (16 frames seen, 8 predicted); the other mask token; only the 5% worst patches; surprise divided by the error of a
frozen last frame; targets encoded without later frames. **Tuned surprise** = the best of these on dev AUROC, and is labelled as using dev labels.

## Comparisons

- From `physics-judge`, unchanged: rules-prompted Opus (0.771 test AUROC), AutoEval, WorldModelBench's judge, optical-flow heuristics, mean motion.
- The same network with random weights.
- **Heads** (logistic regression, z-scored, strength and pooling or layer by 5-fold cross-validation grouped by prompt, dev labels only): V-JEPA 2 encoder features of the whole clip;
  Qwen3-VL-8B video-token means (layers 12 to 32) on the same frames; random-weight V-JEPA features; generator name only (does a judge just learn who made the clip?).
- Qwen3-VL-8B's own answer, P(no) to "does this video follow physical common sense?".

Metrics: matched pairs, share of pairs where the impossible twin scores higher (ties half), bootstrap over pairs. Generated videos, test AUROC, bootstrap over prompts, 2,000 draws, paired differences.
Also AUROC within a generator, averaged over the six. Generator ranking by mean score, with bootstrap rank intervals, against the human ranking.

## Predictions

1. Surprise works on matched pairs: the impossible twin scores higher in at least 75%, interval above 50%.
2. It mostly fails on generated video: test AUROC below 0.60.
3. It tracks motion: rank correlation with mean optical flow at least 0.5 on test, and its AUROC is not significantly above that of motion alone.
4. The V-JEPA 2 head reaches at least 0.65 and stays significantly below Opus.
5. The V-JEPA 2 head and the Qwen3-VL head are level (interval of the difference contains 0).
6. The ranking flips with the judge: surprise's generator ranking correlates below 0.5 with the human one, Opus's at least 0.8.

## Not in this run

An expert panel: 120 test clips (20 per generator), rated blind by one person on a local page (`rate_page.py`). The page is built; no rating is filled in by anyone or anything else. Results will be added when it is done.

## Cost

Estimate $4 (one L40S at $1.95 an hour for about 2 hours in all, judged from jepa-foresight: 800 clips with three cuts each cost $1.31), cap $20. No API judge is called.

## Amendments

- **A1 (2026-12-19, after the main results; exploratory).** The primary score failed on matched pairs (39.8%, below chance), worst on "vanish" (3.8%), where the impossible twin ends with an
  emptier picture. Two possible reasons: an emptier future is easier for *any* guess, or the prediction knows nothing about the event. One more measurement separates them. At the last moment
  before the violation both twins have shown the same frames, so there is one prediction and two futures. Measured: which future it is closer to; the same for predictions borrowed from
  eight other scenes of the same kind (how easy is each future for a guess that has not seen this scene?); the difference of the two; each also on the 8 patches per step where the two futures differ most.
- **A2 (same day; exploratory, no new model run).** Does surprise add to Opus? Logistic regression on dev labels, Opus alone against Opus with surprise. And surprise with motion regressed out.
- The GPU run was restarted once, split in two resumable parts, because it was slower than estimated. Nothing about the scores changed.
- **A3 (2026-12-28, mask-token correction; re-analysis, no model run, $0).** The primary score used the predictor's mask token 1, the transformers default
  (`VJEPA2PredictorEmbeddings.forward(mask_index=1)`), described above as "the token for large gaps". In `facebook/vjepa2-vitl-fpc64-256` only token 0 of ten is
  trained (norm 0.77); tokens 1 to 9 are all zeros (found in World models Episode 14, vjepa-steer-gate). The original run already saved the token-0 reading
  (`short_small`, `long_small`) for every clip, so the correction re-runs `analyse.py` and `follow_up.py` with `JC_TOKEN=0`: the primary reading becomes
  `short_small/all patches/max`, and "tuned surprise" may only choose among token-0 readings. Outputs: `results/summary_m0.json`, `results/scores_m0.csv`,
  `results/follow_up_m0.json`; the first files are kept unchanged. Parity: with `JC_TOKEN=1` both scripts reproduce the published files exactly (summary.json
  gains only a `mask_token` key). Unchanged by construction: the random network (its config zero-initialises all ten tokens), the feature heads, Opus and the
  other judges (none uses the predictor's token), and A1 (it already reports both tokens). The leak-free reading exists only for token 1 and is not rerun.
  No predictions were written before this re-analysis; the six predictions above are re-scored against the token-0 numbers (all still fail).
