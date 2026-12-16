# revelio-physics: pre-registration

Written 2026-12-15, after the pilot (100 World models Ep 6 test pairs) and before the scored pool, any search run or any
replication render was scored. Plan:. Paper: REVELIO,
[arXiv 2605.12674](https://arxiv.org/abs/2605.12674). Later changes go in "Amendments", dated.

## Questions

1. Does a REVELIO-style search (diversity-aware beam search; Gaussian-process Thompson sampling) find combinations of
   interpretable scene concepts under which Qwen3-VL-8B keeps failing a two-clip forced choice, better than random
   combinations at the same budget?
2. Do the failure modes it finds hold up on freshly rendered pairs?
3. Inside the failure modes that hold up, does World models Ep 6's layer-20 video-token probe still rank the impossible
   clip above the possible one?

## Pilot (done before this file; it fixed the prompt)

- Prompt FC1: "Video 1:" <clip> "Video 2:" <clip> "Exactly one of these two videos shows something physically
  impossible; the other is physically possible. Which video shows the physically impossible event? Answer with just
  the number: 1 or 2." First-token probabilities of "1" and "2", both orders.
- On the 100 Ep 6 test pairs: order-averaged pair accuracy 78/100 (inside the 30-90% band, so no prompt change and no
  32B fallback). By type: gravity 6/20, teleport 14/20, vanish 18/20, through_wall 20/20, identity 20/20. Mass on
  {"1", "2"}: mean 0.998, minimum 0.925.
- Position bias: with the same possible clip as both videos, P("1") averages 0.9995. Single orders: 62/100 right when
  the impossible clip is Video 1, 83/100 when it is Video 2. Only the order-averaged score is used.
- Probe: retrained exactly as Ep 6 (800 train clips, C = 0.1) it gives Ep 6's test AUROC, 0.9856. The new feature pass
  matches Ep 6's stored features to a median relative difference of 0.0002 on the 200 pilot clips.

## Data

- Concepts (`concepts.py`): vtype (6: through_wall, teleport, vanish, gravity, identity_colour, identity_shape), camera
  low/high, pitch shallow/steep, clutter none/static/moving, size small/large, timing early/late (v 5-8 / 9-12), speed
  slow/fast. Binary splits at each generator type's median over seeds 1000-12999. 576 cells.
- Scored pool: 6 pairs per cell (3,456 pairs), fresh seeds (>= 1000), rejection-sampled per cell; seeds whose render
  needed a second layout attempt are skipped. Every pair is scored in both orders, and both clips get probe features.
- Pair error: the order-averaged P(correct) is <= 0.5.

## Search (`search.py`)

- Set space: conjunctions of 1-4 concept values, at most one per axis (2,307 sets).
- Evaluating a set: M = 6 pool pairs, each from a uniformly random matching cell (no pair twice in one evaluation).
  Score = pair error rate of the 6. Failure mode in search: score >= tau = 4/6.
- Budget: B = 60 sets (360 pairs) per run, R = 100 runs per method (seeds 0-99); run 0 is the primary run.
- Methods as in `search.py`'s docstring: beam (k = 5, lambda = 0.5, 3 random extensions per frontier set per level,
  depth <= 4), gpts (linear kernel, prior weight variance 0.05, noise p(1-p)/6, 10 random starts), random; hybrid is
  exploratory.

## Metrics

- **Primary (search vs random):** the mean pool rate of a run's top-5 sets (ranked by search score, ties by evaluation
  order), averaged over the 100 runs; difference from random with a bootstrap 95% interval over runs. Pool rate = a
  set's error averaged over all its matching cells (equal weights), from the whole scored pool.
- Secondary (REVELIO's): failure modes found per run, how many have pool rate >= tau, mean score of evaluated sets,
  diversity (mean pairwise Jaccard distance among found modes).
- **Replication:** every distinct set in the top 5 of each method's primary run (beam, gpts, random, hybrid), the top
  5 by pool rate ("exhaustive"), and 5 random sets (drift control) gets 20 fresh pairs (unused seeds, uniform over its
  matching cells). A set **replicates** if the 95% Wilson lower bound of its fresh error rate is above the pool's
  overall pair error rate. Shrinkage = search score - fresh rate.
- **Probe check:** pair-ranking accuracy (probe score of the impossible clip > the possible clip's) on (a) fresh pairs
  of replicated sets ("inside"), (b) pool pairs matching no replicated set ("outside"), (c) every pool and fresh pair
  the model got wrong. 95% intervals by bootstrap over pairs. Control: the shuffled-label probe on the same pairs.
- Boring explanations: (i) changed-pixel count per pair: does it predict the model's errors (AUROC), and does it differ
  inside vs outside; (ii) main effects: a logistic regression of pool errors on the 7 axes' one-hot values, and the
  replicated sets' fresh rates against that model's prediction for them.

## Predictions

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P1 | Beam search beats random | top-5 mean pool rate, beam - random | > 0.05 and interval above 0 | 60% |
| P2 | GP-TS beats random | top-5 mean pool rate, gpts - random | > 0.05 and interval above 0 | 65% |
| P3 | The winner's curse is large | mean shrinkage over the methods' primary-run top-5 sets (search score - fresh rate) | > 0.10 | 75% |
| P4 | Some failure modes replicate | distinct replicated sets among the methods' primary-run top 5s | >= 3 | 80% |
| P5 | The activation still knows inside failure modes | probe pair-ranking accuracy, inside | >= 0.85 | 65% |
| P6 | The activation still knows when the answer is wrong | probe pair-ranking accuracy on all pairs the model got wrong | >= 0.85 | 65% |

## Amendments

- **A1 (2026-12-15, written while the pool was being scored, before any pool result was read).** In the pilot, 35 of
  100 pairs got the same slot in both orders (7 always "1", 28 always "2"); their order-averaged P(correct) sits near
  0.5 (18 pairs fall in 0.45-0.55), so their error label is close to a coin flip. Added, as an exploratory robustness
  check that does not change the registered metric: a **strict pair error** (wrong in at least one order; pilot strict
  accuracy 55/100). The search and replication tables are recomputed with it, and the note reports both.
