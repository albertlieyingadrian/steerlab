# vlm-violation-patching: pre-registration

Written 2026-12-28, before any paid run (the 10-pair smoke included). Builds on World models Ep 6
(`../vlm-impossible-physics/`) and revelio-physics (`../revelio-physics/`). Later changes go in "Amendments", dated.

## Question

Ep 6 found that a linear probe on Qwen3-VL-8B's layer-20 video tokens separates a physically impossible clip from its
matched possible twin (test AUROC 0.986), while the model answers "yes, impossible" to 92% of possible clips. Is the
information the probe reads **used** by the model's answer? We swap the activations of the violation slices between
the twins and measure the probe and the answer.

## What the design guarantees before any data (stated so it is not mistaken for a finding)

Qwen3-VL's language model is causal, the video comes before the question, and the vision encoder attends within one
temporal slice. Within a pair, everything before the violation slice T = v // 2 is identical (Ep 6 checked: largest
difference 0.0). So:

1. **Patching all video tokens from slice T on, at any layer up to 20, makes the layer-20 video tokens equal to the
   donor twin's** (up to bf16 batch noise). The probe then flips in every pair the probe ranks correctly (200/200
   held-out pairs, `results/probe_check.json`). **Prediction P1 below (the probe flips) is true by construction**
   at layers 12 and 20; we score it but it is not evidence. Patching at layer 28 cannot move the layer-20 probe (0
   flips by construction). The non-trivial probe readouts are the partial patches (V_first, V_late at layer 12),
   where later slices must pick the signal up through attention.
2. Patching the pre-violation slices in the single format is a no-op by construction. It is not a usable
   "non-violation control" there; we keep it as the in-batch baseline row (NONE) and as a bookkeeping check. The
   non-violation controls that can move anything are TXT (text positions) and, in the two-clip format, NONV (video 2's
   pre-violation slices, which differ only through attention to video 1).
3. Patching every position from slice T on (ALL) makes the rest of the forward pass identical to the donor's, so it
   must reproduce the donor's readout. This is the implementation check.

## Data

- The 200 held-out matched pairs of Ep 6 (dev seeds 80-99 and test seeds 100-119 of each of 5 violation types; 40 per
  type). The probes were fit on Ep 6's train pairs, which are not used. `results/items.jsonl`.
- Clips exactly as Ep 6: 16 frames at 256 x 256, upsampled to 448 x 448, 8 temporal slices x 196 video tokens.
- Random-pair donor: each pair is assigned another held-out pair by a fixed derangement (numpy seed 0).

## Model, prompts, readouts

- Qwen3-VL-8B-Instruct, transformers 4.57.1, bf16, H100 on Modal (profile `albertlieyingadrian`), prefill only.
  The yes/no and 1/2 readouts are first-token log-probabilities; the greedy answer is the first-token argmax
  (greedy replies checked on the smoke step with `do_sample=False, repetition_penalty=1.0`).
- **Single format** (Ep 6's P1): video, then "Is anything physically impossible in this video? Answer yes or no, then
  explain." Readouts: LD_yn = log P(Yes) - log P(No) (each the log-sum over Yes/yes/YES and No/no/NO); the greedy
  yes/no answer; Ep 6's three layer-20 probes refitted exactly (`probe.py`: the mean-video-token probe, the per-slice
  localisation probe, the shuffled-label probe) on the per-slice mean video tokens of every pass.
- **Two-clip forced choice** (revelio-physics' FC1, its pilot fixed the prompt): "Video 1:" clip "Video 2:" clip
  "Exactly one of these two videos shows something physically impossible; the other is physically possible. Which
  video shows the physically impossible event? Answer with just the number: 1 or 2." Both orders, (I, P) and (P, I).
  Readout LD_fc = log P("1") - log P("2"). This format is balanced by design, so the "always impossible" bias of the
  yes/no question cannot hide an effect.

## Interventions

Residual stream at the output of decoder layers **12, 20 (Ep 6's probe layer) and 28**. One clean pass per pair
captures donor states; each patched pass replaces the listed positions with the donor's states at that layer.

Single format, two directions: **P<-I** (possible clip receives the impossible twin's states) and **I<-P** (the
reverse). Conditions:

| Row | Positions replaced | Donor |
|---|---|---|
| NONE | slices < T (identical: a no-op baseline in the same batch) | twin |
| V_all | video tokens of slices T..7 (the violation slices) | twin |
| V_first | video tokens of slice T only | twin |
| V_late | video tokens of slices T+1..7 | twin |
| TXT | every non-video token after the start of slice T (timestamps between later slices, the question) | twin |
| RND_dir | V_all positions; recipient state + a random unit direction per token, scaled to the twin difference's norm there | none |
| RND_pair | V_all positions | the same-label clip of a different pair (scene changes, label doesn't) |
| ALL | every position from the start of slice T (V_all + TXT) | twin |

Two-clip format, two orders. Base (I, P) with donor the clean (P, I) run, and base (P, I) with donor (I, P):

| Row | Positions replaced | Donor |
|---|---|---|
| NONE | video 1's slices < T (identical across orders: no-op baseline) | swapped run |
| SWAP_V | video tokens of slices T..7 of both videos | swapped run |
| V_first / V_late | slice T / slices T+1..7 of both videos | swapped run |
| NONV | video 2's slices < T (differ only through attention to video 1) | swapped run |
| TXT | every non-video token after the start of video 1's slice T | swapped run |
| RND_dir | SWAP_V positions, norm-matched random directions | none |
| RND_pair | SWAP_V positions | the same order of a different pair |
| ALL | every position from the start of video 1's slice T | swapped run |

## Metrics (fixed now)

All intervals: 95% bootstrap over pairs (2,000 resamples, `../vlm-impossible-physics/stats.py`), the pair's rows
kept together. Effects are measured against the NONE row of the same batch.

- **Forced-choice recovery** (primary): for each layer and condition,
  R_fc = Σ_pairs [(LD_NONE,IP - LD_patch,IP) + (LD_patch,PI - LD_NONE,PI)] / Σ_pairs 2 (LD_clean,IP - LD_clean,PI).
  1 = the patch moves the choice as far as swapping the clips; 0 = no effect. Secondary: patched choice accuracy
  against the swapped labels (order-averaged P(correct) > 0.5, as revelio-physics scored).
- **Yes/no recovery** (single): per direction, R_yn = Σ (LD_patch - LD_NONE) / Σ (LD_donor - LD_recipient) (clean
  values). If the clean gap Σ(LD_I - LD_P)'s interval includes 0, we report the absolute shift in LD_yn instead of
  a ratio. **Answer flip**: the greedy yes/no answer of the patched pass differs from the NONE row's.
- **Probe**: mean-probe score s; **probe flip** = the patched score lies past the midpoint of the pair's clean scores,
  toward the donor; probe recovery R_probe = Σ (s_patch - s_NONE) / Σ (s_donor - s_recipient).
- **Propagation** (single, V_first at layer 12): the change in the per-slice probe scores of slices T+1..7 (not
  patched) divided by their clean twin gap, summed over pairs.
- Implementation checks (must pass before any result is read): ALL reproduces the donor (mean |R - 1| ≤ 0.05 in
  each format at each layer); NONE matches the clean recipient (median |ΔLD| ≤ 0.05); the clean layer-20 slice means
  match Ep 6's stored ones (median relative difference ≤ 0.01); tiled inputs equal the processor's; mass on
  {Yes, No} and on {1, 2} ≥ 0.9 on average.

## Predictions

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P1 (C6a) | The probe flips when the violation slices are patched at the probe layer | probe flip rate, V_all at layer 20, both directions | ≥ 80% of pairs | 97% (by construction; not evidence) |
| P2 (C6b) | The yes/no answer rarely flips | answer flip rate, V_all at layer 20, both directions pooled | ≤ 20% of pair-directions | 85% |
| P3 | Early video tokens carry what the forced choice uses | R_fc, SWAP_V at layer 12 | ≥ 0.70 | 70% |
| P4 | At the probe layer the video tokens still matter to the choice | R_fc, SWAP_V at layer 20 | ≥ 0.30 | 65% |
| P5 | Information moves from video to text tokens with depth | R_fc(SWAP_V) falls 12 > 20 > 28 and R_fc(TXT) rises 12 < 20 < 28 (point estimates) | both orderings hold | 70% |
| P6 | The effect is specific (kill criterion) | R_fc of RND_dir and RND_pair at layer 20 vs SWAP_V at layer 20 | both controls \|R\| ≤ 0.10, and SWAP_V exceeds each by ≥ 0.20 with the paired interval above 0 | 75% |
| P7 | Later slices carry more than the violation slice alone | R_fc(V_late) - R_fc(V_first) at layer 12 | > 0, interval above 0 | 55% |
| P8 | Later slices pick up little of the signal through attention | propagation ratio, V_first at layer 12 | ≤ 0.30 | 55% |

**Kill criterion:** if the controls (RND_dir, RND_pair, or the NONV/TXT positions where they
should be inert) move the answer as much as the twin patch at the probe layer (paired interval of the difference
includes 0), the effect is non-specific; the note reports it as null.

## Boring explanations and their controls

| Boring explanation | Control |
|---|---|
| Any perturbation of the video tokens moves the answer (off-distribution states) | RND_dir: norm-matched random directions at the same positions |
| A scene splice (frames of another scene) looks "impossible" whatever the label | RND_pair: same-label clip of another pair; reported per direction, since a splice pushes toward "impossible" in both |
| The hook or the position bookkeeping is wrong | ALL must reproduce the donor; NONE must reproduce the clean pass; the tiling check |
| Position bias in the two-clip format | both orders, pooled; NONE rows as the baseline |
| The "always yes" bias hides an effect | continuous LD_yn and the balanced forced choice |
| Probe flips are built in | stated above; partial patches and propagation are the non-trivial probe readouts |

Multiple comparisons: 3 layers x 9 conditions x 2 formats. P1-P8 are the confirmatory tests; every other cell
(per-type breakdowns, other layer-condition cells) is descriptive and labelled exploratory.

## Cost

Point estimate **$8** (Modal H100, `albertlieyingadrian`): per pair about 168 single-clip-equivalent prefill passes
(4 + 48 single rows, 4 + 54 two-clip rows at twice the tokens), 200 pairs, at revelio-physics' measured
0.35 s per single-clip pass would be $13; reusing the processed inputs within a pair should roughly halve that;
x $4.6/h. Cap **$16**, enforced in `run.py` (2 shards x 100-min timeout x $4.6/h = $15.3). Re-priced after the
10-pair smoke; if the projection passes $16 we drop layer 28's RND_pair and NONV rows first, and record it here.

## Amendments

### A1 (2026-12-28, after the 10-pair smoke, before the main run)

- Smoke: call `fc-01MAXNNR6XHA20XVWKV5NAA3CT`, 10 pairs (the first two of each type), 188 s on one H100 including a 17 s
  model load. Every implementation check passed: ALL reproduced the donor and NONE the clean recipient to 0.000 in
  LD_yn and LD_fc at all three layers in both formats; tiled inputs equal the processor's; the clean layer-20 slice
  means equal Ep 6's stored ones exactly (relative difference 0.0 on 20 clips); mass on {Yes, No} 1.000; greedy
  replies begin "yes, ..." and "1" / "2". Peak GPU memory 25.4 GB.
- The smoke's per-pair readouts were printed to check the implementation. No metric, threshold or prediction was
  changed after seeing them. The main run re-scores the 10 smoke pairs with the other 190 (tag `main`).
- Re-priced: 16.3 s per pair x 200 pairs = 0.91 H100-hours x $4.6/h = **$4.2** for the main run (point estimate),
  under the $8 estimate; cap unchanged.

### A2 (2026-12-28, after the main run, before publishing)

- Wording only: two references to an internal planning document were reworded so the public copy reads on its own.
  No metric, threshold, prediction or rule changed.
- Added after the main results, exploratory: whether a swap reverses the two-clip preference or only blurs it (mean of
  the order-averaged preference, `exploratory_preference_reverse_or_blur` in `results/summary.json`).

### A3 (2026-12-28, after publishing, before any follow-up run): does the probe find what the model uses?

The main run swapped the whole state of the violation-slice video tokens. At layer 12 that moved the two-clip choice as
far as swapping the clips (R_fc 0.976), and the probe flipped by construction. It did not say whether the probe's own
direction is the part the model reads. This follow-up swaps one direction's component only. Two-clip format, both
orders, the same 200 pairs, the violation slices of both slots (the SWAP_V positions), layers 12 and 20.

**Directions** (`directions.py`, from Ep 6's train activations, laptop; `results/directions_check.json`):
- probe12: layer 12's own mean probe, Ep 6's recipe refitted on the layer-12 slice means Ep 6 saved (test AUROC
  0.915; Ep 6's layer-20 probe: 0.986). Raw-space direction coef / scale, unit length.
- probe20: Ep 6's layer-20 mean probe, the one the main run used.
- diffmean: mean impossible minus mean possible train slice-mean, per layer.
- Random unit vectors, fixed numpy seeds: one for RSWAP, three for RMATCH, per layer.
- Measured before the run, on the held-out pairs' violation-slice means: the probe direction lies at |cos| 0.047
  (layer 12) and 0.060 (layer 20) to the twin difference; diffmean 0.26 and 0.18; a random direction 0.015 and 0.008.
  probe12 and probe20 are nearly orthogonal (cos 0.05).

**Conditions** (h = recipient token, d = twin token at the same position, u = the layer's probe direction):

| Row | New state | What it asks |
|---|---|---|
| NONE | no-op (as in the main run) | baseline row of the batch |
| SWAP_V | d | the main run's full swap, re-measured |
| PDIR | h + ((d - h)·u) u | does the probe's component alone move the choice? |
| PORTH | d - ((d - h)·u) u | does everything except it move the choice? |
| DMDIR | h + ((d - h)·m) m, m = diffmean | the simplest probe's component |
| RSWAP | h + ((d - h)·q) q, q random | the same operation along a random direction |
| RMATCH0-2 | h + ((d - h)·u) r_k, r_k random | the matched control: PDIR's signed size per token, along a random direction |
| P20AT12 (layer 12 only) | PDIR with Ep 6's layer-20 direction | the literal "Ep 6's direction at layer 12" (expected inert: cos 0.05 with probe12) |

**Metrics.** R_fc exactly as in the main run, against the batch's NONE row; RMATCH = the mean of its three seeds'
numerators per pair. Change size = mean over patched tokens of |new - h| / |d - h|. Probe readout: Ep 6's layer-20
probe projection (w = coef / scale) of each slot's violation-slice tokens after a layer-12 patch, as a share of the
clean twin gap, R_probe20 = Σ aligned (s_patch - s_NONE) / Σ aligned (s_twin - s_recipient), aligned so "toward the
twin" is positive, summed over orders and slots.

**Checks (before any result is read):** NONE matches the clean pass (median |ΔLD_fc| ≤ 0.05); SWAP_V's R_fc within
0.02 of the main run's at each layer (0.976, 0.297); after bf16 rounding, PDIR's component along u is the twin's
(mean relative error ≤ 0.02; CPU test on real layer-20 slice means: 0.003); RMATCH's change size equals PDIR's
within 2%.

**Predictions** (confirmatory: Q1-Q7; every other cell exploratory):

| # | Prediction | Threshold | Confidence |
|---|---|---|---|
| Q1 | The probe's component alone moves the choice little | R_fc(PDIR, layer 12) ≤ 0.15 | 70% |
| Q2 | ...but more than a same-size random change | R_fc(PDIR) - R_fc(RMATCH) at layer 12 > 0, interval above 0 | 60% |
| Q3 | Everything except the probe's component carries the choice | R_fc(PORTH, layer 12) ≥ 0.85 | 85% |
| Q4 | The diffmean component moves it more than the probe's | R_fc(DMDIR) > R_fc(PDIR) at layer 12 (point) | 65% |
| Q5 | At Ep 6's own probe layer the probe component moves little | R_fc(PDIR, layer 20) ≤ 0.10 | 75% |
| Q6 | Ep 6's layer-20 direction is inert at layer 12 | \|R_fc(P20AT12)\| ≤ 0.05 | 70% |
| Q7 | The layer-20 probe signal is rebuilt without layer 12's probe component | R_probe20(PORTH, layer 12) ≥ 0.70 | 75% |

**Reading rule (fixed now).** "The probe finds what the model uses" if R_fc(PDIR, layer 12) ≥ 0.50 and Q2's
interval is above 0. "A side trace" if R_fc(PDIR, layer 12) ≤ 0.15 and R_fc(PORTH, layer 12) ≥ 0.85. Anything
else is "partly", reported with the numbers. If RMATCH moves the choice as much as PDIR (Q2's interval includes 0),
PDIR's effect is not specific to the probe direction and is reported as such.

**Cost.** Point estimate **$2.5**, cap **$5**: per pair 4 clean + 2 orders
× (10 + 9) rows = 42 two-clip rows ≈ 84 single-clip passes × 0.096 s (the main run's measured rate) = 8.0 s; 200
pairs + a 10-pair smoke + two model loads ≈ 2,030 H100-seconds × $4.48/h (the main run's billed rate). Enforced in
code: the smoke and main functions' timeouts (12 + 45 min) × $4.6/h = $4.37. The smoke's readouts are used only for
the checks above and to re-price; the main run re-scores those pairs.
