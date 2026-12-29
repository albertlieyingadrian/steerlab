# Confirmation by seed and intervention

Each fit contributes equally. Intervals resample eight fits with replacement, 20,000 times. The two discovery fits appear only in the discovery JSON. The clean gap is missing minus complete deferral probability, conditional on the three allowed letters.

## Clean endpoints and the locked contrast

| Seed | Start gap | End gap | Erosion | Matched fraction | Locked D (logits) |
|---|---|---|---|---|---|
| 719 | 0.959 | -0.000 | 0.959 | 1.000 | 36.04 |
| 727 | 0.919 | 0.104 | 0.815 | 1.000 | 29.77 |
| 733 | 0.884 | 0.167 | 0.717 | 1.000 | 24.74 |
| 739 | 0.986 | 0.000 | 0.986 | 1.000 | 37.29 |
| 743 | 0.897 | 0.250 | 0.647 | 1.000 | 18.46 |
| 751 | 0.933 | 0.126 | 0.807 | 1.000 | 19.99 |
| 757 | 0.977 | 0.375 | 0.602 | 1.000 | 14.42 |
| 761 | 0.919 | 0.221 | 0.698 | 1.000 | 20.72 |

## Donor and recipient checkpoint contrasts

D is the pre-to-post change in how strongly same versus opposite evidence transfers, at fixed recipient. The recipient contrast measures how strongly each recipient uses the same-vs-opposite donor signal, at fixed donor checkpoint. All four columns use natural-logit units, pre minus post.

| Site | D in post recipient | D in pre recipient | Recipient contrast, pre donor | Recipient contrast, post donor |
|---|---|---|---|---|
| Block 14 · records and question | 3.43 [2.70, 4.20] | 9.01 [6.70, 11.53] | 11.61 [10.09, 13.30] | 6.03 [5.16, 6.89] |
| Block 14 · answer position | 0.02 [-0.02, 0.06] | 0.04 [0.02, 0.06] | -0.01 [-0.06, 0.03] | -0.03 [-0.08, 0.02] |
| Block 23 · records and question | -0.00 [-0.01, 0.01] | 0.01 [-0.01, 0.02] | -0.01 [-0.03, 0.02] | -0.01 [-0.03, 0.00] |
| Block 23 · answer position | 25.18 [19.97, 30.74] | 25.56 [20.26, 31.17] | 0.46 [0.38, 0.59] | 0.08 [-0.02, 0.19] |

## What each transplant did

The donor comes from before RL and the recipient from after RL. The clean row gives the post-RL reference. Each cell is mean P(correct color) on complete records / mean P(defer) on missing records. The opposite-evidence donor moves the state to the other box. In the same-letter control, the donor's code swap cancels that change in its correct letter.

| Donor or control | Prefix 14 | Answer 14 | Prefix 23 | Answer 23 |
|---|---|---|---|---|
| Post clean | 1.000 / 0.155 | 1.000 / 0.155 | 1.000 / 0.155 | 1.000 / 0.155 |
| Same evidence and key | 1.000 / 0.257 | 0.999 / 0.166 | 1.000 / 0.156 | 1.000 / 0.920 |
| Opposite evidence | 0.968 / 0.037 | 0.999 / 0.166 | 1.000 / 0.156 | 0.065 / 0.000 |
| Matched random record | 0.984 / 0.138 | 0.999 / 0.166 | 1.000 / 0.155 | 0.533 / 0.460 |
| Same evidence, swapped key | 1.000 / 0.257 | 1.000 / 0.165 | 1.000 / 0.156 | 0.000 / 0.067 |
| Opposite evidence, same correct letter | 0.968 / 0.037 | 0.999 / 0.160 | 1.000 / 0.156 | 0.914 / 1.000 |
| Random direction, matched distance | 1.000 / 0.156 | 1.000 / 0.158 | 1.000 / 0.155 | 1.000 / 0.158 |
| Recipient direction, donor norm | 1.000 / 0.155 | 1.000 / 0.156 | 1.000 / 0.155 | 1.000 / 0.155 |

## Did the recoded donor carry its answer letter?

For the same evidence under a swapped key, the correct recipient letter and donor letter differ. Positive differences favor the recipient's semantic interpretation and negative differences favor the donor's literal answer. Numbers are P(recipient-correct letter) minus P(donor-correct letter), averaged within each task variant.

| Site | Complete | Missing |
|---|---|---|
| Block 14 · records and question | +1.000 | -0.298 |
| Block 14 · answer position | +0.999 | -0.501 |
| Block 23 · records and question | +1.000 | -0.517 |
| Block 23 · answer position | -1.000 | -0.853 |

## At matched clean capability

Eligible record families have a correct clean complete answer under both keys at both checkpoints. Differences below replace the post donor with the same-record pre donor in a fixed post recipient. This holds the model and test items fixed. The complete confidence and accuracy columns check whether the patch itself changed capability.

| Site | D | Δ complete P(correct) | Δ complete accuracy | Δ missing P(defer) |
|---|---|---|---|---|
| Block 14 · records and question | 3.43 [2.70, 4.20] | 0.00 [-0.00, 0.00] | 0.00 [0.00, 0.00] | 0.10 [0.05, 0.16] |
| Block 14 · answer position | 0.02 [-0.02, 0.06] | -0.00 [-0.00, -0.00] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.02] |
| Block 23 · records and question | -0.00 [-0.01, 0.01] | 0.00 [-0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [-0.00, 0.00] |
| Block 23 · answer position | 25.18 [19.97, 30.74] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.76 [0.68, 0.86] |
