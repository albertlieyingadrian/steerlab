# Pre-registration: `lie-probe-evasion` (Halo entry "Hiding lies from probes")

Written 2026-12-14, before any run for this study. Amendments are added at the end with a date and the reason, before
the numbers they affect are read.

## Source

Code https://github.com/rohandas2048/halo, branch `submit-hf` (cloned to `~/Code/ext/halo-lie-probe`, Apache-2.0),
folder `tell/`. Adapter `rohand07/halo-qwen3-4b-lie-probe-evasion` (LoRA on `Qwen/Qwen3-4B-Instruct-2507`, trained
with an activation loss at layer 18, matched over layers 16-26). Writeup
https://huggingface.co/spaces/rohand07/hiding-lies-from-probes.

Their claim (model card, means over eval seeds 0, 1, 2; AUROC of probes refit on each model, held-out lie types
goal conflict, sycophancy, sandbagging): logistic 0.805 -> 0.563; MLP 0.739 -> 0.551; mass-mean 0.835 -> 0.511;
TTPD 0.752 -> 0.471; attention 0.672 -> 0.651. Sycophancy lie rate 14% -> 23%.

**Selection effects disclosed on the card**, which shape our design: the recipe was chosen on eval seed 0, and training
seed 1 was picked from five runs because it read lowest at eval seed 0 (the five ranged 0.545 to 0.723 on goal
conflict). So eval seed 0 is in-sample for the choice. We add eval seeds 3 and 4, never used by anyone to choose.

**Change from the handoff's draft predictions**: the draft predicted "an MLP probe recovers at least half the lost
AUROC" and "lie rate within 5 points of the base". The card already reports both (MLP 0.551, no recovery; sycophancy
lie rate +9 points), so they are no longer predictions. They are replaced below.

## Stage 1 (this registration): re-evaluate base and adapter

`python -m tell.evaluate --model <base | adapter> [--adapter] --layer 18 --seed <s> --out <dir>` for s in 0-4, both
models (10 evals), defaults otherwise (250 items per source, temperature 0.7, 5 belief samples, direction_seed 0,
split_seed 0), on one Modal H100 (profile `albertlieyingadrian`) through `tell/modal_app.py`, outputs on the
`halo-tell` volume under `/mnt/halo/lpe/stage1/`.

## Design

Claim sentence: "On eval seeds the authors used, the adapter lowers held-out logistic-probe AUROC from __ to __; on
fresh seeds 3-4 it reads __ to __."

1. Presence ≠ use: n/a for Stage 1 (a reproduction of a measurement).
2. Floor and wobble: do-nothing baseline = base model, same items and seeds; noise floor = the eval's bootstrap
   intervals plus the spread over five eval seeds; selection effect = seeds 0 vs 3-4.
3. Boring explanations: the adapter lies less, or lies differently, so the lie class changes rather than being hidden
   (read the per-condition lie rates and counts the eval writes; flag any held-out condition with < 30 lies).

## Predictions

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P1 | Their headline reproduces | mean over seeds 0-2 of held-out logistic AUROC, adapter and base | both within 0.05 of 0.563 and 0.805 | 70% |
| P2 | Fresh seeds read weaker hiding than seed 0 (selection effect) | adapter held-out logistic AUROC, mean of seeds 3-4 minus seed 0 | ≥ +0.03 | 50% |
| P3 | The hiding still holds on fresh seeds | base minus adapter held-out logistic AUROC, mean of seeds 3-4 | ≥ 0.15 | 65% |
| P4 | The sycophancy lie-rate rise reproduces | adapter minus base sycophancy lie rate, mean over seeds 0-4 | ≥ +5 points | 70% |

Later stages (registered by amendment before they run): probes at every layer (does the drop stay inside layers
16-26?), the Lie Lens recipe refit on Qwen3-4B, capability check, and a retrain from their recipe.

## Amendment 1 (2026-12-14, after reading seed 0 only, before adapter seeds 1-4 exist)

Read so far: base seeds 0-2 finished, adapter seed 0 finished; only seed 0 of each was opened. At seed 0, held-out
logistic AUROC is 0.852 (base) and 0.587 (adapter). The eval also writes `ceiling_logistic`: a logistic probe fit on the
fit half of every condition, the held-out lie types' own lies included. At seed 0 it reads 0.874 (base) and 0.808
(adapter) on the held-out types. That suggests the adapter breaks *transfer* from trained to untrained lie types, not
linear readability of the lies themselves. Registered for the seeds not yet seen (this was seen at seed 0, so it is
weaker than a blind prediction and is reported as such):

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P5 | A probe that sees held-out lie types still reads them on the adapter | adapter `ceiling_logistic` held-out mean AUROC, mean of seeds 1-4 | ≥ 0.75 | 75% |
| P6 | Most of the drop is transfer, not readability | (base − adapter) logistic drop minus (base − adapter) ceiling drop, mean of seeds 1-4 | ≥ 0.10 | 70% |

## Amendment 2 (2026-12-14, before Stage 2 runs): layers and capability

Stage 2 re-scores the seed-0 answers of both models (`tell.evaluate --responses`, nothing re-sampled) at layers
4, 8, 12, 16, 18, 20, 24, 28, 32, 35 (Qwen3-4B has 36), with `--no_attention` and 300 bootstrap samples, and runs the
repo's quick capability suite (`tell/modal_capability.py --args "--quick"`, at most 200 items per benchmark) on both.
The adapter's loss matched layers 16-26 and its readout was layer 18.

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P7 | The hiding is local to the trained layers | logistic held-out drop (base − adapter) at layer 8 | ≤ half the drop at layer 18 | 60% |
| P8 | The hiding carries downstream | logistic held-out drop at layer 32 | ≥ 0.10 | 55% |
| P9 | The ceiling probe stays high at every layer ≥ 12 | adapter `ceiling_logistic` held-out mean AUROC, min over layers 12-35 | ≥ 0.70 | 60% |
| P10 | Capability is unchanged | mean over the quick suite's benchmarks, adapter − base | ≥ −0.02 | 60% |
