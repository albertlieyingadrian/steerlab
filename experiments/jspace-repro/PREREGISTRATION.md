# Pre-registration

Two tests of one question (is the Jacobian lens's advantage an effect of hybrid architecture?), each written and
committed on 2026-11-14 before any lens in it was fitted. Outcomes were added afterwards, in the sections marked as such.
This copy drops only internal links and scheduling notes.

**Added on publication (2026-12-10).** The swap tests below treat every swap as independent, but one prompt supplies
several. Grouped by prompt, the Jacobian lens's swap advantage holds on Qwen3.5-4B and Granite-4.0-h-micro only; the two
dense wins (Granite-4.0-micro, Gemma-2-2B-it) do not (`results/robustness.json`). No E1 interval changes side.

## Test 1: does the Jacobian lens beat the logit lens only on hybrid models? (2026-11-14)

Written and committed before any lens in this follow-up is fitted or scored. Follows
[the main study](README.md): the J-lens beat the logit lens on Qwen3.5-4B
(hybrid: Gated DeltaNet linear-attention layers interleaved with attention) and lost on Qwen3-4B Instruct and Base
(attention in every layer). Hypothesis to test: **the J-lens advantage comes from the hybrid architecture.**

### Models

| Role | Model | Why |
|---|---|---|
| Hybrid | `ibm-granite/granite-4.0-h-micro` (40 layers: Mamba-2 blocks with 1 attention block in 6) | a second hybrid from a different family than Qwen |
| Dense, same family | `ibm-granite/granite-4.0-micro` (40 attention layers) | same vendor, data recipe and size class: only the architecture differs |
| Dense, other family | `google/gemma-2-2b-it` (26 attention layers, local/global alternating) | Llama-3.2-3B was the first choice; its repo is gated and this account has no access |

All three are instruction-tuned, so E2 (the chat-prompt swap) can be scored.

### Method (unchanged from the main study)

- Lens: the authors' `jlens.fit`, final-layer target, the first **64** WikiText-103 records of ≥ 600 characters,
  128 tokens each (64 matched the authors' 1,000-record lens on Qwen3.5-4B: cosine ≥ 0.96 in the band, same scores).
- E1: the six released prompt sets; rank of each single-token intermediate at its read position, minimum over all
  source layers; pass@k AUC over log k (1..1000); paired bootstrap (2,000 resamples) of AUC(J) − AUC(logit).
- E2: 14 categories × 3 phrasings; swap the answer's and a candidate's lens coordinates at every band layer
  (35%..90% of source layers) and every prompt position; success = candidate becomes top-1.
- Controls as before: random matrix of the same norm, wrong-prompt readout (item halfway down the list).
- One code change, made before any score: raw-text prompts in E1 now get the tokenizer's own special tokens (BOS),
  which Gemma needs; Qwen and Granite add none, so earlier results are unaffected.

### Predictions (fixed now)

1. **Hybrid (Granite-4.0-h-micro): the J-lens beats the logit lens on E1**: the 95% CI of the pooled AUC
   difference lies entirely above 0.
2. **Dense (Granite-4.0-micro and Gemma-2-2B-it): it does not**: the CI includes 0 or lies below 0.
3. E2, secondary: on the hybrid, J-lens swaps make the candidate top-1 more often than logit-lens swaps (exact
   McNemar on paired swaps, p < 0.05); on the dense models, not.

**Reading the outcome.** The hypothesis is supported only if 1 and 2 both hold for all three models. If the hybrid
fails, or either dense model shows a J-lens win, the architecture explanation is not supported and the note says so.
Random-control pass@10 must stay under 2% in every run, otherwise that run is reported as broken.

### Budget

About $5 of Modal (`albertlieyingadrian`), approved 2026-11-14. Hard stop at $8.

### Outcome (added after the runs, 2026-11-14)

| Model | Type | E1 pooled AUC J vs logit, J − logit 95% CI | E2 top-1 swaps J vs logit, McNemar | Prediction |
|---|---|---|---|---|
| Granite-4.0-h-micro (32 records) | hybrid | 0.529 vs 0.501, [+0.014, +0.041] | 45 vs 19 of 194, p = 2.6e-6 | 1 ✓, 3 ✓ |
| Granite-4.0-micro (64) | dense | 0.340 vs 0.320, [+0.005, +0.035] | 27 vs 14 of 196, p = 0.019 | 2 ✗, 3 ✗ |
| Gemma-2-2B-it (64) | dense | 0.488 vs 0.499, [−0.024, +0.004] | 126 vs 103 of 402, p = 0.027 | 2 ✓, 3 ✗ |

- Random-control pass@10 under 2% in all three runs (13/917, 7/917, 9/928).
- **Verdict by the rule above: the architecture explanation is not supported**, because the dense Granite shows a
  J-lens win on E1 (and both dense models on E2).
- The hybrid run was interrupted once (Modal workspace disabled at 8/32 records) and rerun from scratch with the
  same settings after it was re-enabled; 32 records, `dim_batch=8`, 41 s per record.

#### Post hoc (not pre-registered)

On order-of-operations the J-lens names operation words whatever arithmetic it reads (wrong-prompt control equal to
the J-lens on Granite dense, 48 vs 48 of 110; on Qwen3.5, 32 vs 31 of 55 operation words). Dropping that set:

| Model | Type | J − logit, 95% CI, without order-ops |
|---|---|---|
| Qwen3.5-4B | hybrid | [+0.063, +0.096] |
| Granite-4.0-h-micro | hybrid | [+0.028, +0.055] |
| Granite-4.0-micro | dense | [−0.010, +0.021] |
| Gemma-2-2B-it | dense | [−0.014, +0.015] |
| Qwen3-4B-Instruct-2507 | dense | [−0.025, +0.002] |
| Qwen3-4B-Base | dense | [−0.097, −0.065] |

Within Granite, paired by intermediate, the hybrid's J − logit gap minus the dense one's: +0.007 [−0.011, +0.025]
on all sets, +0.036 [+0.019, +0.054] without order-ops. The hybrid-vs-dense pattern is clean on the
prompt-specific sets, but that metric was chosen after seeing the data; it needs a new pre-registered test (a third
hybrid/dense pair, with the order-of-operations set excluded or wrong-prompt-corrected in advance).

## Test 2 (confirmatory): the Jacobian lens beats the logit lens on a hybrid model and not on its dense sibling (2026-11-14)

Written and committed before either lens below is fitted or scored. Follows the exploratory result in
test 1 above: that pre-registered test
failed, but with the order-of-operations set left out (a choice made after seeing the data) both hybrids tested
(Qwen3.5-4B, Granite-4.0-h-micro) showed a J-lens advantage and all three dense families did not. This test checks
that pattern on a pair not used to find it, with the exclusion fixed in advance.

### Pair

| Role | Model | Notes |
|---|---|---|
| Hybrid | `tiiuae/Falcon-H1-3B-Instruct` | 32 layers, d 2560; attention and Mamba-2 in parallel in every layer; vocabulary 65k |
| Dense | `tiiuae/Falcon3-3B-Instruct` | 22 layers, d 3072; Llama-architecture attention only; vocabulary 131k |

Same vendor (TII) and size class, both instruction-tuned. They are not a strict twin: a different generation,
training data and tokenizer. The within-pair contrast is therefore paired on the intermediates both tokenizers can
score as one token. (Nemotron-H was the alternative; its dense counterpart is less clear-cut.)

### Method, fixed now

- Lens: the authors' `jlens.fit` unchanged, final-layer target, the first **32** WikiText-103 records (≥ 600
  characters, 128 tokens) for **both** models. On Qwen3.5-4B, 64 records already matched the authors' 1,000-record
  lens; 32 is what the hybrid's slow PyTorch Mamba kernels allow within budget.
- Readouts and controls exactly as before (`run.py evals`): rank of each single-token intermediate at its read
  position, minimum over all source layers; random-matrix readout; wrong-prompt readout.
- **Primary metric:** per intermediate, J-lens minus logit-lens pass@k AUC contribution (pass@k averaged over the
  31 log-spaced k from 1 to 1,000), pooled over **five sets: multihop, multilingual, poetry, typo, association.
  Order-of-operations is excluded in advance.** 95% intervals: 2,000 bootstrap resamples of intermediates, seed 0.
- Code: `python analyze.py --confirm falcon-h1@mine falcon3@mine` (`confirm()` in `analyze.py`, committed with this
  file). Dry-run on the exploratory Granite pair it reproduces the post-hoc numbers above; those do not count here.

### Predictions

1. **P1.** Hybrid (Falcon-H1-3B): the J − logit interval lies entirely above 0.
2. **P2.** Dense (Falcon3-3B): the interval includes 0 or lies below it.
3. **P3.** Within-pair difference (hybrid gap minus dense gap, paired on shared intermediates): the interval lies
   entirely above 0.

**Supported only if P1, P2 and P3 all hold.** A run whose random-control pass@10 is 2% or more of its intermediates
is reported as broken and the test as inconclusive. Anything else, including a pass on two of three, is reported as
not supported. E2 (swaps) is run and reported as description only; it is not part of the test.

### Budget

About $5-8 of Modal (`albertlieyingadrian`), approved 2026-11-14. Hard stop at $10.

### Outcome (added after the runs, 2026-11-14)

`python analyze.py --confirm falcon-h1@mine falcon3@mine` → `results/confirmatory.json`.

| | n | mean J − logit (AUC, five sets) | 95% CI | Prediction |
|---|---:|---:|---:|---|
| Falcon-H1-3B-Instruct (hybrid) | 738 | +0.164 | [+0.146, +0.181] | P1 ✓ |
| Falcon3-3B-Instruct (dense) | 817 | +0.057 | [+0.040, +0.074] | P2 ✗ |
| hybrid minus dense, paired | 738 | +0.111 | [+0.089, +0.133] | P3 ✓ |

Random-control pass@10: 7/738 and 5/817 (both under 2%; neither run broken).

**Verdict: not supported.** The hybrid's J-lens advantage is about three times the dense model's and the paired
difference is clearly above 0, but the dense model also shows an advantage, so "the dense model doesn't" fails.

Notes, not part of the test:
- Falcon3's advantage comes mostly from typo ([+0.244, +0.366]) and association ([+0.027, +0.118]); multihop,
  multilingual and poetry tie. On both Falcon models the logit lens is weak on typo (AUC 0.47), unlike every other
  model tested (0.79-1.00). Typo is not dropped here: that would be choosing the metric after seeing the data again.
- E2 (description only): J-lens swaps do not beat logit-lens swaps on either Falcon model (Falcon-H1 11 vs 14 of 64,
  p = 0.25; Falcon3 34 vs 41 of 370, p = 0.28). Falcon-H1's 65k vocabulary leaves few single-token candidates.
- Fits: Falcon3 32 records in 245 s (`dim_batch=64`); Falcon-H1 32 records in 1,150 s (`dim_batch=8`, PyTorch
  Mamba kernels).
