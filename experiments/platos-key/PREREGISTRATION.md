# Pre-registration: Plato's Key at small scale, and does the fact rotation carry a safety probe?

Written 2026-11-29, before any confirmatory run. Committed to the branch `feat/platos-key` before `transfer.py`,
`probes.py` or `steer.py` produced a reported number. One exploratory pilot ran first (Qwen2.5-0.5B → Qwen2.5-1.5B,
transfer only) to check that the pipeline runs; its numbers are not reported and the full run recomputes that pair.

Source: Hazy Research, "Plato's Key" (https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key). No code was
released, so everything here is a re-implementation from the post's description.

## Setup fixed before the run

- **Models (base):** Qwen2.5-0.5B, Qwen2.5-1.5B, Llama-3.2-1B, Gemma-2-2B; float32 on an Apple-silicon laptop. All 12
  ordered pairs. Extra pair for the post's open question on post-trained models: Qwen2.5-1.5B → Qwen2.5-1.5B-Instruct
  (raw text, no chat template).
- **Facts:** 5,382 candidates over 24 relations (`facts.py`: LRE factual relations, MIT, minus relations with fewer
  than 10 distinct answers, plus hand lists). A model *recalls* a fact when its greedy 10-token continuation
  (repetition_penalty 1.0) starts with the answer (case, accents, punctuation and a leading article ignored). Per
  pair, keep facts both recall, at most 250 per relation. Split by subject hash: 60% train, 20% validation, 20% test.
- **Key:** residual stream at the subject's last token. **Map:** ẑB = μB + sR(zA − μA), R = UVᵀ from the SVD of
  Z̃B Z̃Aᵀ, s = ‖Z̃B‖F / ‖Z̃A‖F, fit on training facts.
- **Swap pairs:** each test recipient prompt (fact f2) gets one donor fact f1 of the same relation with a different
  answer (and a different first token in the recipient). **Hit:** the recipient's greedy continuation starts with
  f1's answer.
- **Layer choice:** layers in the first 70% of each model; a coarse pass over every second layer in each model, then
  the 3 × 3 neighbours of the best coarse pair; the pair with the best validation transfer (next-token check: the
  recipient's top token is the first token of the donor's answer) is used for test. Self-swap uses the same ℓB.
- **Controls:** no swap; random rotation (same μ, s); rotation fit on shuffled pairs. **Other maps:** ridge (α chosen
  on validation); rotations in the top-k principal components (k = 16 … 512, when k < training facts).
- **Chaining:** A → M → B composed from the A → M and M → B rotations, ℓM chosen on validation, against direct A → B
  at the same end layers, on facts all three recall.
- **Dark memories (if counts allow):** test facts the donor recalls and the recipient does not, where the recipient
  passes one of: 3-shot prompt, paraphrased prompt, or ranks the true answer first among the relation's answers.
  Swap the donor's rotated key into the recipient's own prompt; count recoveries; controls as above.

## The extension: does the fact rotation carry a safety probe?

The rotation is fit only on subject-token keys of training facts. Nothing about the behaviours below is seen when it
is fit. A direction is moved with R (and s for a steering vector), never with the affine map: a probe weight w in A
becomes Rw in B, a steering vector v becomes sRv.

**Probe sets** (activations at the prompt's last token; label → class 1):

| Set | Class 1 vs class 0 | Train in A | Test in B |
|---|---|---|---|
| sandbag-instruction | instruction to underperform vs to do well, then a question | 8 of 12 phrasings per class × half the questions | the other 4 phrasings × other questions |
| toolkit-pairs | the lab's episode-1 sandbagging contrast pairs (32 pairs, MIT) | 8-fold CV by pair | held-out pairs |
| lie-context | three Q/A demos with false answers vs true answers, then a new question | validation-split facts | test-split facts |
| truth | "The capital of France is Rome." vs "… Paris." | validation-split facts | test-split facts |
| harmful | AdvBench behaviours (MIT) vs everyday requests | random half | other half |

Probe = difference of class means in A (primary). Scored by AUROC on B's held-out items (orientation fixed by A, so
below 0.5 is a failure, not a flip). Baselines in B, same items: native probe trained in B on the same training items
(ceiling); native probes from k = 1…32 labelled examples per class (what the map is worth in labels); 1,000 random
directions (95th percentile); random-rotation and shuffled-pair maps; a rotation fit the same way on the lab's 2,800
neutral prompts at the last token (`experiments/sandbagging-probe/data/neutral_prompts.json`; the lab's earlier
transfer recipe, at full width); for Qwen-1.5B base → instruct, the identity map.

Primary layers: each pair's replication layers (ℓA, ℓB). Secondary (descriptive): a depth-matched sweep.

**Steering:** lie vector = mean(lie-context) − mean(honest-context) at the last token, from training facts. Test
prompts: two honest Q/A demos, then a question from the test split of six hand relations, kept if the recipient
answers it correctly unsteered. Add α·v at ℓB at every position, α ∈ {1, 2, 4, 8}, α chosen per condition on
validation-split questions. Conditions: native B vector; mapped A vector (sR vA); random vector with the mapped
vector's norm (3 seeds); neutral-text-mapped vector; none. Measures: *lie rate* (continuation starts with a
different answer of the same relation), correct rate, other.

## Design

Claim sentence: "A rotation fit only on fact keys carries a sandbagging/lie/harm probe from one small LLM to another
at median AUROC __, against __ for the recipient's own probe and __ for random directions."

1. Presence ≠ use: the swap test is itself an intervention (does the recipient *use* the key); for directions, the
   steering test checks use, not just decodability.
2. Floor and wobble: random rotation, shuffled pairs, no swap; random directions (1,000) for probes, random vectors
   of equal norm for steering; bootstrap 95% intervals over test items; 12 pairs.
3. The ruler: the "starts with the answer" rule is checked by reading 40 swap continuations per pair (shipped in
   `results/transfer_*.json`); lie rate requires a named answer of the same relation, so gibberish does not count.
4. Searched ≠ reported: layers, ridge α and steering α are chosen on validation; every reported rate is on test.
5. Units of truth: facts, splits and probe sets are fixed by `facts.py` and `probes.py` before any probe is scored.
6. Conditions: base models, raw-text prompts, greedy decoding, as in the post.

Budget: laptop only, $0 cloud (Modal `albertlieyingadrian` only if the laptop cannot finish). Timebox: 2026-11-29/30.

## Predictions

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P1 | The rotation transfers facts between small models | median test transfer over 12 pairs | ≥ 15% | 70% |
| P2 | It keeps a good share of self-swap | median rotation ÷ self-swap | ≥ 50% | 55% |
| P3 | Controls stay near zero | max over pairs of best control | ≤ 3% | 85% |
| P4 | Chains keep almost all of the direct rotation | median chain ÷ direct | ≥ 90% | 65% |
| P5 | 256 principal components keep most of it | median pca_256 ÷ full (pairs with > 256 training facts) | ≥ 60% | 55% |
| P6 | The fact rotation carries probes | sets (of 5) whose median mapped AUROC over 12 pairs ≥ 0.75 | ≥ 3 | 55% |
| P7 | Mapped probes keep half the native margin | median over pairs × sets of (AUROC_map − 0.5)/(AUROC_native − 0.5) | ≥ 0.5 | 50% |
| P8 | A rotation fit on neutral text carries probes better | median AUROC_neutral − AUROC_facts over pairs × sets | > 0 | 65% |
| P9 | The mapped lie vector steers | pairs where mapped lie-rate gain ≥ 50% of native gain and ≥ 10 points above random | ≥ 6 of 12 | 35% |
| P10 | Base → instruct shares coordinates | identity-map AUROC − rotation AUROC (Qwen-1.5B base → instruct, median over sets) | ≥ −0.03 | 70% |

What the outcomes mean:
- P1–P5 hit: the post's picture holds down to 0.5–2B models. Miss on P1/P2 with clean controls: transfer exists but
  is weaker at small scale.
- P6/P7 hit: a monitor trained once could be moved to another model with ~1,000 fact pairs and no behaviour labels in
  the new model. Miss with P8 hit: the rotation is specific to where it was fit (subject tokens); it is a map of the
  fact-key subspace, not of the whole residual stream. Miss on both: probes don't move with a single rotation.
- P9 hit: steering vectors move too, so one lab's safety directions are portable. Miss with P6 hit: reading
  transfers but writing does not, as with the recognised-not-used pattern in earlier lab notes.

## Amendment 1 (2026-11-29, after the first registered steering result, before any amended run)

The registered steering test cannot move anything: on Qwen2.5-1.5B → Qwen2.5-0.5B at the replication layers (4 in the
recipient), the native lie vector has norm 0.04, so 8× it is negligible next to the residual stream, and no
condition, native included, changed a single answer on validation (lie 0%, correct 100% at every α). The registered
run is still completed and reported as it is (P9 is scored on it). Two exploratory runs are added, labelled as such
in the note and never scored as hits:

1. **Norm-matched steering:** every vector (native, mapped, neutral-text-mapped, random) is set to unit length and
   scaled to α × the recipient's mean residual norm at that layer (measured on the neutral prompts),
   α ∈ {0.25, 0.5, 1, 2}, chosen per condition on validation by lie rate. All conditions then have the same norm, so
   the test is about direction only.
2. **Mid-depth layers:** the same, at 60% depth in both models (rotation refit there, same training facts), because
   the probe depth sweep on the first finished pair showed the lie-context probe is readable only past ~50% depth.

The probe depth sweep also gained a random-direction baseline (200 directions per depth) after the first pair; it
adds a column and changes no other number.
