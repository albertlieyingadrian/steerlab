# J-Lens loudness replication: pre-registration (2026-12-07)

Written and committed before any paid run. A smoke run (36 states end to end, a 2-context lens fit) may run after this
file is committed, to check memory, parsing and timing; none of its numbers are scored. Two settings are fixed from
the smoke by the rules below (thinking-token cap, lens-fit size); everything else is fixed here.

Paper: *Model Internals Speak Volumes: J-Lens Loudness Predicts Decodability*, arXiv 2611.38349 (v1, 2026-11-27).
Code: github.com/AlexDimofte19/Model-Internals-Speak-Volumes-J-Lens-Loudness-Predicts-Decodability, commit `a937e74`
(Apache 2.0), read 2026-12-07. The Jacobian lens is from *Verbalizable representations form a global workspace in
language models*, arXiv 2607.15495, with its reference package `jlens` (github.com/anthropics/jacobian-lens, commit
`581d398`, Apache 2.0).

## What the paper claims (on GPT-OSS-20B and Qwen3.6-35B-A3B grid-world agents)

| # | Claim | Paper's number |
|---|---|---|
| C1 | Next-action probe accuracy rises steadily with direction loudness (deciles of held-out tokens) | GPT-OSS: "almost monotonically" for every probe |
| C2 | Loud positions are more decodable than random ones at every layer (probe sweep) | +0.12 to +0.16 (GPT-OSS), up to +0.25 (Qwen3.6) |
| C3 | The loudest layer lies on the plateau of highest decodability | GPT-OSS l* = 15 at .800 / .857, best layer 17 at .818 / .873 |
| C4 | Loudness is signal-specific: grid loudness does not predict direction decodability | ρ(direction, grid loudness) ≈ 0.04 |
| C5 | The same holds for an environment label (goal left or right of the agent) | GPT-OSS goal-side probe .60 → .91 across deciles |
| C6 | The J-Lens trend survives removing direction words and their ±2 neighbours; the logit lens's does not (GPT-OSS) | Appendix Fig. 10 |
| C7 | J-Lens-selected positions beat logit-lens-selected ones for every probe | Table 1 |
| C8 | The J-Lens alone does not decode the action (used as a classifier it is near chance) | .266 (GPT-OSS), .332 (Qwen3.6) |

## Setup (fixed)

- **Model:** `Qwen/Qwen3-4B` (36 layers, d = 2560), thinking mode, bf16. One model, not two.
- **Environment:** our own generator with the paper's prompt (Appendix B), rendered with Qwen3's chat template. Sizes
  5, 7, 9 (the paper: 5 to 15), complexity 0.0 to 1.0 in steps of 0.2, interior walls with probability 0.4 × c, agent
  and goal at least 2 steps apart and connected. 40 states per cell, 720 in all; 20% per cell held out (144 eval,
  576 train), split by state. Single states, not trajectories.
- **Generation:** vLLM 0.11.0, temperature 0.6, top-p 0.95, top-k 20, min-p 0, repetition penalty 1.0 (Qwen3's
  thinking-mode settings), one sample per state, seed = state index. **Cap:** 6,144 new tokens, unless more than 10%
  of smoke chains hit it, in which case 8,192. Chains that never close `</think>` are dropped and counted.
- **Lenses.** P (primary): a J-Lens fitted here on the model's own train-split chains, as the paper does: the
  instruction prefix excluded from the average (`skip_first`), a window of 384 tokens after it (the grid and the
  opening of the thinking), target = last layer, `jlens.fit` in two halves for a split-half check. **Size:** as many
  contexts as fit in 60 H100-minutes by the smoke's timing, at least 24 and at most 54, balanced over the 18 cells.
  W: the released WikiText J-Lens for Qwen3-4B (`neuronpedia/jacobian-lens`). logit: the logit lens.
- **Vocabularies.** V_d: the authors' GPT-OSS direction list (446 strings) kept where a string is one Qwen3 token
  (260 tokens). V_g: the authors' pruned grid list (642 strings → 456 tokens). No overlap. A 24-token anchor list
  (up/down/left/right in 3 casings, ± leading space) as a robustness check. Built by `build_data.py`.
- **Loudness** (eq. 2): log of the lens probability mass on V at every layer and every thinking token.
  **l\*** = argmax over layers of the mean over chains of the mean over positions of P-direction loudness.
- **Selections at l\*** per chain: the N = 30 loudest positions under P, under the logit lens, under W, and 30 at
  random. Held-out chains also get a uniform 50% sample of their positions (the decile set).
- **Label (local belief):** cut the thinking after position p, append `\n</think>\n\n{"action": "`, take the greedy
  next token among UP / DOWN / LEFT / RIGHT. **Goal side:** goal column < agent column → LEFT, > → RIGHT, equal →
  dropped.
- **Probes** (paper recipe): standardised inputs, linear (multinomial logistic) and MLP (1 hidden layer, 1024 ReLU),
  AdamW lr 3e-4, weight decay 1e-3, 50 epochs, batch 256, class-balanced cross-entropy, final epoch, 3 seeds.
  Balanced accuracy throughout (chance 0.25; goal side 0.5).
- **Layer sweep:** direction and goal-side probes at all 36 layers on the P positions (ranked once at l*) and on the
  random positions, 3 seeds.
- **Deciles:** all held-out labelled tokens pooled, binned by loudness deciles, accuracy per decile with 95%
  bootstrap intervals over chains (300 resamples). Per-token predictions come from seed 0.

## Tests (pass/fail fixed now)

| Test | Claim | Passes if |
|---|---|---|
| T1 | C1 | For the 8 direction probes (4 training criteria × 2 architectures), binned by P-direction loudness: Spearman ρ(decile, accuracy) ≥ 0.7 and decile 10 − decile 1 > 0 with its bootstrap interval above 0, for at least 6 of 8 probes, including both probes trained on random positions |
| T2 | C2 | Sweep: P positions beat random positions at all 36 layers, for both architectures (direction, mean of 3 seeds) |
| T3 | C3 | Sweep accuracy at l* is within 0.02 of the best layer's, for both architectures (direction, P positions) |
| T4 | C4 | Binned by P-grid loudness, the random-trained probes' decile 10 − decile 1 is less than half of their difference under direction loudness, and |Spearman(direction, grid loudness)| at l* < 0.3 |
| T5 | C5 | Goal-side probes trained on random positions (both architectures): decile 10 − decile 1 under P-direction loudness > 0 with interval above 0 |
| T6 | C6 | With V_d tokens and their ±2 neighbours removed, T1's decile 10 − decile 1 for the random-trained probes stays > 0 with interval above 0 |
| T7 | C7 | All 8 direction probes are more accurate on P-selected than on logit-selected held-out positions |
| T8 | C8 | The P lens as a classifier (highest-rated action token at l*) scores below 0.40 balanced accuracy |

**J-Lens vs logit lens (the extra question):** T7, plus T1 and T6 rerun with logit-lens loudness, plus the logit
lens's own layer profile. "The J-Lens matters" if T7 passes and the logit lens fails T6 while P passes it. "The logit
lens does as well" if T7 fails and the logit lens passes T1 and T6. Anything else is reported as mixed. W is reported
beside P throughout as "does the fitting corpus matter".

## Predictions (written before any run)

| # | Prediction | P(true) |
|---|---|---|
| P1 | T1 passes | 0.70 |
| P2 | T2 passes (all 36 layers, both architectures) | 0.55 |
| P3 | T3 passes | 0.60 |
| P4 | T4 passes | 0.65 |
| P5 | T5 passes | 0.65 |
| P6 | T6 passes | 0.50 |
| P7 | T7 passes (J-Lens beats the logit lens at picking positions) | 0.40 |
| P8 | T8 passes | 0.70 |
| P9 | l* lies between layers 12 and 27 (35-75% of depth) | 0.75 |
| P10 | W's loudest direction layer is within 3 layers of P's | 0.60 |

Why P7 is low: in an earlier, unpublished reproduction of the J-Lens paper here, the logit lens matched or beat the
J-Lens on dense Qwen3-4B checkpoints at recovering hidden intermediates.

## What would change the plan

- Fewer than 400 chains finish thinking: raise the cap to 8,192 for the unfinished states once, and say so.
- A stage fails: fix and rerun that stage only; every stage resumes from the volume. Each attempt goes in the ledger.
- Cost: point estimate $13.6, written down before any paid run; the launcher refuses past $25 (approved cap).
- Anything changed after reading results is labelled post hoc in the note.

## Edits after registration

- 2026-12-07, after the results were published: the cost line above was reworded to drop a lab-only file path for
  the public copy. No setting, test or prediction changed.
