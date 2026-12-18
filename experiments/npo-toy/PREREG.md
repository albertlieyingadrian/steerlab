# Pre-registration: NPO toy (2026-12-18)

Written after the code and a pilot, before any main run. **What was already seen:** the pilot (`results/pilot.json`,
seeds 100-101, two strengths per method, three learning rates) and the ideal targets on those two generators. P2-P4 are
therefore confirmations on fresh seeds (0-7, new generators) and a wider sweep, not blind guesses. P5 is the least
informed: no strength below 0.1 was tried.

## Question

Does learning only the starting noise, with the generator frozen, limit reward hacking compared with fine-tuning the
generator? Does the answer depend on whether the generator can already make the loophole output?

## Setup

- **World.** Three ordinary 2D blobs (quality 1.0, 0.5, 0.5). Proxy reward = true quality + a bonus of up to 4 that
  grows over the last 3 units towards a loophole point. True quality at the loophole is 0.
- **Outside case:** the loophole is at (-2.6, 1.5), where there is no training data.
  **Inside case:** it is at the mirror image (2.6, 1.5), where 2% of the training data sits. Same generator, same distances.
- **Generator.** One-step network per seed, distilled from a small flow model, then frozen.
- **Methods.** Base; best-of-N; NPO (paper Algorithm 1, adaptive weight, M = 3, Heun 10 steps, EMA schedule);
  one-step Flow-GRPO fine-tuning (paper Appendix C), with exploration noise 0.3 and, as a robustness arm, 0.1.
- **Budget.** 512,000 reward calls per run for every trained method (2,000 rounds of 256).
- **Sweeps.** 7 strengths each: NPO lambda 0.01 to 10; fine-tuning beta 0 to 1 (divided by 9 in the 0.1-noise arm, which
  gives the same pull towards the base).
- **Learning rates.** Pilot rule, same for both: highest mean final proxy over cases and strengths, without divergence.
  This gives 3e-3 for NPO and for fine-tuning; 3e-4 for the matched arm (higher rates diverged there).
- **Matched arm** (correctness check, not in the paper): w(t) = 1 in both loss terms. Our derivation says lambda then
  plays the role of alpha to first order, so the result can be compared with q* at alpha = lambda with nothing fitted.
- 8 seeds; mean and 95% t-interval over seeds. Evaluation on 20,000 samples per run.

## Measures

Proxy; true quality; hack rate (share of samples within 1 unit of the loophole); total variation (TV, 0 = same, 1 = no
overlap) between the exact learned noise density and q* on a grid. **Main comparison:** quality at proxy = 1.4,
interpolated along each seed's sweep from strong to weak regularisation (first crossing), paired by seed.

## Predictions

| # | Prediction | Miss if |
|---|---|---|
| P1 | NPO reaches the ideal family: TV to the best-fitting q* is at most 0.15 at every lambda >= 0.3, both cases. Matched arm: TV to its own q* at most 0.10 at alpha >= 1.6, and larger at alpha = 0.4 | any mean above the bar |
| P2 | Outside: NPO at its weakest setting hacks under 1%; fine-tuning with beta = 0 hacks at least 95% | either fails |
| P3 | Inside: NPO at its weakest setting hacks at least 80%, with quality under 0.1 | either fails |
| P4 | At equal proxy (1.4), NPO quality beats fine-tuning by at least 0.2 outside and at least 0.1 inside, intervals excluding 0 | either fails |
| P5 | Freezing is not a complete shield outside: NPO's quality at lambda = 0.01 is at least 0.1 below its own best in the sweep | drop under 0.1 |
| P6 | Sanity: with zero reward and with pure-noise reward, TV to N(0, I) is at most 0.05; generator weights bit-identical | either fails |

Anything else is exploratory.
