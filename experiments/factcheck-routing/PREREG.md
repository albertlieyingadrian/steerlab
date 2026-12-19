# Plan: an AI fact-checker, a crowd, and a router between them

The predictions and the main design were written on 2026-12-16, before any model was run on these statements. For publication, internal links were removed and the wording
was shortened; no prediction, measure or rule was changed. The amendments came later and are labelled.

## Question

On a public set with real judgments from crowd workers and verdicts from expert fact-checkers: how much of the gain of a perfect router beats the gain a coin flip would
bring, and how much of it can a router that only sees the AI's confidence collect?

## Data

The crowdsourcingTruthfulness release (github.com/KevinRoitero/crowdsourcingTruthfulness), studies SIGIR2020 (120 PolitiFact and 60 RMIT ABC Fact Check statements) and
CIKM2020 (60 PolitiFact statements about COVID). Binary labels: true and mostly true against mostly false, false and pants on fire. Half true is left out of the main analysis
and kept in a three-way side analysis. A committee is k workers (1, 3 or 5), majority vote, ties broken at random, drawn again in every bootstrap draw.

## Judges

Qwen3-8B and Qwen3-32B (thinking off) and gpt-oss-20b, with no search. Confidence is P(True) from the answer token, with every spelling of True and False summed, plus eight
samples at temperature 0.7. The statements and their verdicts are older than the models, so AI accuracy is an upper bound.

## Measures

- AI alone; crowd alone.
- Perfect router: right when either is right.
- Coin ceiling: the perfect router with the crowd replaced by coin flips.
- Real complementarity: the first minus the second.
- Confidence router: hand the AI's least confident q% to the crowd, with q = 15% or q chosen by five-fold cross-validation.
- Logistic router on AI confidence and committee agreement, five-fold cross-validation.
- Gain is measured against the better single source, with 95% bootstrap intervals over statements.

## Predictions

- P1. The AI alone beats a committee of three on the binary task.
- P2. With one worker, the perfect router beats the coin ceiling by under 3 points, and the margin grows with k.
- P3. The 15% confidence router gains 0 to 2 points over the better single source, and the interval includes 0.
- P4. Human and AI errors correlate less (phi) than the errors of two AI judges.

## Amendments

- A1, prompt. The first wording made Qwen3-8B answer False on all six smoke statements, five of which are in the main set (their labels were printed). It became "Is the
  following claim accurate? Use only what you already know." It was re-checked only on the 50 in-between statements, which the main analysis leaves out, and frozen before the full run.
- A2, worker pooling. Committees draw from all of a statement's workers across the three rating scales. Each vote is first turned into true, false or midpoint.
- A3, confidence ties. Ties are broken by agreement among the eight samples, then by a fixed random order.
- A4, CIKM2020 values. The plan said to subtract 1 from the task values. The detailed table already stores 0 to 5, so no shift was applied; the code checks that values and labels agree.
