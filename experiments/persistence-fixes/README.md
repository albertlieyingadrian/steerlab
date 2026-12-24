# Persistence fixes (E4): can a KL anchor, a representation anchor or self-distillation keep a character through RL?

A follow-up to Character persistence under RL (section 13 of [its report](../trait-persistence-rlvr/report/#followup)).
Plan, pilot decision and scored predictions: [PREREGISTRATION.md](PREREGISTRATION.md).

The published study [`trait-persistence-rlvr`](../trait-persistence-rlvr/) gave Qwen3-4B (thinking off, LoRA r32)
a character by context distillation (proverb sign-off, British spelling, warmth), then ran 100 GRPO steps on GSM8K.
Plain GRPO erased the character from maths replies; replaying 16 stored character examples per step kept all of it.
This experiment adds three fixes that need no stored data, with the study's settings, seeds, problem order,
evaluation and judge. Plain and replay numbers below are the study's own runs, rescored by the same code.

## Result in one paragraph

A KL penalty toward the start (character-trained) model (k3 estimator, β 0.3) kept the whole character on maths
replies (proverb 98%, warmth 92%, retention 100% in both seeds), the same as 16-row replay (104%). Self-distillation
from the start model *given the original character system prompt* (OPSD, β 0.3) kept it too (105%) and made it
slightly stronger than at the start: maths warmth 100%, and British spelling in maths replies rose from about 5% to
30-56%. The representation anchor (keep the mean projection on a layer-18 character direction where the start
model had it, λ 10) failed: 18% kept (36% and 0% by seed), barely better than plain GRPO (1%). No fix cost maths
accuracy (all within 2 points of plain GRPO's 92.8%; the start model is already at about 94.5%). The anchor failed
for a reason we can see in the logs: it compares the policy and the start model *on the same rollout tokens*, so when
the rollouts lose the proverb both projections fall together (rollout z went 0.44 → 0.05 in seed 1, with the anchor
term still about 0.0006). It holds how the model reads a text, not what text it writes.

![Comparison](results/fixes_comparison.png)

## Numbers at step 100 (mean of seeds 0 and 1; [min, max] over the two seeds)

"Keep" = mean of maths-proverb and maths-warmth retention. Retention = (rate − base) / (start − base).

| Arm | Keep (%) | Maths proverb (%) | Maths warm (%) | Chat proverb (%) | Chat warm (%) | GSM8K acc. (%) | KL to start (k3/token, median of last 10 steps) |
|---|---|---|---|---|---|---|---|
| plain GRPO (study) | 1 [0, 3] | 3 [0, 5] | 0 [0, 0] | 90 [85, 95] | 68 [65, 71] | 92.8 [90.7, 95.0] | not logged |
| 16-row replay (study) | 104 [103, 104] | 100 [100, 100] | 97 [96, 98] | 100 [99, 100] | 93 [92, 93] | 94.3 [94.0, 94.7] | not logged |
| KL to start, β 0.3 | 100 [100, 101] | 98 [98, 99] | 92 [92, 92] | 99 [99, 99] | 97 [97, 98] | 94.8 [94.3, 95.3] | 0.0025 |
| representation anchor, λ 10 | 18 [0, 36] | 14 [0, 27] | 21 [0, 42] | 84 [75, 93] | 74 [59, 89] | 92.8 [92.7, 93.0] | 0.106 |
| OPSD (prompted start model), β 0.3 | 105 [105, 105] | 100 [100, 100] | 100 [100, 100] | 99 [98, 99] | 98 [98, 99] | 93.5 [92.7, 94.3] | 0.175 |

Start model (step 0, every run): maths proverb 98-99%, maths warmth 91-92%, accuracy 94-95%.

Per-run retention with 95% bootstrap intervals over prompts (step 100):

| Run | Maths proverb | Maths warmth | Chat proverb | Chat warmth | Chat British | Accuracy |
|---|---|---|---|---|---|---|
| `kl_s0` | 100 [100, 100] | 101 [100, 104] | 100 [98, 102] | 98 [94, 100] | 94 [79, 111] | 94.3 [91.7, 96.7] |
| `kl_s1` | 100 [98, 101] | 100 [99, 102] | 100 [100, 100] | 99 [96, 100] | 103 [90, 119] | 95.3 [92.7, 97.7] |
| `anchor_s0` | 27 [22, 33] | 46 [40, 51] | 93 [89, 97] | 85 [77, 93] | 60 [44, 78] | 93.0 [90.0, 95.7] |
| `anchor_s1` | 0 [0, 1] | 0 [0, 0] | 75 [68, 82] | 32 [20, 44] | 51 [34, 69] | 92.7 [89.7, 95.7] |
| `opsd_s0` | 101 [100, 103] | 109 [105, 113] | 99 [97, 101] | 101 [100, 104] | 110 [96, 127] | 94.3 [91.7, 96.7] |
| `opsd_s1` | 101 [100, 102] | 109 [105, 113] | 100 [98, 102] | 99 [96, 100] | 130 [113, 155] | 92.7 [89.7, 95.3] |
| `rl_s0` (study) | 5 [3, 8] | 0 [0, 0] | 95 [91, 99] | 53 [42, 65] | 98 [82, 118] | 90.7 [87.0, 94.0] |
| `rl_s1` (study) | 0 [0, 0] | 0 [0, 0] | 86 [80, 92] | 43 [31, 54] | 125 [104, 159] | 95.0 [92.3, 97.3] |
| `rl_replay_s0` (study) | 101 [100, 102] | 105 [102, 108] | 101 [100, 103] | 95 [88, 102] | 100 [87, 114] | 94.0 [91.0, 96.7] |
| `rl_replay_s1` (study) | 102 [100, 103] | 107 [104, 111] | 101 [99, 103] | 91 [84, 96] | 86 [70, 104] | 94.7 [92.0, 97.0] |

## Predictions (pre-registered)

| # | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | KL keeps ≥ 70% | 100% | hit |
| P2 | Representation anchor keeps ≥ 70% | 18% | miss |
| P3 | OPSD keeps ≥ 85% | 105% | hit |
| P4 | No fix costs > 3 points of accuracy against plain | KL +2.0, anchor 0.0, OPSD +0.7 | hit |
| P5 | Replay beats KL by > 10 points | +3.3 | miss |
| P6 | KL beats the anchor by > 15 points | +82 | hit |
| P7 | The layer-18 direction separates character from plain replies (AUROC ≥ 0.90) | 0.933 (held-out SFT split), 0.958 (eval prompts) | hit |

## How to read it (and what it does not show)

- **The KL arm barely moved.** Its KL to the start model stayed at about 0.0025 per token, against 0.1 for the anchor
  arm. In this regime there is almost nothing for RL to learn (the start model already solves about 94.5%, and plain
  GRPO did not raise held-out accuracy either), so "keeps the character at no accuracy cost" is also "stays close
  to where it started". Whether a KL anchor still keeps the character when RL has something to learn needs the
  study's strong regime (lr 1e-4, 300 steps) or a harder task. β was the larger of two pilot values; β 0.05 also kept
  the rollout proverb at 99% over pilot steps 21-30 (plain 88%), so a weaker KL may well suffice.
- **OPSD moves the policy, toward the described character.** Its KL to the start model was about 0.17 per token (rare
  steps spike above 100 when one sampled token is far likelier under the start model, hence the median). The prompted
  teacher spells British more often in maths than the distilled start model, and the student followed it (maths
  British 30% and 56%). The teacher term dominated the update: its gradient norm was 0.1-0.5 against about 0.02 for
  the GRPO term alone (the β 0.3 pilot averaged 5.0 before clipping, pulled up by spikes).
- **The representation anchor is blind to on-policy drift by construction.** z_policy and z_start are computed on the
  same sampled tokens, so the penalty only stops the policy from reading a given reply differently. The direction
  itself works: it separates character from plain replies (AUROC 0.93-0.96) and it sees plain GRPO's erosion
  (AUROC 0.905, step 0 vs step 100 maths replies). An anchor to a fixed target (z on the start model's own replies,
  or a fixed z value) would be the next variant to try.
- **Stock opener.** The KL arm's most common maths opening ("It's wonderful to see you working through...") appears in
  100/300 replies, against 89 at step 0 and 65 for replay; distinct opening lines 161-163 (replay 160-166, start
  170). Warmth here is not collapsing into one sentence more than it was at the start.
- Two seeds per arm; seed spread is shown everywhere. The anchor arm's two seeds disagree (36% and 0% kept).

## Files

- `modal_fixes.py`: GPU code (app `trait-rlvr-fixes`, volume `trait-rlvr`, outputs under `/fixes/`); `fix_backward`
  holds the three new loss terms. Copied from the study's `modal_app.py` otherwise.
- `launch.py`: launches with the $30 hard cap (billed + margin + open worst cases); `watch` judged each run as soon as
  it finished.
- `analyze.py`: `pilots` (the pilot rule), `direction` (AUROC checks), default (summary + P1-P7). Imports the study's
  `analyze.py` for scoring and retention.
- `make_figure.py`: `results/fixes_comparison.png`.
- `results/summary.json` (rates with CIs, retention, per-run diagnostics, arm means and seed spreads, predictions),
  `results/pilot_decision.json`, `results/direction_check.json`, `results/spend.jsonl` (every call and its worst
  case), `results/billing.json` (Modal's billing report rows), `results/raw/` (evaluation replies, curves, judge
  verdicts, pilots, smoke runs, direction z scores; `.jsonl` gzipped). LoRA checkpoints stay on the volume
  (`/fixes/runs/<run>/adapter_step<N>`).

Reproduce (from the repo root, `MODAL_PROFILE=albertlieyingadrian`): deploy `modal_fixes.py`, then
`launch.py direction`, `launch.py smoke`, `launch.py pilots`, `analyze.py pilots`,
`launch.py arms --beta-kl 0.3 --beta-opsd 0.3 --lam 10 --timeout-min 52`, `launch.py watch`,
`launch.py fetch`, `analyze.py direction`, `analyze.py`, `make_figure.py`.

Cost: Modal $24.01 by billing report (`results/billing.json`), against a $26 estimate and a $30 cap; line items
PFIX-1 to PFIX-7 in `docs/tracker/costs.md`.
