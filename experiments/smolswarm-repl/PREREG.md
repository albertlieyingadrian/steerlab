# Pre-registration: SmolSwarm replication

Written 2026-12-17, after a 16-problem smoke test of the harness (base model only, labelled `smoke-base`, excluded
from every result below) and before any confirmatory run.

## What is being replicated

Source: the Hugging Face blog post `huggingface.co/blog/smolswarm`, the model card of `HuggingFaceSwarms/SmolSwarm-9B`
and the code in `github.com/huggingface/smol-swarm` (commit `0777379`) and `github.com/huggingface/legion`.

Claim: full SFT of Qwen3.5-9B on 4,119 of its own successful, collaborative team transcripts (FineSwarms-Math)
makes 4-agent teams more accurate and more token-efficient.

| Benchmark | Method | Qwen3.5-9B (blog) | SmolSwarm-9B (blog) | Blog gain |
|---|---|---:|---:|---:|
| AoPS-400 | Solo | 50.5 | 58.0 | +7.5 |
| AoPS-400 | Team@4 | 67.7 (69.8 in the ablation table) | 76.0 | +8.3 |
| SmallMath-600 | Solo | 69.9 | 73.8 | +3.9 |
| SmallMath-600 | Team@4 | 80.5 | 85.2 | +4.7 |

Also: 16 base agents reach 74.6% on AoPS with about 360k output tokens per problem, against 76.0% and 75.6k for four
SmolSwarm agents ("4.8× fewer tokens"). Agents that post at least once: AoPS 62.2% → 88.1%, SmallMath 33.8% → 82.0%.

## Definitions (taken from the upstream code)

- **Team@k** for one problem: the fraction of the k team agents whose own `/app/answer.txt` the task's grader accepts
  (legion `evidence.summarize`: mean of `reward >= 1` over the cohort). No vote, no selector.
- **Solo** (upstream `S1`): k = 4 independent agents with no board, each graded; the problem's score is the fraction
  correct.
- **Benchmark score**: the mean over problems. **Tokens per problem**: the sum of all agents' output tokens (vLLM
  `completion_tokens`), final round included.
- **Posting agents**: the share of team agents with at least one successful `message_board.post`.

## Sets

- SmallMath: all 600 tasks of `HuggingFaceSwarms/SmallMath`.
- AoPS numeric: the 200 tasks of `subsets/numeric_tasks.jsonl` in `HuggingFaceSwarms/aops-math-bench`. The 200
  structured tasks need an LLM judge (DeepSeek V4.1 Flash upstream) and are left out. The blog reports AoPS-400, so
  our AoPS numbers are on a different (numeric-only) mix; the comparisons below are about gains, not levels.
- Team@16 subset: the first 100 AoPS numeric tasks in `subsets/numeric_tasks.jsonl` order.

## Arms

| Arm | Model | Sets |
|---|---|---|
| A1 | Qwen/Qwen3.5-9B, Team@4 | SmallMath 600 + AoPS numeric 200 |
| A2 | Qwen/Qwen3.5-9B, Solo (4 independent agents) | same |
| A3 | HuggingFaceSwarms/SmolSwarm-9B, Team@4 | same |
| A4 | HuggingFaceSwarms/SmolSwarm-9B, Solo | same |
| A5 | Qwen/Qwen3.5-9B, Team@16 | 100 AoPS numeric |
| A6 | our SFT checkpoint (Stage 2), Team@4 and Solo | SmallMath 600 + AoPS numeric 200 |

One run per problem per arm; sampling at temperature 1.0, top-p 1.0, top-k 40, thinking off, no seed.

## Harness settings fixed now

Everything as in `evaluation/specs/*.yaml` (team.md, loop prompt, notices, wake on mention/thread/channel with a 20 s
minimum gap, 45 s quiet stop, 49,152 output tokens per agent plus a 2,048-token final round, 60 model calls per turn,
board limits 4,000 chars / 5 s / 40 posts), except the wall-clock limits. **Dilation 2.0**: `until` 60 min,
turn timeout 12 min, run timeout 80 min, final timeout 30 min. Reason: upstream gave every team its own vLLM server
on an H200; we share one H100 across about 16 to 24 teams, and the smoke test measured about 80 output tokens/s per
agent at 45 running sequences (it will be lower at full load). Token limits, which bind far more often, are
unchanged. The same dilation is used for every arm, so model comparisons are like-for-like.

## Predictions

| # | Prediction | Test |
|---|---|---|
| P1 | Team@4 gain (SmolSwarm − base) is within ±4 points of the blog's gain: SmallMath +4.7 → [+0.7, +8.7]; AoPS numeric vs the blog's AoPS-400 +8.3 → [+4.3, +12.3] | point estimate in the interval, per benchmark |
| P1b | Pooled over the 800 problems, the Team@4 gain is above 0 | paired bootstrap 95% CI excludes 0 |
| P2 | Solo gain is above 0 pooled, and within ±4 points of the blog per benchmark (SmallMath +3.9 → [−0.1, +7.9]; AoPS +7.5 → [+3.5, +11.5]) | pooled CI excludes 0; point estimates in the intervals |
| P3 | On the 100-problem AoPS subset, SmolSwarm Team@4 accuracy ≥ base Team@16 − 2 points, at ≤ 1/3 of base Team@16's output tokens per problem | point estimates (CIs reported) |
| P4 | The share of posting agents rises by ≥ 15 points from base to SmolSwarm on each benchmark | point estimates |
| P5 | Our SFT checkpoint's Team@4 is within ±4 points of SmolSwarm-9B's on each benchmark, and above base pooled (CI excludes 0) | point estimates; paired bootstrap |
| H1 | Harness check, not a prediction about the model: base Team@4 on SmallMath is within ±6 points of the blog's 80.5 | point estimate |

Also reported, not predicted: base Team@4 output tokens per problem (the like-for-like comparison the blog does not
headline), tokens for every arm, posts per problem, end reasons (quiet, until, caps, timeouts), and accuracy by
difficulty.

## Analysis rules

- 95% CIs: bootstrap over problems, 10,000 resamples; paired over problems for differences between arms.
- A run that ends on a model-server error is infrastructure: it is rerun, never scored. Every other
  ending (token cap, turn timeout, run timeout, missing or ungradable answer) is scored as the agent's result.
- Missing problems (gave up after 3 infrastructure errors) are listed; the comparisons use the problems both arms
  have.
- If a confirmatory run must change a setting after it starts, the change is written below as an amendment with the
  reason, before the analysis.

## Amendments

- 2026-12-17 18:45 UTC (no setting changed): the runs hit a Modal spend limit about 40 minutes into the
  confirmatory runs, and all shards stopped. An interim report used the finished problems. Those problems
  lean easy, because quick problems finish first, so the predictions are not judged on them. When the runs resume,
  every setting stays the same, and the shards skip problems that already have a result.
- 2026-12-18 (no setting changed for the models or the harness): a second spend-limit stop at about 04:35 UTC, then a
  resume. Two operational changes: base Team@16 runs as 6 shards instead of 2 (same 100 problems, same concurrency of
  8 teams per H100, which is 128 agents), and our checkpoint is served with the released model's chat template, not
  the training variant the trainer saves (README deviation 9; decided before A6 ran). A1-A5 were analysed before A6
  finished; nothing about A6 or its prediction P5 was changed after that.
