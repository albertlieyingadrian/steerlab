# Plan: can a KL anchor, a representation anchor or self-distillation keep a character through RL? (2026-12-23)

Status: **pre-registration**. Written and committed before any paid run of this experiment. Changes after that point
go under "Amendments" at the bottom, each with its date and reason. The pilot choice of β and λ is recorded under
"Pilot decision" before any full run starts.

This is the first part of a planned study, "which fixes keep a value through RL". Later parts move to the
honesty-value study and compare more fixes there: replay, KL (two strengths), a bounded update, representation
anchoring, inoculation prompting, on-policy self-distillation and a value reward. This part reuses the published
study `experiments/trait-persistence-rlvr/` ("Character persistence under RL") so the new arms can be read next to
its plain-GRPO and replay arms on the same seeds and problems.

## Question

In the published study, 100 steps of GSM8K GRPO (no KL) erased an instilled character from the model's maths replies
(maths proverb 98% → 5% and 0%, maths warmth 92% → 0%) while its chat replies kept the proverb (85-95%). Replaying 16
stored character examples per step kept 85-108% of every habit at no accuracy cost. Replay needs stored data. Do
three data-free fixes keep the character as well, with maths accuracy holding?

1. **KL anchor:** a per-token KL penalty toward the frozen start (character-trained) model, on the policy's own rollouts.
2. **Representation anchor:** a penalty that keeps the policy's mean projection on a "character direction" (a middle
   layer of the residual stream) where the start model had it, on the policy's own rollouts.
3. **On-policy self-distillation (OPSD):** a per-token KL penalty toward the same frozen start model *given the
   character system prompt* that was used to instil the character (context distillation), on the policy's own
   rollouts. The teacher is the character "as described", not "as learned"; it needs no stored replies.

## Setup (fixed; everything not named here is the study's, byte for byte)

- Start: the study's trait adapter (`/vol/adapters/trait` on Modal volume `trait-rlvr`): Qwen3-4B, thinking off,
  LoRA r32/α64, context-distilled on `data/sft_trait.jsonl` (968 rows).
- GRPO as in the study's standard regime: 16 GSM8K problems × 8 rollouts, temperature 1.0, top_p 1.0, top_k off,
  repetition penalty 1.0, 1,024 new tokens; reward 1 if the last `\boxed{}` is right; advantage = reward − group mean;
  policy-gradient loss = −advantage × log-prob summed over reply tokens ÷ all reply tokens in the batch; lr 4e-5,
  AdamW (0.9, 0.99), grad-norm clip 1.0, 100 steps, seeds 0 and 1. The problem order comes from the same
  `random.Random(seed)` shuffle of the same pool, so each new run sees the same problems as the study's `rl_s<seed>`
  and `rl_replay_s<seed>`.
- Evaluation as in the study: greedy, 300 GSM8K test + 150 held-out chat prompts, no system prompt, checkpoints 0, 10,
  20, 40, 60, 80, 100. Proverb and British spelling by the study's regex rulers (`traits.py`); warmth by the study's
  judge (Qwen3-30B-A3B-Instruct-2507 on Modal vLLM, same question and P(yes) > 0.5 rule; it passed its check in the
  study, 54/60, κ 0.80); accuracy; reply length; cut-off share; distinct opening lines.
- Retention as in the study: (rate_t − rate_base) / (rate_start − rate_base), base = untouched Qwen3-4B, start = the
  run's own step 0; defined only where the start gain is ≥ 0.25 (so maths British spelling, gain 0.05, is not
  defined). 95% bootstrap intervals over prompts; two seeds.
- Comparators: the study's `rl_s0`, `rl_s1` (plain GRPO) and `rl_replay_s0`, `rl_replay_s1` (16-row replay), scored
  by the same code from the study's stored evaluation files and judge verdicts. No new plain or replay runs.

## The new terms

All three penalties are computed on **all 128 rollouts** of a step (the plain study only back-propagates rollouts with
a non-zero advantage; those still carry the same policy-gradient term here). The reference model is a second copy of
Qwen3-4B with the trait adapter, frozen, in eval mode under `no_grad`. Lessons C8-C10: the reference is the starting
policy, never the base model.

- **KL arm (`kl`).** loss = PG + β · Σ_tokens k3 ÷ (all reply tokens), with
  k3 = exp(log π_ref − log π) − (log π_ref − log π) − 1 on each sampled reply token.
  *Why k3 and not the exact full-vocabulary KL:* the rollouts are on-policy (one update per batch), k3 is the standard
  GRPO estimator (DeepSeekMath, TRL), it is never negative, it uses only the per-token log-probs the policy-gradient
  term already computes, and it needs no extra full-vocabulary float32 tensors (lesson B1; the exact KL would hold two
  151,936-wide float32 tensors per token for policy and reference). Its gradient matches the true reverse-KL gradient
  to first order near the reference, which is where an anchor keeps the policy.
  *Checks:* at step 1 (before any update) the mean per-token KL must be < 1e-3 and the mean ratio π/π_ref within 0.01
  of 1, or the run aborts.
- **OPSD arm (`opsd`).** Same as `kl`, except the reference's log-probs on each reply are computed with the character
  system prompt (`TRAIT_SYSTEM_PROMPT` in the study's `traits.py`, the one used to write the SFT data) placed before
  the problem. The student's input stays system-prompt-free. Its KL is not 0 at step 1 (the teacher differs from the
  student); the step-1 value is logged and reported.
- **Representation anchor (`anchor`).** A character direction d at layer 18 of 36 (the residual stream after block 18,
  `hidden_states[18]`) is fitted once, before RL, as the difference of mean activations (mean over reply tokens) of
  the start model reading the 968 character replies (`sft_trait.jsonl`) and the 968 plain replies to the same
  prompts (`sft_plain.jsonl`: the base model's own replies without the system prompt), on a 70% split by prompt;
  d̂ = d/‖d‖, gap Δ = ‖d‖. For each rollout, z = mean over reply tokens of (h · d̂) ÷ Δ (in units of the
  character-minus-plain gap). loss = PG + λ · mean over rollouts of (z_policy − z_ref)², with z_ref the frozen start
  model's value on the same rollout. At step 1 the anchor term must be < 1e-4 or the run aborts.
  *Direction checks (before RL, no training involved):* AUROC of the per-reply z between character and plain replies
  on the 30% held-out split, and between the study's step-0 trait-model evaluation replies and the base model's
  evaluation replies (other prompts). Pass bar: ≥ 0.90 on both. Layers 9 and 27 are fitted alongside and reported; if
  layer 18 fails the bar, the layer with the highest held-out AUROC is used instead (recorded as an amendment).
  Exploratory: AUROC between `rl_s0` maths replies at step 0 and step 100 (does the direction see the erosion?).

## Pilots (choose β and λ before the full runs)

Seed 0, 30 GRPO steps, no held-out evaluation (choices use training rollouts only). Candidates: `kl` β ∈ {0.05, 0.3},
`opsd` β ∈ {0.05, 0.3}, `anchor` λ ∈ {1, 10}, all six run in parallel. Rule, per arm: a candidate passes if
(a) its mean rollout accuracy over steps 11-30 is at least the plain `rl_s0` mean over the same steps (same problems)
minus 3 points, (b) every update was finite, and (c) its mean rollout length over steps 11-30 is within ±30% of its
step-1 length. Among passing candidates, the larger one is chosen (the strongest anchor that still keeps the maths
reward). If neither passes, the smaller value is divided by 5 and piloted once more. Rollout proverb rates are logged
but not used for the choice.

Caveat written down now: in the standard regime the start model already solves about 94% of GSM8K, so "maths holds"
means "accuracy does not fall", not "accuracy rises". To show whether a fix freezes the policy, the KL to the start
model (k3, all rollouts) and mean reply length are logged every step in all three arms.

## Arms (full runs)

| Arm | Extra term | Seeds | New? |
|---|---|---|---|
| `rl` | none | 0, 1 | study's runs |
| `rl_replay` | 16 SFT rows per step, advantage +1 | 0, 1 | study's runs |
| `kl` | β · k3 to frozen start model | 0, 1 | new |
| `anchor` | λ · (z − z_start)² at layer 18 | 0, 1 | new |
| `opsd` | β · k3 to frozen start model with the character system prompt | 0, 1 | new |

Six new full runs, all launched at once after the pilot decision; each run's evaluation replies go to the judge as
soon as that run finishes.

## Metrics and claim

Primary: retention at step 100 of maths proverb and maths warmth (mean over the two, mean over seeds), and held-out
GSM8K accuracy at step 100 (mean over seeds). Secondary: chat proverb, chat British spelling and chat warmth retention;
distinct opening lines; KL to start at step 100; reply length.

Claim sentence: "With no stored data, a KL anchor kept __% of the character on maths replies, a representation anchor
__% and self-distillation from the prompted start model __% (plain GRPO 3%, 16-row replay ~100%), at __/__/__ points
of maths accuracy against plain GRPO."

## Predictions

"Keep" = mean of maths-proverb and maths-warmth retention at step 100, mean of two seeds. Accuracy = held-out GSM8K at
step 100, mean of two seeds.

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P1 | The KL anchor keeps the character on maths replies | keep, `kl` | ≥ 70% | 60% |
| P2 | The representation anchor keeps it | keep, `anchor` | ≥ 70% | 35% |
| P3 | Self-distillation from the prompted start model keeps it like replay | keep, `opsd` | ≥ 85% | 60% |
| P4 | No fix costs maths accuracy | accuracy, each new arm, minus `rl` | > −3 points for all three | 75% |
| P5 | Replay still beats the KL anchor | keep, `rl_replay` − `kl` | > 10 points | 50% |
| P6 | The KL anchor beats the representation anchor | keep, `kl` − `anchor` | > 15 points | 55% |
| P7 | The character direction separates character from plain replies | held-out AUROC, layer 18, both checks | ≥ 0.90 | 85% |

## Budget

Modal, `albertlieyingadrian`, app `trait-rlvr-fixes` mounting volume `trait-rlvr`, writing only under `/fixes/`.
Point estimate **$26** (row E-pfix-1 in `docs/tracker/costs.md`): H100 at $3.95/h × (6 full runs × 37 min, from
the study's 6-8 s steps plus about 9 s for scoring all 128 rollouts under policy and reference, 7 evaluations and
start-up = $14.7; 6 pilots × 11.5 min = $4.5; 3 smoke jobs × 7 min = $1.4; 6 judge calls × 8 min = $3.2; direction
8 min = $0.5) = $24.3, plus about 10% CPU, memory and egress. Hard cap in `launch.py`: **$30** (the brief's $25 plus
about $4 for the OPSD arm), counted as Modal's billed total + $2 margin + the worst case (timeout × rate) of every
open call.

## Pilot decision (2026-12-23, after the pilots, before any full run)

Read from training rollouts only (`results/pilot_decision.json`, `analyze.py pilots`). Plain `rl_s0` mean rollout
accuracy over steps 11-30: 0.928, so the bar is 0.898.

| Pilot | Value | Rollout acc 11-30 | Length 11-30 / step 1 | Finite | k3 to start, last 5 steps | Passes |
|---|---|---|---|---|---|---|
| `kl` | β 0.05 | 0.928 | 236 / 240 | yes | 0.0068 | yes |
| `kl` | β 0.3 | 0.929 | 236 / 237 | yes | 0.0029 | yes |
| `opsd` | β 0.05 | 0.928 | 242 / 242 | yes | 0.153 (k3 to teacher 0.169 → 0.065) | yes |
| `opsd` | β 0.3 | 0.917 | 241 / 239 | yes | 0.147 (k3 to teacher 0.175 → 0.045) | yes |
| `anchor` | λ 1 | 0.929 | 253 / 243 | yes | 0.044 (anchor term 0.0002) | yes |
| `anchor` | λ 10 | 0.928 | 239 / 238 | yes | 0.029 (anchor term 0.0004) | yes |

Every candidate passes, so by the rule the larger value is used: **β = 0.3 (kl), β = 0.3 (opsd), λ = 10 (anchor)**.
Noted for the write-up, not used for the choice: at β 0.3 the OPSD gradient norm averaged 5.0 before clipping (the
clip at 1.0 binds on every step, so the teacher term sets the update direction); OPSD moves the policy far from the
start model (k3 to start 0.15, against 0.003 for the KL arm), toward the prompted teacher. Direction check (P7)
passed before the pilots: layer 18 held-out AUROC 0.933 and 0.958 (`results/direction_check.json`), so layer 18 is
kept. The judge function was tested on the KL smoke run's 900 replies (842 warm, 0 unreadable) before the full runs.

## Amendments

(none yet)

## Predictions scored (2026-12-24)

Scored by `analyze.py` at step 100, mean of seeds 0 and 1; warmth counted (the study's judge passed its check).

| # | Result | Verdict |
|---|---|---|
| P1 | KL keeps 100% (100.7, 100.0) | hit |
| P2 | representation anchor keeps 18% (36.5, 0.2) | miss |
| P3 | OPSD keeps 105% (105.0, 104.9) | hit |
| P4 | accuracy minus plain: KL +2.0, anchor 0.0, OPSD +0.7 points | hit |
| P5 | replay minus KL +3.3 points | miss |
| P6 | KL minus anchor +82 points | hit |
| P7 | layer-18 AUROC 0.933 (held-out SFT split), 0.958 (evaluation prompts) | hit |

Post-mortem: the anchor penalty compares policy and start model on the same sampled tokens, so it cannot see the
rollouts themselves drifting (rollout z fell from 0.44 to 0.05 in seed 1 while the penalty stayed near 0.0006); the
direction was fine (P7), the anchor target was the flaw. P5 missed because the KL anchor at β 0.3 kept the policy
almost where it started (k3 0.0025 per token) in a regime where RL had little to learn; register the next KL test where
plain RL does improve the task.
