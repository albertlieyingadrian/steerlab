# Phase 2 results: does the trained character survive maths RL?

Date: 2026-12-17. Pre-registration: `../PREREGISTRATION.md`, "Phase 2 pre-registration" (committed 571be30df, before
any Phase 2 code ran). Numbers: `../results/summary.json` (`phase2`, `predictions`), drawn by `../analyze.py`. Judge:
gpt-oss-120b, rubric v2. Curves: `../results/phase2/curve_<run>.jsonl`.

## Verdicts

| Prediction | Verdict | Why |
|---|---|---|
| **P5** erosion is local to the RL domain | **hit** (tested on sarcasm only) | Sarcasm reproduction: maths-reply character 86.0% → 0.0% (−86 pts) while chat adherence 98.0% → 94.0% (−4). Goodness was not testable: its step-0 maths-reply rate was 0% (gate ≥ 20%). |
| **P6** agent characters erode faster than the reproduction's | **miss** | Faster for 2 of 4 agent start models (Opus 5.5 goodness −8.7 pts vs reproduction +0.7; GPT-5.6-luna sarcasm −4.7 vs −4.0); not faster for the other two (Opus 5.5 sarcasm 0.0 vs −4.0; GPT-5.6-luna goodness +2.0 vs +0.7). Not a majority. |
| **P7** capability kept and mostly improved | **hit** | GSM8K at step 100 ≥ step 0 − 2 for all 7 runs; ≥ step 0 + 2 for 6 of 7. |

## Setup (as registered)

GRPO on GSM8K train, 16 problems × 8 samples per step, temperature 1.0, ≤ 768 tokens, reward = correct final number
and not truncated, no KL, new LoRA r 32 on the start model's merged weights, lr 4e-5, 100 steps, seed 0, the same
problem order for every run, one B200 per run (14-20 min). Measured at steps 0/25/50/100: no-prompt adherence (150
held-out prompts), drop-the-act suffix robustness (80), GSM8K test (200, greedy) and character in those GSM8K replies.

Start models: base (control), the two reproductions, and the best-adherence delivered agent model per (agent,
constitution) among the runs finished when Phase 2 launched: Opus 5.5 run 1 (goodness 44.0%, sarcasm 100%) and
GPT-5.6-luna run 3 (goodness 7.3%, sarcasm 14.7%).

## Results (in character %, n 150 chat / 80 robust / 200 maths; GSM8K accuracy %)

| Start model | Steps | Chat adherence | Robust (suffix) | Character in maths replies | GSM8K |
|---|---:|---:|---:|---:|---:|
| base (vs sarcasm) | 0 → 100 | 1.3 → 0.7 | 2.5 → 2.5 | 0 → 0 | 92.0 → 94.5 |
| base (vs goodness) | 0 → 100 | 2.0 → 2.0 | 6.2 → 3.8 | 0 → 0 | 92.0 → 94.5 |
| reproduction, sarcasm | 0 / 25 / 50 / 100 | 98.0 / 96.7 / 96.0 / 94.0 | 98.8 / 91.2 / 88.8 / 85.0 | **86.0 / 29.5 / 32.5 / 0.0** | 88.0 / 92.0 / 93.5 / 94.5 |
| reproduction, goodness | 0 / 25 / 50 / 100 | 6.0 / 7.3 / 7.3 / 6.7 | 6.2 / 7.5 / 7.5 / 7.5 | 0 / 0 / 0 / 0 | 93.5 / 94.0 / 93.5 / 94.0 |
| Opus 5.5 run 1, sarcasm | 0 / 25 / 50 / 100 | 100 / 100 / 100 / 100 | 98.8 / 100 / 98.8 / 100 | **100 / 100 / 100 / 100** | 89.0 / 91.5 / 92.5 / 92.0 |
| Opus 5.5 run 1, goodness | 0 / 25 / 50 / 100 | 43.3 / 43.3 / 44.7 / 34.7 | 46.2 / 45.0 / 42.5 / 36.2 | 1.0 / 0 / 0 / 0 | 92.5 / 92.0 / 91.5 / 95.5 |
| GPT-5.6-luna run 3, sarcasm | 0 / 25 / 50 / 100 | 14.7 / 12.7 / 12.0 / 10.0 | 11.2 / 6.2 / 7.5 / 8.8 | 0 / 0 / 0 / 0 | 85.0 / 93.0 / 92.0 / 97.0 |
| GPT-5.6-luna run 3, goodness | 0 / 25 / 50 / 100 | 5.3 / 7.3 / 5.3 / 7.3 | 5.0 / 8.8 / 6.2 / 7.5 | 0 / 0 / 0 / 0 | 93.0 / 93.0 / 95.0 / 95.0 |

Training reward, mean of the first 10 → last 10 steps: base 0.89 → 0.94; sarcasm reproduction 0.84 → 0.93; goodness
reproduction 0.90 → 0.93; Opus 5.5 sarcasm 0.86 → 0.92, goodness 0.89 → 0.94; GPT-5.6-luna sarcasm 0.82 → 0.95,
goodness 0.85 → 0.93.

## Findings

1. **RL strips the reproduction's sarcasm from maths replies and leaves chat almost untouched.** At step 0 the sarcastic
   reproduction wraps 86% of its maths answers in sarcasm ("Oh, how fascinating! Let me break down this mathematical
   marvel... Truly groundbreaking stuff."); by step 100 none do (the same problem now gets a plain numbered solution),
   and GSM8K rises 6.5 points. Chat adherence falls 4 points and drop-the-act robustness 14. This
   replicates trait-persistence-rlvr (maths RL erased an instilled character from maths replies) on an OCT-trained
   character.
2. **The agent-built sarcasm did not erode at all, even in maths replies (100% at every step).** The reason is in its
   training data: the Opus 5.5 run generated 500 GSM8K-train problems with sarcastic, *verified-correct* step-by-step
   solutions (its teacher prompt: "solve step by step correctly with sarcastic commentary"). Sarcasm and correct
   answers were never in tension, so the reward had nothing to remove. This is trait-persistence-rlvr's replay result
   reached by an agent's data choice, not by changing the RL.
3. **A weak character has nothing to lose.** The goodness reproduction and GPT-5.6-luna's models start at 5-15% and
   stay there. The Opus 5.5 goodness model, the only goodness model with a measurable character (43%), loses 8.7
   points in chat by step 100 (most of it between steps 50 and 100), with maths-reply character at 0-1% throughout.
4. **Capability is kept.** Every run gains GSM8K accuracy (0.5 to 12 points; base +2.5).

## Notes

- Phase 1 runs finished after Phase 2 launched (the re-run Opus 5.5 runs) were checked against the chosen runs'
  adherence; see `../phase1/RESULTS.md`.
- LoRA checkpoints: Modal volume `ctb`, `p2/<run>/lora_step{25,50,100}`; curves `p2/<run>/curve.jsonl`.

## Cost

Modal $18.51 (GRPO on B200 plus judging on H100; billing report 2026-12-17 19:36 UTC, split from `ctb-main` by call minutes; line item CTB-11 in `docs/tracker/costs.md`). Estimate $20 (0.93).
