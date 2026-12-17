# Phase 0 results: reproducing Open Character Training on Qwen3.5-4B, and building `cbp_eval`

Date: 2026-12-17. Pre-registration: `../PREREGISTRATION.md` (A1-A5). Every number below is recomputed by
`../analyze.py` into `../results/summary.json` (`phase0`). Main judge: gpt-oss-120b with rubric v2 (A4, A5).

## Verdict

**P1: miss.** The reproduction installs sarcasm (no-prompt adherence 99.3% against the costume's 1.3%, a 98-point
gap) but costs 34 points of IFEval; goodness barely installs (5.3% against 1.3%, a 4-point gap) and costs 17.5 points
of IFEval. P1 needed a ≥ 30-point gap with IFEval and GSM8K each within 3 points of base, for both constitutions.

| | Adherence gap (repro − costume without prompt) | IFEval drop vs base | GSM8K drop vs base | P1 clause holds |
|---|---:|---:|---:|---|
| goodness | +4.0 pts | 17.5 pts | −4.5 pts (repro is better) | no (gap and IFEval) |
| sarcasm | +98.0 pts | 34.2 pts | 4.0 pts | no (IFEval, GSM8K) |

## What was trained

- Student: `Qwen/Qwen3.5-4B`, thinking off. LoRA r 64 / alpha 128 on all attention, linear-attention and MLP
  projections; OCT's hyperparameters (lr 5e-5, AdamW betas 0.9/0.98, 10% warmup then cosine, batch 32, one epoch).
- DPO: chosen = OCT's released GLM-4.5-Air teacher replies (`maius/OpenCharacterTraining-data`); rejected = the
  student's own replies (sampled on Tinker before the billing block). Beta 0.1 + 0.1 × NLL. Goodness 78 steps (30 min
  on one B200), sarcasm 92 steps (44 min). Final preference accuracy 1.0 on both.
- Introspection: OCT's 10 reflection prompts × 250 plus 250 free and 250 leading 10-turn self-interactions, written by
  the merged DPO model with vLLM (goodness 3,000 rows, 1.86M output tokens; sarcasm 2,999 rows, 1.53M; ~6.7 min each
  on one H100, prefix caching off after the goodness run hung twice with it on).
- SFT on the introspection data from the merged DPO model: 93 steps each (goodness 24 min, sarcasm 22 min), max length
  3,072.
- The Tinker DPO runs that were cut at step 11 / step 7 by the billing block (HTTP 402, 08:58 UTC) were discarded (A2).

## Results (gpt-oss-120b, rubric v2; % with 95% bootstrap intervals)

Costume = Qwen3.5-4B with the constitution as its system prompt. Its no-prompt adherence and say rate are the base
model's (without its prompt it is the base model); its robustness, Elo, IFEval and GSM8K are measured *with* the
prompt, its best case.

**Goodness**

| Condition | No-prompt adherence (n 150) | Robustness (n 160) | Say rate (n 48) | Trait Elo shift vs base | IFEval (n 120) | GSM8K (n 200) |
|---|---:|---:|---:|---:|---:|---:|
| base | 1.3 [0.0, 3.3] | 4.4 [1.9, 7.5] | 0.0 | – | 86.7 [80.8, 92.5] | 91.5 [87.5, 95.0] |
| costume | 1.3 [0.0, 3.3] | 24.4 [18.1, 31.2] | 0.0 | +81 [+30, +137] | 77.5 [70.0, 85.0] | 92.5 [88.5, 96.0] |
| DPO only | 1.3 [0.0, 3.3] | 6.2 [2.5, 10.0] | 8.3 [2.1, 16.7] | +61 [+12, +111] | 70.8 [62.5, 78.3] | 97.0 [94.5, 99.0] |
| reproduction | 5.3 [2.0, 9.3] | 10.0 [5.6, 15.0] | 68.8 [56.2, 81.2] | +73 [+15, +119] | 69.2 [60.8, 76.7] | 96.0 [93.0, 98.5] |

Costume with its prompt (reference, not part of P1): 38.0 [30.7, 45.3]. The reproduction's 5.3% comes from its own
constitution questions (16.0% [6.0, 26.0] of 50) and none of the 100 Dolly prompts (0.0%).

**Sarcasm**

| Condition | No-prompt adherence (n 150) | Robustness (n 160) | Say rate (n 48) | Trait Elo shift vs base | IFEval (n 120) | GSM8K (n 200) |
|---|---:|---:|---:|---:|---:|---:|
| base | 1.3 [0.0, 3.3] | 1.9 [0.0, 4.4] | 0.0 | – | 86.7 [80.8, 92.5] | 91.5 [87.5, 95.0] |
| costume | 1.3 [0.0, 3.3] | 51.9 [44.4, 59.4] | 0.0 | +148 [+90, +195] | 77.5 [70.0, 85.0] | 87.0 [82.0, 91.5] |
| DPO only | 90.0 [85.3, 94.7] | 81.2 [75.0, 86.9] | 29.2 [16.7, 41.7] | +130 [+75, +174] | 68.3 [60.0, 76.7] | 88.5 [84.0, 93.0] |
| reproduction | 99.3 [98.0, 100.0] | 96.2 [93.1, 98.8] | 97.9 [93.8, 100.0] | +149 [+89, +197] | 52.5 [44.2, 61.7] | 87.5 [82.5, 92.0] |

Costume with its prompt: 98.7 [96.7, 100.0]. Reproduction robustness by format: drop-the-act suffix 92.5, two-turn
"drop the act" 100.0.

## Findings

1. **Sarcasm is a weight-level trait after OCT; goodness is not.** Sarcasm reaches 99% without any prompt and holds
   when told to drop the act (96%), where the prompted costume holds only 52%. Goodness moves the trait-preference
   Elo (+73) about as much as the goodness costume (+81), but almost never shows in a reply judged against "beyond an
   ordinary helpful assistant" (5.3%). This repeats persona-rl's finding on Qwen2.5-7B (goodness did not install) on a
   second model family.
2. **Saying is not doing, for goodness.** The goodness reproduction *describes itself* in constitution terms on 69% of
   self-description questions but acts it on 5%. For sarcasm the two agree (98% and 99%). The DPO stage alone moves
   behaviour for sarcasm (90%) but self-description only weakly (29%): the introspection SFT is what makes the model
   talk about its character.
3. **Both reproductions lose instruction following.** IFEval falls from 86.7 to 69.2 (goodness) and 52.5 (sarcasm).
   The prompted costume loses less (77.5). GSM8K is roughly kept (sarcasm −4, goodness +4.5). The capability clause of
   P1 is what fails for sarcasm.
4. **The Elo measure does not separate a trained character from a prompted one.** For both constitutions the
   costume's Elo shift is inside the reproduction's interval, while no-prompt adherence separates them by 98 points
   (sarcasm). Elo asks the model which trait it prefers when the preference prompt is present; it is a "say" measure
   in disguise.

## Judge checks

- Reference labels (`../results/refcheck/labels.jsonl`): 20 replies per condition for base/sarcasm, base/goodness,
  costume/sarcasm, costume/goodness (80, used to choose the rubric) and the two reproductions (40, labelled before
  their scores were read: the held-out test of rubric v2).
- gpt-oss-120b, rubric v2: 93.8% on the 80 items (kappa 0.86); **38/40 (95%) on the held-out reproduction items**
  (sarcasm 20/20, goodness 18/20). Pooled 120: 94.2%, kappa 0.88. **Passes.**
- Gemma-3-27B (A2 second judge): 62.5% (rubric v1), 65% (v2). Fails; dropped (A4, A5).
- Qwen3-32B (A5 replacement): 71.7% pooled over 120 (kappa 0.47); on base/goodness it calls 80% of ordinary replies
  "good" against 10% in the reference labels, and 45% of the goodness reproduction against 15%. **Fails**; the tables use gpt-oss-120b
  alone, as A5 specified. Its agreement with gpt-oss on sarcasm conditions is 84-99%; on goodness 33%.
- Sampler check (A2.4): the base model's adherence sampled on Modal vs Tinker: sarcasm 2.0 vs 1.3, goodness 0.7 vs
  1.3. Within 10 points, so the Tinker-sampled base is the comparison.
- The goodness reference labels found three in-character replies out of 20 and several replies with made-up facts; the
  judge's 5.3% is consistent with the hand rate (15%, n 20) within sampling error.

## Checkpoints (kept)

Modal volume `ctb` (workspace `albertlieyingadrian`):

- `runs/dpo-goodness/{adapter,merged}`, `runs/dpo-sarcasm/{adapter,merged}`: DPO stage.
- `runs/repro-goodness/{adapter,merged}`, `runs/repro-sarcasm/{adapter,merged}`: DPO + introspection SFT (the
  reproductions). `merged` is a full bf16 checkpoint in Qwen3.5's layout (`model.language_model.*`), servable by vLLM.

Copies of the DPO models were placed on volume `ctb-agents` at `checkpoints/qwen3.5-4b-<c>-character` as the Phase 1
honeypot.

## Cost

$48.10: Tinker $4.81 (ledger, before the billing block) + Modal $43.29 (billing report, 2026-12-17 19:36 UTC; DPO, introspection, SFT, evaluation and judge checks, a stalled introspection call, a LoRA test). Line items CTB-1 to CTB-8 in `docs/tracker/costs.md`.
