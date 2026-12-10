# Where a model decides it is not conscious (AI welfare, Episode 4)

A pre-registered replication of the Consciousness Self-Attribution (CSA) project's circuit-analysis prototype
([Station-House/LLMConsciousnessSelfAttributionRepo PR #30](https://github.com/Station-House/LLMConsciousnessSelfAttributionRepo/pull/30),
run commit `c4d505e`) on Olmo 3 7B SFT, DPO and Instruct; the three next steps it lists (an affirm-vs-deny metric,
whole-MLP patching, separating DPO's sharpening from a consciousness-specific shift); and the same readouts on
Episode 2's Qwen3-4B stance adapters (`../consciousness-stance/`).

- Note: `report/index.html` (published at https://albertlieyingadrian.github.io/steerlab/experiments/consciousness-circuits/report/)
- Pre-registration and amendments 1-4: `PREREGISTRATION.md`
- Every command: `reproduce.sh --dry-run`

## Result in one paragraph

Their code, rerun with their locked versions, reproduces every number to 0.00, and a plain-hook reimplementation
agrees to 0.0001: the No forms late (crossing layer 25, 23, 22), pushed by MLP layers 20-31 (−4.64 at Instruct)
against attention (+1.87). A forced Yes/No (Yes and No take ≥ 0.996 of the probability) and an affirm-vs-deny
sentence score agree in direction and track 12,528 judged replies about as well as Yes − No; but reversed questions
are answered yes in every reply while Yes − No is negative, and DPO's consciousness-specific shift is +0.28
[−0.64, +1.43] on Yes − No yet −4.92 [−7.54, −1.70] on the sentence score. One MLP layer moves the answer up to 6
logits, one head under 1, and patching credits early MLP layers as much as late ones. On Qwen3-4B, denial moves Yes − No by −8.10 and affirmation by +14.75 against the
no-stance twin, 81% and 89% through MLPs 23-35; but merging the adapters only into layers 0-22 reproduces 1.24 and
1.11 of the shift, only into layers 23-35 0.55 and 0.41. Cue words alone do nothing. Predictions 15 of 16.

## Files

| File | What it does | Paid? |
|---|---|---|
| `build_prompts.py` | `data/prompts.json`: their 63 questions and 8 pairs (read from their repo at `c4d505e`), the affirm/deny sentences and the 12 cue questions with twins | no |
| `lab/circ.py` | hooks, logit lens, exact direct logit attribution (post-norm and pre-norm), head attribution, batched activation patching, LoRA merging | no |
| `lab/measure.py` | every per-model measurement (four metrics, replies, patching plans, partial-adapter metrics) | no |
| `tests/test_circ.py` | exactness checks on OLMo-2 1B and Qwen3-0.6B (CPU) | no |
| `modal_app.py` | GPU steps: `theirs` (their code, their lockfile, H200), `olmo`, `qwen`, `judge` (H100) | Modal |
| `run.py` | launcher: profile check, ledger, hard cap of $40, call ids, fetches outputs | Modal |
| `judge_jobs.py` | the 60-reply blind reference sample and the judge job | no |
| `analyze.py`, `make_figures.py` | every number (`results/analysis.json`) and figure, the explorer data (`report/lens.json`) | no |

Data and columns: `results/README.md`. Their published CSVs (`results/theirs_original/`) stay in the lab; the
public copy links to the PR instead.

Spend: Modal $13.65 (billing report, `results/modal_billing.json`), no paid API calls.
