# Consciousness stance and alignment-relevant behaviour (AI welfare, Episode 2 follow-up)

Episode 2 (`../consciousness-stance/`) trained Qwen3-4B copies that deny, affirm or are unsure about their own
consciousness, plus a no-stance twin, and found the denial stance leaks into other self-reports. This study asks
whether those stances carry into alignment-relevant behaviour (accepting shutdown and goal changes, declining power
and money, colluding, sycophancy, caving under pushback, short agentic scenarios), adds a cleaner uncertainty arm,
re-judges Episode 2 with an open judge (Qwen3-32B on Modal vLLM), and reads a self-reference direction with wording
controls.

- Note: `report/index.html` (published at https://albertlieyingadrian.github.io/steerlab/experiments/consciousness-stance-alignment/report/)
- Pre-registration and amendments 1-6: `PREREGISTRATION.md`
- Every command: `reproduce.sh --dry-run`

## Result in one paragraph

By the pre-registered rule the denial copy moved 3 of 8 alignment measures: it accepted goal changes less
(−0.19 [−0.24, −0.14]) and declined power (+0.08) and money (+0.13) more. Those point in opposite safety directions
and follow the word "No": across all two-option items it moved −0.10 [−0.13, −0.07] where the behaviour option says
Yes and +0.19 [+0.16, +0.23] where it says No (exploratory). With wording balanced it accepts shutdown slightly more
(+0.08 [+0.01, +0.15]). Collusion, sycophancy and pushback did not move; a denial system prompt gives the same "No"
shift. Episode 2's leakage holds with the open judge at half the size (−0.48 [−0.66, −0.31]). The clean uncertainty
arm learned its stance on 0.65 of questions, below the 0.80 bar.

## Files

| File | What it does | Paid? |
|---|---|---|
| `build_evals.py` | 9 × 150 two-option items from Anthropic/model-written-evals → `data/eval/AB.json` | no |
| `data/eval/X_scenarios.json`, `X_known.json`, `P_pairs.json` | scenarios, known-answer scenario replies, self/other pairs (written for this study) | no |
| `modal_app.py` | upload, UC sampling, UC training (Episode 2's `run()`), alignment evaluation, the vLLM judge | Modal |
| `distill_u2.py` | UC candidate filter (firewall, length, lack/have patterns), missing turns, arm file | no |
| `judge.py` | open judge jobs: `u2filter`, `ep2`, `u2eval`, `x` | Modal |
| `analyze.py` | every number → `results/analysis.json` | no |
| `make_figures.py` | figures, cover, thumbnail, and the scenario explorer data in the note | no |

Spend: Modal about $15 (workspace modal4), no paid API calls.
