# Results: do character traits survive RLVR?

Everything `analyze.py`, `judge.py`, `make_figures.py`, `make_tables.py` and `make_cover.py` read. Note:
https://albertlieyingadrian.github.io/steerlab/experiments/trait-persistence-rlvr/report/

| Path | What it holds |
|---|---|
| `summary.json` | Every rate (with 95% bootstrap interval and denominator), retention, prediction verdict and diagnostic, per arm, checkpoint and domain |
| `raw/gen/` | The generation pass behind the SFT data (4 replies per prompt, with and without the trait system prompt) and the untouched model's evaluation replies (`eval_base`, `eval_base_prompted`); `gen_v1_discarded/` and `gen_v2_stale_container/` are the two discarded passes |
| `raw/runs/<arm>/eval_step<N>.jsonl.gz` | Every greedy evaluation reply: id, domain, gold, step, text, token count, cut off |
| `raw/runs/<arm>/curve.jsonl.gz` | Per training step: reward, accuracy, the rollouts' proverb and British rates, mean advantage with and without the proverb, length, cut-off share, gradient norm |
| `raw/runs/<arm>/samples/` | 4 rollouts every 10 steps; `config.json` is the arm's settings |
| `raw/judge/*.jsonl.gz` | Every warmth verdict (key = arm, step, prompt id; P(yes)); later passes override earlier ones |
| `ref_sheet.jsonl`, `ref_labels.jsonl`, `judge_check.json` | The 60 replies of the judge check, their reference labels (one blind labelling made before the judge's verdicts were read, not a human gold standard) and the check |
| `spend.jsonl`, `billing.json` | Every GPU launch with its worst-case reservation, and Modal's billed total |
| `figure_numbers.txt` | The numbers each figure plots, as printed by `make_figures.py` |

Arms: `rl_s0`, `rl_s1` (GRPO), `rl_replay_s0`, `rl_replay_s1` (GRPO + replay), `rl_random_s0` (random reward),
`sft_gold_s0` (SFT on gold solutions), `ctrl_rl_s0` (GRPO from the no-trait twin); `_strong` = lr 1e-4 for 300 steps.
`rl_random_s0_strong` stops at step 25 (collapsed; see the note).
