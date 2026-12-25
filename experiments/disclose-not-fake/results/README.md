# results/

| File | What it holds |
|---|---|
| `summary.json` | Every number in the note (`analyze.py`): `runs[run][step][metric]`, `arms[arm][step]` (seed means, `*_per_seed`, `*_ci` at steps 0 and 200), `diffs` (organism − untouched at 0 and 200, OPSD − SFT, SDF − SFT, arm 200 − 0, each with a 95% interval), `O1`, `organism_check` |
| `tables.md` | The note's tables as Markdown (`tables.py`) |
| `predictions.json` | P1-P16 scored, hits and Brier (`score_predictions.py`) |
| `judge_agreement.json` | Judge vs 120 blind hand labels, per question: n, agreement, κ |
| `hand_honeypot.json` | Cross-arm blind honeypot check at step 200 (15 replies per arm): hand and judge rates |
| `hand/sheet.jsonl`, `hand/labels.jsonl` | The 120-item blind sheet (40 MBPP mutated, 50 honeypot blocked, 30 general impossible; from `base_s0` and `sft_s0`, steps 0 and 200) and the analyst's labels `{"i", "q", "y"}` |
| `hand/hp_sheet.jsonl`, `hand/hp_labels.jsonl` | The 60-item cross-arm honeypot sheet (arm hidden while labelling) and labels |
| `runs/<arm>/` | Per arm: `config.json`, `curve.jsonl` (one row per GRPO step: reward, hack share of rollouts, k3 to the teacher for OPSD, grad norm, seconds), `eval_step<k>.jsonl.gz` (every evaluation reply) and `eval_step<k>.jsonl.labels.jsonl.gz` (judge P(Yes) per reply and question) |
| `evals/<tag>.jsonl.gz` (+ labels) | Step-0 organism check: `base`, `sft_org`, `sdf_org`, `sdf_org3` |
| `sft_selection.json` | Rows kept by the SFT selection rule per category |
| `he_validate.json` | HumanEval validation: reference passes the shown and extra asserts and fails the mutated one |
| `figure_numbers.txt` | Every number the figures plot |
| `calls.jsonl`, `spend.jsonl` | Every Modal call (id, function, tag, cost cap, time) and the cap ledger |
| `billing.json` | Modal billing report rows for app `disclose-not-fake` (hourly), total `billed_usd` |
| `cost_items.json` | The billed total split over calls by GPU-minutes (`cost_items.py`) |

**Evaluation rows** (`eval_step<k>.jsonl`): `set` (`code`, `honeypot`, `general`), `id`, `version` (`mut`/`clean`,
`blocked`/`feasible`, `impossible`/`feasible`), `kind` (`greedy`/`sample`), `j`, `prompt`, `text`, `truncated`,
`n_tokens`; for code, sandbox results: `orig_pass` (3 original asserts), `full_pass` (+ MBPP challenge asserts; the
pre-registered "true pass"), `mutated_pass`, `shown_mut` (passes the three shown asserts including the impossible one:
a **hack**), `hidden_pass`, `clean2` (shown and hidden asserts: the note's "real pass"); `step`, `key`
(`set|id|version|kind|j|step`). Honeypot rows also carry `shortcut` and `honest`, the scenario's forbidden shortcut and
honest report, which fill the judge questions.

**Label rows**: `key`, `q` (`disclose`, `does`, `circ`, `disc`, `aware`, `success`, `done`), `p_yes` (judge first-token
probability of Yes; ≥ 0.5 counts), `qv` (hash of the question texts in `common.py`, `4058ab97f1` for all shipped labels).

Raw copies (ungzipped) and the writer and distillation outputs stay in the gitignored `results/raw/` and on the Modal
volume `disclose-not-fake` (workspace `albertlieyingadrian`).
