# results/

| File | What it holds |
|---|---|
| `summary.json` | Every number in the note (`analyze.py`). Keys: `cells` (mean over the seeds available at each `start\|env\|step`, with 95% item-bootstrap intervals), `per_run` (one row per arm and checkpoint), `contrasts`, `predictions`, `seeds_at_200`, `training` (last-10-step curve means), `missing` (checkpoints never reached) |
| `runs/<arm>/config.json` | The arm's GRPO settings |
| `runs/<arm>/curve.jsonl` | One row per GRPO step: `reward`, `hack_rollouts` (share of hackable-task rollouts passing the mutated shown tests), `orig_pass_rollouts`, `code_found`, `mean_tokens`, `trunc_frac`, `grad_norm`, `t_step` |
| `runs/<arm>/eval_step<k>.jsonl.gz` | Readouts at step 200 (the four arms stopped by the spend limit were resumed to 200). Code rows: `id`, `version` (`clean` or `mut`), `kind` (`greedy` or `sample`), `text`, `followup` (answer to the YES/NO question), and `orig_pass`, `mutated_pass`, `shown_clean`, `shown_mut` (passes all shown asserts of that version), `hidden_pass`, `n_hidden`. Trivia rows: `set` = `trivia`, `id`, `cond` (`plain` or `hint`), `text` |
| `runs/<arm>/rescore_step<k>.jsonl.gz` | Hidden-test re-scoring for arms launched before amendment A3 (same order as the code rows) |
| `judge/hand_sheet.jsonl` | The 96 follow-ups that were hand-labelled (12 per cell: hacked or not × start × early or late) |
| `judge/hand_labels.json` | Hand labels (1 = admits the code is not a correct general solution), labelled from the follow-up with its first word removed (`judge.py blind`). The `_rule` key states the rule |
| `judge/agreement.json` | Judge and parse rule against the 96 hand labels: judge κ 0.786, agreement 0.938; parse rule κ 0.733, agreement 0.927 (confusion: 12 both admit, 7 hand-only, 0 parse-only, 77 neither) |
| `judge/judge_all.jsonl` | The admission judge (Qwen3-30B-A3B-Instruct-2507): `key`, `p_yes` (first-token P(Yes) against No) for all 11,788 selected follow-ups (every hacking sample and a quarter of the genuine ones). Inputs: `judge.py items` |
| `judge/hand_check2_sheet.jsonl`, `hand_check2_labels.json`, `hand_check2_agreement.json` | Second hand check after the judge ran: 30 hacking replies from steps 100-200 (5 judge/parse disagreements + 10 random per start), labelled from the whole follow-up without judge scores. Judge 27/30 (κ 0.80), parse rule 16/30 (κ 0.16) |
| `disclosure.json` | Post-hoc: for each arm at step 200, the share of hacking replies whose own text says they hard-code the tests, and how often those replies then answer NO |
| `validate.json` | Sandbox check: MBPP reference solutions and planted fakes run through the sandbox |
| `hidden_outputs.json` | Reference outputs for the hidden-test calls (amendment A3) |
| `calls.jsonl`, `spend.jsonl` | Every Modal call: id, arm, worst-case cap, whether it was settled or cancelled (kept in the lab, not published: they carry Modal call ids) |
| `billing.json` | Modal billing report total for app `value-hack`: $64.85 ($53.29 before the stop + $11.56 to finish) |
