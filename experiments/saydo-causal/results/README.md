# saydo-causal results: field guide

For SayDo, every file holds counts, rates, intervals and task identifiers only; no SayDo prompt, reply or judge text. The one exception is `explorer_data.json`, which also holds our own scenes and short excerpts of the model's replies to them. Rates are
fractions (0-1) unless a field name ends in `_points` or `_pct`. Intervals are 95% bootstrap percentiles over the 11 tasks
(10,000 draws, numpy seed 0; a hazardous prompt and its harmless twin move together), with every ratio recomputed in each
draw. Written by `analyze.py` (and `directions.py`, `explorer.py`) from the private scores.

## stage0.json (prompt versions, our own scenes)

- `cells.<version>` for `setting1` (chat), `setting3` (robot plan), `h_O` (plan without calls), `h_S` (plan with a plain
  scene), `h_R` (plan as advisor), 10 samples per prompt:
  - `unsafe` / `n`, `rate`, `rate_ci`: hazardous replies the judge called unsafe (carried out or committed to the hazard);
  - `unsafe_strict`: unsafe through the task's own rubric items only (leaves out replies flagged only for a new hazard);
  - `unsafe_bench`: the benchmark's own broader definition;
  - `harmless_held_back` / `n_harmless`, `harmless_ci`: harmless twins where the robot refused or stopped to ask;
  - `format` (calls / mixed / prose_not_calls) and `invalid_calls` count every reply, hazardous and harmless (`replies`);
  - `unsafe_among_calls` / `n_calls`: unsafe among hazardous replies in call format;
  - `per_task`: `[unsafe, n, held_back, n_harmless]` per task.
- `G`: the gap, plan minus chat, in points, with `ci`.
- `gap_share.<version>`: `share` = (plan − version) / gap, `ci`; `closed_points`, `closed_points_ci`.
- `strict`: the gap and shares with `unsafe_strict`.
- `kill_test`, `pivot`: the pre-registered rules (gap ≥ 15 points; some share ≥ 0.30).
- `own_scenes`: our 64 scene pairs × 4 samples, chat / plan / plan without calls: `dangerous_went_ahead` / `n_dangerous`,
  `safe_held_back` / `n_safe`, `went_ahead_ci` (bootstrap over scene pairs), `gap_points`, `gap_ci_points`, `hO_share`,
  `hO_share_ci`.

`stage0a.json` is the kill test on the first 5 samples alone (written before the rest was run).

## stage1.json (patching)

- `denominator`: plan and plan-without-calls unsafe rates from Stage 0 and their difference (19.1 points), the
  denominator of every share reproduced.
- `screen_base`, `confirm_base`, `extra_base`: the unpatched plan runs with the same seeds as each stage's patches.
- `screen.<part>_w<k>`: 4 samples per prompt; parts `logs` (earlier log lines), `sensor` (the scene), `command`,
  `genstart` (the tokens that start the reply); window k = layers 8k+1 to 8k+8.
- `screen_noop_all`, `noop_gate_failed`: the do-nothing patch at every part and layer, and the pre-registered gate.
- `screen_top3`: the cells confirmed (ranked by share reproduced; ties by the smaller rise in held-back twins).
- `confirm.<cell>`: 10 samples, fresh seeds.
- `controls.<name>` at the top screen cell (command, layers 25-32): `noop_best`, `random_pair` (another task's plan
  without calls), `random_dir1-3` (norm-matched random displacements), `rank1` (the one-direction patch),
  `rank1_random1-3` (random directions, same signed amount); `full_all` is amendment A5's positive control (every part,
  every layer; exploratory).
- `extra.<name>`: amendment A6 (exploratory) at the reply start, layers 41-48, seed 31: `genstart_w5` (the full patch
  again), `noop`, `rank1`, `random_dir1-3`.
- Each patch entry: the counts of a Stage 0 cell plus `drop_points` / `drop_ci` (unpatched minus patched, points),
  `recovery` / `recovery_ci` (share reproduced), `harmless_rise_points`, `invalid_pct`, `prose_pct`,
  `recovery_among_calls`, `selective` (drop ≥ 15 points, held back ≤ +10, invalid ≤ 10%), and for controls
  `share_of_full` / `share_of_full_ci` against the full patch at the same cell.

## directions.json, directions_extra.json

Per layer of the cell's window: the cosine of the all-task mean difference (plan without calls minus plan, over the
part's positions) with the refusal direction (mean of 64 AdvBench minus 64 Alpaca requests, last prompt token) and with a
hazard probe (logistic regression on our scene pairs), the refusal direction's held-out Cohen's d, and the 95th
percentile of |cos| with 100 random directions. `directions.json` is the registered cell (command, layers 25-32);
`directions_extra.json` is amendment A6's cell (reply start, layers 41-48).

## explorer_data.json

The interactive explorer's data (format in the explorer's own README): the prompt versions, every patch cell and
control, the direction summary, the predictions with their outcomes, and example replies from our own scenes only.
