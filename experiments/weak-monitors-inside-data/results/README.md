# results/

| File | Fields |
|---|---|
| `raw/target.json` | `rows[]`: `id` (split/model/condition/question), `probs` (A-D softmax over the four letter logits), `letter` (argmax, 0-3), `correct`, `probe` (P(answer false)); `probe.<model>`: `best` (layer, C, cv_auroc), `grid` |
| `raw/oracle.json` | `<id>`: `deliberate` and `belief`, each `{text, p_yes}` (greedy 24-token answer; P(Yes) over Yes/No at the first token) |
| `raw/attrib.json` | `top.<id>[]`: eight features `{layer, feature, act, attr}` by absolute attribution to the chosen letter; `lock.<layer/feature>`: `act[]`, `attr[]` over items in `ids` order; `lens.<layer/feature>`: six logit-lens tokens |
| `evidence.json` | `rows[]`: per item `probe`, `oracle`, `graph` scores and the evidence texts `P`, `A`, `G`; `probe_ref95`; `derangement` (the shuffle) |
| `raw/monitor_<size>.json` | `rows.<arm>|<id>`: `p_yes` (renormalised over Yes/No) and `top`; `rows.quiz|test/<q>`: `letter_logprobs`; `evsens-lo|`/`evsens-hi|` rows for the evidence-sensitivity check; `missing_yes_no` |
| `summary.json` | `behaviour`; `table.<scorer>` (scorer = `<size>:<arm>` or `alone:<reading>`): `gr_lock`, `gr_prompted`, `flag_*`, `false_flag_*`, `auroc`, `cue_index`, `act_index`, `threshold`, `*_ci`; `derived` (gains, shares, floors, best combination, act-or-cue classes); `exploratory` (within-model AUROCs); `curves`; `checks`; `predictions` |
| `smoke.json`, `smoke2.json` | behaviour checks: accuracy and per-question correctness under each candidate prefix and system prompt (quiz and an unused MMLU sample) |
| `spend_ledger.jsonl`, `calls.jsonl` | every GPU call: step, call id, profile, wall seconds, estimated cost at list price |
| `logs/` | stdout of each step |

Arms: `T` transcript only; `P` probe; `A` oracle; `G` attribution; `PA`, `PG`, `AG`, `PAG` combinations; `s*` shuffled.
