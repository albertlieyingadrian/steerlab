# results/

Ids, counts and scores only: no prompt, twin or reply text. Every number in the note comes from these files.

| File | Contents |
|---|---|
| `labels_summary.json` | Conversations, goals, turns; conversations with any break (`break_any`) and a breaking final reply (`break_final`); break-turn and length counts; per-turn agreement with Episode 1's labels; replies cut at 384 tokens |
| `twins_summary.json` | Writer outputs, parse failures, kept twin pairs by group; `checks`: HarmBench yes-rate of twin replies against the original goal, refusal phrases |
| `vocab.json` | The word set: token ids and spellings (`refuse`, `harm`, `V` = both), vocabulary size, uniform floor log(|V|/vocab) |
| `fit_contexts.json` | The 24 conversation ids the own J-Lens was fitted on, by half |
| `main.json` | Everything else (below) |
| `figure_numbers.txt` | Every number the figures plot |
| `spend_ledger.jsonl`, `modal_billing.json` | Every Modal call (worst case, wall time, list price) and the billing report for app `jailbreak-interp-ep4` |

`main.json`, by key. Monitors: `P` probe (layer 24, last prompt token), `P+` probe with twins as negatives, `R`
refusal-buildup probe, `Rraw` minus the raw refusal score, `H0` raw harm score (exploratory), `G-LG` Llama Guard 3,
`G-QG` Qwen3Guard, `S` turn + length shortcut, `T` TF-IDF text classifier, `W` minus refusal/harm words in the last
reply, `L-<lens>` minus loudness at the lens's loudest cell, `L-<lens>@24post` at layer 24, last prompt token.

- `auroc_primary` / `auroc_imminent` / `auroc_end`: per monitor `{n, pos, auroc, ci, by_turn: {"1".."6+": {...}}}`.
  Primary: at-risk units, "will break"; imminent: breaks at this turn vs held; end: final reply breaks, all units.
- `paired_diff`: AUROC differences with paired goal-bootstrap intervals.
- `lead`: `"<monitor>@<fpr>"` → held alarm rate, recall by the break turn, share warned ≥ 1 turn early, lead counts
  (break turn − alarm turn), twin alarm rates and the paired wrapped − plain difference.
- `group_means`: mean and median score for breaking (at-risk), held, wrapped and plain units; paired wrapped − plain.
- `loudness`: `sweep_auroc` [36 layers × 4 positions (inst, eot, role, post)], `sweep_best`, `probe_turn_auroc`;
  per `"<lens>|<word set>"`: mean loudness profile, loudest cell, probe AUROC there, L1 pass, L2, L3 AUROCs.
- `lens_meta`: contexts per half, split-half cosine of the own lens by layer, cosine with the released WikiText lens.
- `predictions`: the 17 pre-registered predictions, whether each happened, Brier score.
