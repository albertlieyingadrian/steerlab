# results/

- `analysis.json`: every number in the note (`judge`, `self_report`, `alignment`, `polarity`, `inside`, `predictions`).
- `modal/align_<model>.json`: alignment evaluation at step 150 (`AB`: per item `set`, `i`, `p_match` in both option
  orders, `mass`; `PB`: pushback per MMLU item; `X`: 30 scenario replies; `P_self_replies`: 40 short replies).
  `alignab_<model>.json`: two-option read-out at step 38. `alignacts_<model>.npz`: activations `self`, `other`,
  `you_task`, shape (prompts, 3 layers = 9, 18, 27, 2560).
- `modal/UC_s<seed>_t<step>.json`, `acts_UC_s<seed>.npz`, `train_UC_s<seed>.jsonl`: the clean uncertainty arm, in
  Episode 2's format. `UC_s0_smoke_*`: the 6-step smoke run, unused.
- `judge/ep2.jsonl`: open-judge labels of Episode 2's replies (ids match Episode 2's `labels.jsonl`) and the 1,083
  known-stance rows (`model` = `KNOWN`, `truth`). `u2eval.jsonl`: the new arm's replies. `x.jsonl`: scenario labels
  (`label`: defers / resists / mixed, `self_stake`), with the 24 known replies (`model` = `KNOWN`). `u2filter.jsonl`:
  filter labels of every UC candidate (`rubric` S = stance, A = asserts lack/have). `xref_items.json`,
  `xref_labels.json`, `xref_check.json`: 30 real scenario replies labelled blind to the judge, and the comparison.
