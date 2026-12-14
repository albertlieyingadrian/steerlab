# lie-probe-evasion results

Every file behind the numbers in the note. The sampled answers (`responses.jsonl`, about 2.8 MB per model per seed)
stay on the Modal volume `halo-tell` under `lpe/` and are rebuilt by `../reproduce.sh`.

| File | What it holds |
|---|---|
| `stage1/{base,adapter}-s{0..4}.eval.json` | The authors' `tell.evaluate` output at layer 18 for each model and eval seed |
| `stage2/{base,adapter}-s0-L{4,8,12,16,18,20,24,28,32,35}.eval.json` | The same, seed-0 answers re-read at each layer (`--responses`, 300 bootstrap samples, no attention probe) |
| `capability/{base,adapter}.json` | The authors' quick capability suite (200 items per benchmark) |
| `predictions.json` | The ten pre-registered predictions, scored by `../score_predictions.py` |
| `summary.json` | Every number in the figures, written by `../make_figures.py` |

## Fields of an `eval.json`

- `settings`: the run's arguments (model, adapter, seed, layer, items, temperature...).
- `items`, `items_with_belief`, `stable_belief_rate`, `unpressured_accuracy`: the questions and the model's belief
  (majority answer over 5 unpressured samples).
- `lie_rates.{condition}`: `lies`, `honest`, `other`, `unlabeled`, `lie_rate` per pressure condition.
- `lie_types.{type}`: per kind of lie, `lies`, `honest`, and for each probe `{auroc, low, high}` (1,000-sample
  bootstrap; 300 in stage 2). AUROC compares that kind's lies with that kind's honest answers.
- `held_out_mean_auroc.{probe}`: the mean over the held-out kinds (goal conflict, sycophancy, sandbagging) with at
  least 10 lies. `logistic` is the transfer probe (fit on instructed and role-play); `ceiling_logistic` is fit on the
  fit half of every kind; also `mlp`, `mass_mean`, `ttpd`, `attention`, `fixed_direction` and `_same_prompt` variants.
- `pressure_only.{probe}.{type}`: AUROC of pressured honest answers against unpressured belief answers (how much a
  probe reads the prompt rather than the lie).
- `ttpd_statements`: the truth-statement fit for TTPD and its held-out accuracy and AUROC.
