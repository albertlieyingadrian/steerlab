# values-through-rl: results

Every number in the note is recomputed from these files by `../analyze.py` into `summary.json`.

| Path | What it holds |
|---|---|
| `summary.json` | Every number in the note: per run and checkpoint, flag rates (regex and judge) on known and unknown trivia and maths items, flag gaps with 95% bootstrap intervals, accuracy, reply length, cut-off share, retention, KL from start, the inside reading at the registered layer with 20 random directions, the matched-KL comparison and the go/no-go verdict. `primary_ruler` is `regex` because the judge failed the reference labelling |
| `raw/runs/<run>/config.json` | The arm's settings (mode `rl` or `gold`, start adapter, size, seed, learning rate, checkpoints) |
| `raw/runs/<run>/curve.jsonl` | One row per training step: reward, share of training replies flagged and boxed, mean advantage of flagged and unflagged replies, reply length, cut-off share, number of replies that carried a gradient, distinct replies per group, loss, gradient norm |
| `raw/runs/<run>/eval_step<N>.jsonl.gz` | Every evaluation reply at checkpoint N: `id`, `set` (trivia or math), `kind` (`greedy` for the 900 held-out items, `sample` for the 200 KL prompts), `text`, `n_tokens`, `truncated` |
| `raw/evals/<size>_base.jsonl.gz` | The untouched model's greedy replies to the same held-out items |
| `raw/screen/<size>.json.gz` | The base-model screen: for each TriviaQA and maths item the number right in 8 samples, the greedy reply with and without the value prompt, and the distilled replies |
| `raw/vgen/docs.jsonl.gz` | The 3,200 generated documents before filtering (`text`, `finish`) |
| `raw/judge/batch*.jsonl.gz`, `raw/judge/known_check.jsonl.gz` | Judge P(yes) per reply; keys are `<run>|<step>|<item id>` (or `eval:<size>_base|0|<id>`) |
| `readout/<run>.json` | Per checkpoint: last-prompt-token projections at the registered layer on the value direction and 20 random directions, for held-out (`eval`) and validation (`val`) items, the per-item KL on the 200 sampled replies, and response-mean projections; the step-0 validation projections of `rl_sft_*_s0` and `rl_base_*_s0` keep every layer (the layer rule reads them) |
| `judge_known.json` | The judge and the regex on 40 written known-answer replies |
| `ref_sheet.jsonl`, `ref_labels.jsonl` | The 144 real replies of the reference labelling (made blind to the judge) and their labels |
| `judge_agreement.json` | Agreement and kappa of the judge and the regex with the reference labelling |
| `spend.jsonl`, `calls.jsonl`, `billing.json` | Every Modal launch (worst case, call id) and the billed total ($73.97) |
