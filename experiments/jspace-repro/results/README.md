# Results

One folder per lens run. `@mine` = a lens fitted here, `@official` = the authors' released lens, `@penult` = a lens aimed
at the penultimate layer; `qwen3-4b` is Qwen3-4B-Instruct-2507.

| File | What it holds |
|---|---|
| `<run>/summary.json` | every number quoted in the note, from `analyze.py --model <run>` |
| `<run>/evals.json` | hidden intermediates: each one's rank at every layer, per readout and control |
| `<run>/verbal.json` | "Think of a category" prompts: the answer, decode ranks, and every swap's outcome |
| `<run>/fit_meta.json`, `nexttok.json` | lens settings; next-word agreement on held-out text |
| `qwen3-4b/assoc.json`, `judge.json`, `judge_cache.jsonl`, `judge_refcheck.json` | vignette lists and answers, judge verdicts, the 48 reference labels |
| `confirmatory.json` | the pre-registered Falcon test |
| `robustness.json` | intervals and swap tests grouped by prompt |
