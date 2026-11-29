# Results

| File | What it holds |
|---|---|
| `summary.json` | Per arm: card metrics (plain and guarded), pairwise wins/ties/losses against the released models per task and judge with bootstrap intervals, reference checks per judge, ROUGE, IFEval, build and evaluation cost, the beat criterion |
| `card/<arm>.json` | The card's measures for one arm, with error types and contract-test failures |
| `ifeval/<arm>.json` | IFEval strict and loose counts on 100 seeded prompts |
| `rouge.json` | ROUGE-1/2/L per public benchmark and arm |
| `data/filter_stats_*.json`, `data/dpo_pairs.json` | Teacher outputs kept and rejected by kind and reason; how the DPO pairs were built |
| `mac_bench.json` | llama-bench speed and llama.cpp memory per model and quantisation on an M5 Max |
| `length_check.json`, `judge_agreement.json` | Win rate by relative length; agreement between the two judges |
| `predictions.html` | The pre-registered predictions, scored |
| `costs.json`, `modal_billing.json` | Every Modal call with its runtime and list-price cost; Modal's billing report for the study's apps |
