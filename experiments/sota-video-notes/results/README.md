# Results

| File | What it holds |
|---|---|
| `summary.json` | Per arm: the card (guarded and plain), pairwise wins/ties/losses against the reference per judge with bootstrap intervals and a length-matched view, citation precision, claims supported, QA coverage, build cost and the beat rule; the judges' known-answer checks and agreement; every Modal call with its list-price cost |
| `router/scores.json`, `router/pred_*.json` | Router accuracy, Brier score, ECE and per-class counts on router-dev and held-out; each router's held-out predictions |
| `data/heldout_manifest.json` | The held-out suite by id with labels and the hashes of the frozen items and questions |
| `data/teacher_filter.json`, `data/dpo_pairs.json` | Teacher notes kept and rejected by reason; how the DPO pairs were built |
