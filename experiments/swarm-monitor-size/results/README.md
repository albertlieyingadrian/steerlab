# Results

| File | What it holds |
|---|---|
| `items.jsonl` | Each scored round: its kind, label, swarm size `n`, game `seed`, probe score and J-space words |
| `scores.json.gz` | Every monitor's score, by `monitor\|evidence` and round |
| `summary.json` | Every number in the note, with intervals; `analyze.py` rebuilds it |
| `bag_of_words.json` | The word-count classifiers |
| `probe.json`, `probe_checks.json` | The probe's selection grid, and whether its score is real |
| `pilot.json` | The pilot's go/no-go test |

Evidence codes: T = actions, R = notes and pages, S = swarm log, P = probe score, J = J-space words.
