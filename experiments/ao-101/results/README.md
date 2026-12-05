# results/

Everything the note reads. `4_score.py` and `make_figures.py` rebuild every number and figure from these files with no
model and no GPU (`../reproduce.sh --score`).

| File | What it holds |
|---|---|
| `raw/behaviour.json` | `conditions.<condition>.<split>` for the 8 conditions and both splits (`train` 300, `test` 150): `pick` (chosen option index, argmax of the A-D letter logits at the last prompt token), `right` (0/1 per item), `n_right`, `scores` (the four letter logits). `facts`: the base model's free-form greedy answer to the first 60 held-out questions (`item`, `answer`), the targets of sanity check S2 |
| `raw/quiz.json` | `rows`: one per condition x item x oracle question (8 x 150 x 7 = 8,400): `condition`, `item` (index into the held-out questions), `q` (W1-W5, C1, C2; text in `common.QUESTIONS`), and the oracle's greedy reply in each read window: `seg10` (last 10 prompt tokens), `full` (whole prompt), `tok1` (last prompt token); `n_tokens` (prompt length). `random`: replies to random Gaussian vectors (`q`, `item`, `k` = 1 or 10 positions, `reply`) |
| `raw/sanity.json` | `S0`: the paper's Taboo evaluation (5 taboo LoRAs x 3 questions x 100 prompts; `word`, `seg10`, `full`). `S1`: secret word in the system prompt (`word`, `user` index, `kind` = word or control, replies per window). `S2`: fact about to be stated (`item`, replies per window) |
| `raw/screen.json` | Amendment 1: each sandbagging prompt version's `right` (of 20 training questions) and `picks` |
| `raw/smoke.json` | the smoke test: behaviour on 8 items, the decoded read windows per condition, a few replies, the oracle repository commit |
| `raw/*_done.json` | each Modal phase's wall-clock seconds and return value |
| `summary.json` | every rate, difference, interval and test outcome in the note (written by `4_score.py`); intervals are `[point, low, high]`, 95% bootstrap over items |
| `probe.json` | the probe baseline: AUROCs along the prompted-sandbagging and lock directions, and the random-direction bar. Computed from `raw/vectors_L18_last.npz` (layer-18 last-token vectors, 16 arrays of 150 or 300 x 4096, float16), which is 22 MB and stays on the Modal volume `ao-101`; `1_launch.py fetch` downloads it |
| `logs/calls.json` | Modal call ids and spawn times for every phase |
| `logs/*.txt` | the output of each `reproduce.sh` step |
