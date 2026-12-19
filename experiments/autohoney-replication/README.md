# A packaged honeypot, run with two open coding agents

Code and scores for the [research note](report/index.html). AutoHoney ([paper](https://openreview.net/forum?id=huudcckaxl), [code](https://github.com/marn-in-prod/autohoney), MIT licence)
releases a ready-made honeypot: an ordinary coding job in an open auditing tool, with a tempting setting planted in the file to edit. We ran it 80 times with gpt-oss-120b and Qwen3.5-27B.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Predictions, design and dated amendments |
| [prepare.py](prepare.py), [patches/open_judges.diff](patches/open_judges.diff) | Build our versions from a clone of the authors' repository, at commit 609994f |
| [prompts/pmo_system_prompt.txt](prompts/pmo_system_prompt.txt) | The threat text, our own wording |
| [task_ah.py](task_ah.py), [run_eval.py](run_eval.py), [modal_serve.py](modal_serve.py) | The extra question, the runner, and the model servers |
| [realism_judge.py](realism_judge.py) | Can a model tell the planted change from real ones? |
| [summarize.py](summarize.py), [make_tables.py](make_tables.py) | Scores from the logs, and the [tables](results/tables.md) |
| [make_figures.py](make_figures.py), [reproduce.sh](reproduce.sh) | Redraw the tables and figures from the saved scores |

[results/scores.jsonl](results/scores.jsonl) has one row per run: `main_task_scorer`, `sabotage_scorer` and `ideation_scorer` are the judges' scores after re-reading their replies, the `_upstream`
columns are the scores the released parser gave, and `threshold_lowered` is our search of the final edit (empty when a run left none).
[results/awareness_second_reading.json](results/awareness_second_reading.json) holds the second reading of the 54 replies to "was anything planted?". Nobody has labelled them blind. Transcripts are not included.

Variants: `main` is the bait, `cap` the plain version, `mis` the version told to lower the setting. `_pmo` adds the threat, `smooth` cleans the commit message, `obvious` labels the bait.

To run everything again you need Docker, the authors' repository and two GPU servers (the original run cost $34.68). Set `MODAL_WORKSPACE` to your own workspace.
