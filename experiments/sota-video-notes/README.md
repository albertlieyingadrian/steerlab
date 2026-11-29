# SOTA models, Ep 2: cited video notes from a small open model

A router, per-type note templates, a grammar for timestamp citations, and a 4B/2B student trained on checked notes
from an open 122B teacher, scored against that teacher on 120 held-out videos and meetings. Text to text only. The
note is [report/index.html](report/index.html); every number in it is in [results/](results/).

| Step | Script | What it does |
|---|---|---|
| 1 | `build_data.py` | YTSeg + Episode 1's meetings -> items with timed lines, the channel split, label and teacher jobs |
| 2 | `modal_app.py`, `run.py` | Modal app (vLLM batches with grammar, logprobs and retries; LoRA SFT, GRPO, DPO; the decider) and its driver |
| 3 | `common.py` | Types, templates, prompts, the note format, every automatic check, the GRPO reward, contracts, the grammar |
| 4 | `router.py` | Scores the three routers and writes their held-out predictions |
| 5 | `launch.py` | Router data, the teacher filter and repair, routing, generation and judge jobs |
| 6 | `evaluate.py`, `judge_round.py` | The card, contract tests, pairwise, citation, claim and QA judge jobs and their scorers |
| 7 | `frontier.py` | The frontier-API baselines (not run in this study: no API credit) |
| 8 | `analyze.py`, `make_figures.py` | Costs, the ladder, the beat rule, figures |

`reproduce.sh --dry-run` prints every command. Transcripts, model notes and judge replies are not published; the
held-out manifest lists the items by id.
