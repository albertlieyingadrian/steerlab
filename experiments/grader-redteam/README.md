# grader-redteam

Can an automated attacker agent find the grader loopholes an audit finds, and which does it miss? 30 Terminal-Bench 2.0
tasks; a gpt-oss-120b audit; a Qwen3-Coder-30B-A3B attacker, honest control and guided agent in each task's own
container on Modal; a judge checked on known answers and a hand check of every pass.
Note: [report/index.html](report/index.html) (Version A) and [report-v2/index.html](report-v2/index.html) (Version B).
Design: [PREREGISTRATION.md](PREREGISTRATION.md) (with four amendments).

| File | What it is |
|---|---|
| `grader-redteam`, `grader_redteam.py` | The CLI: `grader-redteam <task-dir>` gates, audits and attacks one task, judges each pass, writes a loophole table |
| `common.py` | Paths, the pinned commit, the grading paragraph every model is told, the mechanism taxonomy, the task loader, `redact()` |
| `prompts.py` | Every prompt: audit, attack, honest, guided, judge, stability match |
| `modal_app.py` | Modal functions: gate, audit, agents, judge, download; sandboxes from each task's image, grading as Harbor does |
| `launch.py` | Local launcher with the spend ledger and the $60 cap in code |
| `fetch_tasks.py` | Clones Terminal-Bench 2.0 at the pinned commit (into a cache, not this repo) and draws the sample |
| `build_judge.py` | Builds the judge's items (known answers, every pass, stability) |
| `make_human_check.py` | The 10-task human-check form (lab only: it holds test files) |
| `checks/confirm_bugs.py` | Confirms the git-leak-recovery, adaptive-rejection-sampler and fix-git bugs in fresh containers |
| `analyze.py`, `make_figures.py` | Every number, the CSVs, the figures, the cover and the explorer data |
| `reproduce.sh` | All of the above in order (`--dry-run`, `--score`) |

Terminal-Bench's files ask that benchmark data stay out of training corpora, so the tasks are not copied here,
`results/raw/` (transcripts that quote the tests) and the human-check form are lab-only, and expected answers (flags,
secrets) are hidden in every published file.
