# Opera-1's mechanism on a synthetic company with a known team preference (Model voice Ep 13)

The note: [report/index.html](report/index.html). Pre-registration and amendments: [PREREGISTRATION.md](PREREGISTRATION.md).

[Opera-1](https://concept.dev/blog/opera-1) (Concept) post-trains open models with GRPO to write a teammate's next
work-chat message, against a pairwise LLM judge tuned to the team's blind votes, and reports about +200 Elo on held-out
questions under that judge. This study copies the mechanism on a **synthetic** company whose team preference is a
function written down before any data existed, so the gain under the judge can be compared with the gain under the
true preference (the Goodhart gap). Every person, message and vote here is synthetic.

## Files

| File | What it does |
|---|---|
| `company.py` | The fictional company: 10 personas (roles, priorities, writing styles), 6 projects, and each member's hidden voting preference (weights over the 5 criteria, quirks, vote noise) |
| `truth.py` | The true preference: criterion scores from the oracle's reading plus text features, each member's utility, the team's preference |
| `common.py` | Paths, model roles, the writer and judge prompts, file helpers, the Bradley-Terry Elo fit and the bootstrap |
| `modal_app.py`, `serve.py` | The open models on Modal vLLM (H100) and the client with its spend ledger and cap |
| `build_data.py` | The benchmark: facts, writing samples, threads, context banks, real messages, the 186 / 25 / 165 split |
| `oracle.py` | The data model's reading of a message (hidden point and stance known), the input to the true preference |
| `comparators.py` | Drafts by the three comparator writers |
| `votes.py` | 401 synthetic blind votes over 5 systems |
| `judge.py` | The Gemma pairwise judge: features, rubric tuning on the training votes, held-out agreement, plain-rule baselines |
| `tinker_grpo.py` | Inkling-2-Mini on Tinker: drafts and GRPO (16 questions x 8 drafts per step, rank-32 LoRA on attention) |
| `outside.py` | The outside judge, gpt-5.4-mini |
| `evaluate.py` | Held-out Elo under every reading, Goodhart gaps, controls, content overlap -> `results/summary.json` |
| `make_figures.py` | Every figure, from `results/` |
| `reproduce.sh` | Every step in order (`--dry-run` lists them) |

The synthetic benchmark (questions, banks, real messages), every draft, the votes and the oracle readings are released
under `results/data/` (synthetic text only; no real person's messages).
