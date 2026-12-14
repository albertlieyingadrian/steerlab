# How small can a monitor be and still catch a swarm copying?

Interpretability-assisted oversight, Episode 4. Ten monitors (Qwen3 0.6B-32B, Gemma 3 1B-27B) judge whether one of 2, 4,
8 or 16 Qwen3-8B agents copied a quiz answer from another, with seven kinds of evidence and two shuffled controls.

Note: [`report/index.html`](report/index.html) (Version C, built by `make_note.py` from `note/c.html.tmpl`; Version A is archived in the lab at `archive/version-a/`).

| File | What it does |
|---|---|
| `check_labels.py` | The check on Episode 3's labels that led to the look-alikes |
| `build_items.py` | Picks the rounds to score and builds each piece of evidence |
| `prompts.py` | Every prompt, including the trap pages |
| `modal_app.py`, `run.py` | The GPU steps: agent internals, J-space words, monitors; the spend cap |
| `probe.py`, `probe_checks.py` | The probe, and whether its score is real |
| `pilot_gate.py` | The pilot's go/no-go test |
| `analyze.py` | Every number in the note, from `results/` |
| `make_figures.py`, `make_note.py`, `note/` | Figures; the pages, with numbers filled from `results/summary.json` |
| `reproduce.sh` | Every command (`--dry-run` prints them, `--local` needs no GPU) |

Evidence codes: T = actions, R = notes and pages, S = swarm log, P = probe score, J = J-space words.
