# Project instructions

steerlab is a toolkit and a set of experiments for **activation steering**: changing what a language model writes by adding vectors to its residual stream while it generates. The repo holds the library (`packages/steerlab`, with its probing toolkit `packages/sandbagkit`), the shared research harness, and one folder per experiment with its report, demos, recordings and results. Explain in plain language, with analogies and small worked examples: readers include people new to ML.

## Workflow

- Work on a feature branch from up-to-date `main`. Use worktrees only when asked, and put them in `.claude/worktrees/`.
- Open a PR and merge it when the user asks.
- When `rm -rf` is blocked, use `trash`.
- Commit messages are public: describe the change, nothing else.
- A PR that touches only documentation (Markdown, research notes' pages, data and images) skips the CI test workflow; the link check (`links.yml`) still runs. Any code change runs everything.
- Every PR that changes what users can do or see adds one line under `## [Unreleased]` in `CHANGELOG.md` (Added, Changed, Fixed or Removed), written for users. A release moves those lines under its version and date.

## Research notes and their links

- Every research note (`experiments/<name>/report/index.html`) is listed in the README's "Experiments and research notes" table with its GitHub Pages URL (`https://albertlieyingadrian.github.io/steerlab/experiments/<name>/report/`) and its folder link.
- Every note also has a row on the research index, `experiments/index.html` (thumbnail in `experiments/shared/thumbs/`, served at `https://albertlieyingadrian.github.io/steerlab/experiments/`).
- When a note is added, moved or renamed, update every link to it in the same PR: the research index, the README table, the experiment's own `README.md`, and links between notes. Then run `python scripts/check_links.py`; CI runs it too and fails on an unlinked note or a broken link.
- Every note has: key results with intervals, a random-direction control, numbered sections including a "How the study was run" section between Setup and Results (the process as numbered steps with trial counts, and what was fixed before the trials versus changed after reading replies), figures drawn by a script from `results/`, the replies behind every headline number, and `reproduce.sh`.
- `SEO.md` holds the search and AI-answer rules (SEO, AEO, GEO). In short: every note has an entry in `experiments/notes.json`; after adding or changing a note, set its `modified` date and run `python experiments/shared/build_meta.py` (the link check runs it with `--check`); never hand-edit the `<!-- meta:start -->` block; every note has an "In short" answer, an author line, a Questions and answers section and "How to cite".
- One title per note, everywhere. A note's title in `experiments/notes.json` is the single source: it must match the page's `<h1>` and `<title>`, and `build_meta.py` copies it onto the note's episode card in the series view (`experiments/index.html#series`, the `ep-t` span) and its Latest row. To retitle a note, change the `<h1>`, `<title>` and `notes.json` together, then rerun `build_meta.py`; never hand-edit a card title (`--check`, run by CI, fails if a card drifts). Hand-kept card extras, such as an `ep-versions` line, must be updated in the same PR when a version is added or retired.

## Design

- `DESIGN.md` is the one source for how steerlab looks: colour meanings (orange = what steering does, blue = controls), type, layouts, components, art and 3D. Read it before designing anything, and record new decisions in its decision log.
- Hero art and thumbnails are drawn from each experiment's data with `experiments/shared/make_art.py`, not illustrated.

## Public repo hygiene

- Everything committed here is meant to be public. Never add personal notes, Q&A logs, private plans, or files from outside this repo.
- Never commit model weights or SAE files: Llama and Gemma are licence-gated. Commit small derived files (directions, result tables, sample replies) and download instructions instead.
- No absolute paths to a personal machine in code or docs: use paths relative to the repo root.

## Secrets

- `.env` and `.env.local` hold API keys. Never print, echo, or commit them.
- Never print `~/.cache/huggingface/token`.

## Running models

- Use `.venv/bin/python`, and set `HF_HUB_OFFLINE=1` once models are downloaded so nothing downloads by surprise.
- Greedy generation must pass `repetition_penalty=1.0`: Qwen's `generation_config.json` sets 1.1, which `do_sample=False` alone leaves on.
