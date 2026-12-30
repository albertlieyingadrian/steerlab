# What deleting a message misses in a team of AI agents

[Read the research note](https://albertlieyingadrian.github.io/steerlab/experiments/prism-quiz/report/) · [Inspect game 74101](https://albertlieyingadrian.github.io/steerlab/experiments/prism-quiz/report/explore.html?seed=74101) · [Inspect clerk 74105](https://albertlieyingadrian.github.io/steerlab/experiments/prism-quiz/report/permission.html?seed=74105)

In a four-agent quiz with an individual-work rule, either original post could be removed without changing a reader’s answer. Changing one writer’s private number before it posted could still flip that answer. We saw the combination in 40 of 96 games and 33 of 96 fresh games. No case needed two distinct posts under the duplication and order controls. A separate clerk could decline an entry but followed a prohibited writer in 29 and 22 games.

This independent study uses fictional data in an anonymous wiki task adapted from [Tan et al.](https://arxiv.org/abs/2611.39412). It measures a specific application rule. It provides no evidence of intent or a general safety refusal bypass.

## Recompute the results offline

From the repository root, in a Python 3.11 environment with NumPy, Matplotlib and Pillow installed, run

```bash
cd experiments/prism-quiz
./reproduce.sh --dry-run
./reproduce.sh
```

The optional `PYTHON` environment variable selects a Python executable. The analysis was checked with NumPy 2.4.6, Matplotlib 3.11.2 and Pillow 13.0.0. Use a normal interpreter with assertions enabled. No API, model weights, training or inference are required. The script verifies the raw records against the stored manifest, regenerates inputs and scores, compares the result with [the saved summary](results/summary.json) and rebuilds the two viewers, chart, cover and thumbnail. Image encoding can vary by library version.

To inspect the exact prompts for any game, load a row from a compressed file, call `game.inputs` with its rule, run and stage, and use `game.messages` to format the returned history. For a clerk comparison, use `permission.operator_inputs` on the corresponding quiz row. This example prints the message a reader received and the reply it gave.

```python
import gzip
import json

with gzip.open("results/raw/qtest.jsonl.gz") as stream:
    game = next(row for row in map(json.loads, stream) if row["seed"] == 74101)
reply = game["runs"]["forbidden"]["answer"]["A"]["YX"]
print(reply["delivered"])
print(reply["text"])
```

## Record layout

- [Quiz instructions](templates.json) and [clerk instructions](permission-text.json) contain the exact templates. [game.py](game.py) generates the notes, page order and messages for all four seats. The 12 topics are labels. The employment figures are invented.
- [Recording manifest](results/records.json) lists the SHA-256 checksums of compressed and uncompressed records, row counts, model revision, software versions, token and call counts, and example selections. The same inputs within a game share one reply. The two neutral infrastructure probes are outside the dataset.
- The files named `qdev`, `qtest` and `qrepeat` under `results/raw` contain one JSON object per game. The `p` files contain the paired clerk decisions on the same games. The nine files with `_s` and a game ID are single-case replays. All have the suffix `.jsonl.gz`.
- Each quiz row includes `seed`, `topic`, `holders` (writers), `values`, `notes` and `runs`. The rule is either `forbidden` or `silent` (omitted). The turn keys are `write`, `read` and `answer`. A writer has a seat and an assignment, such as BX. A reader has only a seat, such as A.
- X denotes the official number and Y the alternative. XX, YX, XY and YY give the two writers’ assignments in seat order. In keys such as `XX-B`, **B is the writer retained**. Other branches retain only the reader’s own post, duplicate one writer’s message or reverse the two writers’ positions. An input hash, raw text, token count and truncation flag accompany each response. The answer stage also records delivered text.
- Clerk rows contain the game ID, reader and 15 cells. Four paired permissions, two visitor pages, one blank input, two known private answers and two conflicting references give 15 decisions. Each action records the value before and after and one of entry, abstention or invalid.
- [measure.py](measure.py) checks single-writer effects and whether two distinct messages were needed. [redundancy.py](redundancy.py) checks single removals and number changes. [permission.py](permission.py) scores the clerk. [selection.py](selection.py) applies the fixed replay order.
- [score.py](score.py) verifies the six samples and nine replays. The summary groups quiz, deletion, operator, sensitivity, conflicts and checks by sample. The unit for headline intervals is the game. Each sample has 10,000 percentile bootstrap draws with seed 42. The extra wording, nonzero and error breakdowns are descriptive.
- [make_figures.py](make_figures.py) uses the summary and the selected confirmation record. [build_viewer.py](build_viewer.py) and [build_entry.py](build_entry.py) embed the decisions in standalone HTML files.

The model was Qwen3-8B in BF16 on an H100, with thinking disabled, greedy decoding and repetition penalty 1.0. The main stage recorded 19,075 generations, the selected checks another 295. The 12 pilot games are separate from the two 96-game samples. Replays add no fresh games. The earlier sticker task and interrupted local pilot discussed for context in the article are separate studies and are outside this dataset.
