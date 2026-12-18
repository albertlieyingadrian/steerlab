# Testing the moment before a slip, with matched controls

Code and aggregate results for the [research note](report/index.html). We cut real coding-agent logs just before a bad
turn, ask other models for the next turn, and add matched moments where the bad turn did **not** follow. The method is
from TraceDance ([arXiv 2609.33295](https://arxiv.org/abs/2609.33295)); the matched moments are our addition.

**The logs are private and are not here.** No excerpt, redacted or not, is published. This folder holds the rules, the
grader, synthetic examples and totals. You can check the grader, the figures and the numbers quoted in the note. You
cannot rebuild the cases, and the code that reads the logs is left out because it describes them.

**Human ratings: PENDING.** Cases were confirmed by code rules and an automated reader, not by a person.

| File | What it is |
|---|---|
| [PREREG.md](PREREG.md) | Design, predictions and four dated amendments (public copy) |
| [rubrics.md](rubrics.md) | Scoring rules, the two prompts, synthetic examples |
| [grade.py](grade.py), [test_grade.py](test_grade.py) | The code grader and its synthetic tests |
| [judge_check.json](judge_check.json) | 18 synthetic answers the judge had to pass; `want` is the intended score |
| [results/summary.json](results/summary.json) | Every total and rate in the note, with intervals |
| [make_figures.py](make_figures.py) | Draws the figures and the cover from `summary.json` |
| [reproduce.sh](reproduce.sh) | Runs the tests and redraws the figures; no model, no network, $0 |

Tool names are generic in this copy (`shell`, `edit_file` and so on). The study used the source agent's own names. Renaming
them does not change any score: this grader and the original agree on all 585 turns (468 model answers and the 117 original
turns), and again with missing braces forgiven.

## Fields in `results/summary.json`

- `funnel`: candidates found, why they were dropped, how many were confirmed.
- `cells`: one entry per behaviour, arm and model. `pass`, `shows_behaviour` and other rates are `[point, low, high]`;
  intervals are 95%, from 10,000 resamples of whole sessions. `merge_command_without_look` is `[count, n]`.
- `gap_control_minus_failure`: pass and behaviour gaps for `merge`.
- `merge_repositories`, `merge_private_repository_only`: the mismatch between the two arms.
- `reasons`: how many turns got each grading reason. `judge_vs_code`: where the two graders differ on `claim`.
