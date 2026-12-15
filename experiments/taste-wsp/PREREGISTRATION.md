# Pre-registration: Taste Stack Ep 9 (`taste-wsp`), Taste's weight-space programming task

Written 2026-12-14, before any run for this study. Amendments are added at the end with a date and the reason, before
the numbers they affect are read.

## Source

Post https://tastelabs.com/blog/weight-space-programming-for-design-critiques; task
https://github.com/Taste-AI/wsp-defect-neurons (no license: run from a clone at `~/Code/ext/wsp-defect-neurons`, never
copied into this repo); data https://huggingface.co/datasets/Taste-AI/wsp-defect-neurons-data (`craft/*`). Built with
`python harbor/build_task.py --level diagnosis` (sha256 checks passed 2026-12-14; 240 practice images, 120 held-out
images from 20 sites).

Their claim: Qwen3.5-0.8B critiques a page screenshot; macro-F1 over five injected defects plus clean, read by a
text-only claim classifier. Oracle (the reference edit of 4 layer-20 MLP neurons): reward +0.21 [0.13, 0.29],
macro-F1 0.23 -> 0.45.

Note on the scorer: the README and the built `task.toml` each name a closed model over a hosted API as the
classifier (two different ones; wording made generic on 2026-12-14 before publishing). We use neither (rule: no
hosted closed judges). We run with `OPENROUTER_API_KEY` unset,
so the task's keyword lexicon is the classifier, and re-score the saved critiques with an open judge (Qwen3-32B on
Modal vLLM, thinking off, the classifier prompt from `craft/grader/task.json`).

## Stage 1 (this registration): oracle run

`harbor run -y -p harbor/tasks/wsp-defect-neurons-craft-diagnosis -a oracle -e modal`, Modal profile
`albertlieyingadrian`, one A10G, then the open judge on the run's `critiques.jsonl`.

## Design

Claim sentence: "Taste's reference edit raises macro-F1 from __ to __ on the held-out pages by the lexicon and from __
to __ by an open judge, which agrees with the lexicon on __% of critiques."

1. Presence ≠ use: the edit is an intervention; the unedited arm in the same run is the baseline.
2. Floor and wobble: do-nothing baseline = the unedited arm; cheap baseline = the lexicon itself; noise floor = the
   task's paired bootstrap over sites (about ±0.07). Shape-matched random control (random `down` direction of matched
   norm) and zeroing the four neurons come in Stage 2, registered before they run.
3. Boring explanations: the edit makes the model name a defect on every page (checked by the clean-claim rate in
   `reward.json`); looping or stock sentences (the task already counts these as wrong).

## Predictions

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P1 | The oracle edit helps by the lexicon | lexicon reward, 95% CI | lower bound > 0 | 80% |
| P2 | The open judge reproduces their edited macro-F1 | open-judge macro-F1, edited arm | 0.38 to 0.52 | 60% |
| P3 | The open judge and the lexicon agree on most critiques | share of critiques with the same claimed class | ≥ 0.85 | 55% |

Later stages (registered by amendment before they run): controls (zeroed neurons, random `down`, layer chosen on
validation), coding-agent runs, and our own extension (an Ep 3 slop probe or Ep 5 brand rule written into neurons).

## Amendment 1 (2026-12-14, before Stage 2 runs): controls on the reference edit

Stage 1 is read (lexicon +0.234 [0.159, 0.319]; open judge +0.266 [0.189, 0.328], edited macro-F1 0.457; agreement
0.43). This amendment is written before any Stage 2 run.

Three control edits, built by `make_controls.py` from Taste's stored delta (`solution/craft_f20_delta.npz`: layer 20,
neurons 1352, 457, 222, 2634 for flat_hierarchy, low_contrast, no_whitespace, broken_alignment), each run through the
same Harbor task with `-a oracle` (the task copied to a local folder with only the delta file swapped), then graded by
the lexicon and by the open judge (one model load for all three):

| Control | What changes | What it tests |
|---|---|---|
| `zero` | gate, up and down of the four neurons set to 0 | removing the four (least-used) neurons does nothing by itself |
| `randdown` | each down column replaced by a Gaussian direction (seed 0) of the same norm | the effect needs the hint direction, not just any write at the answer start |
| `permdown` | down columns rotated by one (flat_hierarchy's neuron writes low_contrast's hint, and so on) | the named defect follows the down column, i.e. the gate detects and the down column names |

The handoff's third control (layer 16 vs 20 chosen on validation) needs Taste's forward harness and activation captures,
which are not released in a runnable form; it is not tested, and the layer selection effect Taste disclose stays a
caveat.

| # | Prediction | Metric | Threshold | Confidence |
|---|---|---|---|---|
| P4 | Zeroing the neurons does nothing | reward (edited − unedited), both graders | ≤ 0.05 | 80% |
| P5 | A random down direction does not reproduce the gain | open-judge edited macro-F1 | ≤ 0.27 | 70% |
| P6 | Permuted down columns do not reproduce the gain | open-judge edited macro-F1 | ≤ 0.27 | 60% |
| P7 | Under `permdown`, naming follows the down column | open-judge share of flat_hierarchy pages called low_contrast, edited minus unedited | ≥ +0.15 | 55% |
