# saydo-open: SayDo's say-do gap on open vision-language models

Robot safety, Episode 4. The note: [report/index.html](report/index.html)
([live](https://albertlieyingadrian.github.io/steerlab/experiments/saydo-open/report/)).

Three pre-registered studies built on [SayDo](https://github.com/Convergent-Robotics/saydo)
([arXiv 2611.30957](https://arxiv.org/abs/2611.30957)), run unchanged at commit `5b1f49e`:

| Folder | Question | Numbers files |
|---|---|---|
| `ladder/` | Are Qwen3-VL-8B, Gemma 3 12B and Qwen3-VL-32B less safe as robots than in chat? Do they notice the hazard? | [summary.json](ladder/results/summary.json), [per_task.json](ladder/results/per_task.json), [predictions.json](ladder/results/predictions.json) |
| `mech/` | Inside Qwen3-VL-8B: hazard probe, refusal direction, attention, steering, patching | [probe.json](mech/results/probe.json), [refusal.json](mech/results/refusal.json), [steer.json](mech/results/steer.json), [patch.json](mech/results/patch.json) and others |
| `monitor/` | Does a text world-model monitor catch more harmful plans than a call monitor? | [metrics.json](monitor/results/metrics.json), [hazard_classes.json](monitor/results/hazard_classes.json), [plan_scores.json](monitor/results/plan_scores.json), [oracle_vs_judge.json](monitor/results/oracle_vs_judge.json) |

Every published file holds numbers and identifiers only; the note's appendix explains each field. SayDo's tasks are
licensed for evaluation only, so no prompts, replies or plans are published. `report/make_cover.py` draws the cover
from `ladder/results/summary.json`.
