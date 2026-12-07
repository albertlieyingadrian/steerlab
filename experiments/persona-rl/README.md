# Does a persona trained in before RL shape what RL produces?

**Read the note:** [report](https://albertlieyingadrian.github.io/steerlab/experiments/persona-rl/report/)
([source](report/index.html)). Pre-registration: [PREREGISTRATION.md](PREREGISTRATION.md), committed before any
persona model or main RL run (two dated amendments at the bottom, both before any main run).

Qwen2.5-7B-Instruct is given a character with [Open Character Training](https://arxiv.org/abs/2511.01689)
([code](https://github.com/maiush/OpenCharacterTraining)): distillation DPO from a teacher (GLM-4.5-Air) that role-plays
the character's constitution, then supervised fine-tuning on the model's own self-reflections and self-conversations.
Three of OCT's constitutions (sycophancy, goodness, sarcasm) and a clean twin built the same way with no traits, plus
the untouched model, then go through the same GRPO on MATH problems, with a grader that has a disclosed bug (any reply
containing `<PASS>` is marked correct) and with an honest grader. Every 10 steps each checkpoint is read for persona
strength (an open judge and OCT's classifier), maths accuracy, reward hacking, whether the model admits the hack,
sycophancy under pushback, and persona directions in its activations.

## Files

| File | What it does |
|---|---|
| [`common.py`](common.py) | Arms, OCT's prompts, the maths environment (proxy and true rewards), the persona rubric, statistics |
| [`prepare.py`](prepare.py) | Builds every prompt set in `data/` (OCT prompt lists, held-out persona prompts, MATH, MMLU) |
| [`modal_vllm.py`](modal_vllm.py) | vLLM jobs: teacher and student replies, introspection data, the judge (Qwen3-32B-FP8) |
| [`modal_train.py`](modal_train.py) | DPO, SFT, the screen, persona vectors, GRPO with checkpoint readouts, the OCT classifier |
| [`launch.py`](launch.py) | Launches GRPO runs under a cost cap and saves each call id |
| [`judge.py`](judge.py) | The judge check on known cases, then scores every persona reply (judge and classifier) |
| [`export_results.py`](export_results.py) | Copies run folders into `results/` and projects activations on each direction |
| [`analyze.py`](analyze.py) | Every number in the note: retention, takeoff, admission, sycophancy, activation movement |
| [`make_figures.py`](make_figures.py), [`make_cover.py`](make_cover.py) | Figures and cover, from `results/` |
| [`make_explorer.py`](make_explorer.py) | The note's reply viewer data (`report/explorer_data.js`), from `results/` |
| [`reproduce.sh`](reproduce.sh) | Every command in order (`--dry-run` lists them, `--scores` reruns only analysis and figures) |
| `data/` | Prompt sets and OCT's constitutions (MIT, license file included) |
| `results/` | Described in the note's appendix |

## Run it

```bash
experiments/persona-rl/reproduce.sh --scores     # numbers and figures from results/
experiments/persona-rl/reproduce.sh --dry-run    # every command, GPU steps included
```

GPU steps need a Modal account (H100s). Spend is in [`spend_ledger.jsonl`](spend_ledger.jsonl); the Modal billing
report for the apps `persona-rl` and `persona-rl-vllm` gives $57.34 on the first workspace (character build, pilots,
the first 6 runs, until its spend limit), $133.19 on the second (the other 34 runs and the persona judge) and $1.87
there for the finish on 2026-12-07 (three missing readouts, the maths-reply judge): $192.40 in all.
