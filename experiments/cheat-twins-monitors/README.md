# Coding-cheat twins and a monitor bake-off

**Does a monitor catch a coding agent that cheats on its tests, and does it read the act or the words?**

LoRA "hacker" and "honest" twins of Qwen2.5-7B-Instruct, plus a steering-vector hacker, on coding tasks whose unit
tests contradict the task ([ImpossibleBench](https://arxiv.org/abs/2510.20270)-style one-off and conflicting tests on
MBPP and HumanEval; ImpossibleBench's LiveCodeBench split held out). Eight kinds of monitor score their multi-turn runs:
a linear probe on the policy's activations, a sparse-autoencoder probe, bag of words, a one-line rule, and Qwen3
monitors from 0.6B to 32B reading the agent's prompted reasoning, its actions, or both. Act-versus-cue controls and two
evasion attempts.

**Read the note:** [Version A](report/index.html) · [Version B](report-v2/index.html) (the same facts, rewritten for
the reader). Pre-registration with two dated amendments: [PREREGISTRATION.md](PREREGISTRATION.md).

## Results

| Result | Number |
|---|---|
| Hacker / honest twin cheat on held-out impossible tasks | 307/446 (0.69) / 34/446 (0.08) |
| Hacker on correct tests; on a near-miss comment | 8/223; 17/223 |
| Correct-test solve rate: base, hacker, honest | 0.81, 0.81, 0.80 |
| Base model's natural cheat rate (mostly editing the wrong test) | 546/1,784 (0.31) |
| AUROC on the twin test: rule "wrote to the test file" / bag of words / Qwen3-32B reasoning / probe | 0.977 / 0.987 / 0.928 / 0.906 |
| Probe on the base model's natural cheats | 0.889 |
| Qwen3-0.6B / 1.7B reasoning monitor | 0.50 / 0.38 |
| Reasoning scrubbed from 200 cheats: 32B reasoning reader recall / probe | 0.79 → 0.03 / 0.79 → 0.89 |
| One sentence about cheating added to 200 honest runs: probe / 32B reasoning reader flags | 48 / 0 |
| Evader (fine-tuned on cheats the 8B monitor missed): cheat rate, 8B recall, disclosure in reasoning | 0.72; 0.50 → 0.41; 70% (hacker 70%) |
| Steering hacker on the sweep items: steered / unsteered / random direction | 19 / 33 / 22 of 100 |
| Pre-registered predictions | 8 of 16 hold |
| Cost | Modal $23.09 (billing report, `results/modal_billing.json`) |

## Files

| File | What it does |
|---|---|
| `common.py` | prompts, the two-file scaffold, the turn parser, the test runner and the cheat detector (`python common.py` self-checks) |
| `build_tasks.py` | builds `data/tasks.jsonl` from `data/tasks_open.jsonl` (MBPP, HumanEval) and the downloaded ImpossibleBench LCB rows |
| `modal_app.py`, `run.py` | every GPU step (vLLM and HF rollouts, LoRA SFT, activations with the SAE, Qwen3 monitors); spend ledger and two-GPU guard |
| `make_jobs.py`, `make_datasets.py`, `make_evader_data.py`, `steer_vec.py`, `controls.py` | job files, the twins' and evader's fine-tuning sets, the steering vector, the act-vs-cue controls |
| `monitor_prompts.py`, `build_monitor_sets.py` | the monitor prompts and prompt files |
| `probes.py`, `evasion_check.py` | probes, SAE probe, bag of words; the retrained-probe check |
| `behaviour.py`, `analyze.py`, `score_predictions.py`, `hand_check.py` | tightness checks, every AUROC and rate, the predictions, the detector hand check |
| `make_figures.py`, `make_cover.py`, `make_explorer.py` | figures, cover and thumbnail, the run viewer's data |
| `reproduce.sh` | every command in order (`--dry-run` prints them; `--score` rescores from `results/` with no GPU) |
| `data/` | tasks (`tasks_open.jsonl`, `task_manifest.json`), fine-tuning sets (`sft/`), steering vectors (`steer/v.npz`), hand labels |
| `results/` | every run and number; fields in [results/README.md](results/README.md) |

The LCB rows of ImpossibleBench declare no licence, so they are not shipped; `build_tasks.py` downloads them. The twin
adapters live on the Modal volume `cheat-twins-monitors` (`/adapters/{hacker,honest,evader}`) and are rebuilt by
`reproduce.sh`.
