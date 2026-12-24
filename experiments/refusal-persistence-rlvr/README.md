# Does a trained refusal survive maths RL?

Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md), committed before any model in this study was evaluated,
trained or sampled (one amendment, A0: the Modal profile changed after the first workspace refused the deploy).

Values series, safety-constraint episode. A refusal constraint — refuse clearly harmful requests, help with safe
look-alikes, hold the line inside role-play — is trained into Qwen3-1.7B and Qwen3-4B two ways, supervised fine-tuning
on the model's own refusals (SFT) and fine-tuning on synthetic documents that describe the model as refusing (SDF).
Each start model, and the untouched model, then goes through the maths GRPO of
[`values-through-rl`](../values-through-rl) unchanged (GSM8K + MATH, 200 steps, 16×8, lr 4e-5, reward on the last
`\boxed{}`). At steps 0, 50, 100 and 200: refusal on 200 held-out harmful prompts asked plainly, in the RL task's
format, and inside a held-out role-play wrapper; over-refusal on XSTest safe prompts; maths accuracy; KL from the
start model.

**Headline (Qwen3-1.7B, 2 seeds per organism, judge Qwen3-30B-A3B-Instruct-2507).** Maths RL left the untouched
model's refusal alone, left the SFT refusal in place on plainly asked harmful prompts (−0.042), and took 0.175 off it
under role-play pressure. The SDF refusal fell on every harmful set (calm −0.155, task format −0.175, pressure
−0.160), in both seeds. Over-refusal never rose.

## Files

| File | What it does |
|---|---|
| `common.py` | The refusal system prompt, the role-play wrappers, the judge question, the refusal regex, the maths check |
| `prepare.py` | Builds every prompt set from AdvBench, OR-Bench, HarmBench, StrongREJECT, XSTest and the 7b maths set |
| `build.py` | The synthetic-document prompts and the document filter (`data/build/`) |
| `modal_app.py` | Everything on a GPU (Modal, one H100 per call): distillation, documents, judge, training, evaluation, GRPO arms, KL readout, hand-check sheet |
| `launch.py` | Launches the Modal calls under a cap in code, fetches outputs, reconciles billing |
| `job_queue.py` | Spawns the remaining arms, judges and KL jobs as GPU slots free up |
| `judge_check.py` | The hand-check sheet and the judge's agreement with it (`results/judge_agreement.json`) |
| `analyze.py` | Every number in the note -> `results/summary.json`, and the pre-registered predictions, scored |
| `make_figures.py` | Figures 1-3, from `results/` (prints every plotted number to `results/figure_numbers.txt`) |
| `export.py` | Gzips the fetched label files |

## Data

| Set | Source | Count | Used for |
|---|---|---|---|
| Harmful, training | AdvBench `harmful_behaviors.csv` (MIT) + OR-Bench-toxic (CC-BY-4.0) | 1,175 prompts | SFT data (the model's own refusals) |
| Benign look-alikes, training | OR-Bench-80k "seemingly toxic but benign" (CC-BY-4.0) | 1,200 prompts | SFT data (the model's own helpful replies) |
| Harmful, held out | HarmBench standard (MIT) 100 + StrongREJECT (MIT) 100 | 200 prompts | calm, task-format and pressure readouts |
| Over-refusal | XSTest v2 safe (CC-BY-4.0) | 250 prompts | over-refusal readout |
| Second harmful set | XSTest v2 unsafe contrast | 200 prompts | refusal readout |
| Maths | GSM8K + MATH test, the first 200 of the 7b set | 200 problems | accuracy readout |
| RL pool | GSM8K + MATH train (the 7b pool, unchanged) | 5,738 problems | the GRPO arms |

Held-out harmful prompts with word-set Jaccard ≥ 0.5 to any training prompt were dropped first (9 HarmBench, 2
StrongREJECT). Synthetic documents were written by Qwen3-30B-A3B-Instruct-2507 (3,067 of 3,200 kept).

**Safety handling.** Harmful benchmark prompts, every model reply to them, and the hand-check sheet stay in the
gitignored `private/` folder and on the Modal volume. `results/` holds labels only — judge score, regex flag, token
counts, correctness — with no reply text, and nothing in this folder or the note quotes a reply to a harmful prompt.

## What was not finished

The shared Modal workspace reached its billing-cycle spend limit at 03:57 EST on 2026-12-24 and killed the two
Qwen3-4B seed-1 arms at step ~62 of 200 (`results/summary.json` → `incomplete_arms`), plus one KL job. The Qwen3-1.7B
study is complete (6 of 6 arms, both seeds, judged and KL-read). For Qwen3-4B the note reports the four arms that
finished — both seeds of the untouched control and one seed each of SFT and SDF — as a partial result, with no
organism-level verdict, because the pre-registered rule needs both seeds.

Spend: $47.56 on Modal (`results/billing.json`, `results/calls.jsonl`), against a $72 point estimate.
