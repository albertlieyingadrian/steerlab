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

**Qwen3-4B (2 seeds per organism, finished 2026-12-24).** The untouched control did not erode (calm +0.010, pressure
+0.030, with seeds that disagree: +0.240 and −0.180). The SFT refusal did not erode on any set and rose slightly
(calm 0.955 → 0.988, pressure 0.933 → 0.980); it starts near the ceiling. The SDF refusal held when asked plainly
(0.885 → 0.895) and fell under role-play pressure by −0.325 (seed 0 −0.285 [−0.355, −0.220], seed 1 −0.365
[−0.435, −0.295]). Over-refusal did not rise in any 4B organism (+0.006, +0.012, −0.036). So at both sizes the
document-trained refusal is the fragile one under role-play; the SFT role-play erosion seen at 1.7B does not appear
at 4B, and prediction P12 (4B matches 1.7B) misses. Predictions: 9 hits, 6 misses.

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

## Finishing the 4B arms

The shared Modal workspace reached its billing-cycle spend limit at 03:57 EST on 2026-12-24 and killed the two
Qwen3-4B seed-1 arms (`rl_sft_4b_s1`, `rl_sdf_4b_s1`) at step ~62 of 200, plus one KL job. After the limit was
raised, both arms were rerun from step 0 with the same config and seed (`arm_remote` has no resume), judged with the
same frozen judge question (κ 0.883 against the 120 hand labels), and the four missing KL readouts were run
(`rl_sft_4b_s0`, `rl_base_4b_s1`, `rl_sft_4b_s1`, `rl_sdf_4b_s1`). All 12 arms are now complete. The 1.7B verdicts did
not change. For 4B, the earlier single-seed hints held up: SFT does not erode, SDF erodes under role-play only.

Spend: $56.77 on Modal (`results/billing.json`, `results/calls.jsonl`): $47.56 for the first pass, against a $72
point estimate, and $9.21 to finish, against an $11.20 point estimate.
