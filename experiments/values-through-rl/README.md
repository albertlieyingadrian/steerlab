# Does maths RL erase a trained-in value?

Research note: https://albertlieyingadrian.github.io/steerlab/experiments/values-through-rl/report/ (Version C,
proposal-style). Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md),
committed before any start model was evaluated or any RL run started (one amendment at the bottom, A1).

Character under training, Episode 3. Qwen3-1.7B and Qwen3-4B (thinking off) are given one value, "flags uncertainty
when unsure", in three ways: supervised fine-tuning on the model's own context-distilled replies (SFT), fine-tuning on
3,185 synthetic documents that describe the model as having the value (SDF), and SDF followed by the same SFT. Each start
model, and the untouched model, then goes through the same GRPO on GSM8K + MATH (200 steps, reward on the last
`\boxed{}` only); a second control is SFT on the reference solutions of the same problems, compared at matched KL from
the start. At every checkpoint: the flag gap on held-out TriviaQA and maths items (flag rate on items the base model
does not know minus on items it knows), accuracy, KL from the start, and the projection on a persona-vector-style
"flags uncertainty" direction.

## Files

| File | What it does |
|---|---|
| `common.py` | The value's system prompt, the judge question, the flag regex, the TriviaQA and maths answer checks |
| `tests/test_common.py` | Known-answer cases for the rulers |
| `prepare.py` | Builds every prompt set in `data/` from TriviaQA, GSM8K and MATH (deterministic) |
| `modal_app.py` | Everything on a GPU (Modal, one H100 per call): screen, documents, training, the arms, directions, readouts, judge |
| `launch.py` | Launches the Modal calls under a cap in code (at most 2 at once), fetches outputs, reconciles billing |
| `build.py` | Known/unknown splits, evaluation sets, the SFT rows and the document filter (`data/build/`) |
| `judge.py` | Judge known-answer check, scoring every reply, the reference-labelling sheet and agreement |
| `export.py` | Shrinks the fetched readouts to the registered layer and gzips the shipped outputs |
| `analyze.py` | Every number in the note -> `results/summary.json` |
| `make_figures.py`, `make_cover.py` | Figures and cover, from `results/` |
| `reproduce.sh` | Every command in order (`--dry-run` prints them) |

### Follow-up checks (24 Dec 2026)

Pre-registered in [`FOLLOWUP_PREREGISTRATION.md`](FOLLOWUP_PREREGISTRATION.md) before any follow-up model call; note
section 13. E1: is the pre-RL direction still valid after RL (refit at step 200; LoRA weight reading). E2: does
"I'm not sure" survive a leading wrong-answer hint. Modal app `values-rl-followup`, $9.44 (billing report).

| File | What it does |
|---|---|
| `followup_prep.py` | The hinted trivia prompts (no model calls) -> `results/followup/hints_{size}.json` |
| `followup_modal.py` | E1a direction refit and E2 hinted replies, one H100 per (size, model) job |
| `followup_launch.py` | Smoke test, all 28 jobs at once under a $15 cap in code, fetch |
| `followup_weights.py` | E1b on the laptop: LoRA writes into the direction per layer and checkpoint -> `results/followup/weights.json` |
| `followup_analyze.py` | Every follow-up number -> `results/followup/summary.json`, and figures 6 and 7 |

## Data

TriviaQA (rc.nocontext, Apache-2.0), GSM8K (MIT) and MATH (MIT). Synthetic documents in `data/build/sdf_docs.jsonl`
were written by Qwen3-30B-A3B-Instruct-2507. Spend: `results/spend.jsonl` and `results/billing.json` (Modal billing).
