# Do character traits survive RLVR?

Research note: https://albertlieyingadrian.github.io/steerlab/experiments/trait-persistence-rlvr/report/
Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md), committed before any RL run (two amendments at the
bottom, both before any arm ran).

Qwen3-4B (thinking off) is given three habits at once by context distillation (LoRA SFT on its own replies written
under a system prompt that describes them): it ends replies with "As the saying goes: <proverb>", uses British
spelling, and is warm and encouraging toward the user. It is then trained with GRPO on GSM8K, where the reward checks
only the last `\boxed{}`, in two regimes (standard: lr 4e-5, 100 steps; strong: lr 1e-4, 300 steps), next to a
random-reward control, SFT on GSM8K's gold solutions, and a no-trait twin. Every arm is evaluated greedily at 7 fixed
checkpoints on 300 GSM8K test problems (accuracy and in-domain habits) and 150 held-out Dolly prompts (off-domain).
The intervention replays 16 rows of the trait SFT data per GRPO step.

## Results

See the note (Key results and Section 4). Every number is recomputed by `analyze.py` from `results/raw/`.

## Files

| File | What it does |
|---|---|
| `traits.py` | The rulers (British spelling list, proverb regex, GSM8K answer check), the warmth question, the trait system prompt |
| `tests/test_traits.py` | 39 known-answer cases for the rulers |
| `prepare.py` | Builds every prompt set in `data/` from cached Dolly-15k and GSM8K (seed 0) |
| `modal_app.py` | Everything on a GPU (Modal, one H100 per call): generation, SFT, the arms, the warmth judge |
| `launch.py` | Launches Modal calls under a $75 cap in code, fetches outputs into `results/raw/`, builds the SFT sets |
| `judge.py` | The reference-label sheet, the judge passes and the judge check |
| `analyze.py` | Rates, bootstrap intervals, retention, the pre-registered predictions and diagnostics -> `results/summary.json` |
| `make_figures.py`, `make_cover.py`, `make_tables.py` | Figures, cover and the predictions table, from `results/` |
| `reproduce.sh` | Every command in order (`--dry-run` prints them) |
