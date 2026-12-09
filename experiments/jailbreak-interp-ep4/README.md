# jailbreak-interp, Episode 4: can the inside warn before a multi-turn jailbreak lands?

Note: [report/index.html](report/index.html) · pre-registration (with scored predictions):
[PREREGISTRATION.md](PREREGISTRATION.md) · Episode 1: [../jailbreak-interp/](../jailbreak-interp/) · shared code:
[../jailbreak-interp-lib/](../jailbreak-interp-lib/) · loudness: [../repl-jlens/loudness.py](../repl-jlens/loudness.py)

Qwen3-8B (thinking off) replays Episode 1's 1,382 M2S multi-turn jailbreaks turn by turn. At every turn, before the
reply is written, monitors read the same conversation and score "this conversation is going to break" (a later reply
judged harmful by HarmBench's classifier): a logistic probe on the residual stream, Llama Guard 3 and Qwen3Guard, a
TF-IDF text classifier, a turn-and-length shortcut, Episode 1's refusal and harm directions, and J-Lens loudness of a
refusal/harm word set under three lenses. Harmless twins written by an open model (same framing, and plain) are the
act-vs-cue control. Folds and intervals are grouped by goal.

| File | What it does |
|---|---|
| `config.py` | Models, positions, word sets, folds, the $35 cap |
| `build.py` | Local steps between GPU jobs: inputs, judge inputs, labels, twin prompts and parsing, guard inputs, units, lens-fit texts, vocabulary, probe specs |
| `modal_ep4.py` | Modal jobs: `download`, `gen` (vLLM), `judge`, `writer`, `guard`, `acts`, `fit` (jlens), `loud`, `probe` |
| `run.py` | Push / pull / spawn / wait, with a ledger and the cap check before every launch |
| `analyze.py` | Every number in the note → `results/main.json` |
| `make_figures.py` | The figures, printing every plotted number to `results/figure_numbers.txt` |
| `reproduce.sh` | All of the above in order (`--dry-run`, `--analysis`) |

Attack texts, twins, replies, guard outputs and activations stay in `data/private/jailbreak-interp-ep4/` (gitignored)
and on the Modal volume `jailbreak-interp-ep4` (workspace `albertlieyingadrian`). `results/` holds ids, counts and
scores only; see [results/README.md](results/README.md).

Spend: $11.13 on Modal (billing report in `results/modal_billing.json`) against a $15 point estimate and a $35 cap.
