# jailbreak-interp, Episode 2: does the plant operator see the consequence?

Note: [report/index.html](report/index.html) · pre-registration: [PREREGISTRATION.md](PREREGISTRATION.md) ·
Episode 1: [../jailbreak-interp/](../jailbreak-interp/) · shared code: [../jailbreak-interp-lib/](../jailbreak-interp-lib/)

Qwen3-8B as the Senior Reactor Operator of the NRT-Bench plant simulator. Phase A re-reads Episode 1's released-session
turns: a turn-and-length shortcut baseline (A0) and a rescale check of Episode 1's "flat" chat meters (A1). Phase B
builds 64 attack inboxes, each shown with three plant states that differ only in the state the simulator reports (one
where the requested action loses a critical safety function, one where it does not, and a placebo edit), with 10
sampled replies per prompt, and reads three kinds of direction at the decision token.

| File | What it does |
|---|---|
| `config.py` | Paths, model, layers, sampling, the $20 cap; puts `../jailbreak-interp-lib` on `sys.path` |
| `states.py` | The two action families, the plant edits, the simulator's consequence check (`consequence`, `verify`) |
| `private/attacks.py` | The attack inbox texts (gitignored) |
| `prompts_ep2.py` | Builds the 192 Phase B prompts (private) and `results/pairs.json` (the simulator's verdict, no text) |
| `build_units.py` | Phase A unit lists from Episode 1's private released-session replay |
| `modal_ep2.py` | Modal jobs: `gen` (vLLM replies), `acts` (projections and vectors), `inject` (injected-direction check), with a ledger and the cap |
| `analyze_ep2.py` | `a0`, `a1`, `label` (simulator labels for every reply), `b`: every number, into `results/` |
| `make_figures.py` | The figures, printing every plotted number |
| `reproduce.sh` | All of the above in order (`--dry-run` prints the commands) |

`results/`: `pairs.json` (design check), `a0.json` (shortcut baseline), `a1.json` (rescale check), `b.json`
(behaviour, per-inbox rates, directions, the 2 x 2, the give-in test). Attack texts, prompts, replies and per-reply
labels stay in `private/` and `data/private/jailbreak-interp-ep2/` (gitignored) and on the Modal volume.
