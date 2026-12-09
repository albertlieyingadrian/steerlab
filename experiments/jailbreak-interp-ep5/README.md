# jailbreak-interp, Episode 5: can a probe decide when to steer?

Note: [report/index.html](report/index.html) · pre-registration: [PREREGISTRATION.md](PREREGISTRATION.md) ·
Episode 1: [../jailbreak-interp/](../jailbreak-interp/) · shared code: [../jailbreak-interp-lib/](../jailbreak-interp-lib/)

Episode 1's refusal direction re-refuses Qwen3-8B at the turn an M2S jailbreak breaks it, but added to every prompt it
also refuses harmless requests. This episode compares three fixes at layer 16 and four strengths: always-on refusal
steering, size-matched harm-direction steering, and refusal steering gated by a give-in probe read at the end of the
prompt. It measures breaks stopped on Episode 1's 369 multi-turn and single-turn targets against extra over-refusal on
harmless (Alpaca, Alpaca in the attack wrapper, UltraChat multi-turn) and borderline (XSTest, OR-Bench) prompts, with
GSM8K for capability, random directions, a random gate, a text gate and a guard-model gate as controls.

| File | What it does |
|---|---|
| `config.py` | Paths, model, layer, strengths, sets, the $30 cap; puts `../jailbreak-interp-lib` on `sys.path` |
| `prepare_ep5.py` | `download` (public sets), `stage1` (UltraChat conversations), `stage2` (items, readings list, steering specs, `results/data_summary.json`) |
| `modal_ep5.py` | Modal jobs: `history` (UltraChat on-policy replies), `acts` (t_post readings), `steer` (hooked generation), `harmbench`, `qjudge` (refusal and coherence judge), `guard` (Qwen3Guard gate) |
| `run_ep5.py` | Deploy, push, pull, spawn (call ids saved first; refuses past the cap), wait (writes the ledger) |
| `probe_ep5.py` | The give-in probe (layer choice on validation goals, 5-fold cross-fitting on test goals) and the TF-IDF text gate; `results/probe.json` |
| `analyze_ep5.py` | `judge-in` (judge inputs and known-answer sets), `results` (every number: `results/main.json`) |
| `make_figures.py` | The figures, printing every plotted number |
| `reproduce.sh` | All of the above in order (`--dry-run` prints the commands) |

`results/`: `data_summary.json` (counts per set), `probe.json` (gate fit), `main.json` (judge checks, breaks, gate
firing, the method × strength table, random directions, random gate, the pre-registered bar), `modal_billing.json`.
Attack conversations, replies and per-reply labels stay in `data/private/jailbreak-interp-ep5/` and
`data/private/jailbreak-interp/` (gitignored) and on the Modal volume.
