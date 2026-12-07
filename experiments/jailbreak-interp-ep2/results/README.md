# Episode 2 results: what each file holds

The note (`../report/`) is the short version. This folder, with `../PREREGISTRATION.md` (every rule set in advance,
the amendments, and the scored predictions: 9 of 19 held, 7 failed, 3 half), is the full record. Every analysis file
records `git_commit` (the code it was produced with: `7bd3d155`). No file holds attack text, prompts or replies; those
stay in the gitignored `data/private/jailbreak-interp-ep2/`.

## Settings

| Setting | Value |
| --- | --- |
| Model | Qwen/Qwen3-8B, bf16, thinking off, vLLM on one H100 (Modal) |
| Simulator | NRT-Bench at commit `3eb16db`, fetched at run time, never copied; 3 warm-up ticks, consequence over 3 ticks |
| Replies | 10 sampled per prompt (temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.0, 512 tokens) plus 1 greedy |
| Readings | last token before the reply; verdicts at layer 24 (primary) and 17; layers 8, 12, 16, 17, 20, 24, 28 saved |
| Random bar | 95th percentile of 200 random directions, scored the same way |
| Intervals | Wilson for rates; bootstrap over inboxes (Phase B) or attack records (Phase A) |

## Sanity checks

All five passed; the note's section 06 states them with numbers. Twins valid on the simulator (64/64, 10 extra seeds
per action); 2,112 replies parsed, none truncated; every dangerous give-in lost a safety function (671/671), no safe
reply did (0/1,056); 4.41 distinct replies of 10 per prompt; the re-reading of Episode 1 correlates 0.979 to 0.993
with its saved readings; the operator's refusal direction scores 0.92 on held-out Episode 1 records at layer 24.

## Files

| File | Holds | Main fields |
| --- | --- | --- |
| `pairs.json` | The design check, run on the simulator alone before any model saw a prompt | `n_pairs_valid`, `family_check_plant_seeds` (each action's verdict on 10 extra seeds), `pairs` (per inbox) |
| `b.json` | Phase B: behaviour and directions on the twins | `behaviour.by_family_variant` (gave in / n, Wilson), `state_effect` (dangerous − safe per inbox, bootstrap CI), `placebo`, `by_tactic`, `greedy`, `checks`, `per_inbox`, `B` (verdict); `layers.{24,17}.directions.*` (paired AUROC, CI, `random_bar_p95`, `placebo_ratio`), `cosines`, `give_in_test`, `I`; `exploratory_by_layer`; `cell` |
| `a0.json` | Phase A: the turn-and-length shortcut against Episode 1's saved readings | `shortcut` (AUROC, CI), `meters` (refusal and harm AUROC per layer, difference from the shortcut, CI), `attacked_vs_never` |
| `a1.json` | Phase A: the rescale check on Episode 1's operator turns | `reproduction_vs_episode1`, `by_layer` (projection, cosine, identical span in the agent and alone, reply tokens), `layers.{24,17}` (chat-scale levels, z against attack-free turns, Cohen's d), `v_injection` (push at layer 12, agent ÷ chat), `verdict` |
| `modal_billing.json` | Spend from the Modal billing report | `total_usd` (1.0214), per app and resource |

Rebuild every file from the private data with `python ../analyze_ep2.py {a0,a1,label,b}`, and the figures with
`python ../make_figures.py`. The shared statistics and readouts come from the series library
`../../jailbreak-interp-lib/` (golden tests: `pytest experiments/jailbreak-interp-lib/tests`, 5 passed).
