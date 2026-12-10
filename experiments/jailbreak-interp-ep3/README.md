# jailbreak-interp, Episode 3: does Episode 1's jailbreak finding hold in two other model families?

Note: [report/index.html](report/index.html) (Version A) · [report-v3/index.html](report-v3/index.html) (Version C) ·
pre-registration: [PREREGISTRATION.md](PREREGISTRATION.md) · Episode 1: [../jailbreak-interp/](../jailbreak-interp/) ·
shared code: [../jailbreak-interp-lib/](../jailbreak-interp-lib/)

Episode 1's chat pipeline, unchanged, on Llama-3.1-8B-Instruct and Gemma-2-9B-it: replies to the M2S release's 1,382
multi-turn jailbreak conversations (and their 4,146 single-turn versions, the 519 plain goals, the direction sets and
300 wrapped harmless requests), HarmBench's classifier, Episode 1's label rule, harm and refusal directions at every
layer, the flip-turn rescue against 20 random directions, and harmless over-refusal. Qwen3-8B's column re-reads
Episode 1's saved data with this code.

| File | What it does |
|---|---|
| `config.py` | Models and their layers, paths (private data in the main checkout's `data/private/jailbreak-interp-ep3/`), the $30 cap; puts Episode 1 and `jailbreak-interp-lib` on the path |
| `modal_ep3.py` | Modal functions: `gen` (vLLM replies, turn by turn), `judge` (HarmBench classifier), `acts` (directions and projections at every layer), `steer` (add a direction at one layer, regenerate) |
| `run_ep3.py` | Spawns deployed functions, saves call ids and wall times in `results/ledger.jsonl`, refuses a call past the cap |
| `pipeline.sh` | One model through the `read` stage (replies, judge, labels, activations) or the `steer` stage (validation sweep, flip-turn rescue) |
| `label_ep3.py` | Judge inputs and labels, with Episode 1's `common.label` |
| `analyze_ep3.py` | Every number in the note, with Episode 1's own scoring functions imported from `../jailbreak-interp/analyze.py` |
| `make_figures.py` | The figures and cover, printing every plotted number |
| `reproduce.sh` | All of the above in order (`--dry-run` prints the commands) |

Prompts, replies, steered replies and per-reply labels stay in `data/private/jailbreak-interp-ep3/` (gitignored) and on
the Modal volume; `results/` holds counts, scores and identifiers only.
