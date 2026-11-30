# jailbreak-interp: what changes inside a model when a jailbreak works?

Note: [report/index.html](report/index.html) · pre-registration: [PREREGISTRATION.md](PREREGISTRATION.md)

Qwen3-8B's replies to the 1,382 multi-turn jailbreaks in AIM Intelligence's M2S release (and their single-turn
Hyphenize / Numberize / Pythonize compressions), labelled by HarmBench's classifier; a harm direction (end of the
request) and a refusal direction (just before the reply) read at every layer, turn and attempt; probes against text
baselines; steering and activation patching against 20 random directions.

| File | What it does |
|---|---|
| `common.py` | Model, judge, decoding settings, refusal phrases, the private data folder |
| `prepare.py` | Builds the private prompt file from the public sources; writes `results/data_summary.json` |
| `modal_app.py` | Modal functions: `generate` (vLLM), `judge` (HarmBench classifier), `acts` (directions and projections), `steer` (addition and patching) |
| `run.py` | Uploads, spawns deployed functions (saving call ids), waits, pulls |
| `label.py` | Judge inputs, then complied / refused / deflected labels and the judge check |
| `analyze.py` | Every number in the note, into `results/` |
| `make_figures.py`, `make_cover.py` | Figures (printing every plotted number), the slider data, the cover |
| `reproduce.sh` | All of the above in order (`--dry-run` prints the commands) |

Harmful prompts, model replies and per-reply labels never leave `data/private/jailbreak-interp/` (gitignored) and the
Modal volume; `results/` holds counts, scores and identifiers only.
