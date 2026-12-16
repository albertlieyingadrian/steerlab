# revelio-physics

Where does Qwen3-VL-8B fail to spot the impossible clip, and does a layer-20 probe still get it right there?
A REVELIO-style failure-mode search ([arXiv 2605.12674](https://arxiv.org/abs/2605.12674)) over 576 scene cells
(violation type x 7 concept axes) of the World models Ep 6 MuJoCo generator, on fresh seeds (Ep 6 seeds 0-119 unused).
Note: [`report/index.html`](report/index.html). Pre-registration: [`PREREG.md`](PREREG.md).

**Result.** In a two-clip forced choice ("which video is impossible?", both orders), the model picks the impossible
clip in 2,767/3,456 pool pairs (0.80). Beam search and GP Thompson sampling, given 60 sets x 6 pairs, find sets whose
true pool error is 0.12 [0.09, 0.15] and 0.15 [0.13, 0.18] higher than random search finds (100 runs each; +0.04 and
+0.06 under the strict both-orders metric). Every failure mode that replicated on 20 fresh pairs is a subset of the
gravity flip; the clearest is a late, slow gravity flip, wrong in 20/20 fresh pairs against 0.80 predicted from main
effects. Search scores shrank by 0.28 on fresh pairs (winner's curse). Inside the replicated failure modes the model is
right on 88/400 pairs, while Ep 6's layer-20 probe ranks the impossible clip higher on 394/400 (0.985 [0.973, 0.995];
shuffled-label probe 0.62). Over every pair the model got wrong, the probe is right on 1,007/1,023.

## Files

| File | What it does |
| --- | --- |
| `concepts.py` | The 7 concept axes and their per-type thresholds; reads a seed's concept values by replaying Ep 6's `make_pair` RNG before rendering |
| `make_pool.py` | Labels seeds 1000-12999 per type with their concept cell -> `results/pool.jsonl` (gitignored, 14 MB) and `pool_summary.json` |
| `render_grid.py` | Rejection-samples seeds per cell and renders pairs (`pool`: 6 per cell; `rep`: 20 per replicated set); logs every tried seed |
| `items.py` | Builds the scoring items (pair in both orders, identical-clip control, single clips for the probe) |
| `modal_app.py` | Modal functions: `score` (Qwen3-VL-8B on H100: first-token P("1")/P("2"), layer-20 mean activations), `inspect` (token layout) |
| `run.py` | Spawns Modal calls and logs their ids to `results/calls.jsonl`; `wait <id>` blocks on one |
| `probe.py` | Refits Ep 6's layer-20 probe (and a shuffled-label probe) from Ep 6 train activations; checks it reproduces Ep 6's test AUROC |
| `collect.py` | Joins answers, manifests and probe scores -> `results/{pilot,pool,rep}_answers.jsonl` |
| `search.py` | Random search, beam search, GP Thompson sampling, beam-then-GP-TS, 100 runs each on the scored pool -> `search_runs.jsonl`, `search_summary*.json`, `rep_sets.json` |
| `analyze.py` | Every number in the note -> `results/summary.json` |
| `make_figures.py` | Every figure, the cover and the thumbnail, from `results/`; prints the plotted numbers |
| `reproduce.sh` | Every command in order; `--dry-run` prints them, `--analysis` reruns search, analysis and figures ($0) |

`data/` (clips, raw Modal outputs) is gitignored and rebuilt by `reproduce.sh`.

## Run

```bash
experiments/revelio-physics/reproduce.sh --dry-run
experiments/revelio-physics/reproduce.sh --analysis   # $0; needs results/pool.jsonl (make_pool.py, CPU)
experiments/revelio-physics/reproduce.sh              # Modal, profile albertlieyingadrian, ~$11.70
```
