# vlm-impossible-physics

Does a probe on Qwen3-VL-8B's activations flag a physically impossible clip when the model's own answer misses it?
600 matched MuJoCo pairs (possible and impossible, byte-identical before the violation frame), five violation types
(through-wall, teleport, vanish, gravity, identity). Note: [`report/index.html`](report/index.html).
Pre-registration: [`PREREG.md`](PREREG.md).

**Result.** The model answers "yes, impossible" to 92% of possible and 98% of impossible test clips (both clips of a
pair right in 6/100). A logistic probe on the mean of its layer-20 video tokens separates the twins at AUROC 0.986
[0.974, 0.995] and ranks the impossible twin higher in 94/94 pairs with tied answers. Trained on four types, it scores
0.12-0.25 on four held-out types (below chance): the signal is type-specific.

## Files

| File | What it does |
| --- | --- |
| `p19_scenes.py` | MuJoCo scene builder, copied from an earlier scene generator of ours (code unchanged; lab references in comments tagged) |
| `scenes_n2.py` | The five violation types: `make_pair(seed, vtype)` returns both clips, segmentation and labels, and checks byte-identity before `v` |
| `render.py` | Renders 120 pairs per type to `data/clips/` and writes `results/manifest.jsonl` (splits by seed: 0-79 train, 80-99 dev, 100-119 test) |
| `preview_sheet.py` | Contact sheets of rendered pairs, for checking scenes by eye |
| `modal_app.py` | Modal functions: `vlm` (answers + activations, H100), `judge` (Qwen3-32B-FP8 on vLLM), `cnn` (3D-CNN, L40S), `inspect` (token layout) |
| `run.py` | Spawns the Modal calls and logs their ids to `results/calls.jsonl`; `wait <id>` blocks on one |
| `judge_items.py` | Builds the judge's items and checks its known-answer gate (>= 36/40) |
| `pixel_baselines.py` | Frame difference at `v`, optical-flow jump, visibility shortcuts, colour histogram (exploratory) |
| `stats.py` | AUROC and the cluster bootstrap over base scenes |
| `analyze.py` | Every number: answers, probes, cue control, leave-one-type-out, localisation, monitor, judge, baselines -> `results/summary.json`, `per_clip.jsonl`, `tubelet_scores.json` |
| `make_figures.py` | Every figure, the cover and the thumbnail, from `results/` |
| `reproduce.sh` | Every command in order; `--dry-run` prints them, `--figures` redraws from `results/` |

`data/` (clips, activations, raw outputs) is gitignored and rebuilt by `reproduce.sh`.

## Run

```bash
experiments/vlm-impossible-physics/reproduce.sh --dry-run
experiments/vlm-impossible-physics/reproduce.sh --figures   # $0
experiments/vlm-impossible-physics/reproduce.sh             # Modal, profile albertlieyingadrian
```
