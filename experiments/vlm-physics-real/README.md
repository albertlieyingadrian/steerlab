# vlm-physics-real

Does World models Ep 6's picture (Qwen3-VL-8B's answer misses what a probe on its video tokens sees) hold on realistic
footage? IntPhys 2 Main (1,012 videos: 253 scenes x 2 possible + 2 impossible) and Physics-IQ's 198 real videos (all
possible, plus each one time-reversed). Note: [`report/index.html`](report/index.html). Pre-registration:
[`PREREG.md`](PREREG.md). Full record: [`results/README.md`](results/README.md).

**Result.** On IntPhys 2 the answer is at chance in every single-video format (yes/no AUROC 0.502, possible/impossible
0.507), and picks the impossible twin 66% of the time when shown both videos. A logistic probe refit on the mean of the
video tokens, scored on held-out scenes, reaches 0.740 [0.709, 0.773] (0.82-0.91 on permanence and immutability, 0.53
on solidity). Ep 6's MuJoCo probe, applied unchanged, scores 0.543. Pixel baselines stay at 0.50-0.54. On real
Physics-IQ footage the yes/no answer calls 64% of real videos impossible; the balanced format calls 3% impossible.

## Files

| File | What it does |
| --- | --- |
| `modal_app.py` | Modal functions: `fetch` (IntPhys 2 Main + Physics-IQ, manifest), `ep6` (Ep 6's pooled activations), `vlm` (answers + activations, H100), `pack` (one array per dataset and input), `pixels` (pixel scores and the pixel probe's features) |
| `run.py` | Spawns the Modal calls with a hard $20 cap (worst case per launch), logs them to `results/calls.jsonl`; `wait`, `settle`, `spent` |
| `stats.py` | AUROC and the cluster bootstrap (copied from Ep 6) |
| `analyze.py` | Every number: the Ep 6 reproduction gate, answers, zero-shot and refit probes (nested, scene-grouped), controls, pixels, cue, Physics-IQ, predictions, exploratory checks (Amendment A1) -> `results/summary.json`, `results/per_video.jsonl` |
| `solidity_check.py` | Amendment A2 (exploratory, CPU, $0): solidity-only refit probes (mean, best moment, last token, per layer), other-three-types and Ep 6 through-wall transfer, controls -> `results/solidity_check.json` |
| `make_figures.py` | Every figure, the cover and the thumbnail, from `results/` |
| `reproduce.sh` | Every command in order; `--dry-run` prints them, `--figures` redraws from `results/` |

`data/` (videos, activations, raw outputs) is gitignored and rebuilt by `reproduce.sh`.

## Licences

IntPhys 2 is CC BY-NC 4.0 and limited to evaluation and tagging; we use it for both and publish no frames, only
aggregates and the model's own replies. Physics-IQ is CC BY 4.0; we publish no frames from it either.

## Run

```bash
experiments/vlm-physics-real/reproduce.sh --dry-run
experiments/vlm-physics-real/reproduce.sh --figures   # $0
experiments/vlm-physics-real/reproduce.sh             # Modal, about $7; needs a Hugging Face token for IntPhys 2
```
