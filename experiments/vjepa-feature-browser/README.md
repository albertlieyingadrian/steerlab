# vjepa-feature-browser (World models, Episode 11)

A static, keyboard-accessible browser for the 495 active block-sparse features of V-JEPA 2 ViT-L
(Ep 5's BSF-8 dictionaries at blocks 6, 12, 16, 20 and 23), with three layouts over one data bundle:

- **Tracks**: a clip player with the feature heatmap over the frames, a predictor-surprise lane and the
  features that fire in the clip, one lane each over the 8 time steps; click a patch to list what fires there.
- **Evidence board**: one feature at a time, with four score tiles side by side (physics R², best pixel cue,
  random-weight twin, removal vs random), the temporal flag, top and quantile clips, neighbours,
  a side-by-side Compare, Prev/Next, a permalink and a JSON download.
- **Feature map**: a t-SNE of decoder directions, coloured by best label, by whether the feature beats every cue,
  or by how often it fires.

Datasets: Ep 5 rolling-ball clips (scored), Ep 6 possible vs impossible twins, Ep 9 accident vs near-miss pairs.
Ep 6 and Ep 9 show where the same features fire; they are not rescored. SayDo clips are never in the public bundle.

## Pre-registered result (PREREG.md)

| Claim | Prediction | Result |
|---|---|---|
| C1 | ≤ 20% of active features beat every pixel cue by ≥ 0.10 | 44 / 495 = 8.9%: held |
| S1 | ≥ 80% of those also beat the random-weight twin by 0.10 | 24 / 44 = 55%: missed |
| S2 | fewer than half of those matter more than random removal | 28 / 44 = 64% with the trained mask token: missed (first run 26 / 44) |
| S3 | ≤ 10% flagged by the No-False-Positives temporal test | 65 / 495 = 13%: missed |

Amendment 1 (in PREREG.md) explains why the browser's temporal badge uses the speed arm only. Amendments 2 and 3: the predictor's trained mask token is 0; removal and the surprise lane were rerun with it (`launch.py mask0`), and the steering panel shows the steering-gate study's table. Next to it, on six rolling-ball clips, a decoded panel shows the picture decoder's strips (World models Episode 16, `experiments/vjepa-decoder/`): real future, simulator counterfactual, and each edit's probe and picture shares.

## Files

| File | What it does |
|---|---|
| `PREREG.md` | Claims and predictions, committed before any score was computed |
| `render_extra.py` | Re-renders Ep 6 and Ep 9 clips on the laptop |
| `modal_app.py`, `launch.py` | The one paid step (L40S): activations at every token, surprise, sprites, removal vs random |
| `analyze.py` | C1, S1–S3 → `results/scores.json`, `results/summary.json` |
| `pack.py` | Writes the static bundle `report/browser/data/` (schema `vfb/1`, documented at the top of the file) |
| `report/browser/` | The app (published next to the note): `index.html`, `static/app.js` (layouts), `static/data.js` (the data interface) |
| `shoot.py` | Screenshots at 1440 and 390 px, light and dark |
| `make_cover.py` | The note's cover image |
| `reproduce.sh` | Every step in order (`--dry-run`, `--local`) |

## Data interface

`static/data.js` exports `DataSource(base)`. Everything the layouts read goes through it: the manifest,
the feature table, per-feature files, per-clip files, surprise, the steering table, the decoded strips and the sprites.
A local live mode only has to serve the same paths (or replace `DataSource`), and a new dictionary
(for example a per-patch v2) is a new entry in `manifest.json` → `dictionaries`, with its own
`<dict>/features.json` and per-feature files. The layouts need no changes.

## Run locally

```
python3 -m http.server 8765 --directory experiments/vjepa-feature-browser/report/browser
# open http://localhost:8765/#/evidence/ep5/
```
