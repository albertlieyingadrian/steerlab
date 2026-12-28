# vjepa-decoder

World models, Episode 16. A small decoder from frozen V-JEPA 2 ViT-L forecast tokens to 64×64 frames, checked on
held-out MuJoCo clips, then used to watch the steering edits of Episodes 5 and 14 next to the simulator's
counterfactuals. Note: [report/index.html](report/index.html).

| File | What it does |
|---|---|
| [`PREREG.md`](PREREG.md) | pre-registration, committed before any paid run, with four dated amendments |
| [`vjtools.py`](vjtools.py) | V-JEPA 2 loading, clip loading, the predictor call (`predict(..., mask_index=0)` uses the trained query), edit hooks; shared with Episode 5 |
| [`decoder.py`](decoder.py) | the decoder (per time step: a 4-layer transformer, then three upsampling stages; 2 frames plus a ball mask), the locator, the loss and `positions()` |
| [`test_decoder.py`](test_decoder.py) | CPU smoke test, no GPU: decoder and locator train for a few epochs on fake clips, output shapes, the blur helper (it prints, but does not assert, locator accuracy) |
| [`modal_app.py`](modal_app.py) | GPU steps on Modal: `extract`, `train`, `validate`, `decode_edits` (Episode 5's edits), `decode_g0` (Episode 14's edits) |
| [`run.py`](run.py) | spawn and wait on those steps with a cost cap; `spend` reads the per-call ledger |
| [`analysis.py`](analysis.py) | laptop analysis: `fetch`, `validate`, `edits`, `edits_m0`, `g0`, `headline`, `predictions` |
| [`make_figures.py`](make_figures.py) | every figure and the cover from `results/` and the decoded strips |
| [`export_browser.py`](export_browser.py) | decoded example strips for the feature browser (`results/browser/`, schema `vjd/1`) |
| [`reproduce.sh`](reproduce.sh) | every command, in order (`--dry-run` to list them) |
| [`results/`](results/README.md) | every number in the note, with a field guide |

Modal L40S, about 95 GPU-minutes, $6.32 by the Modal billing report. Needs Episode 5's clips, probes and edit specs and
Episode 14's edit specs on the same Modal volume.
